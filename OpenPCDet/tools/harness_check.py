"""Intervention harness check for five target Car detections (harness_check stage).

Deletes a locked fraction of points inside one predicted box, re-runs the
PointPillars eval path on that in-memory cloud, and associates the new Car
prediction back to the original box by 3D IoU.

Removal and thinning are the same random delete. This script does not train,
does not edit velodyne bins, and does not overwrite result.pkl.
"""

import argparse
from pathlib import Path

import numpy as np

from point_reliance import runtime

# tools/ and OpenPCDet/ must be on sys.path before pcdet is imported. This
# stage never changed directory, so relative paths resolve from the caller.
runtime.use_tools_path()

from point_reliance.association import associate  # noqa: E402
from point_reliance.audits import confirm_detection_counts, confirm_locked_artifacts  # noqa: E402
from point_reliance.config import (  # noqa: E402
    ASSOC_IOU,
    DETECTOR_SCORE_THRESHOLD,
    F0_IOU_MIN,
    F0_SCORE_TOL,
    FRACTIONS,
    MASK_DEFINITION,
    OPERATION_NOTE,
    SEED,
)
from point_reliance.detector import count_deleted_in_fov, forward_cloud, load_model  # noqa: E402
from point_reliance.edits import other_car_boxes, other_car_edit_ok, prepare_removal  # noqa: E402
from point_reliance.kitti_io import (  # noqa: E402
    box_from_row,
    index_infos,
    index_results,
    load_pickle,
    load_velodyne,
    read_detection_rows,
)
from point_reliance.paths import (  # noqa: E402
    DEFAULT_CFG,
    DEFAULT_CKPT,
    DEFAULT_DATA_ROOT,
    DEFAULT_INFOS,
    DEFAULT_RESULT,
    DEFAULT_VELODYNE,
    DEFAULT_WALKED,
    DEFAULT_BASELINE_SUMMARY,
    DEFAULT_DETECTION_CSV,
    results_dir,
    stage_output_dir,
)
from point_reliance.results_io import (  # noqa: E402
    SMOKE_COLUMNS,
    bool_text,
    copy_outputs,
    score_text,
    write_rows_csv,
    write_text,
)
from point_reliance.stamps import file_stamp, stamp_tree, velodyne_bin_paths  # noqa: E402

DEFAULT_OUTPUT = stage_output_dir("harness_check")
DEFAULT_COPY = results_dir("harness_check")
COPY_NAMES = (
    "smoke.csv",
    "sidecar.txt",
    "check_log.txt",
)


def parse_args():
    """Parse CLI paths. Defaults are inside this repository."""
    parser = argparse.ArgumentParser(description="Interior-removal harness check")
    parser.add_argument("--result-pkl", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--infos-pkl", type=Path, default=DEFAULT_INFOS)
    parser.add_argument("--detection-csv", type=Path, default=DEFAULT_DETECTION_CSV)
    parser.add_argument("--walked-txt", type=Path, default=DEFAULT_WALKED)
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument("--velodyne-dir", type=Path, default=DEFAULT_VELODYNE)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--cfg-file", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--copy-dir", type=Path, default=DEFAULT_COPY)
    return parser.parse_args()


def _highest_score(cands):
    """Highest score, then smaller pred_idx, then frame_id, for a stable pick."""
    return max(cands, key=lambda row: (row["score"], -row["pred_idx"], row["frame_id"]))


def select_smoke(rows):
    """Pick the five smoke rows. Record a fallback note if a filter is empty.

    A fallback is written next to the slot; the filter itself is not
    silently rewritten.
    """
    notes = []

    near = [row for row in rows if row["range_m"] < 20.0 and row["num_points_in_box"] >= 100]
    if near:
        near_row = _highest_score(near)
    else:
        relaxed = [row for row in rows if row["range_m"] < 20.0]
        if not relaxed:
            relaxed = [row for row in rows if row["num_points_in_box"] >= 100]
        if not relaxed:
            raise ValueError("near-dense filter matched nothing and no closest row exists")
        near_row = _highest_score(relaxed)
        notes.append("near dense: filter matched nothing; picked closest high-score row")

    far = [row for row in rows if row["range_m"] >= 40.0]
    if far:
        far_row = _highest_score(far)
    else:
        far_row = max(rows, key=lambda row: (row["range_m"], row["score"]))
        notes.append("far: filter matched nothing; picked the farthest row")

    sparse = [row for row in rows if 1 <= row["num_points_in_box"] < 20]
    if sparse:
        sparse_row = _highest_score(sparse)
    else:
        positive = [row for row in rows if row["num_points_in_box"] > 0]
        if not positive:
            raise ValueError("sparse filter matched nothing and no positive point row exists")
        sparse_row = min(positive, key=lambda row: (row["num_points_in_box"], -row["score"]))
        notes.append("sparse: filter matched nothing; picked the smallest positive point count")

    empty = [row for row in rows if row["num_points_in_box"] == 0]
    if empty:
        empty_row = _highest_score(empty)
    else:
        empty_row = min(rows, key=lambda row: (row["num_points_in_box"], -row["score"]))
        notes.append("empty box: filter matched nothing; picked the smallest point count")

    mid_slice = [
        row
        for row in rows
        if row["gt_matched"]
        and 20.0 <= row["range_m"] < 40.0
        and 20 <= row["num_points_in_box"] < 100
    ]
    if mid_slice:
        median_score = float(np.median([row["score"] for row in mid_slice]))
        mid_row = min(
            mid_slice,
            key=lambda row: (abs(row["score"] - median_score), row["pred_idx"], row["frame_id"]),
        )
    else:
        matched = [row for row in rows if row["gt_matched"]]
        if not matched:
            raise ValueError("mid filter matched nothing and no matched row exists")
        mid_row = min(
            matched,
            key=lambda row: (
                0 if 20.0 <= row["range_m"] < 40.0 else min(abs(row["range_m"] - 20.0), abs(row["range_m"] - 40.0)),
                0 if 20 <= row["num_points_in_box"] < 100 else abs(row["num_points_in_box"] - 20),
                -row["score"],
            ),
        )
        notes.append("mid: filter matched nothing; picked the closest matched row")

    slots = [
        ("near_dense", near_row),
        ("far", far_row),
        ("sparse", sparse_row),
        ("empty_box", empty_row),
        ("mid", mid_row),
    ]
    return slots, notes


def sidecar_text(slots, notes):
    """Definitions and the five targets, written before any forward pass."""
    lines = [
        "Harness check sidecar",
        "seed: %d" % SEED,
        "fractions: %s" % ", ".join("%.2f" % fraction for fraction in FRACTIONS),
        "num_removed: Python round(fraction * num_points_before), half even",
        "operation: %s" % OPERATION_NOTE,
        "association: highest 3D IoU of a new Car box to the original predicted box",
        "iou helper: d3_box_overlap on KITTI camera boxes",
        "association bar: %.2f (detection-table match bar, not official AP 0.7)" % ASSOC_IOU,
        "sensor range (raw field range_m): horizontal lidar sqrt(x^2+y^2)",
        "interior mask: %s" % MASK_DEFINITION,
        "fov: n_deleted_in_fov is informational. The mask is not FOV-filtered.",
        "detector: pointpillar_7728.pth through the PointPillars evaluation path",
        "source predictions: post-processed detector outputs after score >= %.1f"
        % DETECTOR_SCORE_THRESHOLD,
        "no confidence survival threshold in this stage",
        "targets:",
    ]
    for slot, row in slots:
        lines.append(
            "  %s frame_id=%s pred_idx=%d score=%.4f range_m=%.4f num_points=%d gt_matched=%s"
            % (
                slot,
                row["frame_id"],
                row["pred_idx"],
                row["score"],
                row["range_m"],
                row["num_points_in_box"],
                bool_text(row["gt_matched"]),
            )
        )
    if notes:
        lines.append("filter notes:")
        for note in notes:
            lines.append("  %s" % note)
    else:
        lines.append("filter notes: every slot matched its filter")
    lines.append("")
    return "\n".join(lines)


def run_point_checks(slots, velodyne_dir, result_by_id, info_by_id):
    """Accounting checks that do not need a forward pass.

    Returns (check_lines, prepared_by_key). prepared_by_key maps
    (frame_id, pred_idx, fraction) to the removal facts and modified cloud.
    """
    checks = []
    prepared = {}
    seen_identity = {}
    for slot, row in slots:
        frame_id = row["frame_id"]
        pred_idx = int(row["pred_idx"])
        original = load_velodyne(velodyne_dir, frame_id)
        box = box_from_row(row)
        info = info_by_id[frame_id]
        image_shape = info["image"]["image_shape"]
        other_boxes = other_car_boxes(result_by_id[frame_id], pred_idx)
        for fraction in FRACTIONS:
            facts = prepare_removal(original, box, fraction, frame_id, pred_idx)
            key = (frame_id, pred_idx, float(fraction))
            prepared[key] = {
                "slot": slot,
                "row": row,
                "original": original,
                "box": box,
                "other_boxes": other_boxes,
                "image_shape": image_shape,
                **facts,
            }
            prefix = "%s %s pred %d f=%.2f" % (slot, frame_id, pred_idx, fraction)
            if facts["num_points_before"] != int(row["num_points_in_box"]):
                checks.append(
                    (
                        False,
                        "%s num_points_before %d != csv %d"
                        % (prefix, facts["num_points_before"], int(row["num_points_in_box"])),
                    )
                )
            else:
                checks.append((True, "%s num_points_before matches detection-table CSV" % prefix))
            if facts["num_points_after"] != facts["num_points_before"] - facts["num_removed"]:
                checks.append((False, "%s interior count after delete is wrong" % prefix))
            else:
                checks.append((True, "%s num_points_after = before - removed" % prefix))
            if not facts["deleted_are_interior"]:
                checks.append((False, "%s deleted a point outside the target box" % prefix))
            else:
                checks.append((True, "%s deleted indices are inside the target" % prefix))
            if not facts["outside_unchanged"]:
                checks.append((False, "%s outside points changed" % prefix))
            else:
                checks.append((True, "%s outside points unchanged" % prefix))
            if not other_car_edit_ok(
                original[:, 0:3],
                facts["modified"][:, 0:3],
                facts["delete_idx"],
                other_boxes,
            ):
                checks.append((False, "%s other-car interior counts changed beyond shared points" % prefix))
            else:
                checks.append((True, "%s other cars change only by shared target points" % prefix))
            if float(fraction) == 0.0:
                identical = np.array_equal(facts["modified"], original) and facts["num_removed"] == 0
                checks.append(
                    (identical, "%s f=0 cloud identical and num_removed=0" % prefix)
                    if identical
                    else (False, "%s f=0 cloud was modified" % prefix)
                )
            if float(fraction) == 1.0 and facts["num_points_before"] > 0:
                emptied = facts["num_points_after"] == 0
                checks.append(
                    (emptied, "%s f=1 interior count is 0" % prefix)
                    if emptied
                    else (False, "%s f=1 left interior points" % prefix)
                )
            if slot == "empty_box":
                unchanged = np.array_equal(facts["modified"], original) and facts["num_removed"] == 0
                checks.append(
                    (unchanged, "%s empty box left the cloud unchanged" % prefix)
                    if unchanged
                    else (False, "%s empty box changed the cloud" % prefix)
                )
        # Determinism: every slot is redrawn at 0.50 so a single unlucky row
        # cannot hide a bug.
        first = prepare_removal(original, box, 0.5, frame_id, pred_idx)
        second = prepare_removal(original, box, 0.5, frame_id, pred_idx)
        same = np.array_equal(first["delete_idx"], second["delete_idx"])
        checks.append(
            (same, "%s %s pred %d f=0.50 delete indices match on a second draw" % (slot, frame_id, pred_idx))
            if same
            else (False, "%s %s pred %d f=0.50 delete indices differed" % (slot, frame_id, pred_idx))
        )
        identity = (frame_id, pred_idx)
        if identity in seen_identity and seen_identity[identity] != slot:
            checks.append(
                (
                    True,
                    "note: %s and %s selected the same detection; both are still checked"
                    % (seen_identity[identity], slot),
                )
            )
        seen_identity[identity] = slot
    return checks, prepared


def run_smoke_forwards(dataset, model, prepared, info_by_id):
    """Run one batch-of-one forward per prepared cell and attach association fields."""
    checks = []
    rows_out = []
    # Cache calib per frame. get_calib reads the calib file; that file is not edited.
    calib_by_frame = {}
    near_dense_f1_done = False
    for key in sorted(prepared.keys(), key=lambda item: (item[0], item[1], item[2])):
        facts = prepared[key]
        frame_id, pred_idx, fraction = key
        slot = facts["slot"]
        info = info_by_id[frame_id]
        if frame_id not in calib_by_frame:
            calib_by_frame[frame_id] = dataset.get_calib(info["point_cloud"]["lidar_idx"])
        calib = calib_by_frame[frame_id]
        n_fov = count_deleted_in_fov(
            facts["original"], facts["delete_idx"], calib, facts["image_shape"]
        )
        pred_dict = forward_cloud(dataset, model, info, facts["modified"])
        score_after, iou, survived = associate(pred_dict, facts["box"], calib)
        prefix = "%s %s pred %d f=%.2f" % (slot, frame_id, pred_idx, fraction)
        if slot == "near_dense" and float(fraction) == 1.0:
            near_dense_f1_done = True
            checks.append((True, "%s f=1 forward returned" % prefix))
        if float(fraction) == 0.0:
            if score_after is None:
                checks.append((False, "%s f=0 forward produced no Car" % prefix))
            else:
                iou_ok = iou >= F0_IOU_MIN
                score_ok = abs(score_after - float(facts["row"]["score"])) < F0_SCORE_TOL
                checks.append(
                    (
                        iou_ok and score_ok,
                        "%s f=0 iou=%.4f score_after=%.4f score_before=%.4f"
                        % (prefix, iou, score_after, float(facts["row"]["score"])),
                    )
                )
        rows_out.append(
            {
                "frame_id": frame_id,
                "pred_idx": pred_idx,
                "slot": slot,
                "fraction": "%.2f" % fraction,
                "score_before": "%.6f" % float(facts["row"]["score"]),
                "num_points_before": facts["num_points_before"],
                "num_removed": facts["num_removed"],
                "num_points_after": facts["num_points_after"],
                "outside_unchanged": bool_text(facts["outside_unchanged"]),
                "score_after": score_text(score_after),
                "iou_to_original": "%.6f" % iou,
                "survived_iou05": bool_text(survived),
                "n_deleted_in_fov": n_fov,
            }
        )
    if not near_dense_f1_done:
        checks.append((False, "near-dense f=1 forward did not run"))
    return checks, rows_out


def format_checks(checks):
    """One line per check, PASS or FAIL, plus a final count."""
    lines = ["Harness check correctness checks"]
    n_fail = 0
    for passed, message in checks:
        if passed:
            lines.append("PASS %s" % message)
        else:
            n_fail += 1
            lines.append("FAIL %s" % message)
    lines.append("failed: %d" % n_fail)
    lines.append("passed: %d" % (len(checks) - n_fail))
    lines.append("")
    return "\n".join(lines), n_fail


def main():
    """Select five targets, check the delete, forward each fraction, write the log."""
    args = parse_args()
    confirm_locked_artifacts(args)
    rows = read_detection_rows(args.detection_csv)
    confirm_detection_counts(rows, args.walked_txt)

    info_by_id = index_infos(load_pickle(args.infos_pkl))
    result_by_id = index_results(load_pickle(args.result_pkl))

    # The sidecar is written before any forward so the targets are fixed first.
    slots, notes = select_smoke(rows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = output_dir / "sidecar.txt"
    write_text(sidecar_path, sidecar_text(slots, notes))
    print(sidecar_path.read_text(encoding="utf-8"))

    before_bins = stamp_tree(velodyne_bin_paths(args.velodyne_dir))
    before_result = file_stamp(args.result_pkl)

    point_checks, prepared = run_point_checks(
        slots, args.velodyne_dir, result_by_id, info_by_id
    )
    point_log, point_fail = format_checks(point_checks)
    if point_fail:
        write_text(output_dir / "check_log.txt", point_log)
        copy_outputs(output_dir, args.copy_dir, COPY_NAMES)
        print(point_log)
        raise SystemExit(1)

    dataset, model = load_model(args.cfg_file, args.data_root, args.ckpt)
    forward_checks, smoke_rows = run_smoke_forwards(dataset, model, prepared, info_by_id)

    # The run must not have touched the clouds or the saved predictions.
    after_bins = stamp_tree(velodyne_bin_paths(args.velodyne_dir))
    after_result = file_stamp(args.result_pkl)
    bins_ok = before_bins == after_bins
    result_ok = before_result == after_result
    file_checks = [
        (
            bins_ok,
            "training/velodyne bin size and mtime unchanged (%d files)" % len(before_bins),
        ),
        (
            result_ok,
            "result.pkl size and mtime unchanged",
        ),
    ]
    if not bins_ok:
        file_checks[0] = (False, "training/velodyne bin size or mtime changed")
    if not result_ok:
        file_checks[1] = (False, "result.pkl size or mtime changed")

    all_checks = point_checks + forward_checks + file_checks
    check_log, n_fail = format_checks(all_checks)
    write_rows_csv(output_dir / "smoke.csv", SMOKE_COLUMNS, smoke_rows)
    write_text(output_dir / "check_log.txt", check_log)
    copy_outputs(output_dir, args.copy_dir, COPY_NAMES)
    print(check_log)
    if n_fail:
        raise SystemExit(1)
    print("wrote", output_dir / "smoke.csv")


if __name__ == "__main__":
    main()
