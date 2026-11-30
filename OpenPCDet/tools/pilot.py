"""Retention pilot on the locked harness interior delete (pilot stage).

Draws 200 Car rows from the detection table, stratified by the baseline
range bins, and runs one in-memory forward per row per locked fraction.
Retention counts a miss as zero. This driver does not train, does not edit
velodyne bins, does not overwrite result.pkl, and does not run the
retention controls.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from point_reliance import runtime

# tools/ and OpenPCDet/ must be on sys.path before pcdet is imported. This
# stage never changed directory, so relative paths resolve from the caller.
runtime.use_tools_path()

from point_reliance.association import associate  # noqa: E402
from point_reliance.audits import (  # noqa: E402
    audit_pilot_csv_rules,
    build_pilot_row,
    check_f0_forward,
    confirm_detection_counts,
    confirm_harness_smoke,
    confirm_locked_artifacts,
    file_change_note,
    require_equal,
)
from point_reliance.bins import RANGE_LABELS, annotate_car_row  # noqa: E402
from point_reliance.config import (  # noqa: E402
    ASSOC_IOU,
    EXPECTED_ELIGIBLE,
    EXPECTED_ELIGIBLE_MATCHED,
    EXPECTED_NEAR_AT_LEAST_100,
    EXPECTED_NEAR_UNDER_20,
    EXPECTED_RANGE_COUNTS,
    FRACTION_LABELS,
    FRACTIONS,
    MIN_POINTS,
    PILOT_N,
    POINTPILLARS,
    QUOTAS,
    SCORE_FLOOR,
    SEED,
    SURVIVAL_SCORE,
)
from point_reliance.detector import load_runtime  # noqa: E402
from point_reliance.edits import prepare_removal  # noqa: E402
from point_reliance.errors import PilotStop  # noqa: E402
from point_reliance.kitti_io import (  # noqa: E402
    box_from_row,
    cached_cloud_all_frames,
    read_detection_rows,
)
from point_reliance.paths import (  # noqa: E402
    DEFAULT_BASELINE_SUMMARY,
    DEFAULT_CFG,
    DEFAULT_CKPT,
    DEFAULT_DATA_ROOT,
    DEFAULT_DETECTION_CSV,
    DEFAULT_HARNESS_DIR,
    DEFAULT_INFOS,
    DEFAULT_RESULT,
    DEFAULT_VELODYNE,
    DEFAULT_WALKED,
    results_dir,
    stage_output_dir,
)
from point_reliance.results_io import (  # noqa: E402
    PILOT_COLUMNS,
    PILOT_IDENTITY_COLUMNS,
    append_row,
    atomic_write,
    bool_text,
    copy_outputs,
    file_has_rows,
    open_append_writer,
    parse_pilot_sidecar_identities,
    pilot_finished_keys,
    read_pilot_rows,
)
from point_reliance.seeds import num_to_remove, pilot_rank_token, rank_digest  # noqa: E402
from point_reliance.stamps import file_stamp, stamp_tree, velodyne_bin_paths  # noqa: E402
from point_reliance.tables import pilot_decision_lines, pilot_metric_lines  # noqa: E402

# result.pkl was written by test.py --batch_size 4. A batch of 1 does not
# reproduce every stored box, so each pilot forward uses that same batch.
EVAL_BATCH_SIZE = POINTPILLARS.eval_batch_size

DEFAULT_OUTPUT = stage_output_dir("pilot")
DEFAULT_COPY = results_dir("pilot")
COPY_NAMES = (
    "results.csv",
    "sidecar.txt",
    "summary.txt",
)


def parse_args():
    """Parse CLI paths. Defaults are inside this repository."""
    parser = argparse.ArgumentParser(description="Retention pilot")
    parser.add_argument("--result-pkl", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--infos-pkl", type=Path, default=DEFAULT_INFOS)
    parser.add_argument("--detection-csv", type=Path, default=DEFAULT_DETECTION_CSV)
    parser.add_argument("--walked-txt", type=Path, default=DEFAULT_WALKED)
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument("--harness-dir", type=Path, default=DEFAULT_HARNESS_DIR)
    parser.add_argument("--velodyne-dir", type=Path, default=DEFAULT_VELODYNE)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--cfg-file", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--copy-dir", type=Path, default=DEFAULT_COPY)
    parser.add_argument(
        "--draw-only",
        action="store_true",
        help="Write the sidecar and stop before any forward",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Draw
# ---------------------------------------------------------------------------


def assert_unique_identities(rows, label):
    """Raise if the same detection (frame_id, pred_idx) appears twice."""
    seen = set()
    for row in rows:
        key = (row["frame_id"], int(row["pred_idx"]))
        if key in seen:
            raise ValueError("duplicate %s identity %s pred %s" % (label, key[0], key[1]))
        seen.add(key)


def select_pilot(rows):
    """Draw the quota in each range bin. Ranking is sha256, then frame, then pred.

    Returns (chosen, eligible_stats). chosen is bin 0, then 1, then 2, and
    inside a bin it is increasing rank digest. A short bin stops the draw.
    """
    assert_unique_identities(rows, "detection-table")
    eligible = [
        annotate_car_row(row)
        for row in rows
        if float(row["score"]) >= SCORE_FLOOR and int(row["num_points_in_box"]) >= MIN_POINTS
    ]
    grouped = [[] for _ in RANGE_LABELS]
    for row in eligible:
        grouped[int(row["range_bin_index"])].append(row)

    # The eligible population is locked; any drift stops the draw.
    require_equal("eligible rows", len(eligible), EXPECTED_ELIGIBLE)
    for index, label in enumerate(RANGE_LABELS):
        require_equal("eligible %s" % label, len(grouped[index]), EXPECTED_RANGE_COUNTS[index])
    matched = sum(1 for row in eligible if row["gt_matched"])
    require_equal("eligible gt_matched", matched, EXPECTED_ELIGIBLE_MATCHED)
    near = grouped[0]
    near_dense = sum(1 for row in near if int(row["num_points_in_box"]) >= 100)
    near_sparse = sum(1 for row in near if int(row["num_points_in_box"]) < 20)
    require_equal("near eligible with >=100 points", near_dense, EXPECTED_NEAR_AT_LEAST_100)
    require_equal("near eligible with <20 points", near_sparse, EXPECTED_NEAR_UNDER_20)

    chosen = []
    for index, label in enumerate(RANGE_LABELS):
        pool = grouped[index]
        quota = QUOTAS[index]
        if len(pool) < quota:
            raise ValueError(
                "range bin %s has %d eligible rows, quota is %d"
                % (label, len(pool), quota)
            )
        decorated = []
        for row in pool:
            token = pilot_rank_token(label, row["frame_id"], row["pred_idx"])
            decorated.append(
                (rank_digest(token), row["frame_id"], int(row["pred_idx"]), token, row)
            )
        decorated.sort(key=lambda item: (item[0], item[1], item[2]))
        for digest, _frame_id, _pred_idx, token, row in decorated[:quota]:
            picked = dict(row)
            picked["rank_token"] = token
            picked["rank"] = digest
            chosen.append(picked)

    if len(chosen) != PILOT_N:
        raise RuntimeError("pilot draw returned %d rows, expected %d" % (len(chosen), PILOT_N))
    assert_unique_identities(chosen, "pilot")
    for index, label in enumerate(RANGE_LABELS):
        got = sum(1 for row in chosen if row["range_bin"] == label)
        require_equal("pilot %s" % label, got, QUOTAS[index])

    stats = {
        "eligible": len(eligible),
        "eligible_matched": matched,
        "range_counts": tuple(len(group) for group in grouped),
        "pilot_matched": sum(1 for row in chosen if row["gt_matched"]),
    }
    return chosen, stats


def sidecar_text(chosen, stats):
    """Definitions and the 200 identities. Written before any forward."""
    lines = [
        "Pilot sidecar",
        "seed: %d" % SEED,
        "fractions: %s" % ", ".join(FRACTION_LABELS),
        "num_removed: Python round(fraction * num_points_before), half even",
        "operation: one random interior delete on an in-memory copy",
        "eval batch: %d (locked test.py batch). Only the target frame is edited."
        % EVAL_BATCH_SIZE,
        "association: highest 3D IoU of a new Car box to the original predicted box",
        "iou helper: d3_box_overlap on KITTI camera boxes",
        "association bar: %.2f" % ASSOC_IOU,
        "best_score: score of that box, or empty when no new Car box exists",
        "score_after: best_score only when best_iou >= %.2f, otherwise empty" % ASSOC_IOU,
        "retained: score_after / score_before when the IoU bar is met, otherwise 0",
        "survived_score05: IoU bar met and score_after >= %.2f" % SURVIVAL_SCORE,
        "survival score threshold: %.2f" % SURVIVAL_SCORE,
        "rank token: sha256(\"%d|<range bin label>|<frame_id>|<pred_idx>\")" % SEED,
        "range bin labels: %s" % " | ".join(RANGE_LABELS),
        "quotas: %s" % ", ".join(
            "%s %d" % (label, QUOTAS[index]) for index, label in enumerate(RANGE_LABELS)
        ),
        "eligible filter: score >= %.2f and num_points_in_box >= %d" % (SCORE_FLOOR, MIN_POINTS),
        "eligible rows: %d" % stats["eligible"],
        "eligible by range: %s" % ", ".join(
            "%s %d" % (label, stats["range_counts"][index])
            for index, label in enumerate(RANGE_LABELS)
        ),
        "eligible gt_matched: %d" % stats["eligible_matched"],
        "pilot gt_matched: %d" % stats["pilot_matched"],
        "draw: inside each range bin, sort by rank digest, then frame_id, then pred_idx",
        "identity_table:",
        ",".join(PILOT_IDENTITY_COLUMNS),
    ]
    for row in chosen:
        fields = [
            row["frame_id"],
            str(int(row["pred_idx"])),
            row["rank_token"],
            row["rank"],
            "%.6f" % float(row["score"]),
            "%.6f" % float(row["range_m"]),
            str(int(row["num_points_in_box"])),
            "%.6f" % float(row["size_m3"]),
            row["range_bin"],
            row["num_points_bin"],
            row["size_bin"],
            bool_text(row["gt_matched"]),
        ]
        if len(fields) != len(PILOT_IDENTITY_COLUMNS):
            raise RuntimeError("identity row width does not match the header")
        lines.append(",".join(fields))
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Forwards
# ---------------------------------------------------------------------------


def removal_or_stop(points, target, fraction):
    """Delete one fraction. Stop if the edit does not match the locked accounting."""
    facts = prepare_removal(
        points,
        box_from_row(target),
        fraction,
        target["frame_id"],
        int(target["pred_idx"]),
    )
    prefix = "%s pred %d f=%.2f" % (target["frame_id"], int(target["pred_idx"]), fraction)
    csv_points = int(target["num_points_in_box"])
    if facts["num_points_before"] != csv_points:
        raise PilotStop(
            "%s num_points_before %d != detection-table %d"
            % (prefix, facts["num_points_before"], csv_points)
        )
    expected_removed = num_to_remove(csv_points, fraction)
    if facts["num_removed"] != expected_removed:
        raise PilotStop(
            "%s num_removed %d != round result %d"
            % (prefix, facts["num_removed"], expected_removed)
        )
    if facts["num_points_after"] != facts["num_points_before"] - facts["num_removed"]:
        raise PilotStop("%s interior count after delete is wrong" % prefix)
    if not facts["deleted_are_interior"]:
        raise PilotStop("%s deleted a point outside the target box" % prefix)
    if not facts["outside_unchanged"]:
        raise PilotStop("%s outside points changed" % prefix)
    if float(fraction) == 0.0:
        identical = facts["num_removed"] == 0 and np.array_equal(facts["modified"], points)
        if not identical:
            raise PilotStop("%s f=0 cloud was modified" % prefix)
    if float(fraction) == 1.0:
        if facts["num_points_before"] <= 0:
            raise PilotStop("%s f=1 target is empty" % prefix)
        if facts["num_points_after"] != 0:
            raise PilotStop("%s f=1 left interior points" % prefix)
    return facts


def run_pending_forwards(args, pending, writer_handle, writer):
    """Forward each unfinished cell from the original cloud, then append the row.

    Two selected cars in one frame are two forwards. Each starts from the
    unmodified bin. The cached cloud is never written back to disk.
    """
    detector = load_runtime(
        args.infos_pkl, args.cfg_file, args.data_root, args.ckpt, EVAL_BATCH_SIZE
    )
    clouds = {}
    calib_by_frame = {}
    started = time.perf_counter()
    for step, (target, fraction, fraction_label) in enumerate(pending, start=1):
        frame_id = target["frame_id"]
        points = cached_cloud_all_frames(clouds, args.velodyne_dir, frame_id)
        facts = removal_or_stop(points, target, fraction)
        if frame_id not in calib_by_frame:
            calib_by_frame[frame_id] = detector.calib(frame_id)
        pred_dict = detector.forward(frame_id, facts["modified"])
        best_score, best_iou, survived = associate(
            pred_dict, box_from_row(target), calib_by_frame[frame_id]
        )
        if float(fraction) == 0.0:
            check_f0_forward(target, best_score, best_iou, survived)
        row = build_pilot_row(
            target, fraction_label, facts, best_score, best_iou, survived
        )
        append_row(writer_handle, writer, row)
        elapsed = time.perf_counter() - started
        print(
            "%d/%d %s pred %s f=%s iou=%s survived=%s elapsed=%.1fs"
            % (
                step,
                len(pending),
                frame_id,
                row["pred_idx"],
                fraction_label,
                row["best_iou"],
                row["survived_iou05"],
                elapsed,
            ),
            flush=True,
        )


def audit_f1_removal(chosen, velodyne_dir, cache):
    """Recompute the f=1 delete. Every pilot target is nonempty by the filter."""
    failures = []
    for target in chosen:
        points = cached_cloud_all_frames(cache, velodyne_dir, target["frame_id"])
        try:
            facts = removal_or_stop(points, target, 1.0)
        except PilotStop as exc:
            failures.append(str(exc))
            if len(failures) > 20:
                break
            continue
        if facts["num_points_after"] != 0 or not facts["outside_unchanged"]:
            failures.append(
                "%s pred %d f=1 did not empty the box or changed outside points"
                % (target["frame_id"], int(target["pred_idx"]))
            )
    return failures


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def summary_text(stats, correctness, rows, file_note):
    """Counts, correctness, then the metric table and GO or NO-GO.

    When correctness fails, the metric comparison is omitted.
    """
    lines = [
        "Pilot summary",
        "eligible: %d (score >= %.2f, num_points_in_box >= %d)"
        % (stats["eligible"], SCORE_FLOOR, MIN_POINTS),
        "eligible by range: %s"
        % ", ".join(
            "%s %d" % (label, stats["range_counts"][index])
            for index, label in enumerate(RANGE_LABELS)
        ),
        "eligible gt_matched: %d" % stats["eligible_matched"],
        "pilot: %d" % PILOT_N,
        "pilot by range: %s"
        % ", ".join(
            "%s %d" % (label, QUOTAS[index]) for index, label in enumerate(RANGE_LABELS)
        ),
        "pilot gt_matched: %d" % stats["pilot_matched"],
        "forwards: %d" % (PILOT_N * len(FRACTIONS)),
        "seed: %d" % SEED,
        "fractions: %s" % " ".join(FRACTION_LABELS),
        "association bar: %.2f" % ASSOC_IOU,
        "score survival threshold: %.2f" % SURVIVAL_SCORE,
        "eval batch size: %d" % EVAL_BATCH_SIZE,
        "correctness:",
    ]
    if correctness:
        lines.append("  failures: %d" % len(correctness))
        for item in correctness:
            lines.append("  FAIL %s" % item)
        lines.append("decision: INVALID")
        lines.append(file_note)
        lines.append("")
        return "\n".join(lines)
    lines.append("  failures: 0")
    lines.append("  %s" % file_note)
    lines.extend(pilot_metric_lines(rows))
    comparison, _decision = pilot_decision_lines(rows)
    lines.extend(comparison)
    lines.append("")
    return "\n".join(lines)


def pending_cells(chosen, done):
    """Cells in sidecar order that are not already in the CSV."""
    pending = []
    for target in chosen:
        for fraction, fraction_label in zip(FRACTIONS, FRACTION_LABELS):
            key = (target["frame_id"], int(target["pred_idx"]), fraction_label)
            if key not in done:
                pending.append((target, fraction, fraction_label))
    return pending


def write_stop_summary(output_dir, message):
    """Record an early stop without a GO or NO-GO line."""
    text = "\n".join(
        [
            "Pilot summary",
            "decision: INVALID",
            "stopped: %s" % message,
            "",
        ]
    )
    atomic_write(Path(output_dir) / "summary.txt", text)


def main():
    """Draw 200 targets, forward unfinished cells, then write the decision."""
    args = parse_args()
    if sum(QUOTAS) != PILOT_N:
        raise RuntimeError("quotas sum to %d, expected %d" % (sum(QUOTAS), PILOT_N))
    confirm_locked_artifacts(args)
    confirm_harness_smoke(args.harness_dir)
    rows = read_detection_rows(args.detection_csv)
    confirm_detection_counts(rows, args.walked_txt)
    chosen, stats = select_pilot(rows)

    # An existing sidecar must name the same targets as a fresh draw.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = output_dir / "sidecar.txt"
    pilot_path = output_dir / "results.csv"
    fresh = [(row["frame_id"], int(row["pred_idx"])) for row in chosen]
    if sidecar_path.exists():
        saved = parse_pilot_sidecar_identities(sidecar_path)
        if saved != fresh:
            raise ValueError("existing sidecar does not match the deterministic draw")
    atomic_write(sidecar_path, sidecar_text(chosen, stats))
    print("sidecar %s identities %d" % (sidecar_path, len(chosen)), flush=True)
    copy_outputs(output_dir, args.copy_dir, COPY_NAMES)
    if args.draw_only:
        print("draw-only stop", flush=True)
        return

    # Resume: only cells missing from the CSV are forwarded.
    existing = read_pilot_rows(pilot_path)
    done = pilot_finished_keys(existing)
    pending = pending_cells(chosen, done)
    print("finished cells %d  pending %d" % (len(done), len(pending)), flush=True)

    print("stamping velodyne and result.pkl", flush=True)
    before_bins = stamp_tree(velodyne_bin_paths(args.velodyne_dir))
    before_result = file_stamp(args.result_pkl)
    print("stamp done, %d velodyne files" % len(before_bins), flush=True)
    writer_handle = None
    try:
        if pending:
            writer_handle, writer = open_append_writer(
                pilot_path, PILOT_COLUMNS, already_has_rows=file_has_rows(pilot_path)
            )
            run_pending_forwards(args, pending, writer_handle, writer)
    except PilotStop as exc:
        write_stop_summary(output_dir, str(exc))
        copy_outputs(output_dir, args.copy_dir, COPY_NAMES)
        print("stopped: %s" % exc, flush=True)
        raise SystemExit(1)
    finally:
        if writer_handle is not None:
            writer_handle.flush()
            writer_handle.close()

    # Audit the stored table and the f=1 deletes, then write the decision.
    finished = read_pilot_rows(pilot_path)
    clouds = {}
    correctness = []
    correctness.extend(audit_pilot_csv_rules(finished, chosen))
    correctness.extend(audit_f1_removal(chosen, args.velodyne_dir, clouds))
    after_bins = stamp_tree(velodyne_bin_paths(args.velodyne_dir))
    after_result = file_stamp(args.result_pkl)
    file_note, file_failures = file_change_note(
        before_bins, after_bins, before_result, after_result
    )
    correctness.extend(file_failures)
    text = summary_text(stats, correctness, finished, file_note)
    atomic_write(output_dir / "summary.txt", text)
    copy_outputs(output_dir, args.copy_dir, COPY_NAMES)
    print(text, flush=True)
    if correctness:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
