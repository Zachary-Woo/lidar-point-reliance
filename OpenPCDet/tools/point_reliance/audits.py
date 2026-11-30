"""Locked-count checks, result-row builders, and stored-CSV audits.

Torch-free. These functions read and check rows; none of them reloads a
cloud or runs a forward (the fraction-1 edit audits that need torch live
in runner.py).
"""

import csv
from pathlib import Path

from point_reliance.config import (
    ASSOC_IOU,
    CONDITIONS,
    EXPECTED_AP_TOKEN,
    EXPECTED_FRAMES,
    EXPECTED_MATCHED,
    EXPECTED_ROWS,
    EXPECTED_SMOKE_FORWARDS,
    EXPECTED_SMOKE_PASSED,
    F0_IOU_MIN,
    F0_SCORE_TOL,
    FRACTION_LABELS,
    FRACTIONS,
    PILOT_N,
    RETAINED_TOL,
    SURVIVAL_SCORE,
)
from point_reliance.errors import PilotStop, RetentionStop
from point_reliance.kitti_io import read_id_lines
from point_reliance.results_io import (
    bool_text,
    pilot_finished_keys,
    score_text,
)
from point_reliance.seeds import num_to_remove


def require_equal(name, actual, expected, error=ValueError):
    """Stop when a locked count does not match. Do not relax the filter."""
    if actual != expected:
        raise error("%s is %s, locked value is %s" % (name, actual, expected))


# ---------------------------------------------------------------------------
# Locked upstream artifacts
# ---------------------------------------------------------------------------


def confirm_locked_artifacts(args):
    """Require the detector, detection-table, and baseline files. Do not rebuild them."""
    required = [
        args.result_pkl,
        args.infos_pkl,
        args.detection_csv,
        args.baseline_summary,
        args.velodyne_dir,
        args.ckpt,
        args.cfg_file,
        args.data_root,
    ]
    missing = [str(path) for path in required if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("required artifact missing: %s" % missing)
    summary = Path(args.baseline_summary).read_text(encoding="utf-8")
    if EXPECTED_AP_TOKEN not in summary:
        raise ValueError(
            "baseline summary does not contain %s; refusing to rescore" % EXPECTED_AP_TOKEN
        )


def confirm_detection_counts(rows, walked_txt):
    """Check the detection-table closeout counts without rebuilding the table."""
    if len(rows) != EXPECTED_ROWS:
        raise ValueError("detection-table CSV has %d rows, expected %d" % (len(rows), EXPECTED_ROWS))
    n_matched = sum(1 for row in rows if row["gt_matched"])
    if n_matched != EXPECTED_MATCHED:
        raise ValueError(
            "detection-table matched count %d, expected %d" % (n_matched, EXPECTED_MATCHED)
        )
    if Path(walked_txt).exists():
        walked = read_id_lines(walked_txt)
        if len(walked) != EXPECTED_FRAMES:
            raise ValueError(
                "walked_frames.txt has %d ids, expected %d" % (len(walked), EXPECTED_FRAMES)
            )


def validate_detection_table(rows, walked_ids, val_ids, expected_preds, near_range_m, high_score):
    """Pass criteria of a Car per-detection table. Raise ValueError on the first failure.

    The walk must be exactly val, the row count must equal the saved Car
    predictions, matched rows must carry an IoU in (0, 1] and a gt_idx,
    and no near high-confidence Car may have zero interior points.
    """
    walked_set = set(walked_ids)
    missing = [frame_id for frame_id in val_ids if frame_id not in walked_set]
    if missing:
        raise ValueError("walk dropped %d val frames, e.g. %s" % (len(missing), missing[:5]))
    extra = [frame_id for frame_id in walked_ids if frame_id not in set(val_ids)]
    if extra:
        raise ValueError("walk included non-val frames, e.g. %s" % extra[:5])

    if expected_preds is not None and len(rows) != expected_preds:
        raise ValueError(
            "row count %d != Car predictions in result.pkl %d"
            % (len(rows), expected_preds)
        )

    for row in rows:
        if row["num_points_in_box"] < 0:
            raise ValueError("negative num_points_in_box at %s" % row["frame_id"])
        if row["gt_matched"]:
            if not (0.0 < row["iou_3d"] <= 1.0 + 1e-6):
                raise ValueError(
                    "matched iou_3d out of (0, 1] at %s pred %s: %s"
                    % (row["frame_id"], row["pred_idx"], row["iou_3d"])
                )
            if row["gt_idx"] == "":
                raise ValueError("matched row missing gt_idx at %s" % row["frame_id"])
        else:
            if row["gt_idx"] != "":
                raise ValueError("unmatched row has gt_idx at %s" % row["frame_id"])
            if abs(row["iou_3d"]) > 1e-12:
                raise ValueError(
                    "unmatched iou_3d must be 0 at %s pred %s: %s"
                    % (row["frame_id"], row["pred_idx"], row["iou_3d"])
                )

    near_high = [
        row
        for row in rows
        if row["score"] >= high_score and row["range_m"] <= near_range_m
    ]
    zero_near_high = [row for row in near_high if row["num_points_in_box"] == 0]
    if zero_near_high:
        sample = zero_near_high[0]
        raise ValueError(
            "high-confidence near Car has 0 interior points; cloud or box frame is wrong. "
            "example frame=%s pred_idx=%s score=%.3f range_m=%.3f"
            % (sample["frame_id"], sample["pred_idx"], sample["score"], sample["range_m"])
        )

    return {
        "frames_walked": len(walked_ids),
        "rows": len(rows),
        "matched": sum(1 for row in rows if row["gt_matched"]),
        "near_high_checked": len(near_high),
    }


def confirm_harness_smoke(harness_dir):
    """Require the locked harness smoke outputs. Do not rerun those 25 forwards."""
    harness_dir = Path(harness_dir)
    smoke_csv = harness_dir / "smoke.csv"
    check_log = harness_dir / "check_log.txt"
    missing = [str(path) for path in (smoke_csv, check_log) if not path.exists()]
    if missing:
        raise FileNotFoundError("harness-check smoke artifact missing: %s" % missing)
    log_text = check_log.read_text(encoding="utf-8")
    if "failed: 0" not in log_text or "passed: %d" % EXPECTED_SMOKE_PASSED not in log_text:
        raise ValueError("harness-check log is not the locked 152 passed / 0 failed result")
    with smoke_csv.open("r", encoding="utf-8", newline="") as handle:
        n_rows = sum(1 for _row in csv.DictReader(handle))
    require_equal("harness-check smoke rows", n_rows, EXPECTED_SMOKE_FORWARDS)
    if EXPECTED_AP_TOKEN != "77.2898":
        raise RuntimeError("baseline AP token constant drifted")


def file_change_note(before_bins, after_bins, before_result, after_result):
    """Return (note, failures). Failures is empty when the inputs are unchanged."""
    bins_ok = before_bins == after_bins
    result_ok = before_result == after_result
    if bins_ok and result_ok:
        return (
            "training/velodyne size and mtime unchanged (%d files); result.pkl unchanged"
            % len(before_bins),
            [],
        )
    failures = []
    if not bins_ok:
        failures.append("training/velodyne size or mtime changed")
    if not result_ok:
        failures.append("result.pkl size or mtime changed")
    return "input files changed", failures


# ---------------------------------------------------------------------------
# Live fraction-0 check
# ---------------------------------------------------------------------------


def check_f0_forward(target, best_score, best_iou, survived, class_name="Car", label="", error=PilotStop):
    """f=0 must come back as the same box and nearly the same score.

    The Car runs report with PilotStop and no label; the per-class run puts
    the class name in front of the message and reports with its own error.
    """
    prefix = "%s pred %d f=0.00" % (target["frame_id"], int(target["pred_idx"]))
    if label:
        prefix = "%s %s" % (label, prefix)
    if not survived or best_score is None:
        raise error("%s forward produced no associated %s" % (prefix, class_name))
    if float(best_iou) < F0_IOU_MIN:
        raise error("%s iou %.4f is below %.2f" % (prefix, float(best_iou), F0_IOU_MIN))
    delta = abs(float(best_score) - float(target["score"]))
    if delta >= F0_SCORE_TOL:
        raise error(
            "%s |score_after %.4f - score_before %.4f| = %.4f"
            % (prefix, float(best_score), float(target["score"]), delta)
        )


# ---------------------------------------------------------------------------
# Pilot rows and audit (one interior delete per fraction)
# ---------------------------------------------------------------------------


def build_pilot_row(target, fraction_label, facts, best_score, best_iou, survived):
    """Build one pilot CSV row. An unassociated box does not count as retained.

    best_score keeps the diagnostic score of the highest-IoU Car box.
    score_after is empty, and retained is 0, when survived_iou05 is false.
    """
    if survived and best_score is None:
        raise PilotStop(
            "%s pred %d f=%s survived with no score"
            % (target["frame_id"], int(target["pred_idx"]), fraction_label)
        )
    score_before = float(target["score"])
    if score_before <= 0.0:
        raise PilotStop(
            "%s pred %d score_before is not positive" % (target["frame_id"], int(target["pred_idx"]))
        )
    if survived:
        score_after_text = score_text(best_score)
        retained = float(best_score) / score_before
        survived_score = float(best_score) >= SURVIVAL_SCORE
    else:
        score_after_text = ""
        retained = 0.0
        survived_score = False
    return {
        "frame_id": target["frame_id"],
        "pred_idx": str(int(target["pred_idx"])),
        "range_bin": target["range_bin"],
        "num_points_bin": target["num_points_bin"],
        "size_bin": target["size_bin"],
        "fraction": fraction_label,
        "score_before": "%.6f" % score_before,
        "num_points_before": str(int(facts["num_points_before"])),
        "num_removed": str(int(facts["num_removed"])),
        "best_iou": "%.6f" % float(best_iou),
        "best_score": score_text(best_score),
        "survived_iou05": bool_text(survived),
        "score_after": score_after_text,
        "retained": "%.6f" % retained,
        "survived_score05": bool_text(survived_score),
    }


def audit_pilot_csv_rules(rows, chosen):
    """Check the stored pilot table against the locked metric rules.

    Returns at most 30 failure lines.
    """
    failures = []
    if len(rows) != PILOT_N * len(FRACTIONS):
        failures.append("row count %d, expected %d" % (len(rows), PILOT_N * len(FRACTIONS)))
    expected_keys = []
    by_identity = {}
    for target in chosen:
        by_identity[(target["frame_id"], int(target["pred_idx"]))] = target
        for fraction_label in FRACTION_LABELS:
            expected_keys.append((target["frame_id"], int(target["pred_idx"]), fraction_label))
    try:
        got = pilot_finished_keys(rows)
    except ValueError as exc:
        failures.append(str(exc))
        got = set()
    for key in expected_keys:
        if key not in got:
            failures.append("missing cell %s pred %s f=%s" % key)
    if len(failures) > 30:
        return failures[:30]

    for row in rows:
        identity = (row["frame_id"], int(row["pred_idx"]))
        target = by_identity.get(identity)
        prefix = "%s pred %s f=%s" % (row["frame_id"], row["pred_idx"], row["fraction"])
        if target is None:
            failures.append("%s is not in the sidecar draw" % prefix)
            continue
        if row["range_bin"] != target["range_bin"]:
            failures.append("%s range_bin does not match the sidecar" % prefix)
        if int(row["num_points_before"]) != int(target["num_points_in_box"]):
            failures.append("%s num_points_before does not match the detection table" % prefix)
        if abs(float(row["score_before"]) - float(target["score"])) > 5e-7:
            failures.append("%s score_before does not match the detection table" % prefix)
        expected_removed = num_to_remove(int(target["num_points_in_box"]), float(row["fraction"]))
        if int(row["num_removed"]) != expected_removed:
            failures.append("%s num_removed does not match round(fraction * n)" % prefix)
        survived = row["survived_iou05"] == "true"
        iou = float(row["best_iou"])
        if survived and iou < ASSOC_IOU - 1e-6:
            failures.append("%s survived_iou05 is true below the IoU bar" % prefix)
        if (not survived) and iou >= ASSOC_IOU:
            failures.append("%s survived_iou05 is false at or above the IoU bar" % prefix)
        score_after = row["score_after"].strip()
        if not survived:
            if score_after != "":
                failures.append("%s missed the IoU bar but score_after is set" % prefix)
            if float(row["retained"]) != 0.0:
                failures.append("%s missed the IoU bar but retained is not 0" % prefix)
            if row["survived_score05"] != "false":
                failures.append("%s missed the IoU bar but survived_score05 is true" % prefix)
        else:
            if score_after == "":
                failures.append("%s met the IoU bar but score_after is empty" % prefix)
            elif row["best_score"].strip() != score_after:
                failures.append("%s score_after does not equal best_score" % prefix)
            else:
                expected_retained = float(score_after) / float(row["score_before"])
                # Both scores are already rounded to 6 decimals, so the ratio
                # can differ from the stored ratio by about one digit.
                if abs(float(row["retained"]) - expected_retained) > 2e-6:
                    failures.append("%s retained does not equal score_after / score_before" % prefix)
                expect_flag = float(score_after) >= SURVIVAL_SCORE
                if (row["survived_score05"] == "true") != expect_flag:
                    failures.append("%s survived_score05 does not match the 0.50 rule" % prefix)
        if row["fraction"] == "0.00":
            if iou + 1e-6 < F0_IOU_MIN:
                failures.append("%s f=0 best_iou %.6f is below %.2f" % (prefix, iou, F0_IOU_MIN))
            if score_after == "":
                failures.append("%s f=0 score_after is empty" % prefix)
            elif abs(float(score_after) - float(row["score_before"])) >= F0_SCORE_TOL + 1e-5:
                failures.append("%s f=0 score moved by %.6f or more" % (prefix, F0_SCORE_TOL))
        if len(failures) > 30:
            return failures[:30]
    return failures


# ---------------------------------------------------------------------------
# Condition rows (retention, cross-detector, per class)
# ---------------------------------------------------------------------------


def blank_metric_row(target, condition, fraction_label, status):
    """One CSV row with no forward. Used for an unavailable placebo."""
    return {
        "frame_id": target["frame_id"],
        "pred_idx": str(int(target["pred_idx"])),
        "range_bin": target["range_bin"],
        "num_points_bin": target["num_points_bin"],
        "size_bin": target["size_bin"],
        "condition": condition,
        "fraction": fraction_label,
        "score_before": "%.6f" % float(target["score"]),
        "num_points_before": str(int(target["num_points_in_box"])),
        "region_points": "",
        "num_removed": "",
        "placebo_status": status,
        "best_iou": "",
        "best_score": "",
        "survived_iou05": "",
        "score_after": "",
        "retained": "",
        "survived_score05": "",
    }


def metric_row(target, condition, fraction_label, region_points, n_removed, status, best_score, best_iou, survived):
    """One applied CSV row. A miss stores retained 0 and an empty score_after.

    retained is computed from the stored six-decimal score_after text, so
    the CSV ratio is reproducible from the CSV itself.
    """
    if survived and best_score is None:
        raise RetentionStop(
            "%s pred %d %s f=%s survived with no score"
            % (target["frame_id"], int(target["pred_idx"]), condition, fraction_label)
        )
    score_before = float(target["score"])
    if score_before <= 0.0:
        raise RetentionStop(
            "%s pred %d score_before is not positive" % (target["frame_id"], int(target["pred_idx"]))
        )
    if survived:
        score_after_text = score_text(best_score)
        stored_score = float(score_after_text)
        retained = stored_score / score_before
        survived_score = stored_score >= SURVIVAL_SCORE
    else:
        score_after_text = ""
        retained = 0.0
        survived_score = False
    return {
        "frame_id": target["frame_id"],
        "pred_idx": str(int(target["pred_idx"])),
        "range_bin": target["range_bin"],
        "num_points_bin": target["num_points_bin"],
        "size_bin": target["size_bin"],
        "condition": condition,
        "fraction": fraction_label,
        "score_before": "%.6f" % score_before,
        "num_points_before": str(int(target["num_points_in_box"])),
        "region_points": str(int(region_points)),
        "num_removed": str(int(n_removed)),
        "placebo_status": status,
        "best_iou": "%.6f" % float(best_iou),
        "best_score": score_text(best_score),
        "survived_iou05": bool_text(survived),
        "score_after": score_after_text,
        "retained": "%.6f" % retained,
        "survived_score05": bool_text(survived_score),
    }


def status_for(condition, target):
    """placebo_status column for a condition that is about to be written."""
    if condition == "placebo":
        return target["placebo_status"]
    return "n/a"


def target_has_pending(target, done):
    """True when any condition and fraction for this target is not in the CSV."""
    frame_id = target["frame_id"]
    pred_idx = int(target["pred_idx"])
    for condition in CONDITIONS:
        for fraction_label in FRACTION_LABELS:
            if (frame_id, pred_idx, condition, fraction_label) not in done:
                return True
    return False


def applied_rows(rows):
    """Rows that received a forward. Unavailable placebo rows are excluded."""
    kept = []
    for row in rows:
        if row["condition"] == "placebo" and row["placebo_status"] == "unavailable":
            continue
        if row["placebo_status"] not in ("applied", "n/a"):
            raise ValueError(
                "bad placebo_status %s at %s" % (row["placebo_status"], row["frame_id"])
            )
        if row["condition"] != "placebo" and row["placebo_status"] != "n/a":
            raise ValueError("non-placebo row has placebo_status %s" % row["placebo_status"])
        if row["condition"] == "placebo" and row["placebo_status"] != "applied":
            raise ValueError("placebo mean row is not applied")
        kept.append(row)
    return kept


def audit_retention_csv_rules(rows, targets):
    """Check stored condition-result fields. Does not reload clouds."""
    failures = []
    expected = {}
    for target in targets:
        expected[(target["frame_id"], int(target["pred_idx"]))] = target
    if len(rows) != len(targets) * len(CONDITIONS) * len(FRACTION_LABELS):
        failures.append(
            "row count %d, expected %d"
            % (len(rows), len(targets) * len(CONDITIONS) * len(FRACTION_LABELS))
        )
    seen = set()
    for row in rows:
        key = (row["frame_id"], int(row["pred_idx"]), row["condition"], row["fraction"])
        if key in seen:
            failures.append("duplicate %s" % (key,))
        seen.add(key)
        target = expected.get((row["frame_id"], int(row["pred_idx"])))
        if target is None:
            failures.append("row not in the sidecar draw: %s pred %s" % (row["frame_id"], row["pred_idx"]))
            continue
        if row["condition"] not in CONDITIONS:
            failures.append("unknown condition %s" % row["condition"])
            continue
        if row["fraction"] not in FRACTION_LABELS:
            failures.append("unknown fraction %s" % row["fraction"])
            continue
        if abs(float(row["score_before"]) - float(target["score"])) > 1.0e-6:
            failures.append("score_before drifted at %s pred %s" % (row["frame_id"], row["pred_idx"]))
        if int(row["num_points_before"]) != int(target["num_points_in_box"]):
            failures.append("num_points_before drifted at %s pred %s" % (row["frame_id"], row["pred_idx"]))
        if row["condition"] == "placebo" and target["placebo_status"] == "unavailable":
            if row["placebo_status"] != "unavailable" or row["retained"] != "":
                failures.append(
                    "unavailable placebo row is not blank at %s pred %s f=%s"
                    % (row["frame_id"], row["pred_idx"], row["fraction"])
                )
            continue
        if row["retained"] == "" or row["region_points"] == "" or row["num_removed"] == "":
            failures.append(
                "applied row has an empty metric at %s pred %s %s f=%s"
                % (row["frame_id"], row["pred_idx"], row["condition"], row["fraction"])
            )
            continue
        fraction = float(row["fraction"])
        region_points = int(row["region_points"])
        if int(row["num_removed"]) != num_to_remove(region_points, fraction):
            failures.append(
                "num_removed does not match round at %s pred %s %s f=%s"
                % (row["frame_id"], row["pred_idx"], row["condition"], row["fraction"])
            )
        if row["condition"] == "interior" and region_points != int(row["num_points_before"]):
            failures.append(
                "interior region_points != num_points_before at %s pred %s"
                % (row["frame_id"], row["pred_idx"])
            )
        survived = row["survived_iou05"] == "true"
        if not survived:
            if row["retained"] != "0.000000" or row["score_after"] != "":
                failures.append(
                    "miss is not stored as retained 0 at %s pred %s %s f=%s"
                    % (row["frame_id"], row["pred_idx"], row["condition"], row["fraction"])
                )
        else:
            if row["score_after"] == "":
                failures.append("survived row missing score_after")
            else:
                ratio = float(row["score_after"]) / float(row["score_before"])
                if abs(float(row["retained"]) - ratio) > RETAINED_TOL:
                    failures.append(
                        "retained does not match score_after / score_before at %s"
                        % row["frame_id"]
                    )
            score_flag = float(row["score_after"]) >= SURVIVAL_SCORE
            if (row["survived_score05"] == "true") != score_flag:
                failures.append("survived_score05 disagrees with score_after")
        if fraction == 0.0:
            if int(row["num_removed"]) != 0:
                failures.append("f=0 removed points at %s" % row["frame_id"])
            if row["survived_iou05"] != "true" or float(row["best_iou"]) < F0_IOU_MIN:
                failures.append("f=0 iou below %.2f at %s" % (F0_IOU_MIN, row["frame_id"]))
            delta = abs(float(row["score_after"]) - float(row["score_before"]))
            if delta >= F0_SCORE_TOL:
                failures.append("f=0 score delta %.4f at %s" % (delta, row["frame_id"]))
    for target in targets:
        for condition in CONDITIONS:
            for fraction_label in FRACTION_LABELS:
                key = (target["frame_id"], int(target["pred_idx"]), condition, fraction_label)
                if key not in seen:
                    failures.append("missing cell %s" % (key,))
    return failures
