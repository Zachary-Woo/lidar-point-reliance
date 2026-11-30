"""Re-derive committed outputs on CPU and check them against the results copies.

Nothing here loads a model, a point cloud, or a pickle, and nothing writes
to the committed files. Every check rebuilds an artifact from other
committed files with the same library code the run scripts use, then
compares it to the committed copy under results/<stage>/ (byte-for-byte
where the whole file is derivable, row-for-row or block-for-block where
only part of it is).

Outputs whose inputs are per-forward results that are not committed are
listed as NOT DERIVABLE with the missing input named; they are reported,
not counted as passes.

    Usage (from OpenPCDet/tools or the repo root):
    python verify_outputs.py
    python verify_outputs.py --results-dir <folder laid out like results/>

Exit status is 0 when every check passes and 1 otherwise.
"""

import argparse
import csv
import io
import sys
import tempfile
from pathlib import Path

from point_reliance import gallery_rules, seeds, strategies
from point_reliance.audits import applied_rows
from point_reliance.bins import POINT_LABELS, RANGE_LABELS, SIZE_LABELS
from point_reliance.config import (
    ASSOCIATION_BARS,
    CONDITIONS,
    ELIGIBILITY_FLOORS,
    FRACTION_LABELS,
    LOW_FLOOR,
    SURVIVAL_THRESHOLDS,
)
from point_reliance.paths import RESULTS_ROOT
from point_reliance.results_io import PILOT_COLUMNS, RESULT_COLUMNS
from point_reliance.tables import (
    build_comparison,
    build_table_rows,
    cross_detector_tex,
    marginal_lines,
    pilot_decision_lines,
    pilot_metric_lines,
    write_table,
)

# Axis labels the ablation tables are built over (Car volume bins).
ABLATION_LABELS = {"range": RANGE_LABELS, "points": POINT_LABELS, "size": SIZE_LABELS}

# Selection CSV columns copied straight from the retention f=1 row, keyed by
# selection column name. gt_iou and gt_match07 come from the detection table,
# which is not committed, so they are not re-derived here.
SELECTION_FROM_ROW = (
    ("frame_id", "frame_id"),
    ("pred_idx", "pred_idx"),
    ("range_bin", "range_bin"),
    ("num_points_bin", "num_points_bin"),
    ("size_bin", "size_bin"),
    ("score_before", "score_before"),
    ("num_points_before", "num_points_before"),
    ("w7_f1_best_iou", "best_iou"),
    ("w7_f1_best_score", "best_score"),
    ("w7_f1_retained", "retained"),
)

# Committed outputs that cannot be rebuilt here, with the missing input.
NOT_DERIVABLE = (
    (
        "detection_table per_detection_car_* and baseline ap / ece / summary",
        "need result.pkl, KITTI infos, and velodyne clouds (official AP and point counts)",
    ),
    (
        "harness_check smoke csv / sidecar / check log",
        "need detector forwards on edited clouds",
    ),
    (
        "pilot results.csv rows",
        "need detector forwards; only the summary blocks are re-derived from the committed rows",
    ),
    (
        "retention results.csv rows",
        "need detector forwards; the table and summary blocks are re-derived from these rows",
    ),
    (
        "cross_detector pvrcnn_table.csv and PV-RCNN summary blocks",
        "need pvrcnn_results.csv, which is not committed (only a sample)",
    ),
    (
        "per_class Pedestrian / Cyclist tables and summary blocks",
        "need <class>_results.csv, which is not committed (only samples)",
    ),
    (
        "ablations fps / voxel strategy rows",
        "need strategy_results.csv, which is not committed (only a sample)",
    ),
    (
        "ablations eligibility floor 0.50 rows",
        "need floor05_results.csv, which is not committed",
    ),
    (
        "ablations association rule rows",
        "need association_results.csv, which is not committed",
    ),
    (
        "gallery descriptors, gallery index, and images",
        "need velodyne clouds, images, and detector forwards",
    ),
    (
        "gallery selection gt_iou / gt_match07 columns",
        "need the full detection table per_detection_car.csv, which is not committed",
    ),
)


class CheckFailed(Exception):
    """A re-derived artifact does not match its committed copy."""


# ---------------------------------------------------------------------------
# Read-only helpers
# ---------------------------------------------------------------------------


def read_csv(path, columns=None):
    """Read a committed CSV as dict rows without modifying it.

    The run scripts' resumable readers repair a trailing partial line in
    place, so they are not used on committed files. When columns is given
    the header must match it exactly.
    """
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if columns is not None and reader.fieldnames != list(columns):
            raise CheckFailed("%s header is not the locked column list" % Path(path).name)
        return list(reader)


def read_text(path):
    """Read a committed text file as UTF-8 with its newlines untouched."""
    return Path(path).read_bytes().decode("utf-8")


def first_difference(expected, got):
    """Short description of where two byte strings first differ."""
    limit = min(len(expected), len(got))
    for index in range(limit):
        if expected[index] != got[index]:
            line = expected[:index].count(b"\n") + 1
            return "first difference at byte %d (line %d)" % (index, line)
    return "lengths differ: committed %d bytes, rebuilt %d bytes" % (len(expected), len(got))


def require_bytes(name, committed_path, rebuilt):
    """Fail unless rebuilt bytes equal the committed file's bytes."""
    committed = Path(committed_path).read_bytes()
    if committed != rebuilt:
        raise CheckFailed("%s differs from the committed file: %s" % (name, first_difference(committed, rebuilt)))
    return "byte-identical (%d bytes)" % len(committed)


def require_block(name, text, lines):
    """Fail unless the joined lines appear as one contiguous block in text."""
    block = "\n".join(lines) + "\n"
    if block not in text:
        raise CheckFailed("%s: the rebuilt %d-line block is not in the committed file" % (name, len(lines)))
    return "%d-line block found verbatim" % len(lines)


def require_rows(name, committed_rows, rebuilt_rows):
    """Fail unless two ordered lists of dict rows are equal."""
    if len(committed_rows) != len(rebuilt_rows):
        raise CheckFailed("%s: committed %d rows, rebuilt %d" % (name, len(committed_rows), len(rebuilt_rows)))
    for index, (committed, rebuilt) in enumerate(zip(committed_rows, rebuilt_rows)):
        if dict(committed) != dict(rebuilt):
            raise CheckFailed("%s: row %d differs (%s)" % (name, index + 1, dict(committed)))
    return "%d rows identical" % len(committed_rows)


def rebuilt_table_bytes(table_rows):
    """Bytes of a retention-shaped table written by the shared table writer."""
    with tempfile.TemporaryDirectory(prefix="verify_outputs_") as scratch:
        path = Path(scratch) / "table.csv"
        write_table(path, table_rows)
        return path.read_bytes()


def rebuilt_comparison_bytes(pointpillars_table, pvrcnn_table):
    """(comparison rows, CSV bytes) written by the shared comparison builder."""
    with tempfile.TemporaryDirectory(prefix="verify_outputs_") as scratch:
        path = Path(scratch) / "comparison.csv"
        comparison = build_comparison(pointpillars_table, pvrcnn_table, path)
        return comparison, path.read_bytes()


# ---------------------------------------------------------------------------
# Checks. Each takes the committed results and returns a one-line pass detail.
# ---------------------------------------------------------------------------


class Results:
    """Committed results files, loaded lazily and shared across checks."""

    def __init__(self, root):
        """Remember the results root; nothing is read yet."""
        self.root = Path(root)
        self._retention = None

    def path(self, stage, name):
        """Path of one committed file in the results/<stage> folder."""
        return self.root / stage / name

    def retention_rows(self):
        """Committed retention rows in file order (read once)."""
        if self._retention is None:
            self._retention = read_csv(self.path("retention", "results.csv"), RESULT_COLUMNS)
        return self._retention


def check_seed_goldens(results):
    """Every draw token and seed function against values from the original scripts."""
    seeds.self_test()
    count = len(seeds.GOLDEN_TOKENS) + len(seeds.GOLDEN_SEEDS) + len(seeds.GOLDEN_DIGESTS)
    return "%d embedded goldens plus seed relations and placebo order" % count


def check_strategies_self_test(results):
    """FPS, voxel, and association-rule self-test of the ablation helpers."""
    strategies.self_test()
    return "passed"


def check_gallery_rules_self_test(results):
    """Gallery category, slot, geometry, and projection self-test."""
    gallery_rules.self_test()
    return "passed"


def check_retention_table(results):
    """retention/table.csv rebuilt from retention/results.csv with plain left-to-right sums."""
    table = build_table_rows(applied_rows(results.retention_rows()))
    return require_bytes("retention/table.csv", results.path("retention", "table.csv"), rebuilt_table_bytes(table))


def check_retention_summary(results):
    """The marginal blocks of retention/summary.txt rebuilt from retention/results.csv."""
    lines = marginal_lines(applied_rows(results.retention_rows()))
    return require_block("retention/summary.txt", read_text(results.path("retention", "summary.txt")), lines)


def check_pilot_summary(results):
    """The range-bin and decision blocks of pilot/summary.txt from pilot/results.csv."""
    rows = read_csv(results.path("pilot", "results.csv"), PILOT_COLUMNS)
    decision, _verdict = pilot_decision_lines(rows)
    lines = pilot_metric_lines(rows) + decision
    return require_block("pilot/summary.txt", read_text(results.path("pilot", "summary.txt")), lines)


def check_cross_detector_comparison(results):
    """cross_detector/comparison.csv and comparison.tex from the two tables.

    Inputs are the committed PointPillars retention/table.csv and the
    committed PV-RCNN cross_detector/pvrcnn_table.csv.
    """
    comparison, csv_bytes = rebuilt_comparison_bytes(
        results.path("retention", "table.csv"), results.path("cross_detector", "pvrcnn_table.csv")
    )
    csv_note = require_bytes(
        "cross_detector/comparison.csv", results.path("cross_detector", "comparison.csv"), csv_bytes
    )
    tex_bytes = cross_detector_tex(comparison).encode("utf-8")
    tex_note = require_bytes(
        "cross_detector/comparison.tex", results.path("cross_detector", "comparison.tex"), tex_bytes
    )
    return "csv %s; tex %s" % (csv_note, tex_note)


def committed_ablation_rows(path, ablation, settings):
    """Committed ablation rows of one ablation and the given settings, file order."""
    rows = read_csv(path, strategies.TABLE_COLUMNS)
    return [row for row in rows if row["ablation"] == ablation and row["setting"] in settings]


def check_ablations_random_strategy(results):
    """Random-strategy rows of the removal strategy table from the retention interior rows."""
    interior = [row for row in results.retention_rows() if row["condition"] == "interior"]
    records = [strategies.stored_record(row) for row in interior]
    rebuilt = strategies.table_rows("removal_strategy", "random", records, ABLATION_LABELS, FRACTION_LABELS)
    committed = committed_ablation_rows(
        results.path("ablations", "removal_strategy_table.csv"), "removal_strategy", ("random",)
    )
    return require_rows("ablations random strategy", committed, rebuilt)


def check_ablations_thresholds(results):
    """Survival-threshold and eligibility-floor 0.70 / 0.90 rows from the retention rows."""
    rows = results.retention_rows()
    survival_rows = [row for row in rows if row["retained"] != ""]
    interior = [row for row in rows if row["condition"] == "interior"]
    rebuilt = []
    for threshold in SURVIVAL_THRESHOLDS:
        records = [strategies.stored_record(row, score_threshold=threshold) for row in survival_rows]
        rebuilt.extend(
            strategies.table_rows(
                "survival_threshold", "%.2f" % threshold, records, ABLATION_LABELS, FRACTION_LABELS, conditions=CONDITIONS
            )
        )
    floors = [floor for floor in ELIGIBILITY_FLOORS if floor != LOW_FLOOR]
    for floor in floors:
        records = [strategies.stored_record(row) for row in interior if float(row["score_before"]) >= floor]
        rebuilt.extend(
            strategies.table_rows("eligibility_floor", "%.2f" % floor, records, ABLATION_LABELS, FRACTION_LABELS)
        )
    path = results.path("ablations", "threshold_table.csv")
    committed = committed_ablation_rows(
        path, "survival_threshold", tuple("%.2f" % value for value in SURVIVAL_THRESHOLDS)
    ) + committed_ablation_rows(path, "eligibility_floor", tuple("%.2f" % value for value in floors))
    return require_rows("ablations thresholds and floors 0.70 / 0.90", committed, rebuilt)


def check_ablations_association_bars(results):
    """Association-bar rows (IoU 0.30 / 0.50 / 0.70) rescored from the retention rows."""
    applied = [row for row in results.retention_rows() if row["retained"] != ""]
    rebuilt = []
    for bar in ASSOCIATION_BARS:
        records = [strategies.bar_record(row, bar) for row in applied]
        rebuilt.extend(
            strategies.table_rows(
                "association_bar", "%.2f" % bar, records, ABLATION_LABELS, FRACTION_LABELS, conditions=CONDITIONS
            )
        )
    committed = committed_ablation_rows(
        results.path("ablations", "association_table.csv"),
        "association_bar",
        tuple("%.2f" % value for value in ASSOCIATION_BARS),
    )
    return require_rows("ablations association bars", committed, rebuilt)


def gallery_candidates(results):
    """Gallery candidates from the retention interior rows at fraction 1."""
    f1_rows = [row for row in results.retention_rows() if row["condition"] == "interior" and row["fraction"] == "1.00"]
    return gallery_rules.candidates(f1_rows, RANGE_LABELS)


def check_gallery_selection(results):
    """Redraw the 24 gallery slots in token order and compare to gallery/selection.csv.

    Every committed row is 'chosen' (no image was missing), so the redraw
    treats every candidate as drawable. Tokens are also recomputed from
    each committed row on their own.
    """
    committed = read_csv(results.path("gallery", "selection.csv"))
    skipped = [row for row in committed if row["status"] != "chosen"]
    if skipped:
        raise CheckFailed("committed selection has %d skipped rows; the redraw assumes none" % len(skipped))
    for row in committed:
        token = seeds.gallery_token(row["category"], row["frame_id"], int(row["pred_idx"]))
        if token != row["token"]:
            raise CheckFailed("token mismatch at slot %s" % row["slot"])
    chosen, redraw_skipped = gallery_rules.draw_slots(gallery_candidates(results), RANGE_LABELS, lambda row: "")
    if redraw_skipped:
        raise CheckFailed("redraw skipped rows with every candidate drawable")
    rebuilt = []
    for item in chosen:
        row = {"status": "chosen", "category": item["category"], "slot": item["slot"], "token": item["token"]}
        for column, field in SELECTION_FROM_ROW:
            row[column] = item["row"][field]
        row["reason"] = ""
        rebuilt.append(row)
    compared = [{key: row[key] for key in rebuilt[0]} for row in committed] if rebuilt else committed
    return require_rows("gallery/selection.csv (gt columns excluded)", compared, rebuilt)


def check_gallery_candidate_counts(results):
    """Candidate count lines of gallery/definitions.txt from the retention rows."""
    lines = ["candidate counts:"] + gallery_rules.candidate_count_lines(gallery_candidates(results), RANGE_LABELS)
    return require_block("gallery/definitions.txt", read_text(results.path("gallery", "definitions.txt")), lines)


CHECKS = (
    ("seed goldens", check_seed_goldens),
    ("strategies self-test", check_strategies_self_test),
    ("gallery_rules self-test", check_gallery_rules_self_test),
    ("pilot summary blocks", check_pilot_summary),
    ("retention table", check_retention_table),
    ("retention summary blocks", check_retention_summary),
    ("cross_detector comparison csv + tex", check_cross_detector_comparison),
    ("ablations random strategy rows", check_ablations_random_strategy),
    ("ablations threshold rows", check_ablations_thresholds),
    ("ablations association bar rows", check_ablations_association_bars),
    ("gallery selection", check_gallery_selection),
    ("gallery candidate counts", check_gallery_candidate_counts),
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    """Parse the results folder to check."""
    parser = argparse.ArgumentParser(description="CPU-only reproducibility check of committed outputs")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_ROOT,
        help="folder laid out like results/, one subfolder per stage (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Run every check, print PASS / FAIL lines and the not-derivable list."""
    args = parse_args(argv)
    results = Results(args.results_dir)
    print("results folder: %s" % results.root)
    failures = 0
    for name, check in CHECKS:
        # gallery_rules.self_test prints its own line; keep it out of the report.
        captured = io.StringIO()
        stdout = sys.stdout
        sys.stdout = captured
        try:
            detail = check(results)
            status = "PASS"
        except (CheckFailed, AssertionError, OSError, ValueError, KeyError) as exc:
            detail = "%s: %s" % (type(exc).__name__, exc)
            status = "FAIL"
        finally:
            sys.stdout = stdout
        if status == "FAIL":
            failures += 1
        print("%s  %s: %s" % (status, name, detail))

    print("")
    print("NOT DERIVABLE without forwards or uncommitted inputs (reported, not checked):")
    for name, reason in NOT_DERIVABLE:
        print("  %s: %s" % (name, reason))
    print("")
    print("%d of %d checks passed" % (len(CHECKS) - failures, len(CHECKS)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
