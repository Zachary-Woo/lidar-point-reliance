"""Aggregate tables, marginal summary lines, and the cross-detector join.

Torch-free. Every mean is a plain left-to-right float sum divided by n.
Python 3.12 changed builtin sum() over floats to a compensated sum, which
moves some committed six-decimal means in the last digit; plain_sum keeps
the arithmetic the committed tables were written with on any Python.
"""

import csv
from pathlib import Path

from point_reliance.bins import (
    POINT_LABELS,
    RANGE_LABELS,
    SIZE_LABELS,
    joint_label,
)
from point_reliance.config import CONDITIONS, FRACTION_LABELS, PVRCNN_ARCHITECTURE, PVRCNN_MODEL_NAME
from point_reliance.errors import CrossDetectorStop
from point_reliance.results_io import COMPARISON_COLUMNS, TABLE_COLUMNS, bool_text, write_dict_csv

CUBIC_METERS = "m" + chr(179)


def plain_sum(values):
    """Left-to-right float sum with no compensation (same on Python 3.8 to 3.12+)."""
    total = 0.0
    for value in values:
        total += float(value)
    return total


# ---------------------------------------------------------------------------
# Slices and per-slice statistics
# ---------------------------------------------------------------------------


def slice_rows(rows, condition, fraction_label, range_bin=None, point_bin=None, size_bin=None):
    """Applied rows for one condition, fraction, and optional bin filters."""
    chosen = []
    for row in rows:
        if row["condition"] != condition or row["fraction"] != fraction_label:
            continue
        if range_bin is not None and row["range_bin"] != range_bin:
            continue
        if point_bin is not None and row["num_points_bin"] != point_bin:
            continue
        if size_bin is not None and row["size_bin"] != size_bin:
            continue
        chosen.append(row)
    return chosen


def mean_number(rows, field):
    """Mean of one numeric column. Empty input is refused."""
    if not rows:
        raise ValueError("cannot average an empty slice")
    return plain_sum(float(row[field]) for row in rows) / float(len(rows))


def flag_rate(rows, field):
    """(hits, rate) of rows whose flag column is the string true."""
    if not rows:
        raise ValueError("cannot rate an empty slice")
    hits = sum(1 for row in rows if row[field] == "true")
    return hits, hits / float(len(rows))


def table_row(condition, stratum_type, stratum, fraction_label, group):
    """One readable table row. n = 0 leaves the rates empty."""
    if not group:
        return {
            "condition": condition,
            "stratum_type": stratum_type,
            "stratum": stratum,
            "fraction": fraction_label,
            "n": "0",
            "mean_region_points": "",
            "mean_num_removed": "",
            "mean_retained": "",
            "score_survival_hits": "",
            "score_survival": "",
            "iou_survival_hits": "",
            "iou_survival": "",
        }
    score_hits, score_rate = flag_rate(group, "survived_score05")
    iou_hits, iou_rate = flag_rate(group, "survived_iou05")
    return {
        "condition": condition,
        "stratum_type": stratum_type,
        "stratum": stratum,
        "fraction": fraction_label,
        "n": str(len(group)),
        "mean_region_points": "%.6f" % mean_number(group, "region_points"),
        "mean_num_removed": "%.6f" % mean_number(group, "num_removed"),
        "mean_retained": "%.6f" % mean_number(group, "retained"),
        "score_survival_hits": "%d/%d" % (score_hits, len(group)),
        "score_survival": "%.6f" % score_rate,
        "iou_survival_hits": "%d/%d" % (iou_hits, len(group)),
        "iou_survival": "%.6f" % iou_rate,
    }


# ---------------------------------------------------------------------------
# Strata and the full table
# ---------------------------------------------------------------------------


def strata(size_labels=SIZE_LABELS):
    """Marginal and joint stratum specs: (type, label, filters).

    size_labels are the Car volume labels by default; the per-class run
    passes its class-specific volume labels.
    """
    items = []
    for label in RANGE_LABELS:
        items.append(("range", label, {"range_bin": label}))
    for label in POINT_LABELS:
        items.append(("points", label, {"point_bin": label}))
    for label in size_labels:
        items.append(("size", label, {"size_bin": label}))
    for range_label in RANGE_LABELS:
        for point_label in POINT_LABELS:
            for size_label in size_labels:
                items.append(
                    (
                        "joint",
                        joint_label(range_label, point_label, size_label),
                        {
                            "range_bin": range_label,
                            "point_bin": point_label,
                            "size_bin": size_label,
                        },
                    )
                )
    return items


def build_table_rows(applied, size_labels=SIZE_LABELS):
    """Every condition, stratum, and fraction, including empty joint cells."""
    built = []
    for condition in CONDITIONS:
        for stratum_type, stratum, filters in strata(size_labels):
            for fraction_label in FRACTION_LABELS:
                group = slice_rows(applied, condition, fraction_label, **filters)
                built.append(table_row(condition, stratum_type, stratum, fraction_label, group))
    return built


def write_table(path, table_rows):
    """Write the readable results table (LF newlines)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in table_rows:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Marginal summary lines
# ---------------------------------------------------------------------------


def marginal_lines(applied, size_labels=SIZE_LABELS, per_class=False, error=ValueError):
    """Summary blocks for the three marginals. Joint rates stay in the table.

    The Car summaries print each survival rate with its hit count; the
    per-class summaries (per_class=True) print only the hit counts.
    """
    lines = []
    marginals = (
        ("range", RANGE_LABELS, "range_bin"),
        ("points", POINT_LABELS, "point_bin"),
        ("size", size_labels, "size_bin"),
    )
    for condition in CONDITIONS:
        for stratum_type, labels, filter_name in marginals:
            for label in labels:
                filters = {filter_name: label}
                base = slice_rows(applied, condition, FRACTION_LABELS[0], **filters)
                lines.append(
                    "%s | %s | %s  n=%d" % (condition, stratum_type, label, len(base))
                )
                if not base:
                    lines.append("  empty")
                    continue
                for fraction_label in FRACTION_LABELS:
                    group = slice_rows(applied, condition, fraction_label, **filters)
                    if len(group) != len(base):
                        if per_class:
                            raise error(
                                "%s %s %s fraction %s changed size"
                                % (condition, stratum_type, label, fraction_label)
                            )
                        raise error(
                            "%s %s %s fraction %s has %d rows, expected %d"
                            % (condition, stratum_type, label, fraction_label, len(group), len(base))
                        )
                    score_hits, score_rate = flag_rate(group, "survived_score05")
                    iou_hits, iou_rate = flag_rate(group, "survived_iou05")
                    if per_class:
                        lines.append(
                            "  f=%s  mean_removed=%.3f  mean_retained=%.6f  "
                            "score_survival=%d/%d  iou_survival=%d/%d"
                            % (
                                fraction_label,
                                mean_number(group, "num_removed"),
                                mean_number(group, "retained"),
                                score_hits,
                                len(group),
                                iou_hits,
                                len(group),
                            )
                        )
                        continue
                    lines.append(
                        "  f=%s  mean_removed=%.3f  mean_retained=%.6f  "
                        "score_survival=%.6f (%d/%d)  iou_survival=%.6f (%d/%d)"
                        % (
                            fraction_label,
                            mean_number(group, "num_removed"),
                            mean_number(group, "retained"),
                            score_rate,
                            score_hits,
                            len(group),
                            iou_rate,
                            iou_hits,
                            len(group),
                        )
                    )
    return lines


# ---------------------------------------------------------------------------
# Pilot summary blocks (range bins only, stored retained values)
# ---------------------------------------------------------------------------


def pilot_slice(rows, range_label, fraction_label):
    """Pilot rows for one range bin and one fraction label."""
    return [
        row
        for row in rows
        if row["range_bin"] == range_label and row["fraction"] == fraction_label
    ]


def pilot_mean_retained(rows):
    """Mean of stored retained (plain left-to-right sum). Misses are already 0."""
    if not rows:
        raise ValueError("cannot average an empty slice")
    return plain_sum(float(row["retained"]) for row in rows) / float(len(rows))


def pilot_metric_lines(rows):
    """One block per range bin, with retained and both survival rates."""
    lines = []
    for label in RANGE_LABELS:
        block = pilot_slice(rows, label, FRACTION_LABELS[0])
        lines.append("range bin %s  n=%d" % (label, len(block)))
        for fraction_label in FRACTION_LABELS:
            group = pilot_slice(rows, label, fraction_label)
            if len(group) != len(block):
                raise ValueError(
                    "range bin %s fraction %s has %d rows, expected %d"
                    % (label, fraction_label, len(group), len(block))
                )
            retained = pilot_mean_retained(group)
            score_hits, score_rate = flag_rate(group, "survived_score05")
            iou_hits, iou_rate = flag_rate(group, "survived_iou05")
            lines.append(
                "  f=%s  mean_retained=%.6f  score_survival=%.6f (%d/%d)  iou_survival=%.6f (%d/%d)"
                % (
                    fraction_label,
                    retained,
                    score_rate,
                    score_hits,
                    len(group),
                    iou_rate,
                    iou_hits,
                    len(group),
                )
            )
    return lines


def pilot_decision_lines(rows):
    """GO only when every range bin drops both metrics from f=0 to f=1.

    Returns (lines, decision). decision is GO or NO-GO. The caller must
    skip this when a correctness check has already failed.
    """
    lines = ["comparisons:"]
    failed = []
    for label in RANGE_LABELS:
        base = pilot_slice(rows, label, "0.00")
        emptied = pilot_slice(rows, label, "1.00")
        retained_0 = pilot_mean_retained(base)
        retained_1 = pilot_mean_retained(emptied)
        _score_hits_0, score_0 = flag_rate(base, "survived_score05")
        _score_hits_1, score_1 = flag_rate(emptied, "survived_score05")
        retained_lower = retained_1 < retained_0
        score_lower = score_1 < score_0
        lines.append(
            "  %s mean_retained f1=%.6f f0=%.6f lower=%s"
            % (label, retained_1, retained_0, bool_text(retained_lower))
        )
        lines.append(
            "  %s score_survival f1=%.6f f0=%.6f lower=%s"
            % (label, score_1, score_0, bool_text(score_lower))
        )
        if not retained_lower:
            failed.append(
                "%s mean_retained (f1=%.6f, f0=%.6f)" % (label, retained_1, retained_0)
            )
        if not score_lower:
            failed.append(
                "%s score_survival (f1=%.6f, f0=%.6f)" % (label, score_1, score_0)
            )
    if failed:
        lines.append("decision: NO-GO")
        for item in failed:
            lines.append("failed: %s" % item)
        return lines, "NO-GO"
    lines.append("decision: GO")
    lines.append("failed: none")
    return lines, "GO"


# ---------------------------------------------------------------------------
# Cross-detector comparison (PointPillars versus PV-RCNN)
# ---------------------------------------------------------------------------


def table_rows_from_csv(path):
    """Read a retention-shaped aggregate table."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != TABLE_COLUMNS:
            raise CrossDetectorStop("aggregate table header is not the locked retention shape: %s" % path)
        return list(reader)


def comparison_record(detector, architecture, row):
    """Convert one marginal aggregate row to the cross-detector schema."""
    return {
        "detector": detector,
        "architecture": architecture,
        "condition": row["condition"],
        "stratum_type": row["stratum_type"],
        "stratum": row["stratum"],
        "fraction": row["fraction"],
        "n": row["n"],
        "mean_retained": row["mean_retained"],
        "score_survival": row["score_survival"],
        "iou_survival": row["iou_survival"],
    }


def comparison_rows(pointpillars_path, pvrcnn_path):
    """Join comparable marginal rows without joining detector identities."""
    pointpillars = table_rows_from_csv(pointpillars_path)
    pvrcnn = table_rows_from_csv(pvrcnn_path)
    marginal_types = ("range", "points", "size")
    pointpillars = [
        row for row in pointpillars if row["stratum_type"] in marginal_types
    ]
    pvrcnn = [row for row in pvrcnn if row["stratum_type"] in marginal_types]

    def key(row):
        """Condition, stratum, and fraction of one aggregate row."""
        return (
            row["condition"],
            row["stratum_type"],
            row["stratum"],
            row["fraction"],
        )

    pp_keys = {key(row) for row in pointpillars}
    pv_keys = {key(row) for row in pvrcnn}
    if pp_keys != pv_keys:
        raise CrossDetectorStop(
            "PointPillars and PV-RCNN aggregate tables do not have matching marginal keys"
        )
    combined = [
        comparison_record("PointPillars", "one-stage", row)
        for row in pointpillars
    ]
    combined.extend(
        comparison_record(PVRCNN_MODEL_NAME, PVRCNN_ARCHITECTURE, row) for row in pvrcnn
    )
    combined.sort(
        key=lambda row: (
            row["condition"],
            row["stratum_type"],
            row["stratum"],
            float(row["fraction"]),
            row["detector"],
        )
    )
    return combined


def build_comparison(pointpillars_path, pvrcnn_path, output_path):
    """Write the joined comparison CSV and return its rows."""
    combined = comparison_rows(pointpillars_path, pvrcnn_path)
    write_dict_csv(output_path, COMPARISON_COLUMNS, combined)
    return combined


def tex_label(label):
    """Translate display labels containing the cubic-meter sign to LaTeX."""
    return (
        label.replace("Under 8 " + CUBIC_METERS, r"Under 8 m$^3$")
        .replace("8-12 " + CUBIC_METERS, r"8--12 m$^3$")
        .replace("12+ " + CUBIC_METERS, r"12+ m$^3$")
    )


def tex_metric(row, field, percent=False):
    """Format one aggregate cell for the compact paper table."""
    if row["n"] == "0" or row[field] == "":
        return "--"
    value = float(row[field])
    if percent:
        return "%.1f\\%%" % (100.0 * value)
    return "%.3f" % value


def tex_count(row):
    """Format n with a thousands separator."""
    if row["n"] == "":
        return "--"
    return format(int(row["n"]), ",")


def cross_detector_tex(comparison):
    """Build a readable full-width fraction-1 interior comparison table."""
    selected = [
        row
        for row in comparison
        if row["condition"] == "interior" and row["fraction"] == "1.00"
    ]
    indexed = {
        (row["detector"], row["stratum_type"], row["stratum"]): row
        for row in selected
    }
    groups = (
        ("Sensor range", "range", RANGE_LABELS),
        ("Interior points", "points", POINT_LABELS),
        ("Predicted volume", "size", SIZE_LABELS),
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-architecture response after removing all points inside each "
        r"eligible predicted Car box. Ret. is mean retained confidence; Score is "
        r"the fraction retaining an associated score of at least 0.5; IoU is the "
        r"fraction retaining a box at 3D IoU at least 0.5. Misses contribute zero. "
        r"Each $n$ is the detector's own eligible population; detections are not paired "
        r"across models.}",
        r"\label{tab:cross_detector_comparison}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{4}{c}{PointPillars (one-stage)} "
        r"& \multicolumn{4}{c}{PV-RCNN (two-stage)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Stratum & $n$ & Ret. & Score & IoU & $n$ & Ret. & Score & IoU \\",
        r"\midrule",
    ]
    for group_index, (heading, stratum_type, labels) in enumerate(groups):
        if group_index:
            lines.append(r"\addlinespace")
        lines.append(r"\multicolumn{9}{l}{\textit{%s}} \\" % heading)
        for label in labels:
            pp = indexed.get(("PointPillars", stratum_type, label))
            pv = indexed.get((PVRCNN_MODEL_NAME, stratum_type, label))
            if pp is None or pv is None:
                raise CrossDetectorStop(
                    "missing fraction-1 interior row for %s %s"
                    % (stratum_type, label)
                )
            lines.append(
                "%s & %s & %s & %s & %s & %s & %s & %s & %s \\\\"
                % (
                    tex_label(label),
                    tex_count(pp),
                    tex_metric(pp, "mean_retained"),
                    tex_metric(pp, "score_survival", percent=True),
                    tex_metric(pp, "iou_survival", percent=True),
                    tex_count(pv),
                    tex_metric(pv, "mean_retained"),
                    tex_metric(pv, "score_survival", percent=True),
                    tex_metric(pv, "iou_survival", percent=True),
                )
            )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)
