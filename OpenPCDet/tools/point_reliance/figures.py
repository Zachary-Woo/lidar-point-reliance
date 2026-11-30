"""Figures that are committed under results/ but have no run-script generator.

Every function here redraws one committed image from committed text inputs
(CSV or summary txt files under results/<stage>/).
The module is torch-free: it only needs the standard library, numpy, and
matplotlib with the non-interactive Agg backend, so it runs on any CPU box.

Two visual styles exist because the originals came from two sources:
    * Detection-table and baseline 'table-*' and 'fig-*' images use an
      Arial look with navy / orange / green fills and despined axes
      (REPORT_RC).
    * Pilot and retention line plots use matplotlib's default font with the
      Okabe-Ito blue / orange / green palette (LINE_RC).

Each draw_* function takes already-parsed rows plus an output path and
writes exactly one PNG. Readers (read_csv_rows, parse_*) are separate so the
entry script can report which input file each figure depends on.
"""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Fill colors used by the detection-table / baseline report-style images.
NAVY = "#1f4e79"
ORANGE = "#c45911"
GREEN = "#548235"
BIN_COLORS = (NAVY, ORANGE, GREEN)

# Table styling shared by every 'table-*' image.
TABLE_HEADER_COLOR = NAVY
TABLE_STRIPE_COLOR = "#f2f2f2"
TABLE_EDGE_COLOR = "#d0d0d0"

# Okabe-Ito colors and markers used by the pilot / retention line plots.
LINE_COLORS = ("#0072b2", "#e69f00", "#009e73")
LINE_MARKERS = ("o", "s", "^")

# Report-style rc: Arial when installed, otherwise a close sans-serif.
REPORT_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
}

# Line-plot rc: matplotlib's stock font and full box spines.
LINE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.spines.top": True,
    "axes.spines.right": True,
}

# Resolution of each original image family.
REPORT_DPI = 160
PILOT_DPI = 140
RETENTION_DPI = 150

# Baseline axis order, panel titles, and short bin labels for the AP bar chart.
# The labels in the committed image are plain ASCII ('m^3'), not a glyph.
BASELINE_AXES = (
    ("range_m", "Range", ("0-20 m", "20-40 m", "40+ m")),
    ("num_points", "Interior points", ("0-19 pts", "20-99 pts", "100+ pts")),
    ("size_m3", "Box volume", ("0-8 m^3", "8-12 m^3", "12+ m^3")),
)

# Pilot / retention range strata in plotting order.
RANGE_STRATA = ("0-20 m", "20-40 m", "40+ m")

# Retention removal conditions: CSV name, legend label, line style.
RETENTION_CONDITIONS = (
    ("interior", "Interior", "-"),
    ("placebo", "Placebo", "--"),
    ("context", "Context", ":"),
)

# Fixed descriptive rows of the detection-table summary image. The committed
# image paraphrases per_detection_car_definitions.txt with these exact strings.
DETECTION_RANGE_DEFINITION = "horizontal lidar sqrt(x^2 + y^2)"
DETECTION_POINT_COUNTER = "points_in_boxes_cpu, full velodyne cloud"

# Number of leading sample rows shown in the detection-table sample-rows image.
DETECTION_SAMPLE_ROWS_SHOWN = 12

# Display clip for the interior-point histogram in the raw-distributions image.
RAW_POINTS_CLIP = 400


def read_csv_rows(path):
    """Read a CSV file into a list of dicts keyed by the header row."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_text(path):
    """Read a UTF-8 text file and return its contents."""
    return Path(path).read_text(encoding="utf-8")


def parse_detection_summary(text):
    """Pull the values shown in the detection-table summary image out of the summary txt.

    Returns a dict of display-ready strings. A missing line raises ValueError
    so a changed summary format is caught instead of drawing blanks.
    """

    def find(pattern):
        """Return the groups of the first line matching pattern, or fail."""
        match = re.search(pattern, text, flags=re.MULTILINE)
        if match is None:
            raise ValueError("detection-table summary is missing a line matching %r" % pattern)
        return match.groups()

    # Counts are copied verbatim from the summary.
    (frames,) = find(r"^frames walked: (\d+)$")
    (predictions,) = find(r"^car predictions: (\d+)$")
    threshold, matched = find(r"^matched \(3D IoU >= ([0-9.]+)\): (\d+)$")
    (unmatched,) = find(r"^unmatched: (\d+)$")

    # Range and point statistics are reformatted to the image's precision.
    range_stats = find(r"^sensor range in meters .*min=([0-9.]+) median=([0-9.]+) max=([0-9.]+)$")
    point_stats = find(r"^interior points in predicted box: min=([0-9.]+) median=([0-9.]+) max=([0-9.]+)$")

    # The result.pkl line ends with the AP quote shown in the last row.
    (ap_quote,) = find(r"^result\.pkl: [^,]*, (.+)$")

    return {
        "frames": frames,
        "predictions": predictions,
        "match_threshold": "%g" % float(threshold),
        "matched": matched,
        "unmatched": unmatched,
        "range_text": "%s m" % " / ".join("%.2f" % float(v) for v in range_stats),
        "points_text": " / ".join("%d" % round(float(v)) for v in point_stats),
        "ap_quote": ap_quote.strip(),
    }


def render_table(path, title, col_labels, cell_text, col_widths, figsize, font_size=9.0):
    """Draw a report-style table image: navy header, striped rows, grey grid.

    col_widths are relative; they are normalized to fill the table width.
    The title sits top-left above the table, as in the committed images.
    """
    with plt.rc_context(REPORT_RC):
        fig = plt.figure(figsize=figsize)

        # Left-aligned title above the table area.
        fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=13)

        # The table fills an invisible axes below the title gap.
        ax = fig.add_axes([0.01, 0.005, 0.98, 0.83])
        ax.axis("off")
        total = float(sum(col_widths))
        table = ax.table(
            cellText=cell_text,
            colLabels=col_labels,
            colWidths=[w / total for w in col_widths],
            cellLoc="center",
            bbox=[0.0, 0.0, 1.0, 1.0],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(font_size)

        # Style every cell: header row navy with white text, body rows
        # alternate white / light grey starting with white.
        for (row, _col), cell in table.get_celld().items():
            cell.set_edgecolor(TABLE_EDGE_COLOR)
            cell.set_linewidth(1.0)
            if row == 0:
                cell.set_facecolor(TABLE_HEADER_COLOR)
                cell.get_text().set_color("white")
            elif row % 2 == 0:
                cell.set_facecolor(TABLE_STRIPE_COLOR)
            else:
                cell.set_facecolor("white")

        fig.savefig(str(path), dpi=REPORT_DPI, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)


def draw_detection_sample_rows(sample_rows, path):
    """Detection-table 'table-sample-rows': first rows of the per-detection Car sample.

    Columns are formatted to the image's precision: score and IoU to 3
    decimals, range to 1, box dimensions to 2, matched as yes / no.
    """
    cell_text = []
    for row in sample_rows[:DETECTION_SAMPLE_ROWS_SHOWN]:
        cell_text.append(
            [
                row["frame_id"],
                row["pred_idx"],
                "%.3f" % float(row["score"]),
                "%.1f" % float(row["range_m"]),
                row["num_points_in_box"],
                "%.2f" % float(row["box_l"]),
                "%.2f" % float(row["box_w"]),
                "%.2f" % float(row["box_h"]),
                "yes" if row["gt_matched"].strip().lower() == "true" else "no",
                "%.3f" % float(row["iou_3d"]),
            ]
        )
    render_table(
        path,
        "Detection table: sample rows from the per-detection table (Car, KITTI val)",
        ["frame", "pred", "score", "range (m)", "points", "l (m)", "w (m)", "h (m)", "matched", "IoU"],
        cell_text,
        col_widths=[100, 80, 100, 108, 90, 88, 88, 92, 118, 128],
        figsize=(7.6, 5.45),
    )


def draw_detection_summary(summary, path):
    """Detection-table 'table-summary': headline counts and stats of the full Car table.

    summary is the dict returned by parse_detection_summary.
    """
    cell_text = [
        ["frames walked", summary["frames"]],
        ["Car predictions (table rows)", summary["predictions"]],
        ["matched at 3D IoU >= %s" % summary["match_threshold"], summary["matched"]],
        ["unmatched", summary["unmatched"]],
        ["range_m min / median / max", summary["range_text"]],
        ["interior points min / median / max", summary["points_text"]],
        ["range definition", DETECTION_RANGE_DEFINITION],
        ["point counter", DETECTION_POINT_COUNTER],
        ["locked result.pkl", summary["ap_quote"]],
    ]
    render_table(
        path,
        "Detection table: summary (full KITTI val, Car only)",
        ["item", "value"],
        cell_text,
        col_widths=[445, 545],
        figsize=(6.8, 4.47),
    )


def draw_baseline_ap_table(ap_rows, path):
    """Baseline 'table-ap-by-bin': official Car 3D AP@R11 per GT bin.

    Bin strings and n_gt are copied from ap_by_bin.csv; AP values are
    shown to 2 decimals.
    """
    cell_text = [
        [
            row["axis"],
            row["bin"],
            row["n_gt"],
            "%.2f" % float(row["ap_r11_easy"]),
            "%.2f" % float(row["ap_r11_moderate"]),
            "%.2f" % float(row["ap_r11_hard"]),
        ]
        for row in ap_rows
    ]
    render_table(
        path,
        "Baseline: official Car 3D AP@R11 by GT bin (IoU 0.7)",
        ["axis", "bin", "n GT", "AP@R11 easy", "AP@R11 mod", "AP@R11 hard"],
        cell_text,
        col_widths=[158, 198, 118, 168, 168, 178],
        figsize=(6.8, 4.8),
    )


def draw_baseline_ece_table(ece_rows, path):
    """Baseline 'table-confidence-ece': prediction-side counts, mean score, ECE.

    Bin strings and counts are copied from confidence_ece_by_bin.csv; mean
    score and ECE are shown to 3 decimals.
    """
    cell_text = [
        [
            row["axis"],
            row["bin"],
            row["n_pred"],
            row["n_matched_iou07"],
            "%.3f" % float(row["mean_score"]),
            "%.3f" % float(row["ece"]),
        ]
        for row in ece_rows
    ]
    render_table(
        path,
        "Baseline: prediction-side confidence and ECE (IoU 0.7)",
        ["axis", "bin", "n pred", "matched @0.7", "mean score", "ECE"],
        cell_text,
        col_widths=[158, 198, 140, 178, 158, 158],
        figsize=(6.8, 4.8),
    )


def draw_baseline_ap_bars(ap_rows, path):
    """Baseline 'fig-ap-by-bin': moderate AP@R11 bars, one panel per bin axis.

    Rows are taken from ap_by_bin.csv in file order within each axis, so the
    three bars per panel follow the locked bin order. Each bar is labelled
    with its value to 1 decimal.
    """
    with plt.rc_context(REPORT_RC):
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.8), sharey=True)
        for ax, (axis_name, panel_title, labels) in zip(axes, BASELINE_AXES):
            # Pick this axis's rows; the 'all' row is not plotted.
            values = [float(r["ap_r11_moderate"]) for r in ap_rows if r["axis"] == axis_name]
            if len(values) != len(labels):
                raise ValueError("expected %d %s rows, got %d" % (len(labels), axis_name, len(values)))

            # One colored bar per bin with its value printed above.
            positions = np.arange(len(values))
            ax.bar(positions, values, width=0.72, color=BIN_COLORS)
            for x, value in zip(positions, values):
                ax.text(x, value + 1.5, "%.1f" % value, ha="center", va="bottom", fontsize=8)

            ax.set_xticks(positions)
            ax.set_xticklabels(labels, rotation=20)
            ax.set_title(panel_title, fontsize=12)
            ax.set_ylim(0, 100)
        axes[0].set_ylabel("Car moderate 3D AP@R11", fontsize=11)
        fig.suptitle("Baseline: official AP falls as the object's own evidence gets weaker", fontsize=12)
        fig.tight_layout()
        fig.savefig(str(path), dpi=REPORT_DPI, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)


def draw_detection_raw_distributions(detection_rows, path):
    """Detection-table 'table-raw-distributions': range and interior-point histograms.

    detection_rows are the rows of the full per-detection Car table. Range
    uses 40 equal bins over the observed range; interior points are clipped
    at RAW_POINTS_CLIP so the long tail collects in the last bin.
    """
    ranges = np.array([float(r["range_m"]) for r in detection_rows])
    points = np.minimum(np.array([float(r["num_points_in_box"]) for r in detection_rows]), RAW_POINTS_CLIP)
    with plt.rc_context(REPORT_RC):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 3.8))

        # Left panel: predicted-box range.
        left.hist(ranges, bins=40, color=NAVY, edgecolor="white", linewidth=0.6)
        left.set_title("Predicted-box range", fontsize=12)
        left.set_xlabel("range (m)", fontsize=11)
        left.set_ylabel("number of Car predictions", fontsize=11)

        # Right panel: interior points with the tail clipped for display.
        right.hist(points, bins=np.linspace(0, RAW_POINTS_CLIP, 41), color=ORANGE, edgecolor="white", linewidth=0.6)
        right.set_title("Interior LiDAR points (clipped at %d for display)" % RAW_POINTS_CLIP, fontsize=12)
        right.set_xlabel("points inside predicted box", fontsize=11)
        right.set_ylabel("number of Car predictions", fontsize=11)

        fig.suptitle("Detection table contents, before any binning", fontsize=12)
        fig.tight_layout()
        fig.savefig(str(path), dpi=REPORT_DPI, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)


def pilot_range_series(pilot_rows):
    """Aggregate the pilot results.csv into per-range curves over removal fraction.

    Returns {range_bin: {"n": targets, "fractions": [...], "retained": [...],
    "score_survival": [...], "iou_survival": [...]}} where each list is
    ordered by ascending fraction. Retained is the mean of the 'retained'
    column; survival rates are the share of rows flagged 'true'.
    """
    series = {}
    for stratum in RANGE_STRATA:
        rows = [r for r in pilot_rows if r["range_bin"] == stratum]
        fractions = sorted({float(r["fraction"]) for r in rows})
        targets = {(r["frame_id"], r["pred_idx"]) for r in rows}
        item = {"n": len(targets), "fractions": fractions, "retained": [], "score_survival": [], "iou_survival": []}

        # One aggregate point per fraction.
        for fraction in fractions:
            at = [r for r in rows if float(r["fraction"]) == fraction]
            item["retained"].append(float(np.mean([float(r["retained"]) for r in at])))
            item["score_survival"].append(
                sum(r["survived_score05"].strip().lower() == "true" for r in at) / float(len(at))
            )
            item["iou_survival"].append(
                sum(r["survived_iou05"].strip().lower() == "true" for r in at) / float(len(at))
            )
        series[stratum] = item
    return series


def draw_pilot_by_range(pilot_rows, path):
    """Pilot 'pilot_by_range': retained confidence and survival by range bin.

    Three panels (retained confidence, score survival, IoU survival) share
    the y axis; each has one line per range bin. The legend with per-bin
    target counts sits in the first panel.
    """
    series = pilot_range_series(pilot_rows)
    panels = (
        ("retained", "Retained confidence"),
        ("score_survival", "Score survival"),
        ("iou_survival", "IoU survival"),
    )
    with plt.rc_context(LINE_RC):
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6), sharey=True)
        for ax, (key, panel_title) in zip(axes, panels):
            for index, stratum in enumerate(RANGE_STRATA):
                item = series[stratum]
                ax.plot(
                    item["fractions"],
                    item[key],
                    color=LINE_COLORS[index],
                    marker=LINE_MARKERS[index],
                    linewidth=1.8,
                    markersize=5,
                    label="%s (n = %d)" % (stratum, item["n"]),
                )
            ax.set_title(panel_title, fontsize=12)
            ax.set_xlabel("Removal fraction")
            ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
            ax.set_xlim(-0.03, 1.03)
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_ylabel("Rate")
        axes[0].legend(loc="lower left", fontsize=7)
        fig.tight_layout()
        fig.savefig(str(path), dpi=PILOT_DPI, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)


def draw_retention_by_range(table_rows, path):
    """Retention 'retention_by_range': mean retained confidence per range bin.

    One panel per range bin; each panel has the interior, placebo, and
    context removal curves from the retention table.csv (stratum_type 'range').
    A shared legend sits below the panels.
    """
    with plt.rc_context(LINE_RC):
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.8), sharey=True)
        y_max = 0.0
        for ax, stratum in zip(axes, RANGE_STRATA):
            for index, (condition, label, style) in enumerate(RETENTION_CONDITIONS):
                # Rows for this condition and range bin, in fraction order.
                rows = [
                    r
                    for r in table_rows
                    if r["condition"] == condition and r["stratum_type"] == "range" and r["stratum"] == stratum
                ]
                rows.sort(key=lambda r: float(r["fraction"]))
                if not rows:
                    raise ValueError("retention table.csv has no %s rows for %s" % (condition, stratum))
                xs = [float(r["fraction"]) for r in rows]
                ys = [float(r["mean_retained"]) for r in rows]
                y_max = max(y_max, max(ys))
                ax.plot(
                    xs,
                    ys,
                    color=LINE_COLORS[index],
                    marker=LINE_MARKERS[index],
                    linestyle=style,
                    linewidth=1.8,
                    markersize=5,
                    label=label,
                )
            ax.set_title(stratum, fontsize=12)
            ax.set_xlabel("Removal fraction")
            ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
            ax.set_xlim(-0.03, 1.03)

        # Leave headroom above context values that rise past 1.0.
        axes[0].set_ylim(0.0, max(1.05, y_max + 0.07))
        axes[0].set_ylabel("Mean retained confidence")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
        fig.savefig(str(path), dpi=RETENTION_DPI, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
