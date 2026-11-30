"""Redraw the committed result figures that have no other generator script.

Each figure is rebuilt from committed CSV / txt inputs under results/,
except the detection-table raw distributions, which need the full
per-detection table that only exists in the gitignored run outputs; that
figure is skipped on machines without it. By default the PNGs go to a scratch folder under the gitignored
OpenPCDet/output, mirroring the results layout (e.g.
<out-dir>/baseline/images/fig-ap-by-bin.png), so nothing committed is
touched. Pass --overwrite-committed to write over the committed images
under results/ instead.

Usage (from OpenPCDet/tools or the repo root):
    python make_figures.py --list
    python make_figures.py
    python make_figures.py --only baseline_fig_ap_by_bin,retention_by_range
    python make_figures.py --overwrite-committed

This script imports only torch-free code (point_reliance.figures).
"""

import argparse
import sys
from pathlib import Path

from point_reliance import figures
from point_reliance.paths import DEFAULT_DETECTION_CSV, RESULTS_ROOT, stage_output_dir

DEFAULT_OUT_DIR = stage_output_dir("make_figures_scratch")

# Root of the gitignored run outputs; inputs under it exist only on the run machine.
RUN_OUTPUT_ROOT = DEFAULT_DETECTION_CSV.parent.parent

# Committed inputs, relative to RESULTS_ROOT.
DETECTION_SAMPLE = "detection_table/per_detection_car_sample.csv"
DETECTION_SUMMARY = "detection_table/per_detection_car_summary.txt"
BASELINE_AP = "baseline/ap_by_bin.csv"
BASELINE_ECE = "baseline/confidence_ece_by_bin.csv"
PILOT_RESULTS = "pilot/results.csv"
RETENTION_TABLE = "retention/table.csv"


def csv_figure(draw):
    """Adapt a draw(rows, path) function to take the single CSV input path."""

    def build(inputs, out_path):
        """Parse the one CSV input and draw it."""
        draw(figures.read_csv_rows(inputs[0]), out_path)

    return build


def build_detection_summary(inputs, out_path):
    """Parse the detection-table summary txt and draw its table."""
    draw_input = figures.parse_detection_summary(figures.read_text(inputs[0]))
    figures.draw_detection_summary(draw_input, out_path)


# Figures that can be redrawn: name -> committed image, inputs, builder.
# Paths are relative to RESULTS_ROOT. Builders take (input paths, output path).
FIGURES = {
    "detection_table_sample_rows": {
        "image": "detection_table/images/table-sample-rows.png",
        "inputs": [DETECTION_SAMPLE],
        "build": csv_figure(figures.draw_detection_sample_rows),
    },
    "detection_table_summary": {
        "image": "detection_table/images/table-summary.png",
        "inputs": [DETECTION_SUMMARY],
        "build": build_detection_summary,
    },
    "baseline_fig_ap_by_bin": {
        "image": "baseline/images/fig-ap-by-bin.png",
        "inputs": [BASELINE_AP],
        "build": csv_figure(figures.draw_baseline_ap_bars),
    },
    "baseline_table_ap_by_bin": {
        "image": "baseline/images/table-ap-by-bin.png",
        "inputs": [BASELINE_AP],
        "build": csv_figure(figures.draw_baseline_ap_table),
    },
    "baseline_table_confidence_ece": {
        "image": "baseline/images/table-confidence-ece.png",
        "inputs": [BASELINE_ECE],
        "build": csv_figure(figures.draw_baseline_ece_table),
    },
    "pilot_by_range": {
        "image": "pilot/images/pilot_by_range.png",
        "inputs": [PILOT_RESULTS],
        "build": csv_figure(figures.draw_pilot_by_range),
    },
    "retention_by_range": {
        "image": "retention/images/retention_by_range.png",
        "inputs": [RETENTION_TABLE],
        "build": csv_figure(figures.draw_retention_by_range),
    },
    # The full per-detection table is a gitignored run output, so this figure
    # can only be redrawn on the machine that ran detection_table.py.
    "detection_table_raw_distributions": {
        "image": "detection_table/images/table-raw-distributions.png",
        "input_root": RUN_OUTPUT_ROOT,
        "inputs": ["detection_table/per_detection_car.csv"],
        "build": csv_figure(figures.draw_detection_raw_distributions),
    },
}

# Committed images without a generator that cannot be redrawn from
# committed data. Listed so --list explains why they are skipped.
PER_PREDICTION_REASON = (
    "needs the full per-prediction Car table OpenPCDet/output/detection_table/per_detection_car.csv "
    "(33133 rows, gitignored); only the 50-row per_detection_car_sample.csv is committed"
)
UNAVAILABLE = {
    "baseline_fig_reliability_range_m": {
        "image": "baseline/images/fig-reliability-range_m.png",
        "reason": PER_PREDICTION_REASON + "; per-score-bin accuracy points are not in any committed file",
    },
    "baseline_fig_reliability_num_points": {
        "image": "baseline/images/fig-reliability-num_points.png",
        "reason": PER_PREDICTION_REASON + "; per-score-bin accuracy points are not in any committed file",
    },
    "baseline_fig_reliability_size_m3": {
        "image": "baseline/images/fig-reliability-size_m3.png",
        "reason": PER_PREDICTION_REASON + "; per-score-bin accuracy points are not in any committed file",
    },
    "baseline_fig_score_hist_range_m": {
        "image": "baseline/images/fig-score-hist-range_m.png",
        "reason": PER_PREDICTION_REASON + "; histogram counts are not in any committed file",
    },
    "baseline_fig_score_hist_num_points": {
        "image": "baseline/images/fig-score-hist-num_points.png",
        "reason": PER_PREDICTION_REASON + "; histogram counts are not in any committed file",
    },
    "baseline_fig_score_hist_size_m3": {
        "image": "baseline/images/fig-score-hist-size_m3.png",
        "reason": PER_PREDICTION_REASON + "; histogram counts are not in any committed file",
    },
}


def parse_args(argv=None):
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Redraw committed result figures from committed CSV / txt inputs."
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="scratch folder for the PNGs (default: %(default)s)",
    )
    target.add_argument(
        "--overwrite-committed",
        action="store_true",
        help="write over the committed images under results/",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="NAME",
        help="figure name to draw; repeatable or comma separated (default: all)",
    )
    parser.add_argument("--list", action="store_true", help="list figure names, inputs, and skipped images")
    return parser.parse_args(argv)


def selected_names(only_args):
    """Turn repeated / comma separated --only values into validated names.

    Returns every available figure when --only was not given. Exits with a
    message for unknown names or names that cannot be regenerated.
    """
    names = [n.strip() for arg in only_args for n in arg.split(",") if n.strip()]
    if not names:
        return list(FIGURES)
    for name in names:
        if name in UNAVAILABLE:
            sys.exit("%s cannot be regenerated: %s" % (name, UNAVAILABLE[name]["reason"]))
        if name not in FIGURES:
            sys.exit("unknown figure %r; run with --list to see names" % name)
    # Keep the order given while dropping duplicates.
    return list(dict.fromkeys(names))


def input_paths(spec):
    """Return the absolute input paths of one figure spec.

    Inputs are relative to RESULTS_ROOT unless the spec names another
    input_root (the gitignored run outputs).
    """
    root = spec.get("input_root", RESULTS_ROOT)
    return [root / rel for rel in spec["inputs"]]


def print_listing():
    """Print the regenerable figures and the skipped images with reasons."""
    print("Regenerable figures (committed image under %s <- inputs):" % RESULTS_ROOT)
    for name, spec in FIGURES.items():
        print("  %s" % name)
        print("      image:  %s" % spec["image"])
        for path in input_paths(spec):
            print("      input:  %s" % path)
    print("")
    print("Committed images that cannot be regenerated from committed data:")
    for name, spec in UNAVAILABLE.items():
        print("  %s" % name)
        print("      image:  %s" % spec["image"])
        print("      reason: %s" % spec["reason"])


def main(argv=None):
    """Draw the selected figures into the scratch or committed location."""
    args = parse_args(argv)
    if args.list:
        print_listing()
        return 0

    names = selected_names(args.only)
    explicit = bool(args.only)
    out_root = RESULTS_ROOT if args.overwrite_committed else Path(args.out_dir).resolve()

    # Figures fed by run outputs are skipped when those outputs are absent,
    # unless they were asked for by name.
    drawable = []
    for name in names:
        spec = FIGURES[name]
        if "input_root" in spec and not explicit and not all(p.is_file() for p in input_paths(spec)):
            print("skipped %s: run output not on this machine (%s)" % (name, input_paths(spec)[0]))
            continue
        drawable.append(name)

    # Check every remaining input up front so a missing file fails before any drawing.
    missing = sorted({str(p) for n in drawable for p in input_paths(FIGURES[n]) if not p.is_file()})
    if missing:
        sys.exit("missing inputs:\n  " + "\n  ".join(missing))

    # Draw each figure into the mirrored results layout under out_root.
    for name in drawable:
        spec = FIGURES[name]
        out_path = out_root / spec["image"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        spec["build"](input_paths(spec), out_path)
        print("drew %s -> %s" % (name, out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
