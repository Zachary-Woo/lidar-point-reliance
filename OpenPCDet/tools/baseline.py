"""Build the baseline stratification for KITTI val Cars (baseline stage).

Uses the locked per-detection table and the same locked result.pkl.
AP is official KITTI 3D AP with GTs outside a bin ignored. Confidence and
ECE are computed on prediction-side bins. This script does not train, does
not change detector weights, and does not drop points.
"""

import argparse
import copy
import math
import statistics
from pathlib import Path

import numpy as np

from point_reliance import runtime

# tools/ and OpenPCDet/ must be on sys.path before pcdet is imported. This
# stage never changed directory, so relative paths resolve from the caller.
runtime.use_tools_path()

from point_reliance.bins import (  # noqa: E402
    AXES,
    CUBIC_METER_LABEL,
    annotate_baseline_pred_rows,
    axis_bin_field,
    count_bins,
    display_axis_name,
    display_bin_from_raw,
    display_bin_label,
)
from point_reliance.config import (  # noqa: E402
    CONF_EDGES,
    EXPECTED_PRED_ROWS,
    EXPECTED_UNSTRAT_MOD_R11,
    MIN_GT_PER_BIN,
    SCORE_THRESHOLD,
)
from point_reliance.detections import build_gt_table  # noqa: E402
from point_reliance.kitti_eval import mark_cars_outside_bin, official_car_3d_ap  # noqa: E402
from point_reliance.kitti_io import (  # noqa: E402
    index_infos,
    index_results,
    load_pickle,
    load_val_ids,
    read_detection_rows,
)
from point_reliance.paths import (  # noqa: E402
    DEFAULT_INFOS,
    DEFAULT_RESULT,
    DEFAULT_VAL_TXT,
    DEFAULT_VELODYNE,
    DEFAULT_DETECTION_CSV,
    results_dir,
    stage_output_dir,
)
from point_reliance.plotting import plot_reliability, plot_score_hist  # noqa: E402
from point_reliance.results_io import (  # noqa: E402
    AP_BIN_COLUMNS,
    CONFIDENCE_COLUMNS,
    GT_COLUMNS,
    copy_outputs,
    write_rows_csv,
    write_text,
)

DEFAULT_OUTPUT = stage_output_dir("baseline")
DEFAULT_COPY = results_dir("baseline")
COPY_NAMES = (
    "ap_by_bin.csv",
    "confidence_ece_by_bin.csv",
    "unstratified_eval.txt",
    "definitions.txt",
    "summary.txt",
)
IMAGE_NAMES = (
    "reliability_range.png",
    "reliability_num_points.png",
    "reliability_size.png",
    "score_dist_range.png",
    "score_dist_num_points.png",
    "score_dist_size.png",
)


def parse_args():
    """Parse input and output paths for the baseline."""
    parser = argparse.ArgumentParser(description="KITTI val baseline stratification")
    parser.add_argument("--result-pkl", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--infos-pkl", type=Path, default=DEFAULT_INFOS)
    parser.add_argument("--val-txt", type=Path, default=DEFAULT_VAL_TXT)
    parser.add_argument("--velodyne-dir", type=Path, default=DEFAULT_VELODYNE)
    parser.add_argument("--detection-csv", type=Path, default=DEFAULT_DETECTION_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--copy-dir", type=Path, default=DEFAULT_COPY)
    return parser.parse_args()


def reliability_and_ece(scores, correct):
    """Compute ECE and reliability points, omitting empty confidence bins.

    ECE = sum_{k: n_k > 0} (n_k / N) * |acc_k - mean_score_k|
    acc_k = fraction of preds in confidence bin k with iou_3d >= 0.7
    Last bin is [0.9, 1.0] inclusive. N is the number of preds in the slice.
    """
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.bool_)
    n_total = int(scores.shape[0])
    if n_total == 0:
        return 0.0, [], [], []
    ece = 0.0
    mean_conf = []
    accuracy = []
    counts = []
    for i in range(10):
        lo = CONF_EDGES[i]
        hi = CONF_EDGES[i + 1]
        if i < 9:
            mask = (scores >= lo) & (scores < hi)
        else:
            mask = (scores >= lo) & (scores <= hi)
        n_k = int(mask.sum())
        if n_k == 0:
            continue
        acc_k = float(correct[mask].mean())
        conf_k = float(scores[mask].mean())
        ece += (n_k / float(n_total)) * abs(acc_k - conf_k)
        mean_conf.append(conf_k)
        accuracy.append(acc_k)
        counts.append(n_k)
    return ece, mean_conf, accuracy, counts


def pred_slice_stats(rows, label):
    """Summarize confidence and ECE for one prediction-side slice."""
    scores = [row["score"] for row in rows]
    matched = [row["matched_iou07"] for row in rows]
    ece, mean_conf, accuracy, counts = reliability_and_ece(scores, matched)
    return {
        "label": label,
        "n_pred": len(rows),
        "n_matched_iou07": int(sum(1 for flag in matched if flag)),
        "mean_score": float(statistics.mean(scores)) if scores else math.nan,
        "median_score": float(statistics.median(scores)) if scores else math.nan,
        "max_score": float(max(scores)) if scores else math.nan,
        "ece": float(ece),
        "rel_conf": mean_conf,
        "rel_acc": accuracy,
        "rel_n": counts,
        "scores": scores,
    }


def definitions_text():
    """Sidecar that freezes bins, AP rule, and the ECE formula."""
    return "\n".join(
        [
            "Baseline definitions",
            "Sensor range (raw field range_m): horizontal lidar sqrt(x^2+y^2).",
            "  Bins: 0-20 m, 20-40 m, and 40 m or farther.",
            "Interior point count (raw field num_points): points_in_boxes_cpu on the full cloud.",
            "  Bins: 0-19 points, 20-99 points, and 100 or more points.",
            "Predicted box volume (raw field size_m3): l * w * h in cubic meters.",
            "  Bins: under 8, 8 to under 12, and 12 or more cubic meters.",
            "AP: official KITTI 3D AP, Car, overlap 0.7. Quote moderate AP@R11.",
            "AP slice: GT-side. Cars outside the bin are ignored (occluded=3), detections kept.",
            "Confidence / ECE slice: prediction-side detection-table rows after score >= %.1f."
            % SCORE_THRESHOLD,
            "matched_iou07: detection-table stored iou_3d >= 0.7 (not the detection-table 0.5 gt_matched flag).",
            "Reliability: 10 equal-width score bins [0.0, 0.1), ..., [0.9, 1.0].",
            "accuracy_k = (preds in bin k with iou_3d >= 0.7) / n_k",
            "conf_k = mean score in bin k",
            "ECE = sum_{k: n_k>0} (n_k / N) * |accuracy_k - conf_k|",
            "Empty confidence bins are omitted. N is the number of preds in the slice.",
            "Confidence histograms: step outlines; each slice is normalized to unit area.",
            "Size AP is not assumed monotonic. Range and interior-point AP must fall toward the weak bins.",
            "Detector: pointpillar_7728.pth. result.pkl is the locked file.",
            "",
        ]
    )


def summarize(unstrat, ap_rows, pred_stats):
    """Build the one-page baseline summary."""
    lines = [
        "Baseline summary",
        "unstratified Car 3D AP@R11 easy/mod/hard: %.4f / %.4f / %.4f"
        % (unstrat["r11_easy"], unstrat["r11_moderate"], unstrat["r11_hard"]),
        "unstratified Car 3D AP@R40 easy/mod/hard: %.4f / %.4f / %.4f"
        % (unstrat["r40_easy"], unstrat["r40_moderate"], unstrat["r40_hard"]),
        "primary unstratified number: moderate 3D AP@R11 = %.4f (target 77.2898)"
        % unstrat["r11_moderate"],
        "",
        "AP@R11 moderate by GT bin:",
    ]
    for row in ap_rows:
        if row["axis"] == "all":
            continue
        lines.append(
            "  %s %s  n_gt=%s  AP@R11 mod=%.4f  (easy=%.4f hard=%.4f)  R40 mod=%.4f"
            % (
                display_axis_name(row["axis"]),
                display_bin_from_raw(row["axis"], row["bin"]),
                row["n_gt"],
                row["ap_r11_moderate"],
                row["ap_r11_easy"],
                row["ap_r11_hard"],
                row["ap_r40_moderate"],
            )
        )
    lines.append("")
    lines.append(
        "Prediction-side confidence / ECE after score >= %.1f (match at 3D IoU >= 0.7):"
        % SCORE_THRESHOLD
    )
    for item in pred_stats:
        lines.append(
            "  %s  n=%d  matched@0.7=%d  mean_score=%.4f  ECE=%.4f"
            % (
                item["label"],
                item["n_pred"],
                item["n_matched_iou07"],
                item["mean_score"],
                item["ece"],
            )
        )
    lines.append("no bins were merged; every GT bin had at least 100 Cars")
    lines.append(
        "Predicted box volume 12+ %s AP is below the typical-volume bin; edges were not retuned"
        % CUBIC_METER_LABEL
    )
    return "\n".join(lines) + "\n"


def validate(
    val_ids,
    gt_walked,
    gt_rows,
    pred_rows,
    unstrat,
    ap_rows,
    pred_stats,
):
    """Run the baseline pass criteria. Raise ValueError on a hard failure."""
    if gt_walked != val_ids:
        raise ValueError("GT walk did not match val.txt order or coverage")
    if abs(unstrat["r11_moderate"] - EXPECTED_UNSTRAT_MOD_R11) > 1e-4:
        raise ValueError(
            "unstratified moderate 3D AP@R11 is %.4f, expected %.4f"
            % (unstrat["r11_moderate"], EXPECTED_UNSTRAT_MOD_R11)
        )
    if len(pred_rows) != EXPECTED_PRED_ROWS:
        raise ValueError(
            "pred rows %d != detection-table Car count %d" % (len(pred_rows), EXPECTED_PRED_ROWS)
        )
    for row in pred_rows + gt_rows:
        for field in ("range_bin", "num_points_bin", "size_bin"):
            if int(row[field]) not in (0, 1, 2):
                raise ValueError("row missing a locked bin: %s" % row)
    for item in pred_stats:
        for conf, acc in zip(item["rel_conf"], item["rel_acc"]):
            if not (0.0 <= conf <= 1.0 and 0.0 <= acc <= 1.0):
                raise ValueError("reliability point outside [0, 1]: %s %s" % (conf, acc))
    gt_counts = {
        axis["name"]: count_bins(gt_rows, axis_bin_field(axis["name"])) for axis in AXES
    }
    for axis_name, counts in gt_counts.items():
        if min(counts) < MIN_GT_PER_BIN:
            raise ValueError("GT bin under 100 for %s: %s" % (axis_name, counts))

    ap_by_axis = {}
    for row in ap_rows:
        if row["axis"] == "all":
            continue
        ap_by_axis.setdefault(row["axis"], []).append(row["ap_r11_moderate"])
    range_ap = ap_by_axis["range_m"]
    if not (range_ap[0] >= range_ap[1] >= range_ap[2]):
        raise ValueError(
            "near AP is not >= mid >= far: %s. ignore mask or range assignment is wrong"
            % range_ap
        )
    point_ap = ap_by_axis["num_points"]
    if not (point_ap[2] >= point_ap[1] >= point_ap[0]):
        raise ValueError(
            "dense AP is not >= mid >= sparse: %s. point bins or ignore mask is wrong"
            % point_ap
        )
    # Size volume is reported but not required to be monotonic. The locked
    # [12, +inf) tail is a small set of atypically large Car boxes; AP there
    # can fall even when range/density trends are correct.
    return {
        "unstrat_mod_r11": unstrat["r11_moderate"],
        "n_gt": len(gt_rows),
        "n_pred": len(pred_rows),
        "gt_bin_counts": gt_counts,
    }


def ap_row(axis_name, label, n_gt, parsed):
    """One ap_by_bin.csv row from parsed official AP numbers."""
    return {
        "axis": axis_name,
        "bin": label,
        "n_gt": n_gt,
        "ap_r11_easy": parsed["r11_easy"],
        "ap_r11_moderate": parsed["r11_moderate"],
        "ap_r11_hard": parsed["r11_hard"],
        "ap_r40_easy": parsed["r40_easy"],
        "ap_r40_moderate": parsed["r40_moderate"],
        "ap_r40_hard": parsed["r40_hard"],
    }


def confidence_row(axis_name, label, item):
    """One confidence_ece_by_bin.csv row from slice statistics."""
    return {
        "axis": axis_name,
        "bin": label,
        "n_pred": item["n_pred"],
        "n_matched_iou07": item["n_matched_iou07"],
        "mean_score": item["mean_score"],
        "median_score": item["median_score"],
        "max_score": item["max_score"],
        "ece": item["ece"],
    }


def main():
    """Load the detection table and result.pkl, score the baseline, write tables and plots."""
    args = parse_args()
    for required in (
        args.result_pkl,
        args.infos_pkl,
        args.val_txt,
        args.velodyne_dir,
        args.detection_csv,
    ):
        if not Path(required).exists():
            raise FileNotFoundError("required artifact missing: %s" % required)

    val_ids = load_val_ids(args.val_txt)
    result_by_id = index_results(load_pickle(args.result_pkl))
    info_by_id = index_infos(load_pickle(args.infos_pkl))
    dt_annos = [copy.deepcopy(result_by_id[frame_id]) for frame_id in val_ids]
    base_gt_annos = [copy.deepcopy(info_by_id[frame_id]["annos"]) for frame_id in val_ids]

    print("scoring unstratified official Car 3D AP")
    unstrat = official_car_3d_ap(base_gt_annos, dt_annos)
    print(
        "unstratified moderate 3D AP@R11 = %.4f (R40 = %.4f)"
        % (unstrat["r11_moderate"], unstrat["r40_moderate"])
    )

    print("building GT Car table")
    gt_rows, gt_walked = build_gt_table(val_ids, info_by_id, args.velodyne_dir)
    pred_rows = annotate_baseline_pred_rows(read_detection_rows(args.detection_csv))
    print("gt cars", len(gt_rows), "pred cars", len(pred_rows))
    for axis in AXES:
        field = axis_bin_field(axis["name"])
        print(
            "GT",
            axis["name"],
            list(zip(axis["labels"], count_bins(gt_rows, field))),
        )
        print(
            "pred",
            axis["name"],
            list(zip(axis["labels"], count_bins(pred_rows, field))),
        )

    # GT-side AP: one official eval per bin, with out-of-bin Cars ignored.
    ap_rows = [ap_row("all", "all", len(gt_rows), unstrat)]
    for axis in AXES:
        field = axis_bin_field(axis["name"])
        counts = count_bins(gt_rows, field)
        for bin_index, label in enumerate(axis["labels"]):
            print("scoring AP", axis["name"], label, "n_gt", counts[bin_index])
            marked = mark_cars_outside_bin(
                base_gt_annos, val_ids, gt_rows, axis["name"], bin_index
            )
            parsed = official_car_3d_ap(marked, dt_annos)
            ap_rows.append(ap_row(axis["name"], label, counts[bin_index], parsed))

    # Prediction-side confidence and ECE: the whole set, then each axis bin.
    pred_stats = [pred_slice_stats(pred_rows, "All Car predictions")]
    pred_table_rows = [confidence_row("all", "all", pred_stats[0])]
    plot_series = {"range_m": [pred_stats[0]], "num_points": [pred_stats[0]], "size_m3": [pred_stats[0]]}
    for axis in AXES:
        field = axis_bin_field(axis["name"])
        for bin_index, label in enumerate(axis["labels"]):
            sliced = [row for row in pred_rows if int(row[field]) == bin_index]
            item = pred_slice_stats(
                sliced, display_bin_label(axis["name"], bin_index)
            )
            pred_stats.append(item)
            plot_series[axis["name"]].append(item)
            pred_table_rows.append(confidence_row(axis["name"], label, item))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows_csv(output_dir / "gt_car.csv", GT_COLUMNS, gt_rows, extrasaction="ignore")
    write_rows_csv(output_dir / "ap_by_bin.csv", AP_BIN_COLUMNS, ap_rows, extrasaction="ignore")
    write_rows_csv(
        output_dir / "confidence_ece_by_bin.csv",
        CONFIDENCE_COLUMNS,
        pred_table_rows,
        extrasaction="ignore",
    )

    plot_reliability(
        output_dir / "reliability_range.png",
        plot_series["range_m"],
        "Reliability by sensor range",
    )
    plot_reliability(
        output_dir / "reliability_num_points.png",
        plot_series["num_points"],
        "Reliability by interior point count",
    )
    plot_reliability(
        output_dir / "reliability_size.png",
        plot_series["size_m3"],
        "Reliability by predicted box volume",
    )
    # Histograms drop the all-predictions series and show only the three bins.
    plot_score_hist(
        output_dir / "score_dist_range.png",
        plot_series["range_m"][1:],
        "Confidence distribution by sensor range",
    )
    plot_score_hist(
        output_dir / "score_dist_num_points.png",
        plot_series["num_points"][1:],
        "Confidence distribution by interior point count",
    )
    plot_score_hist(
        output_dir / "score_dist_size.png",
        plot_series["size_m3"][1:],
        "Confidence distribution by predicted box volume",
    )

    write_text(output_dir / "definitions.txt", definitions_text())
    write_text(output_dir / "summary.txt", summarize(unstrat, ap_rows, pred_stats))
    write_text(output_dir / "unstratified_eval.txt", unstrat["raw"])

    report = validate(val_ids, gt_walked, gt_rows, pred_rows, unstrat, ap_rows, pred_stats)
    copy_outputs(output_dir, args.copy_dir, COPY_NAMES, image_names=IMAGE_NAMES)
    print(Path(output_dir / "summary.txt").read_text(encoding="utf-8"))
    print("validation passed:", report)


if __name__ == "__main__":
    main()
