"""Build the per-detection metadata table for KITTI val Cars (detection_table stage).

Reads the locked PointPillars result.pkl, walks every id in
ImageSets/val.txt, and writes one row per Car prediction with range,
interior point count, box geometry, and 3D-IoU match metadata.

This script does not train, does not change detector weights, and does
not regenerate predictions unless result.pkl is missing (it should not be).
"""

import argparse
import statistics
from pathlib import Path

from point_reliance import runtime

# tools/ and OpenPCDet/ must be on sys.path before pcdet is imported. This
# stage never changed directory, so relative paths resolve from the caller.
runtime.use_tools_path()

from point_reliance.audits import validate_detection_table  # noqa: E402
from point_reliance.config import (  # noqa: E402
    CLASS_NAME,
    DETECTOR_SCORE_THRESHOLD,
    HIGH_SCORE,
    MATCH_IOU_THRESH,
    MATCH_RULE,
    NEAR_RANGE_M,
    RANGE_DEFINITION,
)
from point_reliance.detections import process_frame  # noqa: E402
from point_reliance.kitti_io import (  # noqa: E402
    count_class_predictions,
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
    results_dir,
    stage_output_dir,
)
from point_reliance.results_io import copy_outputs, write_detection_csv, write_text  # noqa: E402

DEFAULT_OUTPUT = stage_output_dir("detection_table")
DEFAULT_COPY = results_dir("detection_table")
COPY_NAMES = (
    "per_detection_car_summary.txt",
    "per_detection_car_definitions.txt",
    "per_detection_car_sample.csv",
)


def parse_args():
    """Parse CLI paths and the optional frame-limit used for local backtests."""
    parser = argparse.ArgumentParser(
        description="KITTI val per-detection metadata table"
    )
    parser.add_argument("--result-pkl", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--infos-pkl", type=Path, default=DEFAULT_INFOS)
    parser.add_argument("--val-txt", type=Path, default=DEFAULT_VAL_TXT)
    parser.add_argument("--velodyne-dir", type=Path, default=DEFAULT_VELODYNE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--copy-dir", type=Path, default=DEFAULT_COPY)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="If > 0, walk only the first N val frames (backtest).",
    )
    parser.add_argument(
        "--iou-thresh",
        type=float,
        default=MATCH_IOU_THRESH,
        help="Minimum 3D IoU to set gt_matched true.",
    )
    return parser.parse_args()


def summarize(rows, walked_ids, iou_thresh):
    """Build the printed summary (counts plus range/point quartiles)."""
    n_rows = len(rows)
    n_matched = sum(1 for row in rows if row["gt_matched"])
    n_unmatched = n_rows - n_matched
    ranges = [row["range_m"] for row in rows]
    points = [row["num_points_in_box"] for row in rows]

    def min_med_max(values):
        """min / median / max text of a list, or 'empty'."""
        if not values:
            return "empty"
        return "min=%.4f median=%.4f max=%.4f" % (
            min(values),
            statistics.median(values),
            max(values),
        )

    lines = [
        "Detection table summary",
        "class: %s" % CLASS_NAME,
        "frames walked: %d" % len(walked_ids),
        "car predictions: %d" % n_rows,
        "matched (3D IoU >= %.2f): %d" % (iou_thresh, n_matched),
        "unmatched: %d" % n_unmatched,
        "sensor range in meters (%s): %s"
        % (RANGE_DEFINITION, min_med_max(ranges)),
        "interior points in predicted box: %s"
        % min_med_max([float(v) for v in points]),
        "match_rule: %s" % MATCH_RULE,
        "iou function: OpenPCDet d3_box_overlap (KITTI camera boxes, CPU rotate_iou)",
        "result.pkl: locked PointPillars val, Car moderate 3D AP@R11 = 77.2898",
        "prediction rows: PointPillars outputs after score >= %.1f"
        % DETECTOR_SCORE_THRESHOLD,
        "do not bin these values in this stage",
    ]
    return "\n".join(lines) + "\n"


def definitions_text(iou_thresh):
    """One-page lock file stored next to the table."""
    return "\n".join(
        [
            "Detection table definitions",
            "range_m: horizontal Euclidean distance of the predicted box center",
            "  from the lidar origin, sqrt(box_x^2 + box_y^2), lidar frame.",
            "  Not 3D Euclidean. Not camera Z.",
            "num_points_in_box: count of velodyne points inside the predicted box",
            "  using pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils.points_in_boxes_cpu.",
            "  Full cloud, no FOV filter.",
            "gt_matched / iou_3d: independent best 3D IoU to a GT Car.",
            "  Function: d3_box_overlap on KITTI camera boxes [x,y,z,l,h,w,ry].",
            "  Threshold: %.2f. Unmatched rows have iou_3d=0 and empty gt_idx." % iou_thresh,
            "  DontCare is ignored. Van / Pedestrian / Cyclist GT are not match targets.",
            "pred_idx: index into that frame's full detector output (all classes).",
            "gt_idx: index into that frame's non-DontCare GT list (gt_boxes_lidar rows).",
            "boxes: OpenPCDet boxes_lidar order [x,y,z,l,w,h,yaw].",
            "split: KITTI val only, 3769 frames from ImageSets/val.txt.",
            "detector: public PointPillars checkpoint pointpillar_7728.pth.",
            "prediction rows: post-processed detector outputs after score >= %.1f."
            % DETECTOR_SCORE_THRESHOLD,
            "",
        ]
    )


def main():
    """Load artifacts, walk val, write the table, then validate the written files."""
    args = parse_args()
    for required in (args.result_pkl, args.infos_pkl, args.val_txt, args.velodyne_dir):
        if not Path(required).exists():
            raise FileNotFoundError("required locked artifact missing: %s" % required)

    val_ids = load_val_ids(args.val_txt)
    if args.limit > 0:
        val_ids = val_ids[: args.limit]

    result_by_id = index_results(load_pickle(args.result_pkl))
    info_by_id = index_infos(load_pickle(args.infos_pkl))

    missing_results = [frame_id for frame_id in val_ids if frame_id not in result_by_id]
    missing_infos = [frame_id for frame_id in val_ids if frame_id not in info_by_id]
    if missing_results:
        raise FileNotFoundError("result.pkl missing val frames: %s" % missing_results[:5])
    if missing_infos:
        raise FileNotFoundError("kitti_infos_val.pkl missing val frames: %s" % missing_infos[:5])

    expected_car_preds = count_class_predictions(result_by_id, val_ids)
    print("walking %d val frames, expected Car rows=%d" % (len(val_ids), expected_car_preds))

    # Walk val in split order; every frame is recorded even when it has no Car.
    rows = []
    walked_ids = []
    for i, frame_id in enumerate(val_ids):
        walked_ids.append(frame_id)
        frame_rows = process_frame(
            frame_id,
            result_by_id[frame_id],
            info_by_id[frame_id],
            args.velodyne_dir,
            args.iou_thresh,
        )
        rows.extend(frame_rows)
        if (i + 1) % 200 == 0 or (i + 1) == len(val_ids):
            print("processed %d/%d frames, rows=%d" % (i + 1, len(val_ids), len(rows)))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "per_detection_car.csv"
    summary_path = output_dir / "per_detection_car_summary.txt"
    definitions_path = output_dir / "per_detection_car_definitions.txt"
    walked_path = output_dir / "walked_frames.txt"
    sample_path = output_dir / "per_detection_car_sample.csv"

    write_detection_csv(table_path, rows)
    write_detection_csv(sample_path, rows[:50])
    write_text(summary_path, summarize(rows, walked_ids, args.iou_thresh))
    write_text(definitions_path, definitions_text(args.iou_thresh))
    write_text(walked_path, "\n".join(walked_ids) + "\n")

    # Validate what was written, not what is in memory.
    reloaded = read_detection_rows(table_path)
    report = validate_detection_table(
        reloaded, walked_ids, val_ids, expected_car_preds, NEAR_RANGE_M, HIGH_SCORE
    )
    copy_outputs(output_dir, args.copy_dir, COPY_NAMES)
    print(summary_path.read_text(encoding="utf-8"))
    print("validation passed:", report)
    print("wrote", table_path)


if __name__ == "__main__":
    main()
