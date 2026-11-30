"""Per-detection metadata rows from a saved result.pkl (GPU box only).

Imports torch and pcdet through edits and association. One row per saved
prediction of one class, with range, interior point count, box geometry,
and the best same-class ground-truth 3D IoU. The Car tables (PointPillars
and PV-RCNN) and the Pedestrian / Cyclist tables share this walk.
"""

import numpy as np

from point_reliance.association import match_preds_to_gt
from point_reliance.bins import assign_bins, size_m3
from point_reliance.config import CLASS_NAME
from point_reliance.edits import count_points_in_boxes
from point_reliance.kitti_io import (
    camera_boxes_from_anno,
    horizontal_range_m,
    load_velodyne,
    non_dontcare_gt,
)


def process_frame(frame_id, pred_dict, info, velodyne_dir, iou_thresh, class_name=CLASS_NAME):
    """Rows for one val frame. pred_idx indexes the frame's full detector output."""
    names = np.asarray(pred_dict["name"])
    if names.size == 0:
        return []
    pred_idx = np.nonzero(names == class_name)[0]
    if pred_idx.size == 0:
        return []

    boxes_lidar = np.asarray(pred_dict["boxes_lidar"], dtype=np.float64)[pred_idx]
    scores = np.asarray(pred_dict["score"], dtype=np.float64)[pred_idx]
    pred_cam = camera_boxes_from_anno(
        np.asarray(pred_dict["location"])[pred_idx],
        np.asarray(pred_dict["dimensions"])[pred_idx],
        np.asarray(pred_dict["rotation_y"])[pred_idx],
    )
    gt = non_dontcare_gt(info["annos"], class_name)
    points = load_velodyne(velodyne_dir, frame_id)
    point_counts = count_points_in_boxes(points[:, 0:3], boxes_lidar)
    ranges = horizontal_range_m(boxes_lidar)
    matched, gt_idx, iou_3d = match_preds_to_gt(
        pred_cam, gt["cam_boxes"], gt["gt_idx"], iou_thresh
    )

    rows = []
    for local_i, full_idx in enumerate(pred_idx):
        box = boxes_lidar[local_i]
        rows.append(
            {
                "frame_id": frame_id,
                "pred_idx": int(full_idx),
                "score": float(scores[local_i]),
                "box_x": float(box[0]),
                "box_y": float(box[1]),
                "box_z": float(box[2]),
                "box_l": float(box[3]),
                "box_w": float(box[4]),
                "box_h": float(box[5]),
                "box_yaw": float(box[6]),
                "range_m": float(ranges[local_i]),
                "num_points_in_box": int(point_counts[local_i]),
                "gt_matched": bool(matched[local_i]),
                "gt_idx": int(gt_idx[local_i]) if matched[local_i] else "",
                "iou_3d": float(iou_3d[local_i]),
            }
        )
    return rows


def build_gt_table(val_ids, info_by_id, velodyne_dir):
    """Walk val and build one row per GT Car with the detection-table definitions."""
    rows = []
    walked = []
    for i, frame_id in enumerate(val_ids):
        walked.append(frame_id)
        annos = info_by_id[frame_id]["annos"]
        boxes = np.asarray(annos["gt_boxes_lidar"], dtype=np.float64)
        names = np.asarray(annos["name"])[: boxes.shape[0]]
        car_idx = np.nonzero(names == CLASS_NAME)[0]
        if car_idx.size == 0:
            if (i + 1) % 400 == 0 or (i + 1) == len(val_ids):
                print("gt walk %d/%d rows=%d" % (i + 1, len(val_ids), len(rows)))
            continue
        points = load_velodyne(velodyne_dir, frame_id)
        car_boxes = boxes[car_idx]
        point_counts = count_points_in_boxes(points[:, 0:3], car_boxes)
        ranges = horizontal_range_m(car_boxes)
        for local_i, gt_idx in enumerate(car_idx):
            box = car_boxes[local_i]
            volume = size_m3(box[3], box[4], box[5])
            range_bin, point_bin, size_bin = assign_bins(
                ranges[local_i], point_counts[local_i], volume
            )
            rows.append(
                {
                    "frame_id": frame_id,
                    "gt_idx": int(gt_idx),
                    "range_m": float(ranges[local_i]),
                    "num_points": int(point_counts[local_i]),
                    "size_m3": volume,
                    "box_l": float(box[3]),
                    "box_w": float(box[4]),
                    "box_h": float(box[5]),
                    "range_bin": int(range_bin),
                    "num_points_bin": int(point_bin),
                    "size_bin": int(size_bin),
                }
            )
        if (i + 1) % 400 == 0 or (i + 1) == len(val_ids):
            print("gt walk %d/%d rows=%d" % (i + 1, len(val_ids), len(rows)))
    return rows, walked
