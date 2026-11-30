"""Box matching by KITTI 3D IoU (pcdet d3_box_overlap; GPU box only).

Imports pcdet at the top. The entry script must set up sys.path through
point_reliance.runtime before importing this module.
"""

import numpy as np
from pcdet.datasets.kitti.kitti_object_eval_python.eval import d3_box_overlap
from pcdet.utils import box_utils

from point_reliance.config import ASSOC_IOU, CLASS_NAME
from point_reliance.kitti_io import camera_boxes_from_anno


def match_preds_to_gt(pred_cam_boxes, gt_cam_boxes, gt_idx_lookup, iou_thresh):
    """Match each prediction to at most one GT by independent best 3D IoU.

    Args:
        pred_cam_boxes: (N, 7) KITTI camera boxes for the predictions.
        gt_cam_boxes: (K, 7) KITTI camera boxes for the GT of the same class.
        gt_idx_lookup: (K,) indices into the frame non-DontCare GT list.
        iou_thresh: minimum IoU to mark a row matched.

    Returns:
        matched: (N,) bool
        gt_idx: (N,) int64, -1 if unmatched
        iou_3d: (N,) float64, 0.0 if unmatched
    """
    n_pred = int(pred_cam_boxes.shape[0])
    matched = np.zeros((n_pred,), dtype=bool)
    gt_idx = np.full((n_pred,), -1, dtype=np.int64)
    iou_3d = np.zeros((n_pred,), dtype=np.float64)
    if n_pred == 0 or gt_cam_boxes.shape[0] == 0:
        return matched, gt_idx, iou_3d

    overlaps = d3_box_overlap(
        np.ascontiguousarray(pred_cam_boxes, dtype=np.float64),
        np.ascontiguousarray(gt_cam_boxes, dtype=np.float64),
    )
    overlaps = np.asarray(overlaps, dtype=np.float64)
    best_local = np.argmax(overlaps, axis=1)
    best_iou = overlaps[np.arange(n_pred), best_local]
    is_match = best_iou >= iou_thresh
    matched[is_match] = True
    gt_idx[is_match] = gt_idx_lookup[best_local[is_match]]
    iou_3d[is_match] = best_iou[is_match]
    return matched, gt_idx, iou_3d


def original_camera_box(original_box_lidar, calib):
    """The saved lidar box as one (1, 7) float64 KITTI camera box."""
    original_cam = box_utils.boxes3d_lidar_to_kitti_camera(
        np.asarray(original_box_lidar, dtype=np.float32).reshape(1, 7),
        calib,
    )
    return np.asarray(original_cam, dtype=np.float64).reshape(1, 7)


def associate(pred_dict, original_box_lidar, calib, class_name=CLASS_NAME):
    """Best returned box of class_name against the original predicted box.

    A box of another class does not count. Returns (score_after or None,
    iou, survived). No box of that class yields (None, 0.0, False).
    survived is iou >= ASSOC_IOU.
    """
    names = np.asarray(pred_dict["name"])
    if names.size == 0:
        return None, 0.0, False
    mask = names == class_name
    if not np.any(mask):
        return None, 0.0, False
    new_cam = camera_boxes_from_anno(
        np.asarray(pred_dict["location"])[mask],
        np.asarray(pred_dict["dimensions"])[mask],
        np.asarray(pred_dict["rotation_y"])[mask],
    )
    overlaps = d3_box_overlap(
        np.ascontiguousarray(new_cam, dtype=np.float64),
        np.ascontiguousarray(original_camera_box(original_box_lidar, calib), dtype=np.float64),
    )
    overlaps = np.asarray(overlaps, dtype=np.float64).reshape(-1)
    best = int(np.argmax(overlaps))
    iou = float(overlaps[best])
    scores = np.asarray(pred_dict["score"], dtype=np.float64)[mask]
    return float(scores[best]), iou, bool(iou >= ASSOC_IOU)


def car_box_list(pred_dict, original_box_lidar, calib):
    """Every returned Car box as [score, iou3d to the original, BEV center distance m].

    Same overlap call and output order as associate, so the ablation rules
    can be re-applied to the saved list later without a forward.
    """
    names = np.asarray(pred_dict["name"])
    if names.size == 0:
        return []
    mask = names == CLASS_NAME
    if not np.any(mask):
        return []
    new_cam = camera_boxes_from_anno(
        np.asarray(pred_dict["location"])[mask],
        np.asarray(pred_dict["dimensions"])[mask],
        np.asarray(pred_dict["rotation_y"])[mask],
    )
    original = np.asarray(original_box_lidar, dtype=np.float32).reshape(1, 7)
    original_cam = np.asarray(box_utils.boxes3d_lidar_to_kitti_camera(original, calib), dtype=np.float64).reshape(1, 7)
    overlaps = d3_box_overlap(
        np.ascontiguousarray(new_cam, dtype=np.float64),
        np.ascontiguousarray(original_cam, dtype=np.float64),
    )
    overlaps = np.asarray(overlaps, dtype=np.float64).reshape(-1)
    scores = np.asarray(pred_dict["score"], dtype=np.float64)[mask]
    lidar = np.asarray(pred_dict["boxes_lidar"], dtype=np.float64)[mask]
    dists = np.hypot(lidar[:, 0] - float(original[0, 0]), lidar[:, 1] - float(original[0, 1]))
    return [[float(s), float(i), float(d)] for s, i, d in zip(scores, overlaps, dists)]


def car_boxes_full(pred_dict, original_box_lidar, calib):
    """Every returned Car box as [score, iou3d to the original, x, y, z, l, w, h, yaw].

    Same overlap call as associate. Score and IoU are rounded to 6 places
    and the box fields to 4, as stored in the gallery forwards CSV.
    """
    names = np.asarray(pred_dict["name"])
    if names.size == 0:
        return []
    mask = names == CLASS_NAME
    if not np.any(mask):
        return []
    new_cam = camera_boxes_from_anno(
        np.asarray(pred_dict["location"])[mask],
        np.asarray(pred_dict["dimensions"])[mask],
        np.asarray(pred_dict["rotation_y"])[mask],
    )
    original = np.asarray(original_box_lidar, dtype=np.float32).reshape(1, 7)
    original_cam = np.asarray(box_utils.boxes3d_lidar_to_kitti_camera(original, calib), dtype=np.float64).reshape(1, 7)
    overlaps = np.asarray(
        d3_box_overlap(
            np.ascontiguousarray(new_cam, dtype=np.float64),
            np.ascontiguousarray(original_cam, dtype=np.float64),
        ),
        dtype=np.float64,
    ).reshape(-1)
    scores = np.asarray(pred_dict["score"], dtype=np.float64)[mask]
    lidar = np.asarray(pred_dict["boxes_lidar"], dtype=np.float64)[mask]
    return [
        [round(float(s), 6), round(float(i), 6)] + [round(float(v), 4) for v in box[:7]]
        for s, i, box in zip(scores, overlaps, lidar)
    ]
