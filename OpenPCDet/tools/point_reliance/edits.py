"""In-memory point deletes and their accounting checks (GPU box only).

Imports torch and pcdet at the top (points_in_boxes_cpu). The entry script
must set up sys.path through point_reliance.runtime first.

Every edit returns a new cloud; the input array is never modified, and
nothing here writes a Velodyne file.
"""

import numpy as np
import torch
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils

from point_reliance.config import CLASS_NAME
from point_reliance.errors import RetentionStop
from point_reliance.kitti_io import box_from_row
from point_reliance.seeds import (
    apply_delete,
    choose_delete_indices,
    condition_draw_seed,
    harness_draw_seed,
    num_to_remove,
)

# ---------------------------------------------------------------------------
# Point-in-box counting
# ---------------------------------------------------------------------------


def count_points_in_boxes(points_xyz, boxes_lidar):
    """Count velodyne points inside each (N, 7) lidar box via OpenPCDet CPU helper."""
    if boxes_lidar.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    point_indices = roiaware_pool3d_utils.points_in_boxes_cpu(
        torch.from_numpy(np.ascontiguousarray(points_xyz, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(boxes_lidar, dtype=np.float32)),
    )
    if hasattr(point_indices, "numpy"):
        point_indices = point_indices.numpy()
    counts = (np.asarray(point_indices) > 0).sum(axis=1)
    return counts.astype(np.int64)


def interior_index(points_xyz, box_lidar):
    """Indices of full-cloud points inside one lidar box.

    Same helper as the detection table: points_in_boxes_cpu, no FOV filter.
    """
    box = np.asarray(box_lidar, dtype=np.float32).reshape(1, 7)
    point_indices = roiaware_pool3d_utils.points_in_boxes_cpu(
        torch.from_numpy(np.ascontiguousarray(points_xyz, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(box, dtype=np.float32)),
    )
    if hasattr(point_indices, "numpy"):
        point_indices = point_indices.numpy()
    mask = np.asarray(point_indices)[0] > 0
    return np.flatnonzero(mask).astype(np.int64)


def outside_indices(num_points, inside):
    """Indices of points that are not in the target interior."""
    all_idx = np.arange(int(num_points), dtype=np.int64)
    return np.setdiff1d(all_idx, np.asarray(inside, dtype=np.int64), assume_unique=True)


def region_hits_obstacle(points_xyz, region_idx, obstacles):
    """True when any point of the region also lies in an obstacle box."""
    if region_idx.size == 0 or obstacles.shape[0] == 0:
        return False
    counts = count_points_in_boxes(points_xyz[region_idx], obstacles)
    return bool(int(np.sum(counts)) > 0)


def cloud_keeps_outside(original, modified, delete_idx, interior_idx):
    """True when the edit only drops interior rows and leaves every other row.

    Comparison is exact array equality on the kept rows, in original order.
    """
    inside = np.zeros(original.shape[0], dtype=bool)
    if interior_idx.size:
        inside[interior_idx] = True
    if delete_idx.size and not bool(np.all(inside[delete_idx])):
        return False
    keep = np.ones(original.shape[0], dtype=bool)
    if delete_idx.size:
        keep[delete_idx] = False
    return bool(np.array_equal(modified, original[keep]))


# ---------------------------------------------------------------------------
# Harness and pilot delete (token without a condition)
# ---------------------------------------------------------------------------


def other_car_boxes(pred_dict, target_pred_idx):
    """Lidar boxes of Car predictions in the frame other than the target."""
    names = np.asarray(pred_dict["name"])
    boxes = np.asarray(pred_dict["boxes_lidar"], dtype=np.float32)
    if names.size == 0:
        return np.zeros((0, 7), dtype=np.float32)
    keep = []
    for pred_idx, name in enumerate(names):
        if name == CLASS_NAME and int(pred_idx) != int(target_pred_idx):
            keep.append(pred_idx)
    if not keep:
        return np.zeros((0, 7), dtype=np.float32)
    return boxes[np.asarray(keep, dtype=np.int64)]


def other_car_edit_ok(original_xyz, modified_xyz, delete_idx, other_boxes):
    """True when other-car count changes equal shared deleted points only.

    A point that sits in the target and in another box is part of the target
    delete, so that other box's count may drop by exactly those shared points.
    Any other drop means a point outside the target was removed.
    """
    if other_boxes.shape[0] == 0:
        return True
    before = count_points_in_boxes(original_xyz, other_boxes)
    after = count_points_in_boxes(modified_xyz, other_boxes)
    if delete_idx.size == 0:
        shared = np.zeros((other_boxes.shape[0],), dtype=np.int64)
    else:
        shared = count_points_in_boxes(original_xyz[delete_idx], other_boxes)
    return bool(np.array_equal(before - after, shared))


def prepare_removal(points, box, fraction, frame_id, pred_idx):
    """Delete one fraction of interior points with the harness token.

    Returns the edited cloud and its facts. The returned cloud is a new
    array; `points` is not modified.
    """
    inside = interior_index(points[:, 0:3], box)
    n_before = int(inside.size)
    n_removed = num_to_remove(n_before, fraction)
    delete_idx = choose_delete_indices(inside, n_removed, harness_draw_seed(frame_id, pred_idx, fraction))
    modified = apply_delete(points, delete_idx)
    n_after = int(count_points_in_boxes(modified[:, 0:3], box.reshape(1, 7))[0])
    deleted_are_interior = bool(delete_idx.size == 0 or np.all(np.isin(delete_idx, inside)))
    outside_ok = cloud_keeps_outside(points, modified, delete_idx, inside)
    return {
        "modified": modified,
        "delete_idx": delete_idx,
        "interior_idx": inside,
        "num_points_before": n_before,
        "num_removed": n_removed,
        "num_points_after": n_after,
        "outside_unchanged": outside_ok,
        "deleted_are_interior": deleted_are_interior,
    }


# ---------------------------------------------------------------------------
# Condition edits: interior, placebo, context
# ---------------------------------------------------------------------------


def target_interior(points, target, error=RetentionStop, source_label="detection-table"):
    """Interior indices. Stop when the live count disagrees with the metadata row.

    source_label names the metadata in the stop message: 'detection-table' for the
    Car table and the PV-RCNN table, 'metadata' for the per-class tables.
    """
    inside = interior_index(points[:, 0:3], box_from_row(target))
    csv_points = int(target["num_points_in_box"])
    if int(inside.size) != csv_points:
        raise error(
            "%s pred %d interior %d != %s %d"
            % (target["frame_id"], int(target["pred_idx"]), int(inside.size), source_label, csv_points)
        )
    return inside


def region_size(points, target, condition, inside):
    """How many points this condition is allowed to delete from."""
    if condition == "interior":
        return int(inside.size)
    if condition == "context":
        return int(points.shape[0] - inside.size)
    if target["placebo_status"] != "applied":
        raise RetentionStop(
            "%s pred %d placebo region requested without a placement"
            % (target["frame_id"], int(target["pred_idx"]))
        )
    return int(target["placebo_points"])


def edit_prefix(target, condition, fraction, label=""):
    """Message prefix of one cell. label (a class name) goes first when set."""
    prefix = "%s pred %d %s f=%.2f" % (
        target["frame_id"],
        int(target["pred_idx"]),
        condition,
        float(fraction),
    )
    if label:
        return "%s %s" % (label, prefix)
    return prefix


def edit_condition(
    points,
    target,
    condition,
    fraction,
    inside,
    obstacles,
    draw_seed=condition_draw_seed,
    error=RetentionStop,
    label="",
):
    """Delete one fraction for one condition. The input cloud is not modified.

    draw_seed(condition, frame_id, pred_idx, fraction) gives the 32-bit seed;
    the Car runs use the condition token and the per-class run binds the
    class name into its own token. error and label only change how a
    region-selection stop is reported. Returns the edited cloud, the region
    size, and the removed count.
    """
    prefix = edit_prefix(target, condition, fraction, label)
    xyz = points[:, 0:3]
    if condition == "interior":
        region_idx = inside
    elif condition == "context":
        region_idx = outside_indices(points.shape[0], inside)
    elif condition == "placebo":
        if target["placebo_status"] != "applied":
            raise error("%s placebo edit requested without a placement" % prefix)
        region_idx = interior_index(xyz, target["placebo_box"])
        if int(region_idx.size) != int(target["placebo_points"]):
            raise error(
                "%s placebo points %d != placement %d"
                % (prefix, int(region_idx.size), int(target["placebo_points"]))
            )
        if region_hits_obstacle(xyz, region_idx, obstacles):
            raise error("%s placebo region intersects an object" % prefix)
    else:
        raise error("%s unknown condition" % prefix)

    region_points = int(region_idx.size)
    n_removed = num_to_remove(region_points, fraction)
    delete_idx = choose_delete_indices(
        region_idx,
        n_removed,
        draw_seed(condition, target["frame_id"], target["pred_idx"], fraction),
    )
    modified = apply_delete(points, delete_idx)
    check_edit(points, target, condition, fraction, inside, region_idx, delete_idx, modified, obstacles)
    return modified, region_points, n_removed


def check_edit(points, target, condition, fraction, inside, region_idx, delete_idx, modified, obstacles):
    """Stop when a delete does not match the condition's accounting."""
    prefix = edit_prefix(target, condition, fraction)
    if delete_idx.size and not bool(np.all(np.isin(delete_idx, region_idx))):
        raise RetentionStop("%s deleted a point outside its region" % prefix)
    if not cloud_keeps_outside(points, modified, delete_idx, region_idx):
        raise RetentionStop("%s kept rows do not match the delete" % prefix)
    if float(fraction) == 0.0:
        if delete_idx.size != 0 or not np.array_equal(modified, points):
            raise RetentionStop("%s f=0 cloud was modified" % prefix)
    if condition == "interior" and float(fraction) == 1.0:
        if int(inside.size) <= 0:
            raise RetentionStop("%s f=1 target is empty" % prefix)
        after = int(count_points_in_boxes(modified[:, 0:3], box_from_row(target).reshape(1, 7))[0])
        if after != 0:
            raise RetentionStop("%s f=1 left interior points" % prefix)
        if not cloud_keeps_outside(points, modified, delete_idx, inside):
            raise RetentionStop("%s f=1 changed points outside the box" % prefix)
    if condition == "context" and float(fraction) == 1.0:
        if not np.array_equal(modified, points[inside]):
            raise RetentionStop("%s f=1 did not leave exactly the interior points" % prefix)
    if condition == "placebo":
        if region_hits_obstacle(points[:, 0:3], delete_idx, obstacles):
            raise RetentionStop("%s deleted a point that lies in an object box" % prefix)
        if float(fraction) == 1.0 and int(region_idx.size) > 0:
            after = int(count_points_in_boxes(modified[:, 0:3], target["placebo_box"].reshape(1, 7))[0])
            if after != 0:
                raise RetentionStop("%s f=1 left points in the placebo box" % prefix)
