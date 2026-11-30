"""Same-volume empty-region placebo placement (GPU box only).

Imports pcdet at the top (boxes_bev_iou_cpu, points_in_boxes_cpu through
edits). The entry script must set up sys.path through
point_reliance.runtime first.

The placement walks the shifts of seeds.iter_placebo_shifts in their
locked order and takes the first shifted box that overlaps no obstacle
box and holds no point of one. Two obstacle sources exist and are kept
distinct: the Car runs use every Car row of the metadata table plus the
Car ground truth; the per-class run uses every predicted box of any class
plus every non-DontCare ground-truth box.
"""

import csv
import time
from pathlib import Path

import numpy as np
from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_bev_iou_cpu

from point_reliance.edits import interior_index, region_hits_obstacle
from point_reliance.errors import CrossDetectorStop, PerClassStop
from point_reliance.kitti_io import (
    box_from_row,
    cached_cloud_current_frame,
    index_infos,
    non_dontcare_gt,
)
from point_reliance.results_io import (
    IDENTITY_COLUMNS,
    PLACEBO_BOX_FIELDS,
    float32_identity_record,
)
from point_reliance.seeds import iter_placebo_shifts, num_to_remove


def boxes_overlap_3d(candidate, obstacles):
    """True when candidate has positive 3D overlap with any obstacle box."""
    if obstacles.shape[0] == 0:
        return False
    bev = boxes_bev_iou_cpu(
        np.ascontiguousarray(candidate.reshape(1, 7), dtype=np.float32),
        np.ascontiguousarray(obstacles, dtype=np.float32),
    )
    bev = np.asarray(bev, dtype=np.float64).reshape(-1)
    cand_z = float(candidate[2])
    cand_h = float(candidate[5])
    height = np.minimum(cand_z + cand_h / 2.0, obstacles[:, 2] + obstacles[:, 5] / 2.0)
    height = height - np.maximum(cand_z - cand_h / 2.0, obstacles[:, 2] - obstacles[:, 5] / 2.0)
    return bool(np.any((bev > 0.0) & (height > 0.0)))


def self_check_counts_and_shifts():
    """Fail fast if half-even rounding or the placebo shift order drifted."""
    if num_to_remove(1, 0.5) != 0 or num_to_remove(3, 0.5) != 2:
        raise RuntimeError("Python round half-even is not the locked num_removed rule")
    box = np.array([0.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0], dtype=np.float32)
    shifts = list(iter_placebo_shifts(box))
    if len(shifts) != 80:
        raise RuntimeError("placebo shift count is %d, expected 80" % len(shifts))
    if abs(float(shifts[0][1]) - 2.0) > 1.0e-5 or abs(float(shifts[0][0])) > 1.0e-5:
        raise RuntimeError("first placebo shift is not one width along lateral")
    if abs(float(shifts[2][0]) - 2.0) > 1.0e-5 or abs(float(shifts[2][1])) > 1.0e-5:
        raise RuntimeError("third placebo shift is not one width along longitudinal")
    obstacles = box.reshape(1, 7)
    if not boxes_overlap_3d(box, obstacles):
        raise RuntimeError("a box must overlap itself")


def find_placebo(points_xyz, box, obstacles):
    """Return (shifted box, point count) or (None, None) when none qualifies."""
    for shifted in iter_placebo_shifts(box):
        if boxes_overlap_3d(shifted, obstacles):
            continue
        region_idx = interior_index(points_xyz, shifted)
        if region_hits_obstacle(points_xyz, region_idx, obstacles):
            continue
        return shifted, int(region_idx.size)
    return None, None


def set_placement(target, shifted, region_points):
    """Store one search result on the target. Returns 1 when a box was placed."""
    if shifted is None:
        target["placebo_status"] = "unavailable"
        target["placebo_box"] = None
        target["placebo_points"] = None
        return 0
    target["placebo_status"] = "applied"
    target["placebo_box"] = shifted
    target["placebo_points"] = int(region_points)
    return 1


# ---------------------------------------------------------------------------
# Car obstacles: Car metadata rows plus Car ground truth
# ---------------------------------------------------------------------------


def frame_obstacle_boxes(frame_rows, gt_boxes):
    """Stack the frame's predicted Car boxes and its GT Car boxes."""
    boxes = [box_from_row(row) for row in frame_rows]
    if gt_boxes is not None and len(gt_boxes):
        gt_arr = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 7)
        for gt_box in gt_arr:
            boxes.append(gt_box)
    if not boxes:
        return np.zeros((0, 7), dtype=np.float32)
    return np.stack(boxes, axis=0).astype(np.float32)


def car_frame_obstacles(preds_by_frame, info_by_id, frame_id):
    """Car obstacle boxes of one frame from metadata rows and Car GT."""
    gt_boxes = non_dontcare_gt(info_by_id[frame_id]["annos"])["boxes_lidar"]
    return frame_obstacle_boxes(preds_by_frame[frame_id], gt_boxes)


def attach_placebos(targets, rows, infos, velodyne_dir):
    """Search one empty box per Car target. Mutates each target with the placement.

    rows is the full metadata table of the detector (every Car prediction,
    not only eligible ones); it supplies the obstacle boxes.
    """
    by_frame = {}
    for row in rows:
        by_frame.setdefault(row["frame_id"], []).append(row)
    info_by_id = index_infos(infos)
    clouds = {}
    placed = 0
    started = time.perf_counter()
    for index, target in enumerate(targets, start=1):
        frame_id = target["frame_id"]
        points = cached_cloud_current_frame(clouds, velodyne_dir, frame_id)
        obstacles = car_frame_obstacles(by_frame, info_by_id, frame_id)
        shifted, region_points = find_placebo(points[:, 0:3], box_from_row(target), obstacles)
        placed += set_placement(target, shifted, region_points)
        if index % 500 == 0:
            print(
                "placed %d / %d  applied %d  %.0f s"
                % (index, len(targets), placed, time.perf_counter() - started),
                flush=True,
            )
    return placed, len(targets) - placed


# ---------------------------------------------------------------------------
# Per-class obstacles: every predicted box plus every non-DontCare GT box
# ---------------------------------------------------------------------------


def as_boxes(array):
    """Return (N, 7) float32 boxes. An empty detector output is an empty array."""
    arr = np.asarray(array, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 7), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 7:
        raise PerClassStop("expected boxes of shape (N, 7), got %s" % (arr.shape,))
    return arr


def all_class_frame_obstacles(pred_dict, annos):
    """Every predicted box, plus every ground-truth box except DontCare."""
    pred = as_boxes(pred_dict["boxes_lidar"])
    gt = as_boxes(annos["gt_boxes_lidar"])
    names = np.asarray(annos["name"])
    if int(names.shape[0]) < int(gt.shape[0]):
        raise PerClassStop("ground-truth names are shorter than gt_boxes_lidar")
    gt = gt[names[: int(gt.shape[0])] != "DontCare"]
    parts = [item for item in (pred, gt) if item.shape[0]]
    if not parts:
        return np.zeros((0, 7), dtype=np.float32)
    return np.concatenate(parts, axis=0).astype(np.float32)


def build_all_class_obstacles(targets, result_by_id, info_by_id):
    """Obstacle boxes for every frame that contains a target."""
    obstacles = {}
    for target in targets:
        frame_id = target["frame_id"]
        if frame_id not in obstacles:
            obstacles[frame_id] = all_class_frame_obstacles(
                result_by_id[frame_id], info_by_id[frame_id]["annos"]
            )
    return obstacles


def attach_placebos_with_obstacles(targets, obstacles, velodyne_dir):
    """Search one empty box per target against a precomputed obstacle map."""
    clouds = {}
    placed = 0
    started = time.perf_counter()
    for index, target in enumerate(targets, start=1):
        frame_id = target["frame_id"]
        points = cached_cloud_current_frame(clouds, velodyne_dir, frame_id)
        shifted, region_points = find_placebo(
            points[:, 0:3], box_from_row(target), obstacles[frame_id]
        )
        placed += set_placement(target, shifted, region_points)
        if index % 500 == 0 or index == len(targets):
            print(
                "placed %d / %d  applied %d  %.0f s"
                % (index, len(targets), placed, time.perf_counter() - started),
                flush=True,
            )
    return placed, len(targets) - placed


# ---------------------------------------------------------------------------
# Restoring placements from a float32 sidecar (cross-detector run)
# ---------------------------------------------------------------------------


def load_sidecar_placebos(path, targets):
    """Restore deterministic placebo placements instead of searching again."""
    text = Path(path).read_text(encoding="utf-8")
    if "placebo geometry precision: float32 round-trip" not in text:
        raise CrossDetectorStop("existing sidecar predates lossless placebo coordinates")
    marker = "identity_table:\n"
    if marker not in text:
        raise CrossDetectorStop("existing sidecar has no identity table")
    reader = csv.DictReader(text.split(marker, 1)[1].splitlines())
    if reader.fieldnames != IDENTITY_COLUMNS:
        raise CrossDetectorStop("existing sidecar identity header has drifted")
    saved = list(reader)
    if len(saved) != len(targets):
        raise CrossDetectorStop(
            "existing sidecar has %d targets, current census has %d"
            % (len(saved), len(targets))
        )
    placed = 0
    unavailable = 0
    for target, raw in zip(targets, saved):
        identity = (target["frame_id"], int(target["pred_idx"]))
        saved_identity = (raw["frame_id"], int(raw["pred_idx"]))
        if identity != saved_identity:
            raise CrossDetectorStop(
                "existing sidecar order differs at %s versus %s"
                % (identity, saved_identity)
            )
        status = raw["placebo_status"]
        if status == "applied":
            if raw["placebo_points"] == "" or any(raw[field] == "" for field in PLACEBO_BOX_FIELDS):
                raise CrossDetectorStop("applied sidecar placebo has an empty field at %s" % (identity,))
            target["placebo_status"] = "applied"
            target["placebo_points"] = int(raw["placebo_points"])
            target["placebo_box"] = np.asarray(
                [float(raw[field]) for field in PLACEBO_BOX_FIELDS],
                dtype=np.float32,
            )
            placed += 1
        elif status == "unavailable":
            if raw["placebo_points"] != "" or any(raw[field] != "" for field in PLACEBO_BOX_FIELDS):
                raise CrossDetectorStop(
                    "unavailable sidecar placebo has stored geometry at %s"
                    % (identity,)
                )
            target["placebo_status"] = "unavailable"
            target["placebo_points"] = None
            target["placebo_box"] = None
            unavailable += 1
        else:
            raise CrossDetectorStop(
                "unknown sidecar placebo status %s at %s" % (status, identity)
            )
        if float32_identity_record(target) != tuple(raw[column] for column in IDENTITY_COLUMNS):
            raise CrossDetectorStop("existing sidecar fields drifted at %s" % (identity,))
    return placed, unavailable
