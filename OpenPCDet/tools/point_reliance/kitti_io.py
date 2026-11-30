"""KITTI inputs: split ids, pickles, Velodyne clouds, ground truth, CSV rows.

numpy only. Point-in-box counting needs torch and lives in edits.py.
"""

import csv
import pickle
from pathlib import Path

import numpy as np

from point_reliance.config import CLASS_NAME


def load_val_ids(val_txt_path):
    """Return KITTI sample ids from val.txt, skipping blank lines."""
    text = Path(val_txt_path).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def read_id_lines(path):
    """Non-blank stripped lines of a walked-frame file."""
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_pickle(path):
    """Load a pickle file and return the stored object."""
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def index_by_frame_id(items, frame_id_fn):
    """Build a dict keyed by zero-padded KITTI frame id strings."""
    indexed = {}
    for item in items:
        frame_id = str(frame_id_fn(item))
        if frame_id in indexed:
            raise ValueError("duplicate frame_id in source: %s" % frame_id)
        indexed[frame_id] = item
    return indexed


def index_results(results):
    """Map frame id to one saved detector prediction dict."""
    return index_by_frame_id(results, lambda item: item["frame_id"])


def index_infos(infos):
    """Map zero-padded frame id to one KITTI info dict."""
    return index_by_frame_id(infos, lambda item: item["point_cloud"]["lidar_idx"])


def load_velodyne(velodyne_dir, frame_id):
    """Load a KITTI velodyne bin as (M, 4) float32 xyz + intensity."""
    lidar_path = Path(velodyne_dir) / ("%s.bin" % frame_id)
    if not lidar_path.exists():
        raise FileNotFoundError("missing velodyne cloud: %s" % lidar_path)
    points = np.fromfile(str(lidar_path), dtype=np.float32).reshape(-1, 4)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("unexpected velodyne shape for %s: %s" % (frame_id, points.shape))
    return points


def frame_point_count(velodyne_dir, frame_id, error=ValueError):
    """Return the number of four-float points without loading the cloud."""
    path = Path(velodyne_dir) / ("%s.bin" % frame_id)
    size = path.stat().st_size
    bytes_per_point = 4 * np.dtype(np.float32).itemsize
    if size % bytes_per_point:
        raise error("Velodyne byte count is not divisible by 16: %s" % path)
    return size // bytes_per_point


# ---------------------------------------------------------------------------
# Cloud caches. Two variants with different memory behavior; do not merge.
# ---------------------------------------------------------------------------


def cached_cloud_all_frames(cache, velodyne_dir, frame_id):
    """Load each frame's velodyne bin once and keep every frame (pilot run).

    The cached array is not edited.
    """
    if frame_id not in cache:
        cache[frame_id] = load_velodyne(velodyne_dir, frame_id)
    return cache[frame_id]


def cached_cloud_current_frame(cache, velodyne_dir, frame_id):
    """Keep only the current frame. The cached array is an owned C-order copy."""
    if frame_id not in cache:
        cache.clear()
        loaded = load_velodyne(velodyne_dir, frame_id)
        cache[frame_id] = np.array(loaded, dtype=np.float32, copy=True, order="C")
    return cache[frame_id]


# ---------------------------------------------------------------------------
# Boxes and ground truth
# ---------------------------------------------------------------------------


def horizontal_range_m(boxes_lidar):
    """Return sqrt(x^2 + y^2) for each lidar box center."""
    return np.sqrt(np.square(boxes_lidar[:, 0]) + np.square(boxes_lidar[:, 1]))


def camera_boxes_from_anno(location, dimensions, rotation_y):
    """Stack KITTI camera boxes as (N, 7) [x, y, z, l, h, w, ry]."""
    location = np.asarray(location, dtype=np.float64)
    dimensions = np.asarray(dimensions, dtype=np.float64)
    rotation_y = np.asarray(rotation_y, dtype=np.float64)
    if location.size == 0:
        return np.zeros((0, 7), dtype=np.float64)
    return np.concatenate(
        [location.reshape(-1, 3), dimensions.reshape(-1, 3), rotation_y.reshape(-1, 1)],
        axis=1,
    )


def non_dontcare_gt(annos, class_name=CLASS_NAME):
    """Return one class of GT aligned to gt_boxes_lidar (DontCare already dropped).

    OpenPCDet stores DontCare only in the label-length arrays. gt_boxes_lidar
    has one row per non-DontCare object, matching names[:n_boxes]. Car is
    the default; the per-class run passes Pedestrian or Cyclist.
    """
    names = np.asarray(annos["name"])
    gt_boxes_lidar = np.asarray(annos["gt_boxes_lidar"])
    n_boxes = int(gt_boxes_lidar.shape[0])
    names_aligned = names[:n_boxes]
    location = np.asarray(annos["location"])[:n_boxes]
    dimensions = np.asarray(annos["dimensions"])[:n_boxes]
    rotation_y = np.asarray(annos["rotation_y"])[:n_boxes]
    class_mask = names_aligned == class_name
    class_indices = np.nonzero(class_mask)[0]
    return {
        "gt_idx": class_indices.astype(np.int64),
        "boxes_lidar": gt_boxes_lidar[class_mask],
        "cam_boxes": camera_boxes_from_anno(
            location[class_mask], dimensions[class_mask], rotation_y[class_mask]
        ),
    }


def count_class_predictions(result_by_id, val_ids, class_name=CLASS_NAME):
    """Count saved predictions of one class over the walked val ids."""
    total = 0
    for frame_id in val_ids:
        names = np.asarray(result_by_id[frame_id]["name"])
        if names.size == 0:
            continue
        total += int(np.sum(names == class_name))
    return total


def box_from_row(row):
    """Lidar box [x, y, z, l, w, h, yaw] of one per-detection CSV row (float32)."""
    return np.array(
        [
            row["box_x"],
            row["box_y"],
            row["box_z"],
            row["box_l"],
            row["box_w"],
            row["box_h"],
            row["box_yaw"],
        ],
        dtype=np.float32,
    )


def read_detection_rows(path):
    """Reload a per-detection table with typed fields."""
    rows = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            rows.append(
                {
                    "frame_id": raw["frame_id"],
                    "pred_idx": int(raw["pred_idx"]),
                    "score": float(raw["score"]),
                    "box_x": float(raw["box_x"]),
                    "box_y": float(raw["box_y"]),
                    "box_z": float(raw["box_z"]),
                    "box_l": float(raw["box_l"]),
                    "box_w": float(raw["box_w"]),
                    "box_h": float(raw["box_h"]),
                    "box_yaw": float(raw["box_yaw"]),
                    "range_m": float(raw["range_m"]),
                    "num_points_in_box": int(raw["num_points_in_box"]),
                    "gt_matched": raw["gt_matched"].strip().lower() == "true",
                    "gt_idx": raw["gt_idx"].strip(),
                    "iou_3d": float(raw["iou_3d"]),
                }
            )
    return rows


def rows_by_frame(rows):
    """Group detection rows by frame id, keeping row order."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["frame_id"], []).append(row)
    return grouped
