"""Official KITTI 3D AP runs and parsing (pcdet eval; GPU box only).

Imports pcdet at the top. The entry script must set up sys.path through
point_reliance.runtime first.
"""

import copy
import re

import numpy as np
from pcdet.datasets.kitti.kitti_object_eval_python.eval import get_official_eval_result

from point_reliance.bins import axis_bin_field
from point_reliance.config import CLASS_NAME


def parse_car_3d_ap(result_str):
    """Parse Car 3D easy/moderate/hard AP@R11 and AP@R40 from official eval text."""
    r11 = re.search(
        r"Car AP@0\.70, 0\.70, 0\.70:\s*.*?3d   AP:([0-9.]+), ([0-9.]+), ([0-9.]+)",
        result_str,
        flags=re.DOTALL,
    )
    r40 = re.search(
        r"Car AP_R40@0\.70, 0\.70, 0\.70:\s*.*?3d   AP:([0-9.]+), ([0-9.]+), ([0-9.]+)",
        result_str,
        flags=re.DOTALL,
    )
    if r11 is None or r40 is None:
        raise ValueError("failed to parse Car 3D AP from eval output:\n%s" % result_str)
    return {
        "r11_easy": float(r11.group(1)),
        "r11_moderate": float(r11.group(2)),
        "r11_hard": float(r11.group(3)),
        "r40_easy": float(r40.group(1)),
        "r40_moderate": float(r40.group(2)),
        "r40_hard": float(r40.group(3)),
    }


def official_car_3d_ap(gt_annos, dt_annos):
    """Run official KITTI eval for Car and return parsed 3D AP numbers plus raw text."""
    result_str, _ret = get_official_eval_result(gt_annos, dt_annos, CLASS_NAME)
    parsed = parse_car_3d_ap(result_str)
    parsed["raw"] = result_str
    return parsed


def parse_class_ap(result_str, class_name, error=ValueError):
    """Read the official 0.50 block. The later 0.25 block is not the zoo number."""
    r11 = re.search(
        r"%s AP@0\.50, 0\.50, 0\.50:\s*.*?3d   AP:([0-9.]+), ([0-9.]+), ([0-9.]+)"
        % class_name,
        result_str,
        flags=re.DOTALL,
    )
    r40 = re.search(
        r"%s AP_R40@0\.50, 0\.50, 0\.50:\s*.*?3d   AP:([0-9.]+), ([0-9.]+), ([0-9.]+)"
        % class_name,
        result_str,
        flags=re.DOTALL,
    )
    if r11 is None or r40 is None:
        raise error("failed to parse %s official 3D AP from eval output" % class_name)
    return {
        "r11_easy": float(r11.group(1)),
        "r11_moderate": float(r11.group(2)),
        "r11_hard": float(r11.group(3)),
        "r40_easy": float(r40.group(1)),
        "r40_moderate": float(r40.group(2)),
        "r40_hard": float(r40.group(3)),
    }


def official_class_ap_text(gt_annos, dt_annos, class_name):
    """Raw official eval text for one class."""
    result_str, _ret = get_official_eval_result(gt_annos, dt_annos, class_name)
    return result_str


def mark_cars_outside_bin(gt_annos, val_ids, gt_rows, axis_name, bin_index):
    """Copy GT annos and ignore Car objects whose GT box is outside one bin.

    Out-of-bin Cars keep class Car but get occluded=3 so official clean_data
    treats them as ignored GT at every difficulty (same role as a Van).
    """
    keep = {}
    field = axis_bin_field(axis_name)
    for row in gt_rows:
        if int(row[field]) == bin_index:
            keep[(row["frame_id"], int(row["gt_idx"]))] = True
    marked = []
    for frame_id, anno in zip(val_ids, gt_annos):
        anno = copy.deepcopy(anno)
        occluded = np.array(anno["occluded"], dtype=np.float64, copy=True)
        names = np.asarray(anno["name"])
        n_boxes = int(np.asarray(anno["gt_boxes_lidar"]).shape[0])
        for gt_idx in range(n_boxes):
            if names[gt_idx] != CLASS_NAME:
                continue
            if (frame_id, int(gt_idx)) not in keep:
                occluded[gt_idx] = 3.0
        anno["occluded"] = occluded
        marked.append(anno)
    return marked
