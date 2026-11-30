"""Locked stratification bins and display labels.

Car runs use the baseline range, interior-point, and volume bins. The
per-class run keeps the range and point bins but picks its own volume cuts
with choose_volume_cuts. Labels produced here appear verbatim in committed
CSVs and sidecars, so their text must not change.
"""

import math

import numpy as np

from point_reliance import config
from point_reliance.errors import PerClassStop

# Locked baseline bins. Overflow range_m >= 80 stays in the last range bin.
AXES = (
    {
        "name": "range_m",
        "labels": ("[0, 20)", "[20, 40)", "[40, 80]"),
        "assign": lambda value: 0 if value < 20.0 else (1 if value < 40.0 else 2),
        "ap_order": "decreasing",
    },
    {
        "name": "num_points",
        "labels": ("[0, 20)", "[20, 100)", "[100, +inf)"),
        "assign": lambda value: 0 if value < 20 else (1 if value < 100 else 2),
        "ap_order": "increasing",
    },
    {
        "name": "size_m3",
        "labels": ("[0, 8)", "[8, 12)", "[12, +inf)"),
        "assign": lambda value: 0 if value < 8.0 else (1 if value < 12.0 else 2),
        "ap_order": "increasing",
    },
)

# Superscript three, built from its code point so the source stays ASCII.
CUBIC_METER_LABEL = "m" + chr(179)

PRESENTATION = {
    "range_m": {
        "axis_name": "sensor range",
        "bin_labels": ("0-20 m", "20-40 m", "40+ m"),
    },
    "num_points": {
        "axis_name": "interior point count",
        "bin_labels": ("0-19 points", "20-99 points", "100+ points"),
    },
    "size_m3": {
        "axis_name": "predicted box volume",
        "bin_labels": (
            "Under 8 %s" % CUBIC_METER_LABEL,
            "8-12 %s" % CUBIC_METER_LABEL,
            "12+ %s" % CUBIC_METER_LABEL,
        ),
    },
}


def size_m3(length, width, height):
    """Return box volume l*w*h in cubic meters."""
    return float(length) * float(width) * float(height)


def display_axis_name(axis_name):
    """Return the publication-facing name for one locked stratification axis."""
    if axis_name not in PRESENTATION:
        raise ValueError("unknown axis: %s" % axis_name)
    return PRESENTATION[axis_name]["axis_name"]


def display_bin_label(axis_name, bin_index):
    """Return a plain-language bin label without exposing code identifiers."""
    if axis_name not in PRESENTATION:
        raise ValueError("unknown axis: %s" % axis_name)
    labels = PRESENTATION[axis_name]["bin_labels"]
    if int(bin_index) not in range(len(labels)):
        raise ValueError("unknown bin %s for axis %s" % (bin_index, axis_name))
    return labels[int(bin_index)]


def display_bin_from_raw(axis_name, raw_label):
    """Translate a locked raw interval label to its publication-facing label."""
    axis = next((item for item in AXES if item["name"] == axis_name), None)
    if axis is None:
        raise ValueError("unknown axis: %s" % axis_name)
    try:
        bin_index = axis["labels"].index(raw_label)
    except ValueError as exc:
        raise ValueError(
            "unknown raw bin %s for axis %s" % (raw_label, axis_name)
        ) from exc
    return display_bin_label(axis_name, bin_index)


def assign_bins(range_m, num_points, volume):
    """Return the locked (range, points, size) bin indices for one box."""
    return (
        AXES[0]["assign"](float(range_m)),
        AXES[1]["assign"](int(num_points)),
        AXES[2]["assign"](float(volume)),
    )


def axis_bin_field(axis_name):
    """Map an axis name to the bin-index column stored on each row."""
    if axis_name == "range_m":
        return "range_bin"
    if axis_name == "num_points":
        return "num_points_bin"
    if axis_name == "size_m3":
        return "size_bin"
    raise ValueError("unknown axis: %s" % axis_name)


def count_bins(rows, field):
    """Return how many rows fall in each of the three locked bins."""
    counts = [0, 0, 0]
    for row in rows:
        counts[int(row[field])] += 1
    return counts


RANGE_LABELS = tuple(display_bin_label("range_m", index) for index in range(3))
POINT_LABELS = tuple(display_bin_label("num_points", index) for index in range(3))
SIZE_LABELS = tuple(display_bin_label("size_m3", index) for index in range(3))
LABELS = {"range": RANGE_LABELS, "points": POINT_LABELS, "size": SIZE_LABELS}


def joint_label(range_label, point_label, size_label):
    """One stratum name for a joint cell."""
    return "%s | %s | %s" % (range_label, point_label, size_label)


def joint_census(targets, size_labels=SIZE_LABELS, error=ValueError):
    """Count targets in each of the 27 joint cells, including zeros.

    Car runs use the locked volume labels and raise ValueError on a target
    outside the bins. The per-class run passes its own volume labels and
    its own error type.
    """
    counts = {}
    for range_label in RANGE_LABELS:
        for point_label in POINT_LABELS:
            for size_label in size_labels:
                counts[(range_label, point_label, size_label)] = 0
    for target in targets:
        key = (target["range_bin"], target["num_points_bin"], target["size_bin"])
        if key not in counts:
            if error is ValueError:
                raise ValueError("target fell outside the locked bins: %s" % (key,))
            raise error("target fell outside the bins: %s" % (key,))
        counts[key] += 1
    return counts


# ---------------------------------------------------------------------------
# Row annotation. Three variants with different outputs; do not merge.
# ---------------------------------------------------------------------------


def annotate_baseline_pred_rows(pred_rows):
    """Add volume, 0.7-match flag, and locked bin indices to detection-table rows.

    Bins are stored as integer indices (baseline stage only).
    """
    annotated = []
    for row in pred_rows:
        volume = size_m3(row["box_l"], row["box_w"], row["box_h"])
        range_bin, point_bin, size_bin = assign_bins(
            row["range_m"], row["num_points_in_box"], volume
        )
        new_row = dict(row)
        new_row["size_m3"] = volume
        new_row["matched_iou07"] = bool(row["iou_3d"] >= config.AP_IOU)
        new_row["range_bin"] = int(range_bin)
        new_row["num_points_bin"] = int(point_bin)
        new_row["size_bin"] = int(size_bin)
        annotated.append(new_row)
    return annotated


def annotate_car_row(row):
    """Add display bin labels and box volume to a Car row. Raw fields are kept."""
    volume = size_m3(row["box_l"], row["box_w"], row["box_h"])
    range_index, point_index, size_index = assign_bins(
        row["range_m"], row["num_points_in_box"], volume
    )
    annotated = dict(row)
    annotated["size_m3"] = float(volume)
    annotated["range_bin_index"] = int(range_index)
    annotated["range_bin"] = display_bin_label("range_m", range_index)
    annotated["num_points_bin"] = display_bin_label("num_points", point_index)
    annotated["size_bin"] = display_bin_label("size_m3", size_index)
    return annotated


def annotate_class_row(row, low, high):
    """Add baseline range and point bins, plus this class's own volume bin."""
    volume = size_m3(row["box_l"], row["box_w"], row["box_h"])
    range_index, point_index, _ignored = assign_bins(
        row["range_m"], row["num_points_in_box"], volume
    )
    annotated = dict(row)
    annotated["size_m3"] = float(volume)
    annotated["range_bin"] = RANGE_LABELS[int(range_index)]
    annotated["num_points_bin"] = POINT_LABELS[int(point_index)]
    annotated["size_bin"] = assign_size_label(volume, low, high)
    return annotated


# ---------------------------------------------------------------------------
# Per-class volume cuts
# ---------------------------------------------------------------------------


def format_m3(value):
    """Two-decimal cubic-meter text. Cuts are multiples of 0.01."""
    return "%.2f" % float(value)


def snap_cut(value, step):
    """Round a cut onto the step, then onto two decimal places."""
    units = round(float(value) / float(step))
    return float("%.2f" % (units * float(step)))


def class_size_labels(low, high):
    """Three display labels for one class's volume cuts."""
    return (
        "under %s m3" % format_m3(low),
        "%s to under %s m3" % (format_m3(low), format_m3(high)),
        "%s m3 or larger" % format_m3(high),
    )


def assign_size_label(volume, low, high):
    """Bin a volume. The low edge belongs to the middle bin, matching the baseline."""
    labels = class_size_labels(low, high)
    if float(volume) < float(low):
        return labels[0]
    if float(volume) < float(high):
        return labels[1]
    return labels[2]


def volume_bin_counts(volumes, low, high):
    """Count values in [under low), [low, high), [high, inf)."""
    values = np.asarray(list(volumes), dtype=np.float64)
    return (
        int(np.sum(values < float(low))),
        int(np.sum((values >= float(low)) & (values < float(high)))),
        int(np.sum(values >= float(high))),
    )


def choose_volume_cuts(volumes):
    """Pick the coarsest round cuts that leave three nonempty eligible bins.

    The one-third and two-thirds ranks of the eligible volumes are the
    starting points. Steps are tried from 1 m3 down to 0.01 m3. The first
    step whose rounded cuts all contain a box is kept.
    """
    values = np.sort(np.asarray(list(volumes), dtype=np.float64))
    count = int(values.size)
    if count < 3:
        raise PerClassStop(
            "eligible boxes are %d; three nonempty volume bins need at least 3" % count
        )
    q1 = float(values[count // 3])
    q2 = float(values[(2 * count) // 3])
    for step in config.VOLUME_STEPS:
        low = snap_cut(math.floor((q1 / step) + 1.0e-9) * step, step)
        high = snap_cut(math.ceil((q2 / step) - 1.0e-9) * step, step)
        if high <= low:
            high = snap_cut(low + step, step)
        counts = volume_bin_counts(values, low, high)
        if min(counts) > 0:
            return low, high, step, counts
    raise PerClassStop(
        "no round volume cut in %s splits these eligible volumes into three nonempty bins"
        % (config.VOLUME_STEPS,)
    )
