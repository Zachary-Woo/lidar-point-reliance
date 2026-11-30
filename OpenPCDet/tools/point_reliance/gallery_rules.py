"""Gallery rules: selection, box geometry, and camera projection.

numpy only. Nothing here loads a model, a cloud, or a pickle, and nothing
draws (drawing lives in plotting.py), so the self-test runs on any machine:

    python -m point_reliance.gallery_rules

The interior counts the paper uses still come from the detection-table
points_in_boxes_cpu path, not from the numpy box test here. The numpy test
is only used to draw.
"""

import hashlib

import numpy as np

from point_reliance.seeds import GALLERY_CATEGORIES as CATEGORIES
from point_reliance.seeds import gallery_token

# ---------------------------------------------------------------------------
# Locked gallery rules. Written into the gallery definitions.txt before any image.
# ---------------------------------------------------------------------------

CATEGORY_TEXT = {
    "A": "confident empty box: interior f=1 returns at IoU >= 0.5 with score >= 0.5",
    "B": "sparse survivor: fewer than 20 interior points, interior f=1 returns at IoU >= 0.5 at any score",
    "C": "collapse: 100 or more interior points, interior f=1 retained confidence below 0.05",
}
SPARSE_MAX_POINTS = 20  # B: num_points_before < 20
DENSE_MIN_POINTS = 100  # C: num_points_before >= 100
COLLAPSE_RETAINED = 0.05  # C: retained < 0.05
PER_RANGE_BIN = {"A": 4, "C": 2}  # taken in every range bin
TOTAL_ANY_RANGE = {"B": 6}  # taken across range bins
GT_MATCH_IOU = 0.7  # ground-truth IoU for "a real car the detector found"
GALLERY_FRACTIONS = (0.0, 0.5, 1.0)

# Descriptors (category A against the rest, by range bin).
SHELL_MARGIN_M = 1.0  # each horizontal face pushed out 1.0 m: l + 2.0, w + 2.0
UNDER_DEPTH_M = 0.5  # footprint slab from the box bottom down 0.5 m

# Drawing constants shared with plotting.py and the definitions text.
BEV_HALF_M = 10.0  # every BEV panel is a 20 m x 20 m square on the box center
BEV_Z_RANGE = (-2.0, 0.5)  # height color scale, lidar frame, metres
CAM_MIN_HALF_PX = (90.0, 60.0)  # minimum camera crop half-size (u, v)
CAM_PAD = 1.5  # camera crop half-size as a multiple of the projected box half-size
RANGE_CMAP = "turbo"
HEIGHT_CMAP = "viridis"


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def category_of(f1_row):
    """Categories one retention interior f=1 row belongs to. A row can be in A and B."""
    found = []
    points = int(f1_row["num_points_before"])
    iou_ok = f1_row["survived_iou05"] == "true"
    score_ok = f1_row["survived_score05"] == "true"
    retained = float(f1_row["retained"])
    if iou_ok and score_ok:
        found.append("A")
    if points < SPARSE_MAX_POINTS and iou_ok:
        found.append("B")
    if points >= DENSE_MIN_POINTS and retained < COLLAPSE_RETAINED:
        found.append("C")
    return found


def candidates(f1_rows, range_labels):
    """{category: {range label: [row, ...]}} sorted by gallery token."""
    out = {category: {label: [] for label in range_labels} for category in CATEGORIES}
    for row in f1_rows:
        for category in category_of(row):
            if row["range_bin"] not in out[category]:
                raise ValueError("range bin %s is not a locked label" % row["range_bin"])
            out[category][row["range_bin"]].append(row)
    for category in CATEGORIES:
        for label in range_labels:
            out[category][label].sort(
                key=lambda r, c=category: gallery_token(c, r["frame_id"], int(r["pred_idx"]))
            )
    return out


def draw_slots(cands, range_labels, drawable):
    """Walk the token order and fill the slots.

    drawable(row) returns "" when the row can be drawn, or the reason it
    cannot. Returns (chosen, skipped): chosen rows carry category, slot,
    and token; skipped rows carry the reason.
    """
    chosen, skipped = [], []

    def take(category, pool, n_wanted, slot_prefix):
        """Fill n_wanted slots of one category from pool in token order."""
        n_taken = 0
        for row in pool:
            if n_taken >= n_wanted:
                break
            reason = drawable(row)
            token = gallery_token(category, row["frame_id"], int(row["pred_idx"]))
            if reason:
                skipped.append({"category": category, "row": row, "token": token, "reason": reason})
                continue
            n_taken += 1
            chosen.append(
                {
                    "category": category,
                    "slot": "%s|%s|%d" % (category, slot_prefix, n_taken),
                    "row": row,
                    "token": token,
                }
            )

    for category in CATEGORIES:
        if category in PER_RANGE_BIN:
            for label in range_labels:
                take(category, cands[category][label], PER_RANGE_BIN[category], label)
        else:
            pool = [row for label in range_labels for row in cands[category][label]]
            pool.sort(key=lambda r, c=category: gallery_token(c, r["frame_id"], int(r["pred_idx"])))
            take(category, pool, TOTAL_ANY_RANGE[category], "any range")
    return chosen, skipped


def candidate_count_lines(cands, range_labels):
    """'  <category>: <total> (<label> <n>, ...)' lines of the definitions file."""
    lines = []
    for category in CATEGORIES:
        counts = ", ".join("%s %d" % (label, len(cands[category][label])) for label in range_labels)
        total = sum(len(cands[category][label]) for label in range_labels)
        lines.append("  %s: %d (%s)" % (category, total, counts))
    return lines


# ---------------------------------------------------------------------------
# Box geometry (lidar frame, box = x, y, z center, l, w, h, yaw)
# ---------------------------------------------------------------------------


def shell_box(box):
    """The predicted box with each horizontal face pushed out SHELL_MARGIN_M."""
    out = np.array(box, dtype=np.float32, copy=True)
    out[3] = float(box[3]) + 2.0 * SHELL_MARGIN_M
    out[4] = float(box[4]) + 2.0 * SHELL_MARGIN_M
    return out


def under_box(box):
    """Same footprint and yaw, from the box bottom down UNDER_DEPTH_M."""
    out = np.array(box, dtype=np.float32, copy=True)
    bottom = float(box[2]) - float(box[5]) / 2.0
    out[5] = UNDER_DEPTH_M
    out[2] = bottom - UNDER_DEPTH_M / 2.0
    return out


def box_corners(box):
    """(8, 3) corners. 0-3 bottom, 4-7 top, both counter-clockwise from +l/+w."""
    x, y, z, l, w, h, yaw = [float(v) for v in box[:7]]
    local = np.array(
        [
            [l / 2, w / 2, -h / 2],
            [-l / 2, w / 2, -h / 2],
            [-l / 2, -w / 2, -h / 2],
            [l / 2, -w / 2, -h / 2],
            [l / 2, w / 2, h / 2],
            [-l / 2, w / 2, h / 2],
            [-l / 2, -w / 2, h / 2],
            [l / 2, -w / 2, h / 2],
        ],
        dtype=np.float64,
    )
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return local @ rot.T + np.array([x, y, z])


BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def median_or_blank(values):
    """Median as a float, or None for an empty list."""
    if len(values) == 0:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


# ---------------------------------------------------------------------------
# KITTI calibration and projection
# ---------------------------------------------------------------------------


def parse_calib_text(text):
    """P2 (3x4), R0_rect (3x3), Tr_velo_to_cam (3x4) from a KITTI calib file."""
    fields = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, values = line.split(":", 1)
        values = values.split()
        if values:
            fields[key.strip()] = np.array([float(v) for v in values], dtype=np.float64)
    try:
        p2 = fields["P2"].reshape(3, 4)
        r0 = fields["R0_rect"].reshape(3, 3)
        tr = fields["Tr_velo_to_cam"].reshape(3, 4)
    except KeyError as exc:
        raise ValueError("calib is missing %s" % exc)
    return {"P2": p2, "R0_rect": r0, "Tr_velo_to_cam": tr}


def lidar_to_image(xyz, calib):
    """Project lidar points. Returns (uv (N, 2), depth (N,)). depth <= 0 is behind."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    hom = np.concatenate([xyz, np.ones((xyz.shape[0], 1))], axis=1)
    cam = hom @ calib["Tr_velo_to_cam"].T
    rect = cam @ calib["R0_rect"].T
    rect_h = np.concatenate([rect, np.ones((rect.shape[0], 1))], axis=1)
    img = rect_h @ calib["P2"].T
    depth = img[:, 2]
    safe = np.where(np.abs(depth) < 1.0e-9, 1.0e-9, depth)
    uv = img[:, 0:2] / safe[:, None]
    return uv, rect[:, 2]


def projected_box_extent(box, calib, image_shape):
    """(u0, v0, u1, v1) of the projected corners, or None if any is behind."""
    uv, depth = lidar_to_image(box_corners(box), calib)
    if np.any(depth <= 0.1):
        return None
    u0, v0 = uv.min(axis=0)
    u1, v1 = uv.max(axis=0)
    height, width = int(image_shape[0]), int(image_shape[1])
    if u1 < 0 or v1 < 0 or u0 >= width or v0 >= height:
        return None
    return float(u0), float(v0), float(u1), float(v1)


def camera_crop(extent, image_shape, extra=None):
    """Integer crop (u0, v0, u1, v1) around a projected box, padded, clipped.

    extra is a second extent to include (the placebo box), or None.
    """
    u0, v0, u1, v1 = extent
    if extra is not None:
        u0, v0 = min(u0, extra[0]), min(v0, extra[1])
        u1, v1 = max(u1, extra[2]), max(v1, extra[3])
    cu, cv = (u0 + u1) / 2.0, (v0 + v1) / 2.0
    half_u = max(CAM_PAD * (u1 - u0) / 2.0, CAM_MIN_HALF_PX[0])
    half_v = max(CAM_PAD * (v1 - v0) / 2.0, CAM_MIN_HALF_PX[1])
    height, width = int(image_shape[0]), int(image_shape[1])
    a = int(max(0, np.floor(cu - half_u)))
    b = int(max(0, np.floor(cv - half_v)))
    c = int(min(width, np.ceil(cu + half_u)))
    d = int(min(height, np.ceil(cv + half_v)))
    return a, b, c, d


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _row(frame_id, pred_idx, range_bin, points, iou_ok, score_ok, retained):
    """A minimal retention f=1 row for the self-test."""
    return {
        "frame_id": frame_id,
        "pred_idx": str(pred_idx),
        "range_bin": range_bin,
        "num_points_before": str(points),
        "survived_iou05": "true" if iou_ok else "false",
        "survived_score05": "true" if score_ok else "false",
        "retained": "%.6f" % retained,
    }


def self_test():
    """Fail fast if a rule or a geometry helper does not do what it says."""
    if gallery_token("A", "000002", 0) != hashlib.sha256(b"6908|gallery|A|000002|0").hexdigest():
        raise AssertionError("gallery token format changed")
    if gallery_token("A", "000002", 0) == gallery_token("B", "000002", 0):
        raise AssertionError("category is not part of the token")

    if category_of(_row("1", 0, "0-20 m", 12, True, True, 0.8)) != ["A", "B"]:
        raise AssertionError("a sparse confident survivor must be in A and B")
    if category_of(_row("1", 0, "0-20 m", 150, False, False, 0.0)) != ["C"]:
        raise AssertionError("a dense miss must be C")
    if category_of(_row("1", 0, "0-20 m", 150, True, False, 0.049)) != ["C"]:
        raise AssertionError("retained 0.049 must be C")
    if category_of(_row("1", 0, "0-20 m", 150, True, False, 0.05)) != []:
        raise AssertionError("retained 0.05 must not be C")
    if category_of(_row("1", 0, "0-20 m", 20, True, False, 0.3)) != []:
        raise AssertionError("20 points is not sparse")
    if category_of(_row("1", 0, "0-20 m", 99, False, False, 0.0)) != []:
        raise AssertionError("99 points is not dense")

    labels = ("0-20 m", "20-40 m", "40+ m")
    rows = []
    for i in range(30):
        label = labels[i % 3]
        rows.append(_row("%06d" % i, 0, label, 10, True, True, 0.9))  # A and B
        rows.append(_row("%06d" % i, 1, label, 200, False, False, 0.0))  # C
    cands = candidates(rows, labels)
    blocked = {("000003", "0")}
    chosen, skipped = draw_slots(
        cands, labels, lambda r: "blocked" if (r["frame_id"], r["pred_idx"]) in blocked else ""
    )
    by_cat = {c: [x for x in chosen if x["category"] == c] for c in CATEGORIES}
    if len(by_cat["A"]) != 12 or len(by_cat["B"]) != 6 or len(by_cat["C"]) != 6:
        raise AssertionError("slot counts are wrong: %s" % {c: len(v) for c, v in by_cat.items()})
    for c in ("A", "C"):
        for label in labels:
            if sum(1 for x in by_cat[c] if x["row"]["range_bin"] == label) != PER_RANGE_BIN[c]:
                raise AssertionError("per-bin count wrong for %s %s" % (c, label))
    for x in chosen:
        if (x["row"]["frame_id"], x["row"]["pred_idx"]) in blocked:
            raise AssertionError("a blocked row was chosen")
    b_tokens = [x["token"] for x in by_cat["B"]]
    if b_tokens != sorted(b_tokens):
        raise AssertionError("B is not in token order")
    again, _ = draw_slots(
        candidates(list(reversed(rows)), labels),
        labels,
        lambda r: "blocked" if (r["frame_id"], r["pred_idx"]) in blocked else "",
    )
    if [x["slot"] + x["row"]["frame_id"] for x in again] != [x["slot"] + x["row"]["frame_id"] for x in chosen]:
        raise AssertionError("selection depends on input order")
    if not all(s["reason"] == "blocked" for s in skipped):
        raise AssertionError("skip reasons not kept")

    box = np.array([10.0, 2.0, -1.0, 4.0, 2.0, 1.5, 0.0], dtype=np.float32)
    corners = box_corners(box)
    if not np.allclose(corners.min(axis=0), [8.0, 1.0, -1.75]) or not np.allclose(
        corners.max(axis=0), [12.0, 3.0, -0.25]
    ):
        raise AssertionError("box corners are wrong for yaw 0")
    turned = box_corners(np.array([0, 0, 0, 4.0, 2.0, 1.0, np.pi / 2], dtype=np.float32))
    if not np.allclose(turned[:, 0:2].min(axis=0), [-1.0, -2.0]) or not np.allclose(
        turned[:, 0:2].max(axis=0), [1.0, 2.0]
    ):
        raise AssertionError("box corners do not rotate with yaw")
    sb = shell_box(box)
    if not np.allclose(sb, [10.0, 2.0, -1.0, 6.0, 4.0, 1.5, 0.0]):
        raise AssertionError("shell box is wrong")
    ub = under_box(box)
    if not np.allclose(ub, [10.0, 2.0, -2.0, 4.0, 2.0, 0.5, 0.0]):
        raise AssertionError("under box is wrong")
    if not np.isclose(float(ub[2]) + float(ub[5]) / 2.0, float(box[2]) - float(box[5]) / 2.0):
        raise AssertionError("under box does not touch the box bottom")

    # Lidar x forward maps to camera z depth under the usual KITTI axes.
    calib = {
        "Tr_velo_to_cam": np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]], dtype=np.float64),
        "R0_rect": np.eye(3),
        "P2": np.array([[700, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]], dtype=np.float64),
    }
    uv, depth = lidar_to_image(np.array([[10.0, 0.0, 0.0], [10.0, 1.0, 0.0], [-5.0, 0.0, 0.0]]), calib)
    if not np.allclose(uv[0], [600, 180]) or not np.isclose(depth[0], 10.0):
        raise AssertionError("projection of a point straight ahead is wrong")
    if not uv[1, 0] < 600:
        raise AssertionError("a point to the left must project left of center")
    if depth[2] > 0:
        raise AssertionError("a point behind must have negative depth")
    text = "P2: %s\nR0_rect: %s\nTr_velo_to_cam: %s\n" % (
        " ".join(str(v) for v in calib["P2"].reshape(-1)),
        " ".join(str(v) for v in calib["R0_rect"].reshape(-1)),
        " ".join(str(v) for v in calib["Tr_velo_to_cam"].reshape(-1)),
    )
    parsed = parse_calib_text(text)
    if not all(np.allclose(parsed[k], calib[k]) for k in calib):
        raise AssertionError("calib text round trip failed")
    extent = projected_box_extent(box, calib, (375, 1242))
    if extent is None:
        raise AssertionError("a box ahead must project")
    if projected_box_extent(np.array([-10, 0, 0, 4, 2, 1.5, 0], dtype=np.float32), calib, (375, 1242)) is not None:
        raise AssertionError("a box behind must not project")
    crop = camera_crop(extent, (375, 1242))
    if not (0 <= crop[0] < crop[2] <= 1242 and 0 <= crop[1] < crop[3] <= 375):
        raise AssertionError("camera crop is outside the image")
    if median_or_blank([]) is not None or median_or_blank([1, 2, 9]) != 2.0:
        raise AssertionError("median helper is wrong")
    print("gallery_rules self-test passed")


if __name__ == "__main__":
    self_test()
