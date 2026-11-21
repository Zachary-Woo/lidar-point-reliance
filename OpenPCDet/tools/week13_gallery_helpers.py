"""Week-13 gallery helpers: selection rule, box geometry, projection, drawing.

numpy only, plus matplotlib inside the drawing functions. Nothing here
loads a model, a cloud, or a pickle, so the self-test runs on any machine:

    python week13_gallery_helpers.py

week13_gallery.py imports these helpers. The interior counts the paper
uses still come from the week-3 points_in_boxes_cpu path, not from the
numpy box test here. The numpy test is only used to draw.
"""

import hashlib

import numpy as np

SEED = 6908

# ---------------------------------------------------------------------------
# Locked gallery rules. Written into week13_definitions.txt before any image.
# ---------------------------------------------------------------------------

CATEGORIES = ("A", "B", "C")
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

# Drawing.
BEV_HALF_M = 10.0  # every BEV panel is a 20 m x 20 m square on the box center
BEV_Z_RANGE = (-2.0, 0.5)  # height color scale, lidar frame, metres
CAM_MIN_HALF_PX = (90.0, 60.0)  # minimum camera crop half-size (u, v)
CAM_PAD = 1.5  # camera crop half-size as a multiple of the projected box half-size
RANGE_CMAP = "turbo"
HEIGHT_CMAP = "viridis"


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def gallery_token(category, frame_id, pred_idx):
    """Order key for one candidate. Lower hex digest is drawn first."""
    if category not in CATEGORIES:
        raise ValueError("unknown category %s" % category)
    text = "%d|gallery|%s|%s|%d" % (SEED, category, frame_id, int(pred_idx))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def category_of(f1_row):
    """Categories one week-7 interior f=1 row belongs to. A row can be in A and B."""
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
# Drawing. Each panel is a plain dict built by the driver.
#
# camera panel: {"kind": "camera", "image": HxWx3, "crop": (u0, v0, u1, v1),
#                "uv": (N, 2), "range": (N,), "highlight_uv": (M, 2) or None,
#                "box_uv": [(8, 2), ...], "title": str}
# bev panel:    {"kind": "bev", "center": (x, y), "xyz": (N, 3),
#                "boxes": [(box7, style), ...], "title": str}
# style is one of "original", "returned", "gt".
# ---------------------------------------------------------------------------

BOX_STYLE = {
    "original": {"color": "black", "linestyle": "--", "linewidth": 1.4},
    "returned": {"color": "red", "linestyle": "-", "linewidth": 1.4},
    "gt": {"color": "limegreen", "linestyle": "-", "linewidth": 1.2},
    "placebo": {"color": "darkorange", "linestyle": "--", "linewidth": 1.4},
}


def _draw_camera(ax, panel, range_norm, cmap):
    u0, v0, u1, v1 = panel["crop"]
    ax.imshow(panel["image"][v0:v1, u0:u1], extent=(u0, u1, v1, v0), interpolation="bilinear")
    uv = np.asarray(panel["uv"]).reshape(-1, 2)
    rng = np.asarray(panel["range"]).reshape(-1)
    keep = (uv[:, 0] >= u0) & (uv[:, 0] < u1) & (uv[:, 1] >= v0) & (uv[:, 1] < v1)
    order = np.argsort(-rng[keep])  # far points first, near points on top
    ax.scatter(
        uv[keep][order, 0], uv[keep][order, 1], c=rng[keep][order], s=6, cmap=cmap, norm=range_norm, linewidths=0
    )
    hl = panel.get("highlight_uv")
    if hl is not None and len(hl):
        hl = np.asarray(hl).reshape(-1, 2)
        ax.scatter(hl[:, 0], hl[:, 1], c="darkorange", s=10, linewidths=0, label=panel.get("highlight_label"))
        ax.legend(loc="upper right", fontsize=7, framealpha=0.85)
    for corners_uv, style in panel.get("box_uv", []):
        for i, j in BOX_EDGES:
            ax.plot(
                [corners_uv[i, 0], corners_uv[j, 0]],
                [corners_uv[i, 1], corners_uv[j, 1]],
                color="white" if style == "original" else BOX_STYLE[style]["color"],
                linewidth=0.9,
            )
    ax.set_xlim(u0, u1)
    ax.set_ylim(v1, v0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(panel["title"], fontsize=8)


def _bev_xy(x, y):
    """Plot coordinates: forward (+x) up, left (+y) to the left."""
    return -np.asarray(y), np.asarray(x)


def _draw_bev(ax, panel, height_norm, cmap):
    cx, cy = panel["center"]
    xyz = np.asarray(panel["xyz"]).reshape(-1, 3)
    near = (np.abs(xyz[:, 0] - cx) <= BEV_HALF_M) & (np.abs(xyz[:, 1] - cy) <= BEV_HALF_M)
    pts = xyz[near]
    order = np.argsort(pts[:, 2])
    px, py = _bev_xy(pts[order, 0], pts[order, 1])
    ax.scatter(px, py, c=pts[order, 2], s=1.5, cmap=cmap, norm=height_norm, linewidths=0)
    for box, style in panel["boxes"]:
        corners = box_corners(box)[[0, 1, 2, 3, 0]]
        bx, by = _bev_xy(corners[:, 0], corners[:, 1])
        ax.plot(bx, by, **BOX_STYLE[style])
        front = (corners[0] + corners[3]) / 2.0
        fx, fy = _bev_xy([float(box[0]), front[0]], [float(box[1]), front[1]])
        ax.plot(fx, fy, color=BOX_STYLE[style]["color"], linewidth=0.8)
    lx, ly = _bev_xy(cx, cy)
    ax.set_xlim(lx - BEV_HALF_M, lx + BEV_HALF_M)
    ax.set_ylim(ly - BEV_HALF_M, ly + BEV_HALF_M)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    ax.set_title(panel["title"], fontsize=8)


def render_rows(rows, path, range_limits, row_labels=None, dpi=200):
    """One figure. rows is a list of panel lists. Writes a PNG at path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.3 * n_cols + 0.9, 2.9 * n_rows + 0.3), squeeze=False
    )
    range_norm = Normalize(vmin=range_limits[0], vmax=range_limits[1])
    height_norm = Normalize(vmin=BEV_Z_RANGE[0], vmax=BEV_Z_RANGE[1])
    range_cmap = plt.get_cmap(RANGE_CMAP)
    height_cmap = plt.get_cmap(HEIGHT_CMAP)
    has_camera = has_bev = False
    for r, panels in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r][c]
            if c >= len(panels):
                ax.axis("off")
                continue
            panel = panels[c]
            if panel["kind"] == "camera":
                _draw_camera(ax, panel, range_norm, range_cmap)
                has_camera = True
            elif panel["kind"] == "bev":
                _draw_bev(ax, panel, height_norm, height_cmap)
                has_bev = True
            else:
                raise ValueError("unknown panel kind %s" % panel["kind"])
        if row_labels is not None:
            axes[r][0].set_ylabel(row_labels[r], fontsize=8)
    fig.tight_layout(rect=(0.0, 0.0, 0.92, 1.0))
    if has_camera:
        cax = fig.add_axes((0.93, 0.55 if has_bev else 0.1, 0.012, 0.35 if has_bev else 0.8))
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=range_norm, cmap=range_cmap), cax=cax)
        bar.set_label("Range (m)", fontsize=8)
        bar.ax.tick_params(labelsize=7)
    if has_bev:
        cax = fig.add_axes((0.93, 0.1, 0.012, 0.35 if has_camera else 0.8))
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=height_norm, cmap=height_cmap), cax=cax)
        bar.set_label("Height (m, lidar)", fontsize=8)
        bar.ax.tick_params(labelsize=7)
    fig.savefig(str(path), dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _row(frame_id, pred_idx, range_bin, points, iou_ok, score_ok, retained):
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
    print("week13_gallery_helpers self-test passed")


if __name__ == "__main__":
    self_test()
