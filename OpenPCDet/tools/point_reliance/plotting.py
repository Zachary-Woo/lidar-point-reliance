"""Matplotlib drawing for the baseline plots and the gallery figures.

Only baseline.py and gallery.py import this module. The run-loop modules
never import it: in the pcdet env, loading pyplot pulls an old pyparsing
call inside matplotlib, so it is kept away from anything that does not draw.
"""

import matplotlib

# The Agg backend must be selected before pyplot is imported; the GPU box has
# no display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from point_reliance.config import SCORE_THRESHOLD  # noqa: E402
from point_reliance.gallery_rules import (  # noqa: E402
    BEV_HALF_M,
    BEV_Z_RANGE,
    BOX_EDGES,
    HEIGHT_CMAP,
    RANGE_CMAP,
    box_corners,
)

# ---------------------------------------------------------------------------
# Baseline reliability diagrams and confidence histograms
# ---------------------------------------------------------------------------

RELIABILITY_STYLES = (
    {"color": "black", "marker": "o"},
    {"color": "#0072B2", "marker": "s"},
    {"color": "#E69F00", "marker": "^"},
    {"color": "#009E73", "marker": "D"},
)

HISTOGRAM_STYLES = (
    {"color": "#0072B2"},
    {"color": "#E69F00"},
    {"color": "#009E73"},
)


def plot_reliability(path, series, title):
    """Save one reliability diagram with an identity line.

    Data curves are solid. Color and marker shape distinguish the strata.
    The dashed line is only the perfect-calibration reference.
    """
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.plot(
        [0, 1],
        [0, 1],
        color="0.55",
        linestyle="--",
        linewidth=1.0,
        label="Perfect calibration",
    )
    for index, item in enumerate(series):
        if not item["rel_conf"]:
            continue
        plot_style = RELIABILITY_STYLES[index % len(RELIABILITY_STYLES)]
        ax.plot(
            item["rel_conf"],
            item["rel_acc"],
            color=plot_style["color"],
            linestyle="-",
            marker=plot_style["marker"],
            markersize=5,
            linewidth=1.8,
            label="%s (ECE = %.3f)" % (item["label"], item["ece"]),
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Mean detector confidence")
    ax.set_ylabel("Accuracy (3D IoU >= 0.7)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.text(
        0.5,
        0.012,
        "PointPillars predictions after post-processing score >= %.1f"
        % SCORE_THRESHOLD,
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_score_hist(path, series, title):
    """Save normalized step histograms for the three bins of one axis.

    Each group is normalized independently to unit area. Every outline is a
    solid line; color is what distinguishes the strata.
    """
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    bins = np.linspace(0.0, 1.0, 21)
    for index, item in enumerate(series):
        if not item["scores"]:
            continue
        plot_style = HISTOGRAM_STYLES[index % len(HISTOGRAM_STYLES)]
        ax.hist(
            item["scores"],
            bins=bins,
            density=True,
            histtype="step",
            color=plot_style["color"],
            linestyle="-",
            linewidth=1.8,
            label="%s (n = %d)" % (item["label"], item["n_pred"]),
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Detector confidence")
    ax.set_ylabel("Normalized density")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.text(
        0.5,
        0.012,
        "Each curve has unit area; predictions shown after score >= %.1f"
        % SCORE_THRESHOLD,
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Gallery drawing. Each panel is a plain dict built by the gallery driver.
#
# camera panel: {"kind": "camera", "image": HxWx3, "crop": (u0, v0, u1, v1),
#                "uv": (N, 2), "range": (N,), "highlight_uv": (M, 2) or None,
#                "box_uv": [(8, 2), ...], "title": str}
# bev panel:    {"kind": "bev", "center": (x, y), "xyz": (N, 3),
#                "boxes": [(box7, style), ...], "title": str}
# style is one of "original", "returned", "gt", "placebo".
# ---------------------------------------------------------------------------

BOX_STYLE = {
    "original": {"color": "black", "linestyle": "--", "linewidth": 1.4},
    "returned": {"color": "red", "linestyle": "-", "linewidth": 1.4},
    "gt": {"color": "limegreen", "linestyle": "-", "linewidth": 1.2},
    "placebo": {"color": "darkorange", "linestyle": "--", "linewidth": 1.4},
}


def _draw_camera(ax, panel, range_norm, cmap):
    """Draw one camera crop with range-colored lidar points and projected boxes."""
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
    """Draw one bird's-eye panel with height-colored points and box outlines."""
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
    # Draw every panel; short rows leave their trailing axes blank.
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
    # Colorbars sit in a right margin; they split the height when both kinds appear.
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
