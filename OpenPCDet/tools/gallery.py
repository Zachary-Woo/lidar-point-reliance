"""Qualitative gallery on the PointPillars Car run (gallery stage).

The retention Car run is the population. Gallery entries are drawn from it
by the locked rules in point_reliance/gallery_rules.py, not by looking at
pictures. Nothing here trains, edits a Velodyne file, or overwrites
result.pkl or any retention file. No table mean changes this stage.

Run the parts in this order:

    python -m point_reliance.gallery_rules   # numpy self-test, seconds
    python gallery.py --part select          # definitions + seeded draw, CPU, no forwards
    python gallery.py --part describe        # shell / under-box point counts, CPU, no forwards
    python gallery.py --part forward         # interior f=0, 0.5, 1 per entry, GPU, about 72 forwards
    python gallery.py --part render          # gallery and scene PNGs, CPU
    python gallery.py --part report          # audits, index, summary, copy

select writes definitions.txt and selection.csv. Both are
locks: a later run that would change either one stops instead.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from point_reliance import runtime

# pcdet reads a git commit at import time from the current directory, so
# this stage changes into tools/ before any pcdet or torch-backed import.
# Relative paths on the command line therefore resolve from OpenPCDet/tools.
runtime.enter_tools_dir()

import matplotlib.image as mpimg  # noqa: E402
import torch  # noqa: E402

from point_reliance import gallery_rules as wg  # noqa: E402
from point_reliance.association import associate, car_boxes_full  # noqa: E402
from point_reliance.audits import check_f0_forward  # noqa: E402
from point_reliance.bins import RANGE_LABELS  # noqa: E402
from point_reliance.config import ASSOC_IOU, POINTPILLARS, SEED, SURVIVAL_SCORE  # noqa: E402
from point_reliance.detector import load_runtime  # noqa: E402
from point_reliance.edits import edit_condition, interior_index, target_interior  # noqa: E402
from point_reliance.errors import GalleryStop, RunStop  # noqa: E402
from point_reliance.kitti_io import (  # noqa: E402
    box_from_row,
    cached_cloud_current_frame,
    index_infos,
    load_pickle,
    non_dontcare_gt,
    read_detection_rows,
)
from point_reliance.paths import (  # noqa: E402
    DEFAULT_CALIB,
    DEFAULT_CFG,
    DEFAULT_CKPT,
    DEFAULT_DATA_ROOT,
    DEFAULT_DETECTION_CSV,
    DEFAULT_IMAGES,
    DEFAULT_INFOS,
    DEFAULT_RESULT,
    DEFAULT_RETENTION_DIR,
    DEFAULT_VELODYNE,
    results_dir,
    stage_output_dir,
)
from point_reliance.plotting import render_rows  # noqa: E402
from point_reliance.results_io import (  # noqa: E402
    append_row,
    atomic_write,
    file_has_rows,
    open_append_writer,
    parse_sidecar_identities,
    read_locked_rows,
    read_result_rows,
    write_csv_atomic,
)
from point_reliance.stamps import WITH_RESULTS_KEYS, StampWording, check_stamp_file, current_stamps  # noqa: E402
from point_reliance.targets import retention_eligible_targets  # noqa: E402

REPRO_TOL = 0.01
EXPECTED_TARGETS = 11125
EVAL_BATCH_SIZE = POINTPILLARS.eval_batch_size
EMPTY_OBSTACLES = np.zeros((0, 7), dtype=np.float32)
FRACTION_LABELS = tuple("%.2f" % f for f in wg.GALLERY_FRACTIONS)
GALLERY_RANGE_LIMITS = (5.0, 60.0)  # camera color scale for every gallery panel

# The three example cars already in the supplement. Same frames and
# predictions as the current captions. The placebo figure is the near car.
SCENES = (("scene_near", "006853", 5), ("scene_far", "007169", 6))
PLACEBO_SCENE = ("scene_placebo", "006853", 5)

PARTS = ("select", "describe", "forward", "render", "report")

SELECTION_COLUMNS = [
    "status",
    "category",
    "slot",
    "token",
    "frame_id",
    "pred_idx",
    "range_bin",
    "num_points_bin",
    "size_bin",
    "score_before",
    "num_points_before",
    "gt_iou",
    "gt_match07",
    "w7_f1_best_iou",
    "w7_f1_best_score",
    "w7_f1_retained",
    "reason",
]
DESCRIPTOR_ROW_COLUMNS = [
    "frame_id",
    "pred_idx",
    "range_bin",
    "group",
    "num_points_before",
    "shell_points",
    "under_points",
    "interior_outside_shell",
    "gt_iou",
    "gt_match07",
]
DESCRIPTOR_TABLE_COLUMNS = [
    "group",
    "range_bin",
    "n",
    "gt_match07_share",
    "median_interior_points",
    "median_shell_points",
    "median_under_points",
]
FORWARD_COLUMNS = [
    "frame_id",
    "pred_idx",
    "fraction",
    "region_points",
    "num_removed",
    "best_iou",
    "best_score",
    "survived_iou05",
    "retained",
    "w7_best_iou",
    "w7_best_score",
    "repro_ok",
    "car_boxes",
]
INDEX_COLUMNS = [c for c in SELECTION_COLUMNS if c not in ("status", "reason")] + [
    "%s_f%s" % (field, label)
    for label in FRACTION_LABELS
    for field in ("rerun_iou", "rerun_score")
] + ["image"]
GROUPS = ("A: score >= 0.5", "returned, score < 0.5", "missed")

DEFAULT_OUTPUT = stage_output_dir("gallery")
DEFAULT_COPY = results_dir("gallery")

NAMES = {
    "definitions": "definitions.txt",
    "selection": "selection.csv",
    "descriptor_rows": "descriptor_rows.csv",
    "descriptors": "descriptors.csv",
    "stamps": "input_stamps.json",
    "forwards": "forwards.csv",
    "index": "gallery_index.csv",
    "summary": "summary.txt",
}
COPY_KEYS = ("definitions", "selection", "descriptors", "index", "summary")

STAMP_WORDING = StampWording(
    changed="%s changed since the gallery baseline",
    mismatch="input stamp mismatch",
    unchanged="checkpoint, result.pkl, retention CSV, and %d Velodyne files unchanged",
    unrecorded="no input baseline recorded",
    indent_json=False,
)


# ---------------------------------------------------------------------------
# Arguments and small file helpers
# ---------------------------------------------------------------------------


def parse_args():
    """Parse the part to run and the locked input and output paths."""
    parser = argparse.ArgumentParser(description="Qualitative gallery")
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--result-pkl", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--infos-pkl", type=Path, default=DEFAULT_INFOS)
    parser.add_argument("--detection-csv", type=Path, default=DEFAULT_DETECTION_CSV)
    parser.add_argument("--retention-dir", type=Path, default=DEFAULT_RETENTION_DIR)
    parser.add_argument("--velodyne-dir", type=Path, default=DEFAULT_VELODYNE)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--calib-dir", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--cfg-file", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--copy-dir", type=Path, default=DEFAULT_COPY)
    return parser.parse_args()


def out_path(args, key):
    """Output file for one NAMES key."""
    return Path(args.output_dir) / NAMES[key]


def image_dir(args):
    """Folder for the rendered PNGs."""
    return Path(args.output_dir) / "images"


def write_csv(path, columns, rows):
    """Atomically write LF rows; missing keys are blank."""
    write_csv_atomic(path, columns, rows)


def read_csv(path, columns):
    """Rows of one gallery CSV. Missing or empty file returns []."""
    name = Path(path).name
    return read_locked_rows(
        path,
        columns,
        "%s header does not match the locked columns" % name,
        "%s has a row with the wrong width" % name,
        error=GalleryStop,
    )


def fmt(value, digits=6):
    """Fixed-point text, or empty for None."""
    return "" if value is None else ("%.*f" % (digits, float(value)))


def entry_key(row):
    """(frame_id, pred_idx) of a target or a CSV row."""
    return (row["frame_id"], int(row["pred_idx"]))


# ---------------------------------------------------------------------------
# Inputs shared by every part
# ---------------------------------------------------------------------------


class Inputs:
    """Detection-table targets, retention rows, and KITTI infos. Loaded once per part."""

    def __init__(self, args, need_infos=True):
        """Load and check the retention population and its interior f=1 rows."""
        detection_rows = read_detection_rows(args.detection_csv)
        targets, _stats = retention_eligible_targets(detection_rows)
        if len(targets) != EXPECTED_TARGETS:
            raise GalleryStop("retention target count %d" % len(targets))
        self.targets = targets
        self.target_by_key = {entry_key(t): t for t in targets}

        retention_dir = Path(args.retention_dir)
        summary = (retention_dir / "summary.txt").read_text(encoding="utf-8")
        if "decision: correctness passed" not in summary.splitlines():
            raise GalleryStop("retention summary is not 'decision: correctness passed'")
        self.retention = {}
        for row in read_result_rows(retention_dir / "results.csv"):
            key = (row["frame_id"], int(row["pred_idx"]), row["condition"], row["fraction"])
            if key in self.retention:
                raise GalleryStop("duplicate retention row %s" % (key,))
            self.retention[key] = row
        self.f1_rows = []
        for target in targets:
            key = entry_key(target) + ("interior", "1.00")
            if key not in self.retention:
                raise GalleryStop("retention interior f=1 row missing for %s pred %d" % entry_key(target))
            self.f1_rows.append(self.retention[key])

        self.info_by_id = index_infos(load_pickle(args.infos_pkl)) if need_infos else None

    def retention_row(self, frame_id, pred_idx, condition, label):
        """One retention result row."""
        return self.retention[(frame_id, int(pred_idx), condition, label)]


def gt_fields(target):
    """Detection-table GT IoU text and whether it reaches the gallery match bar."""
    gt_iou = float(target["iou_3d"])
    return "%.6f" % gt_iou, "true" if gt_iou >= wg.GT_MATCH_IOU else "false"


def load_calib(args, frame_id):
    """Parsed KITTI calib file of one frame."""
    path = Path(args.calib_dir) / ("%s.txt" % frame_id)
    return wg.parse_calib_text(path.read_text(encoding="utf-8"))


def image_shape(inputs, frame_id):
    """(height, width) of one frame's left camera image."""
    return tuple(int(v) for v in inputs.info_by_id[frame_id]["image"]["image_shape"][:2])


# ---------------------------------------------------------------------------
# Definitions and selection (no forwards)
# ---------------------------------------------------------------------------


def definitions_text(inputs, cands):
    """The locked definitions text. A later run that would change it stops."""
    lines = [
        "Gallery definitions",
        "population: the %d retention PointPillars Car targets, interior removal, random strategy" % EXPECTED_TARGETS,
        "retention settings unchanged: seed %d, association bar %.2f, survival score %.2f" % (SEED, ASSOC_IOU, SURVIVAL_SCORE),
        "categories (retention interior row at fraction 1):",
    ]
    for category in wg.CATEGORIES:
        lines.append("  %s: %s" % (category, wg.CATEGORY_TEXT[category]))
    lines += [
        "a box can be a candidate in more than one category; it is drawn per category",
        "order: sha256(\"%d|gallery|<category>|<frame_id>|<pred_idx>\") hex digest, lowest first" % SEED,
        "counts: A %d per range bin; B %d across all ranges; C %d per range bin"
        % (wg.PER_RANGE_BIN["A"], wg.TOTAL_ANY_RANGE["B"], wg.PER_RANGE_BIN["C"]),
        "skip rule: an entry is skipped only if its image or calib file is missing or the box does not"
        " project into the camera image; the next token is taken and the skip is logged",
        "gallery fractions: %s, interior removal with the retention draw token" % ", ".join(FRACTION_LABELS),
        "rerun check: best_iou and best_score within %.2f of the retention row, f=0 also passes the pilot check" % REPRO_TOL,
        "ground-truth match: detection-table iou_3d >= %.2f" % wg.GT_MATCH_IOU,
        "descriptors (all targets, no forwards):",
        "  groups: %s" % "; ".join(GROUPS),
        "  shell points: points in the predicted box with each horizontal face pushed out %.1f m"
        " (l + %.1f, w + %.1f, same z and height), minus the interior points" % (wg.SHELL_MARGIN_M, 2 * wg.SHELL_MARGIN_M, 2 * wg.SHELL_MARGIN_M),
        "  under points: points in the box footprint from the box bottom down %.1f m" % wg.UNDER_DEPTH_M,
        "  point test: points_in_boxes_cpu on the full cloud, the detection-table path",
        "  reported: n, ground-truth match share, medians of interior, shell, and under points, by group and range bin",
        "  descriptive only; no causal claim",
        "drawing:",
        "  camera panel: left color image, crop %.1fx the projected box, at least %d x %d px half-size,"
        " points colored by horizontal range, %s, %.0f to %.0f m"
        % (wg.CAM_PAD, wg.CAM_MIN_HALF_PX[0], wg.CAM_MIN_HALF_PX[1], wg.RANGE_CMAP, GALLERY_RANGE_LIMITS[0], GALLERY_RANGE_LIMITS[1]),
        "  BEV panels: %.0f m square on the box center, forward up, points colored by lidar height %s,"
        " %.1f to %.1f m" % (2 * wg.BEV_HALF_M, wg.HEIGHT_CMAP, wg.BEV_Z_RANGE[0], wg.BEV_Z_RANGE[1]),
        "  boxes: original predicted (black dashed), returned box at IoU >= 0.5 (red), ground-truth Cars (green)",
        "  body candidate figure: the first A entry in each range bin and the first C entry, by slot order",
        "scene figures redrawn: %s, and %s (placebo region of the near car)"
        % (", ".join("%s %s pred %d" % s for s in SCENES), PLACEBO_SCENE[0]),
        "candidate counts:",
    ]
    lines.extend(wg.candidate_count_lines(cands, RANGE_LABELS))
    return "\n".join(lines) + "\n"


def ensure_locked_text(path, text, label):
    """Write text once; a later different text stops the run."""
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise GalleryStop("%s exists and differs; the %s is locked" % (path.name, label))
        return "unchanged"
    atomic_write(path, text)
    return "written"


def drawable_check(args, inputs):
    """Return a function giving the skip reason for one candidate, or empty."""

    def check(row):
        """Skip reason: missing image or calib, or a box outside the image."""
        frame_id = row["frame_id"]
        if not (Path(args.image_dir) / ("%s.png" % frame_id)).exists():
            return "image_2 file missing"
        if not (Path(args.calib_dir) / ("%s.txt" % frame_id)).exists():
            return "calib file missing"
        target = inputs.target_by_key[entry_key(row)]
        extent = wg.projected_box_extent(box_from_row(target), load_calib(args, frame_id), image_shape(inputs, frame_id))
        if extent is None:
            return "box does not project into the camera image"
        return ""

    return check


def selection_rows(inputs, chosen, skipped):
    """Selection CSV rows: chosen entries first, then logged skips."""
    rows = []
    for status, items in (("chosen", chosen), ("skipped", skipped)):
        for item in items:
            row = item["row"]
            target = inputs.target_by_key[entry_key(row)]
            gt_iou, gt_match = gt_fields(target)
            rows.append(
                {
                    "status": status,
                    "category": item["category"],
                    "slot": item.get("slot", ""),
                    "token": item["token"],
                    "frame_id": row["frame_id"],
                    "pred_idx": row["pred_idx"],
                    "range_bin": row["range_bin"],
                    "num_points_bin": row["num_points_bin"],
                    "size_bin": row["size_bin"],
                    "score_before": row["score_before"],
                    "num_points_before": row["num_points_before"],
                    "gt_iou": gt_iou,
                    "gt_match07": gt_match,
                    "w7_f1_best_iou": row["best_iou"],
                    "w7_f1_best_score": row["best_score"],
                    "w7_f1_retained": row["retained"],
                    "reason": item.get("reason", ""),
                }
            )
    return rows


def build_selection(args, inputs):
    """Candidates per category and the seeded selection rows."""
    cands = wg.candidates(inputs.f1_rows, RANGE_LABELS)
    chosen, skipped = wg.draw_slots(cands, RANGE_LABELS, drawable_check(args, inputs))
    return cands, selection_rows(inputs, chosen, skipped)


def run_select(args):
    """Write or confirm the locked definitions and selection."""
    wg.self_test()
    inputs = Inputs(args)
    cands, rows = build_selection(args, inputs)
    note = ensure_locked_text(out_path(args, "definitions"), definitions_text(inputs, cands), "definitions file")
    print("definitions %s" % note, flush=True)
    path = out_path(args, "selection")
    if path.exists():
        if read_csv(path, SELECTION_COLUMNS) != rows:
            raise GalleryStop("%s exists and a fresh draw differs; the selection is locked" % path.name)
        print("selection unchanged", flush=True)
    else:
        write_csv(path, SELECTION_COLUMNS, rows)
        print("selection written", flush=True)
    chosen = [r for r in rows if r["status"] == "chosen"]
    for category in wg.CATEGORIES:
        print("  %s chosen %d" % (category, sum(1 for r in chosen if r["category"] == category)), flush=True)
    print("  skipped %d" % sum(1 for r in rows if r["status"] == "skipped"), flush=True)
    print("  unique boxes to forward %d" % len({entry_key(r) for r in chosen}), flush=True)


def chosen_entries(args):
    """Chosen selection rows. Stops unless select has run."""
    rows = read_csv(out_path(args, "selection"), SELECTION_COLUMNS)
    if not rows:
        raise GalleryStop("run --part select first")
    if not out_path(args, "definitions").exists():
        raise GalleryStop("definitions file missing; run --part select first")
    return [r for r in rows if r["status"] == "chosen"]


# ---------------------------------------------------------------------------
# Descriptors (no forwards)
# ---------------------------------------------------------------------------


def group_of(f1_row):
    """Descriptor group of one interior f=1 row."""
    if f1_row["survived_score05"] == "true":
        return GROUPS[0]
    if f1_row["survived_iou05"] == "true":
        return GROUPS[1]
    return GROUPS[2]


def descriptor_table(rows):
    """Group by range-bin descriptor medians, including an all-ranges row."""
    out = []
    for group in GROUPS:
        for label in RANGE_LABELS + ("all ranges",):
            cell = [r for r in rows if r["group"] == group and (label == "all ranges" or r["range_bin"] == label)]
            n = len(cell)
            share = None if n == 0 else sum(1 for r in cell if r["gt_match07"] == "true") / float(n)
            out.append(
                {
                    "group": group,
                    "range_bin": label,
                    "n": str(n),
                    "gt_match07_share": fmt(share, 3),
                    "median_interior_points": fmt(wg.median_or_blank([int(r["num_points_before"]) for r in cell]), 1),
                    "median_shell_points": fmt(wg.median_or_blank([int(r["shell_points"]) for r in cell]), 1),
                    "median_under_points": fmt(wg.median_or_blank([int(r["under_points"]) for r in cell]), 1),
                }
            )
    return out


def run_describe(args):
    """Shell and under-box point counts for every target. No forwards."""
    chosen_entries(args)  # definitions must be locked first
    inputs = Inputs(args, need_infos=False)
    clouds = {}
    rows = []
    started = time.perf_counter()
    for index, (target, f1) in enumerate(zip(inputs.targets, inputs.f1_rows), start=1):
        points = cached_cloud_current_frame(clouds, args.velodyne_dir, target["frame_id"])
        inside = target_interior(points, target)
        xyz = points[:, 0:3]
        box = box_from_row(target)
        shell = interior_index(xyz, wg.shell_box(box))
        under = interior_index(xyz, wg.under_box(box))
        gt_iou, gt_match = gt_fields(target)
        rows.append(
            {
                "frame_id": target["frame_id"],
                "pred_idx": str(int(target["pred_idx"])),
                "range_bin": target["range_bin"],
                "group": group_of(f1),
                "num_points_before": str(int(target["num_points_in_box"])),
                "shell_points": str(int(np.setdiff1d(shell, inside).size)),
                "under_points": str(int(under.size)),
                "interior_outside_shell": str(int(np.setdiff1d(inside, shell).size)),
                "gt_iou": gt_iou,
                "gt_match07": gt_match,
            }
        )
        if index % 500 == 0:
            print("described %d / %d  %.0f s" % (index, len(inputs.targets), time.perf_counter() - started), flush=True)
    write_csv(out_path(args, "descriptor_rows"), DESCRIPTOR_ROW_COLUMNS, rows)
    write_csv(out_path(args, "descriptors"), DESCRIPTOR_TABLE_COLUMNS, descriptor_table(rows))
    print("descriptors written for %d targets" % len(rows), flush=True)


# ---------------------------------------------------------------------------
# Forwards (GPU)
# ---------------------------------------------------------------------------


def check_stamps(args, record_if_missing):
    """Return (note, failures). The forward part records the baseline."""
    now = current_stamps(
        args.result_pkl,
        args.ckpt,
        args.velodyne_dir,
        retention_results=Path(args.retention_dir) / "results.csv",
    )
    return check_stamp_file(
        out_path(args, "stamps"),
        now,
        WITH_RESULTS_KEYS,
        STAMP_WORDING,
        record_if_missing=record_if_missing,
    )


def repro_ok(best_score, best_iou, reference):
    """True when a rerun matches its retention row within REPRO_TOL."""
    if abs(float(best_iou) - float(reference["best_iou"] or 0.0)) > REPRO_TOL:
        return False
    if (best_score is None) != (reference["best_score"] == ""):
        return False
    if best_score is not None and abs(float(best_score) - float(reference["best_score"])) > REPRO_TOL:
        return False
    return True


def run_forward(args):
    """Interior f=0, 0.5, 1 for every chosen box. Stops on the first mismatch."""
    chosen = chosen_entries(args)
    note, failures = check_stamps(args, record_if_missing=True)
    print(note, flush=True)
    if failures:
        raise GalleryStop("; ".join(failures))
    inputs = Inputs(args)
    path = out_path(args, "forwards")
    done = {(r["frame_id"], int(r["pred_idx"]), r["fraction"]) for r in read_csv(path, FORWARD_COLUMNS)}
    entries = sorted({entry_key(r) for r in chosen})
    print("boxes %d, finished cells %d of %d" % (len(entries), len(done), len(entries) * len(FRACTION_LABELS)), flush=True)
    detector = load_runtime(args.infos_pkl, args.cfg_file, args.data_root, args.ckpt, EVAL_BATCH_SIZE)
    handle, writer = open_append_writer(path, FORWARD_COLUMNS, file_has_rows(path))
    forwarded = 0
    started = time.perf_counter()
    try:
        for frame_id, pred_idx in entries:
            pending = [
                (f, label)
                for f, label in zip(wg.GALLERY_FRACTIONS, FRACTION_LABELS)
                if (frame_id, pred_idx, label) not in done
            ]
            if not pending:
                continue
            target = inputs.target_by_key[(frame_id, pred_idx)]
            points = cached_cloud_current_frame({}, args.velodyne_dir, frame_id)
            inside = target_interior(points, target)
            calib = detector.calib(frame_id)
            box = box_from_row(target)
            for fraction, label in pending:
                if fraction == 0.0:
                    modified, region_points, n_removed = points, int(inside.size), 0
                else:
                    modified, region_points, n_removed = edit_condition(
                        points, target, "interior", fraction, inside, EMPTY_OBSTACLES
                    )
                pred_dict = detector.forward(frame_id, modified)
                forwarded += 1
                best_score, best_iou, survived = associate(pred_dict, box, calib)
                if fraction == 0.0:
                    check_f0_forward(target, best_score, best_iou, survived)
                reference = inputs.retention_row(frame_id, pred_idx, "interior", label)
                ok = repro_ok(best_score, best_iou, reference)
                retained = 0.0 if not survived else float("%.6f" % best_score) / float(target["score"])
                row = {
                    "frame_id": frame_id,
                    "pred_idx": str(pred_idx),
                    "fraction": label,
                    "region_points": str(region_points),
                    "num_removed": str(n_removed),
                    "best_iou": fmt(best_iou),
                    "best_score": fmt(best_score),
                    "survived_iou05": "true" if survived else "false",
                    "retained": fmt(retained),
                    "w7_best_iou": reference["best_iou"],
                    "w7_best_score": reference["best_score"],
                    "repro_ok": "true" if ok else "false",
                    "car_boxes": json.dumps(car_boxes_full(pred_dict, box, calib), separators=(",", ":")),
                }
                append_row(handle, writer, row)
                print(
                    "%s pred %d f=%s  iou %.3f  score %s  retention %s / %s  %s"
                    % (
                        frame_id,
                        pred_idx,
                        label,
                        best_iou,
                        fmt(best_score, 3) or "-",
                        reference["best_iou"],
                        reference["best_score"] or "-",
                        "ok" if ok else "MISMATCH",
                    ),
                    flush=True,
                )
                if not ok:
                    raise GalleryStop("%s pred %d f=%s does not reproduce its retention row" % (frame_id, pred_idx, label))
    finally:
        handle.flush()
        handle.close()
        del detector
        torch.cuda.empty_cache()
    note, failures = check_stamps(args, record_if_missing=False)
    print(note, flush=True)
    if failures:
        raise GalleryStop("; ".join(failures))
    print("forwarded %d new cells in %.0f s" % (forwarded, time.perf_counter() - started), flush=True)


# ---------------------------------------------------------------------------
# Rendering (CPU)
# ---------------------------------------------------------------------------


def read_image(args, frame_id):
    """Left color image of one frame."""
    return mpimg.imread(str(Path(args.image_dir) / ("%s.png" % frame_id)))


def projected_cloud(xyz, calib, shape):
    """Image coordinates and horizontal range of points in front of the camera and in the image."""
    uv, depth = wg.lidar_to_image(xyz, calib)
    keep = (depth > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
    return uv[keep], np.hypot(xyz[keep, 0], xyz[keep, 1]), keep


def gt_car_boxes(inputs, frame_id):
    """Ground-truth Car boxes of one frame (lidar frame)."""
    gt = non_dontcare_gt(inputs.info_by_id[frame_id]["annos"])
    return [np.asarray(b, dtype=np.float32) for b in np.asarray(gt["boxes_lidar"]).reshape(-1, 7)]


def cell_title(fraction_label, row):
    """Title of one BEV panel: points left and the returned score / IoU."""
    left = int(row["region_points"]) - int(row["num_removed"])
    head = "f=%s, %d interior pts left" % (fraction_label, left)
    if row["survived_iou05"] == "true":
        return "%s\nscore %.2f, IoU %.2f" % (head, float(row["best_score"]), float(row["best_iou"]))
    return "%s\nno box at IoU 0.5 (best %.2f)" % (head, float(row["best_iou"]))


def returned_box(row):
    """Highest-IoU returned Car box of one forward row, or None on a miss."""
    if row["survived_iou05"] != "true":
        return None
    boxes = json.loads(row["car_boxes"])
    best = max(boxes, key=lambda b: b[1])
    return np.asarray(best[2:9], dtype=np.float32)


def entry_panels(args, inputs, sel, cells):
    """One camera panel plus one BEV panel per gallery fraction."""
    frame_id, pred_idx = entry_key(sel)
    target = inputs.target_by_key[(frame_id, pred_idx)]
    points = cached_cloud_current_frame({}, args.velodyne_dir, frame_id)
    inside = target_interior(points, target)
    box = box_from_row(target)
    calib = load_calib(args, frame_id)
    shape = image_shape(inputs, frame_id)
    image = read_image(args, frame_id)
    uv, rng, _keep = projected_cloud(points[:, 0:3], calib, shape)
    extent = wg.projected_box_extent(box, calib, shape)
    corners_uv, _d = wg.lidar_to_image(wg.box_corners(box), calib)
    camera = {
        "kind": "camera",
        "image": image,
        "crop": wg.camera_crop(extent, shape),
        "uv": uv,
        "range": rng,
        "box_uv": [(corners_uv, "original")],
        "title": "%s pred %d, %.0f m, %d pts\nscore %.2f, %s"
        % (
            frame_id,
            pred_idx,
            float(target["range_m"]),
            int(target["num_points_in_box"]),
            float(target["score"]),
            # the detection table stores iou_3d 0 when no labelled Car matches at 0.5
            "GT IoU %.2f" % float(target["iou_3d"]) if target["gt_matched"] else "no GT Car at IoU 0.5",
        ),
    }
    panels = [camera]
    gts = gt_car_boxes(inputs, frame_id)
    for fraction, label in zip(wg.GALLERY_FRACTIONS, FRACTION_LABELS):
        row = cells[(frame_id, pred_idx, label)]
        if fraction == 0.0:
            cloud = points
        else:
            cloud, _r, _n = edit_condition(points, target, "interior", fraction, inside, EMPTY_OBSTACLES)
        boxes = [(g, "gt") for g in gts] + [(box, "original")]
        rbox = returned_box(row)
        if rbox is not None:
            boxes.append((rbox, "returned"))
        panels.append(
            {
                "kind": "bev",
                "center": (float(box[0]), float(box[1])),
                "xyz": cloud[:, 0:3],
                "boxes": boxes,
                "title": cell_title(label, row),
            }
        )
    return panels


def safe_name(text):
    """Filename-safe version of a slot label."""
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text).strip("_")


def scene_panels(args, inputs, frame_id, pred_idx):
    """The three camera panels of the existing near / far figures."""
    target = inputs.target_by_key[(frame_id, pred_idx)]
    points = cached_cloud_current_frame({}, args.velodyne_dir, frame_id)
    inside = target_interior(points, target)
    calib = load_calib(args, frame_id)
    shape = image_shape(inputs, frame_id)
    image = read_image(args, frame_id)
    crop = wg.camera_crop(wg.projected_box_extent(box_from_row(target), calib, shape), shape)
    panels, ranges = [], []
    edits = (
        ("Original", None, None),
        ("Interior removed", "interior", inputs.retention_row(frame_id, pred_idx, "interior", "1.00")),
        ("Object points only", "context", inputs.retention_row(frame_id, pred_idx, "context", "1.00")),
    )
    for title, condition, reference in edits:
        if condition is None:
            cloud = points
            score_line = "score %.2f" % float(target["score"])
        else:
            cloud, _r, _n = edit_condition(points, target, condition, 1.0, inside, EMPTY_OBSTACLES)
            score_line = "score %.2f" % float(reference["score_after"]) if reference["survived_iou05"] == "true" else "no associated box"
        uv, rng, _keep = projected_cloud(cloud[:, 0:3], calib, shape)
        in_crop = (uv[:, 0] >= crop[0]) & (uv[:, 0] < crop[2]) & (uv[:, 1] >= crop[1]) & (uv[:, 1] < crop[3])
        ranges.extend(rng[in_crop].tolist())
        panels.append({"kind": "camera", "image": image, "crop": crop, "uv": uv, "range": rng, "title": "%s\n%s" % (title, score_line)})
    limits = (min(ranges), max(ranges)) if ranges else GALLERY_RANGE_LIMITS
    return panels, limits


def placebo_box_for(args, frame_id, pred_idx):
    """Placebo box and point count of one target from the retention sidecar."""
    identities = parse_sidecar_identities(Path(args.retention_dir) / "sidecar.txt")
    for fields in identities:
        if fields[0] == frame_id and int(fields[1]) == int(pred_idx):
            if fields[7] != "applied":
                raise GalleryStop("%s pred %d has no placebo placement" % (frame_id, pred_idx))
            return np.asarray([float(v) for v in fields[9:16]], dtype=np.float32), int(fields[8])
    raise GalleryStop("%s pred %d is not in the retention sidecar" % (frame_id, pred_idx))


def placebo_panel(args, inputs, frame_id, pred_idx):
    """One camera panel with the placebo region's points highlighted."""
    target = inputs.target_by_key[(frame_id, pred_idx)]
    points = cached_cloud_current_frame({}, args.velodyne_dir, frame_id)
    calib = load_calib(args, frame_id)
    shape = image_shape(inputs, frame_id)
    pbox, ppoints = placebo_box_for(args, frame_id, pred_idx)
    region = interior_index(points[:, 0:3], pbox)
    if int(region.size) != ppoints:
        raise GalleryStop("placebo region has %d points, sidecar says %d" % (region.size, ppoints))
    reference = inputs.retention_row(frame_id, pred_idx, "placebo", "1.00")
    score_line = "score %.2f" % float(reference["score_after"]) if reference["survived_iou05"] == "true" else "no associated box"
    extent = wg.projected_box_extent(box_from_row(target), calib, shape)
    pextent = wg.projected_box_extent(pbox, calib, shape)
    crop = wg.camera_crop(extent, shape, extra=pextent)
    uv, rng, _keep = projected_cloud(points[:, 0:3], calib, shape)
    huv, _hr, _hk = projected_cloud(points[region, 0:3], calib, shape)
    in_crop = (uv[:, 0] >= crop[0]) & (uv[:, 0] < crop[2]) & (uv[:, 1] >= crop[1]) & (uv[:, 1] < crop[3])
    panel = {
        "kind": "camera",
        "image": read_image(args, frame_id),
        "crop": crop,
        "uv": uv,
        "range": rng,
        "highlight_uv": huv,
        "highlight_label": "Placebo points",
        "title": "Placebo region, %d points\n%s" % (ppoints, score_line),
    }
    limits = (float(rng[in_crop].min()), float(rng[in_crop].max())) if np.any(in_crop) else GALLERY_RANGE_LIMITS
    return panel, limits


def run_render(args):
    """Entry PNGs, category composites, the body figure, and the scene figures."""
    chosen = chosen_entries(args)
    inputs = Inputs(args)
    cells = {(r["frame_id"], int(r["pred_idx"]), r["fraction"]): r for r in read_csv(out_path(args, "forwards"), FORWARD_COLUMNS)}
    for sel in chosen:
        for label in FRACTION_LABELS:
            if entry_key(sel) + (label,) not in cells:
                raise GalleryStop("forward cell missing for %s pred %d f=%s; run --part forward" % (entry_key(sel) + (label,)))
    out = image_dir(args)
    (out / "entries").mkdir(parents=True, exist_ok=True)
    rows_by_slot = {}
    for sel in chosen:
        panels = entry_panels(args, inputs, sel, cells)
        rows_by_slot[sel["slot"]] = panels
        name = "%s_%s_%s.png" % (safe_name(sel["slot"]), sel["frame_id"], sel["pred_idx"])
        render_rows([panels], out / "entries" / name, GALLERY_RANGE_LIMITS)
        print("drew %s" % name, flush=True)

    def composite(slots, filename):
        """Stack the entry rows of these slots into one figure."""
        rows = [rows_by_slot[s] for s in slots]
        if rows:
            render_rows(rows, out / filename, GALLERY_RANGE_LIMITS, row_labels=slots)
            print("drew %s (%d rows)" % (filename, len(rows)), flush=True)

    slots = [s["slot"] for s in chosen]
    for category in ("A", "C"):
        for label in RANGE_LABELS:
            composite([s for s in slots if s.startswith("%s|%s|" % (category, label))], "gallery_%s_%s.png" % (category, safe_name(label)))
    composite([s for s in slots if s.startswith("B|")], "gallery_B.png")
    body = []
    for label in RANGE_LABELS:
        first = [s for s in slots if s.startswith("A|%s|" % label)]
        body.extend(first[:1])
    body.extend([s for s in slots if s.startswith("C|")][:1])
    composite(body, "gallery_body.png")

    for name, frame_id, pred_idx in SCENES:
        panels, limits = scene_panels(args, inputs, frame_id, pred_idx)
        render_rows([panels], out / ("%s.png" % name), limits)
        print("drew %s.png" % name, flush=True)
    panel, limits = placebo_panel(args, inputs, PLACEBO_SCENE[1], PLACEBO_SCENE[2])
    render_rows([[panel]], out / ("%s.png" % PLACEBO_SCENE[0]), limits)
    print("drew %s.png" % PLACEBO_SCENE[0], flush=True)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def run_report(args):
    """Re-check the locks, rerun audit, descriptors, and images; write index and summary."""
    lines = ["Gallery summary", ""]
    failures = []
    inputs = Inputs(args)
    chosen = chosen_entries(args)

    cands, fresh = build_selection(args, inputs)
    if fresh != read_csv(out_path(args, "selection"), SELECTION_COLUMNS):
        failures.append("a fresh draw does not reproduce %s" % NAMES["selection"])
    if definitions_text(inputs, cands) != out_path(args, "definitions").read_text(encoding="utf-8"):
        failures.append("%s does not match the current rules" % NAMES["definitions"])
    lines.append("selection and definitions reproduced: %s" % ("yes" if not failures else "NO"))
    lines.append("")
    lines.append("Candidates and entries")
    for category in wg.CATEGORIES:
        counts = ", ".join("%s %d" % (label, len(cands[category][label])) for label in RANGE_LABELS)
        lines.append("%s candidates: %s" % (category, counts))
    for category in wg.CATEGORIES:
        rows = [r for r in chosen if r["category"] == category]
        lines.append("%s chosen: %d, of them ground-truth IoU >= %.1f: %d" % (category, len(rows), wg.GT_MATCH_IOU, sum(1 for r in rows if r["gt_match07"] == "true")))
    sel_all = read_csv(out_path(args, "selection"), SELECTION_COLUMNS)
    skipped = [r for r in sel_all if r["status"] == "skipped"]
    lines.append("skipped: %d" % len(skipped))
    lines.extend("  skipped %s %s pred %s: %s" % (r["category"], r["frame_id"], r["pred_idx"], r["reason"]) for r in skipped)

    lines += ["", "Rerun check"]
    cells = {(r["frame_id"], int(r["pred_idx"]), r["fraction"]): r for r in read_csv(out_path(args, "forwards"), FORWARD_COLUMNS)}
    entries = sorted({entry_key(r) for r in chosen})
    missing = [k + (l,) for k in entries for l in FRACTION_LABELS if k + (l,) not in cells]
    bad = [k for k, r in cells.items() if r["repro_ok"] != "true"]
    if missing:
        failures.append("%d forward cells missing" % len(missing))
    if bad:
        failures.append("%d forward cells do not reproduce the retention run" % len(bad))
    diffs = [
        max(abs(float(r["best_iou"]) - float(r["w7_best_iou"] or 0)), abs(float(r["best_score"] or 0) - float(r["w7_best_score"] or 0)))
        for r in cells.values()
    ]
    lines.append("boxes %d, cells %d of %d, mismatches %d, max difference %.4f"
                 % (len(entries), len(cells), len(entries) * len(FRACTION_LABELS), len(bad), max(diffs) if diffs else 0.0))
    note, stamp_failures = check_stamps(args, record_if_missing=False)
    failures.extend(stamp_failures)
    lines.append("inputs: %s" % note)

    lines += ["", "Descriptors (interior f=1 group by range; medians)"]
    table = read_csv(out_path(args, "descriptors"), DESCRIPTOR_TABLE_COLUMNS)
    if not table:
        failures.append("descriptor table missing; run --part describe")
    for r in table:
        lines.append(
            "%-22s %-10s n %5s  GT>=0.7 %5s  interior %6s  shell %6s  under %6s"
            % (r["group"], r["range_bin"], r["n"], r["gt_match07_share"], r["median_interior_points"], r["median_shell_points"], r["median_under_points"])
        )
    drows = read_csv(out_path(args, "descriptor_rows"), DESCRIPTOR_ROW_COLUMNS)
    if drows:
        lines.append("interior points outside the enlarged shell box (should be 0): %d" % sum(int(r["interior_outside_shell"]) for r in drows))

    lines += ["", "Images"]
    index_rows = []
    for sel in chosen:
        name = "%s_%s_%s.png" % (safe_name(sel["slot"]), sel["frame_id"], sel["pred_idx"])
        if not (image_dir(args) / "entries" / name).exists():
            failures.append("image missing: %s" % name)
        row = {c: sel[c] for c in INDEX_COLUMNS if c in sel}
        for label in FRACTION_LABELS:
            cell = cells.get(entry_key(sel) + (label,))
            row["rerun_iou_f%s" % label] = cell["best_iou"] if cell else ""
            row["rerun_score_f%s" % label] = cell["best_score"] if cell else ""
        row["image"] = "entries/" + name
        index_rows.append(row)
    write_csv(out_path(args, "index"), INDEX_COLUMNS, index_rows)
    pngs = sorted(p.name for p in image_dir(args).glob("*.png"))
    lines.append("composite and scene figures: %s" % ", ".join(pngs))
    for name in [s[0] for s in SCENES] + [PLACEBO_SCENE[0]]:
        if "%s.png" % name not in pngs:
            failures.append("scene figure missing: %s.png" % name)

    lines += ["", "correctness failures: %d" % len(failures)]
    lines.extend("failure: %s" % f for f in failures)
    lines.append("decision: INVALID" if failures else "decision: correctness passed")
    atomic_write(out_path(args, "summary"), "\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if failures:
        raise GalleryStop("report found %d failures" % len(failures))
    copy_outputs(args)


def copy_outputs(args):
    """Copy the concise files and the whole images folder to the results folder."""
    if args.copy_dir is None:
        return
    copy_dir = Path(args.copy_dir)
    if not copy_dir.parent.exists():
        print("skip copy; parent missing: %s" % copy_dir.parent, flush=True)
        return
    copy_dir.mkdir(parents=True, exist_ok=True)
    for key in COPY_KEYS:
        source = out_path(args, key)
        if source.exists():
            shutil.copy2(str(source), str(copy_dir / NAMES[key]))
    if image_dir(args).exists():
        shutil.copytree(str(image_dir(args)), str(copy_dir / "images"), dirs_exist_ok=True)
    print("copied outputs to %s" % copy_dir, flush=True)


def main():
    """Run one part. A locked-check stop returns exit code 2."""
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        {
            "select": run_select,
            "describe": run_describe,
            "forward": run_forward,
            "render": run_render,
            "report": run_report,
        }[args.part](args)
    except RunStop as exc:
        print("STOP: %s" % exc, flush=True)
        return 2
    print("part %s done in %.0f s" % (args.part, time.perf_counter() - started), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
