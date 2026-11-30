"""Resumable forward loops shared by the long runs (GPU box only).

retention.py (PointPillars Car), cross_detector.py (PV-RCNN Car), and
per_class.py (PointPillars Pedestrian / Cyclist) all forward the same
cells: one unedited fraction-0 forward shared by the applied conditions,
then one edited forward per positive fraction and condition. What differs
between them is explicit in RunSpec: the detector files and eval batch
size, the class that association looks for, the draw-seed function, where
obstacle boxes come from, and how stops are labelled.

ablations.py has three loops of a different shape; PartRunner holds what
they share (model, one-frame caches, progress, and the restart chunk).

Imports torch and pcdet at the top through detector, edits, association.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch

from point_reliance.association import associate
from point_reliance.audits import (
    blank_metric_row,
    check_f0_forward,
    metric_row,
    status_for,
    target_has_pending,
)
from point_reliance.config import (
    CLASS_NAME,
    CONDITIONS,
    FRACTION_LABELS,
    FRACTIONS,
    RESTART_AFTER_FORWARDS,
)
from point_reliance.detector import load_runtime
from point_reliance.edits import edit_condition, region_size, target_interior
from point_reliance.errors import PilotStop, RestartChunk, RetentionStop, RunStop
from point_reliance.kitti_io import box_from_row, cached_cloud_current_frame, read_detection_rows
from point_reliance.placebo import car_frame_obstacles
from point_reliance.results_io import (
    RESULT_COLUMNS,
    append_row,
    file_has_rows,
    open_append_writer,
)
from point_reliance.seeds import condition_draw_seed, num_to_remove


@dataclass
class RunSpec:
    """Everything one condition run needs besides its target list.

    Detector: infos_pkl, cfg_file, data_root, ckpt, and batch_size (the
    test.py batch that wrote that detector's result.pkl).

    Obstacles: set obstacle_csv to the Car metadata table (every Car row of
    the frame plus the frame's Car ground truth), or obstacle_by_frame to a
    precomputed map (per-class run). Exactly one must be set.

    class_name: the class association looks for. label: put in front of
    stop messages and the restart message (the per-class run uses the
    class name; the Car runs leave it empty). draw_seed(condition,
    frame_id, pred_idx, fraction) seeds each delete. edit_error is raised
    by region-selection stops; interior_source names the metadata in the
    interior-count stop message.
    """

    velodyne_dir: Path
    infos_pkl: Path
    cfg_file: Path
    data_root: Path
    ckpt: Path
    batch_size: int
    restart_after_forwards: int = RESTART_AFTER_FORWARDS
    obstacle_csv: Optional[Path] = None
    obstacle_by_frame: Optional[dict] = None
    class_name: str = CLASS_NAME
    label: str = ""
    draw_seed: Callable = condition_draw_seed
    edit_error: type = RetentionStop
    f0_error: type = PilotStop
    interior_source: str = "detection-table"

    def validate(self):
        """Refuse an ambiguous obstacle source or a non-positive restart chunk."""
        if (self.obstacle_csv is None) == (self.obstacle_by_frame is None):
            raise ValueError("set exactly one of obstacle_csv and obstacle_by_frame")
        if int(self.restart_after_forwards) <= 0:
            raise ValueError("restart_after_forwards must be positive")
        if int(self.batch_size) <= 0:
            raise ValueError("batch_size must be positive")


class ObstacleSource:
    """Per-frame obstacle boxes for one RunSpec, computed once per frame."""

    def __init__(self, spec, info_by_id):
        """Read the Car metadata table now when the spec uses one."""
        self.spec = spec
        self.info_by_id = info_by_id
        self.cache = {}
        self.preds_by_frame = None
        if spec.obstacle_csv is not None:
            # Obstacles use every Car of the frame, not only eligible ones.
            self.preds_by_frame = {}
            for row in read_detection_rows(spec.obstacle_csv):
                self.preds_by_frame.setdefault(row["frame_id"], []).append(row)

    def boxes(self, frame_id):
        """Obstacle boxes of one frame. A precomputed map must contain the frame."""
        if self.spec.obstacle_by_frame is not None:
            if frame_id not in self.spec.obstacle_by_frame:
                raise self.spec.edit_error("missing obstacle boxes for %s" % frame_id)
            return self.spec.obstacle_by_frame[frame_id]
        if frame_id not in self.cache:
            self.cache[frame_id] = car_frame_obstacles(self.preds_by_frame, self.info_by_id, frame_id)
        return self.cache[frame_id]


def edit_cell(spec, points, target, condition, fraction, inside, obstacles):
    """One condition delete with the spec's seed and stop labelling."""
    return edit_condition(
        points,
        target,
        condition,
        fraction,
        inside,
        obstacles,
        draw_seed=spec.draw_seed,
        error=spec.edit_error,
        label=spec.label,
    )


def log_progress(started, forwarded, written, n_targets):
    """Print a pace line every 50 forwards."""
    if forwarded == 0 or forwarded % 50 != 0:
        return
    elapsed = time.perf_counter() - started
    rate = forwarded / elapsed
    print(
        "forwards %d  rows_written %d  targets %d  %.2f s/forward  elapsed %.0f s"
        % (forwarded, written, n_targets, 1.0 / rate, elapsed),
        flush=True,
    )


def run_forwards(spec, targets, results_path, done):
    """Forward unfinished cells and append one row per cell. Returns the forward count.

    Fraction 0 is one unedited forward shared by the applied conditions and
    must reproduce the saved box. An unavailable placebo writes blank rows
    with no forward. After spec.restart_after_forwards new forwards the
    loop raises RestartChunk once the current target is finished; every
    row is already flushed.
    """
    spec.validate()
    runtime = load_runtime(spec.infos_pkl, spec.cfg_file, spec.data_root, spec.ckpt, spec.batch_size)
    obstacle_source = ObstacleSource(spec, runtime.info_by_id)
    clouds = {}
    calib_by_frame = {}
    handle, writer = open_append_writer(results_path, RESULT_COLUMNS, file_has_rows(results_path))
    started = time.perf_counter()
    written = 0
    forwarded = 0
    try:
        for target in targets:
            if not target_has_pending(target, done):
                continue
            frame_id = target["frame_id"]
            pred_idx = int(target["pred_idx"])
            points = cached_cloud_current_frame(clouds, spec.velodyne_dir, frame_id)
            inside = target_interior(points, target, spec.edit_error, spec.interior_source)
            obstacles = obstacle_source.boxes(frame_id)
            if frame_id not in calib_by_frame:
                calib_by_frame[frame_id] = runtime.calib(frame_id)
            calib = calib_by_frame[frame_id]

            # An unavailable placebo is stored as blank rows, one per fraction.
            for fraction_label in FRACTION_LABELS:
                key = (frame_id, pred_idx, "placebo", fraction_label)
                if target["placebo_status"] == "unavailable" and key not in done:
                    append_row(
                        handle,
                        writer,
                        blank_metric_row(target, "placebo", fraction_label, "unavailable"),
                    )
                    done.add(key)
                    written += 1

            # Fraction 0: one unedited forward serves every pending condition.
            f0_conditions = []
            for condition in CONDITIONS:
                key = (frame_id, pred_idx, condition, FRACTION_LABELS[0])
                if key in done:
                    continue
                if condition == "placebo" and target["placebo_status"] != "applied":
                    continue
                f0_conditions.append(condition)
            if f0_conditions:
                pred_dict = runtime.forward(frame_id, points)
                forwarded += 1
                best_score, best_iou, survived = associate(
                    pred_dict, box_from_row(target), calib, spec.class_name
                )
                check_f0_forward(
                    target,
                    best_score,
                    best_iou,
                    survived,
                    class_name=spec.class_name,
                    label=spec.label,
                    error=spec.f0_error,
                )
                for condition in f0_conditions:
                    region_points = region_size(points, target, condition, inside)
                    if num_to_remove(region_points, 0.0) != 0:
                        message = "%s pred %d %s f=0 removed points" % (frame_id, pred_idx, condition)
                        if spec.label:
                            message = "%s %s" % (spec.label, message)
                        raise spec.edit_error(message)
                    row = metric_row(
                        target,
                        condition,
                        FRACTION_LABELS[0],
                        region_points,
                        0,
                        status_for(condition, target),
                        best_score,
                        best_iou,
                        survived,
                    )
                    append_row(handle, writer, row)
                    done.add((frame_id, pred_idx, condition, FRACTION_LABELS[0]))
                    written += 1
                log_progress(started, forwarded, written, len(targets))

            # Positive fractions: one edited forward per condition.
            for fraction, fraction_label in zip(FRACTIONS, FRACTION_LABELS):
                if float(fraction) == 0.0:
                    continue
                for condition in CONDITIONS:
                    key = (frame_id, pred_idx, condition, fraction_label)
                    if key in done:
                        continue
                    if condition == "placebo" and target["placebo_status"] != "applied":
                        continue
                    modified, region_points, n_removed = edit_cell(
                        spec, points, target, condition, fraction, inside, obstacles
                    )
                    pred_dict = runtime.forward(frame_id, modified)
                    forwarded += 1
                    best_score, best_iou, survived = associate(
                        pred_dict, box_from_row(target), calib, spec.class_name
                    )
                    row = metric_row(
                        target,
                        condition,
                        fraction_label,
                        region_points,
                        n_removed,
                        status_for(condition, target),
                        best_score,
                        best_iou,
                        survived,
                    )
                    append_row(handle, writer, row)
                    done.add(key)
                    written += 1
                    if forwarded % 500 == 0:
                        torch.cuda.empty_cache()
                    log_progress(started, forwarded, written, len(targets))
            if forwarded >= spec.restart_after_forwards:
                message = "forwarded %d new cells" % forwarded
                if spec.label:
                    message = "%s %s" % (spec.label, message)
                raise RestartChunk(message)
    finally:
        handle.flush()
        handle.close()
    return forwarded


def audit_f1_edits(spec, targets, info_by_id):
    """Recompute every fraction-1 delete from the original clouds.

    Returns failure lines; a stop raised by an edit becomes one line.
    """
    failures = []
    obstacle_source = ObstacleSource(spec, info_by_id)
    clouds = {}
    for target in targets:
        frame_id = target["frame_id"]
        points = cached_cloud_current_frame(clouds, spec.velodyne_dir, frame_id)
        try:
            obstacles = obstacle_source.boxes(frame_id)
        except RunStop:
            failures.append("missing obstacles for %s" % frame_id)
            continue
        try:
            inside = target_interior(points, target, spec.edit_error, spec.interior_source)
            for condition in CONDITIONS:
                if condition == "placebo" and target["placebo_status"] != "applied":
                    continue
                edit_cell(spec, points, target, condition, 1.0, inside, obstacles)
        except RunStop as exc:
            failures.append(str(exc))
    return failures


class PartRunner:
    """Shared runtime for one ablation forward part: model, clouds, calib, progress.

    Clouds and calibrations are cached for the current frame only, since
    targets arrive sorted by frame. The caller appends rows itself and calls
    wrote() after each one and maybe_restart() after each target.
    """

    def __init__(self, infos_pkl, cfg_file, data_root, ckpt, velodyne_dir, batch_size,
                 restart_after_forwards=RESTART_AFTER_FORWARDS):
        """Load the detector once and zero the counters."""
        self.runtime = load_runtime(infos_pkl, cfg_file, data_root, ckpt, batch_size)
        self.velodyne_dir = velodyne_dir
        self.restart_after_forwards = int(restart_after_forwards)
        self.clouds = {}
        self.calibs = {}
        self.forwarded = 0
        self.written = 0
        self.started = time.perf_counter()

    def cloud(self, frame_id):
        """Original cloud of one frame (one-frame cache)."""
        return cached_cloud_current_frame(self.clouds, self.velodyne_dir, frame_id)

    def calib_for(self, frame_id):
        """Calibration of one frame (one-frame cache)."""
        if frame_id not in self.calibs:
            self.calibs.clear()
            self.calibs[frame_id] = self.runtime.calib(frame_id)
        return self.calibs[frame_id]

    def forward(self, frame_id, points):
        """One forward inside the original eval batch. Frees CUDA cache every 500."""
        pred_dict = self.runtime.forward(frame_id, points)
        self.forwarded += 1
        if self.forwarded % 500 == 0:
            torch.cuda.empty_cache()
        return pred_dict

    def wrote(self, n_targets):
        """Count one appended row and print a pace line every 50 forwards."""
        self.written += 1
        log_progress(self.started, self.forwarded, self.written, n_targets)

    def maybe_restart(self):
        """Raise RestartChunk once this process has done its chunk of forwards."""
        if self.forwarded >= self.restart_after_forwards:
            raise RestartChunk("forwarded %d new cells" % self.forwarded)
