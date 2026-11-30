"""PointPillars run for Pedestrian and Cyclist (per_class stage).

The Car table and the PV-RCNN comparison stay as they are. This driver
builds one metadata table per class from the saved PointPillars
result.pkl, locks class-specific volume cuts, then repeats the retention
edits. It does not train, does not edit Velodyne files, and does not
overwrite result.pkl.

Rerun the same command when the process exits 75. Finished cells are kept.

    python per_class.py --draw-only
    python per_class.py
    python per_class.py --class-name Pedestrian
"""

import argparse
import copy
import csv
import statistics
from pathlib import Path

import numpy as np

from point_reliance import runtime

# pcdet reads a git commit at import time from the current directory, so
# this stage changes into tools/ before any pcdet or torch-backed import.
# Relative paths on the command line therefore resolve from OpenPCDet/tools.
runtime.enter_tools_dir()

import torch  # noqa: E402

from point_reliance.audits import (  # noqa: E402
    applied_rows as select_applied_rows,
    audit_retention_csv_rules,
    check_f0_forward,
    confirm_detection_counts,
    confirm_locked_artifacts,
    target_has_pending,
)
from point_reliance.bins import (  # noqa: E402
    POINT_LABELS,
    RANGE_LABELS,
    annotate_class_row,
    assign_size_label,
    choose_volume_cuts,
    class_size_labels,
    format_m3,
    joint_census,
    joint_label,
    size_m3,
    volume_bin_counts,
)
from point_reliance.config import (  # noqa: E402
    ASSOC_IOU,
    CONDITIONS,
    DETECTOR_SCORE_THRESHOLD,
    EXPECTED_FRAMES,
    FRACTION_LABELS,
    MATCH_IOU_THRESH,
    MIN_POINTS,
    PER_CLASS_CLASSES,
    PER_CLASS_OFFICIAL_OVERLAP,
    PER_CLASS_PUBLISHED_AP_TOLERANCE,
    PER_CLASS_PUBLISHED_MODERATE_R11,
    POINTPILLARS,
    RESTART_AFTER_FORWARDS,
    RESTART_EXIT_CODE,
    SCORE_FLOOR,
    SEED,
    SURVIVAL_SCORE,
    VOLUME_STEPS,
)
from point_reliance.association import associate  # noqa: E402
from point_reliance.detections import process_frame  # noqa: E402
from point_reliance.detector import load_runtime  # noqa: E402
from point_reliance.edits import target_interior  # noqa: E402
from point_reliance.errors import PerClassStop, RestartChunk, RunStop  # noqa: E402
from point_reliance.kitti_eval import official_class_ap_text, parse_class_ap  # noqa: E402
from point_reliance.kitti_io import (  # noqa: E402
    box_from_row,
    count_class_predictions,
    index_infos,
    index_results,
    load_pickle,
    load_val_ids,
    load_velodyne,
    read_detection_rows,
    read_id_lines,
)
from point_reliance.paths import (  # noqa: E402
    DEFAULT_BASELINE_SUMMARY,
    DEFAULT_CFG,
    DEFAULT_CKPT,
    DEFAULT_DATA_ROOT,
    DEFAULT_DETECTION_CSV,
    DEFAULT_INFOS,
    DEFAULT_RESULT,
    DEFAULT_VAL_TXT,
    DEFAULT_VELODYNE,
    DEFAULT_WALKED,
    results_dir,
    stage_output_dir,
)
from point_reliance.placebo import (  # noqa: E402
    attach_placebos_with_obstacles,
    build_all_class_obstacles,
    self_check_counts_and_shifts,
)
from point_reliance.results_io import (  # noqa: E402
    AP_COLUMNS,
    IDENTITY_COLUMNS,
    atomic_write,
    copy_outputs as copy_named_outputs,
    float32_identity_record,
    float32_text,
    parse_sidecar_identities,
    read_result_rows,
    result_finished_keys,
    write_detection_csv,
)
from point_reliance.runner import RunSpec, audit_f1_edits, run_forwards  # noqa: E402
from point_reliance.seeds import class_condition_draw_seed, condition_draw_seed  # noqa: E402
from point_reliance.stamps import BASE_KEYS, StampWording, check_stamp_file, current_stamps  # noqa: E402
from point_reliance.tables import build_table_rows, marginal_lines, write_table  # noqa: E402

CLASSES = PER_CLASS_CLASSES
EVAL_BATCH_SIZE = POINTPILLARS.eval_batch_size

DEFAULT_OUTPUT = stage_output_dir("per_class")
DEFAULT_COPY = results_dir("per_class")
DEFINITIONS_NAME = "definitions.txt"
STAMP_NAME = "input_stamps.json"
COPY_NAMES = (
    DEFINITIONS_NAME,
    "pedestrian_summary.txt",
    "cyclist_summary.txt",
    "pedestrian_table.csv",
    "cyclist_table.csv",
    "pedestrian_sample.csv",
    "cyclist_sample.csv",
)

STAMP_WORDING = StampWording(
    changed="%s changed since the per-class baseline",
    mismatch="input stamp mismatch",
    unchanged="checkpoint, result.pkl, and %d Velodyne files unchanged",
    indent_json=False,
)

PLACEBO_BOX_FIELDS = (
    "placebo_x",
    "placebo_y",
    "placebo_z",
    "placebo_l",
    "placebo_w",
    "placebo_h",
    "placebo_yaw",
)


def parse_args():
    """Parse CLI paths. Defaults point at the locked PointPillars artifacts."""
    parser = argparse.ArgumentParser(description="Per-class Pedestrian and Cyclist run")
    parser.add_argument(
        "--class-name",
        choices=CLASSES + ("all",),
        default="all",
        help="One class, or all for Pedestrian then Cyclist.",
    )
    parser.add_argument("--result-pkl", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--infos-pkl", type=Path, default=DEFAULT_INFOS)
    parser.add_argument("--val-txt", type=Path, default=DEFAULT_VAL_TXT)
    parser.add_argument("--detection-csv", type=Path, default=DEFAULT_DETECTION_CSV)
    parser.add_argument("--walked-txt", type=Path, default=DEFAULT_WALKED)
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument("--velodyne-dir", type=Path, default=DEFAULT_VELODYNE)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--cfg-file", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--copy-dir", type=Path, default=DEFAULT_COPY)
    parser.add_argument(
        "--draw-only",
        action="store_true",
        help="Write metadata, volume cuts, and the sidecar, then stop before any forward.",
    )
    parser.add_argument(
        "--max-targets",
        type=int,
        default=None,
        help="Prefix of the eligible list. Refuses the official output directory.",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Check the volume rule and the draw seed, then exit.",
    )
    return parser.parse_args()


def slug(class_name):
    """Filename token for one KITTI class."""
    return class_name.lower()


def class_paths(output_dir, class_name):
    """Output paths for one class. The full CSVs stay in this directory."""
    root = Path(output_dir)
    token = slug(class_name)
    return {
        "metadata": root / ("%s_per_detection.csv" % token),
        "walked": root / ("%s_walked.txt" % token),
        "sample": root / ("%s_sample.csv" % token),
        "eval": root / ("%s_eval.txt" % token),
        "ap": root / ("%s_ap.csv" % token),
        "sidecar": root / ("%s_sidecar.txt" % token),
        "results": root / ("%s_results.csv" % token),
        "preflight": root / ("%s_preflight.txt" % token),
        "summary": root / ("%s_summary.txt" % token),
        "table": root / ("%s_table.csv" % token),
    }


def self_check_protocol():
    """Fail before any file is written if the per-class locks drifted."""
    spread = choose_volume_cuts([0.2 + (i * 0.1) for i in range(30)])
    if spread[:3] != (1.0, 3.0, 1.0) or min(spread[3]) <= 0:
        raise RuntimeError("spread volume cuts drifted: %s" % (spread,))
    tight = choose_volume_cuts([0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90, 1.00])
    if tight[:3] != (0.5, 1.0, 0.5) or min(tight[3]) <= 0:
        raise RuntimeError("tight volume cuts drifted: %s" % (tight,))
    try:
        choose_volume_cuts([1.0, 1.0, 1.0, 1.0])
    except PerClassStop:
        pass
    else:
        raise RuntimeError("identical volumes were given three bins")
    labels = class_size_labels(1.0, 3.0)
    if assign_size_label(0.99, 1.0, 3.0) != labels[0]:
        raise RuntimeError("volume below the low cut is not the small bin")
    if assign_size_label(1.0, 1.0, 3.0) != labels[1]:
        raise RuntimeError("the low cut is not in the middle bin")
    if assign_size_label(3.0, 1.0, 3.0) != labels[2]:
        raise RuntimeError("the high cut is not in the large bin")
    # The class name must change the seed, and must not reuse the Car seed.
    pedestrian = class_condition_draw_seed("Pedestrian", "interior", "000001", 2, 1.0)
    cyclist = class_condition_draw_seed("Cyclist", "interior", "000001", 2, 1.0)
    if pedestrian == cyclist:
        raise RuntimeError("class name is not part of the draw seed")
    car_seed = condition_draw_seed("interior", "000001", 2, 1.0)
    if pedestrian == car_seed:
        raise RuntimeError("per-class seed collided with the retention Car seed")
    # Placebo coordinates are stored as text and must round-trip float32.
    sample = np.float32(np.pi)
    text = float32_text(sample)
    restored = np.float32(float(text))
    if restored != sample or float32_text(restored) != text:
        raise RuntimeError("placebo coordinate text does not round-trip float32")
    draw = np.random.RandomState(SEED).uniform(-80.0, 80.0, size=64).astype(np.float32)
    for value in draw:
        text = float32_text(value)
        if np.float32(float(text)) != value:
            raise RuntimeError("placebo coordinate text does not round-trip %s" % text)
    self_check_counts_and_shifts()


def refuse_preflight_on_official_dir(args):
    """A short run must not overwrite the official sidecar or CSV."""
    if args.max_targets is None:
        return
    if int(args.max_targets) <= 0:
        raise PerClassStop("max-targets must be positive")
    if Path(args.output_dir).resolve() == Path(DEFAULT_OUTPUT).resolve():
        raise PerClassStop("max-targets cannot write the official per-class output directory")


def selected_classes(args):
    """Pedestrian first, then Cyclist, unless one class was requested."""
    if args.class_name == "all":
        return CLASSES
    return (args.class_name,)


# ---------------------------------------------------------------------------
# Metadata and AP
# ---------------------------------------------------------------------------


def validate_metadata(rows, walked_ids, val_ids, expected_rows, class_name):
    """Check the written table against the pickle. Do not apply the Car near-box rule."""
    if walked_ids != list(val_ids):
        raise PerClassStop("%s metadata walk is not the val split" % class_name)
    if len(rows) != int(expected_rows):
        raise PerClassStop(
            "%s metadata has %d rows, result.pkl has %d"
            % (class_name, len(rows), int(expected_rows))
        )
    seen = set()
    min_score = None
    for row in rows:
        identity = (row["frame_id"], int(row["pred_idx"]))
        if identity in seen:
            raise PerClassStop("%s duplicate metadata identity %s" % (class_name, identity))
        seen.add(identity)
        if row["num_points_in_box"] < 0:
            raise PerClassStop("%s negative interior count at %s" % (class_name, row["frame_id"]))
        score = float(row["score"])
        min_score = score if min_score is None else min(min_score, score)
        if row["gt_matched"]:
            if not (0.0 < float(row["iou_3d"]) <= 1.0 + 1.0e-6) or row["gt_idx"] == "":
                raise PerClassStop(
                    "%s matched row is incomplete at %s pred %s"
                    % (class_name, row["frame_id"], row["pred_idx"])
                )
        elif row["gt_idx"] != "" or abs(float(row["iou_3d"])) > 1.0e-12:
            raise PerClassStop(
                "%s unmatched row stores an IoU at %s pred %s"
                % (class_name, row["frame_id"], row["pred_idx"])
            )
    if min_score is not None and min_score < float(DETECTOR_SCORE_THRESHOLD) - 1.0e-6:
        raise PerClassStop(
            "%s metadata score %.4f is below the saved-output floor %.1f"
            % (class_name, min_score, DETECTOR_SCORE_THRESHOLD)
        )
    return {
        "rows": len(rows),
        "matched": sum(1 for row in rows if row["gt_matched"]),
        "min_score": min_score,
    }


def build_or_load_metadata(args, class_name, val_ids, result_by_id, info_by_id):
    """Build the per-detection table once. A later process only reloads it."""
    paths = class_paths(args.output_dir, class_name)
    expected = count_class_predictions(result_by_id, val_ids, class_name)
    if expected == 0:
        raise PerClassStop(
            "%s has no rows in result.pkl. Do not rerun test.py from this driver."
            % class_name
        )
    if not paths["metadata"].exists() or not paths["walked"].exists():
        rows = []
        walked = []
        print(
            "building %s metadata over %d frames, expected rows %d"
            % (class_name, len(val_ids), expected),
            flush=True,
        )
        for index, frame_id in enumerate(val_ids, start=1):
            walked.append(frame_id)
            rows.extend(
                process_frame(
                    frame_id,
                    result_by_id[frame_id],
                    info_by_id[frame_id],
                    args.velodyne_dir,
                    MATCH_IOU_THRESH,
                    class_name,
                )
            )
            if index % 200 == 0 or index == len(val_ids):
                print(
                    "metadata %s %d/%d frames, rows %d"
                    % (class_name, index, len(val_ids), len(rows)),
                    flush=True,
                )
        paths["metadata"].parent.mkdir(parents=True, exist_ok=True)
        write_detection_csv(paths["metadata"], rows)
        atomic_write(paths["walked"], "\n".join(walked) + "\n")
    rows = read_detection_rows(paths["metadata"])
    walked = read_id_lines(paths["walked"])
    report = validate_metadata(rows, walked, val_ids, expected, class_name)
    write_detection_csv(paths["sample"], rows[:50])
    print("%s metadata rows %d matched %d" % (class_name, report["rows"], report["matched"]), flush=True)
    return rows, report


def load_or_score_ap(args, class_name, val_ids, result_by_id, info_by_id):
    """Score the saved predictions once. Compare moderate AP@R11 with the zoo."""
    paths = class_paths(args.output_dir, class_name)
    published = PER_CLASS_PUBLISHED_MODERATE_R11[class_name]
    if paths["ap"].exists() and paths["eval"].exists():
        with paths["ap"].open("r", encoding="utf-8", newline="") as handle:
            loaded = list(csv.DictReader(handle))
        if len(loaded) != 1 or any(column not in loaded[0] for column in AP_COLUMNS):
            raise PerClassStop("%s cached AP file has the wrong shape" % class_name)
        ap = {column: float(loaded[0][column]) for column in AP_COLUMNS}
    else:
        gt_annos = [copy.deepcopy(info_by_id[frame_id]["annos"]) for frame_id in val_ids]
        dt_annos = [copy.deepcopy(result_by_id[frame_id]) for frame_id in val_ids]
        result_str = official_class_ap_text(gt_annos, dt_annos, class_name)
        ap = parse_class_ap(result_str, class_name, PerClassStop)
        paths["ap"].parent.mkdir(parents=True, exist_ok=True)
        with paths["ap"].open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=AP_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerow({column: "%.4f" % ap[column] for column in AP_COLUMNS})
        atomic_write(paths["eval"], result_str)
    difference = abs(float(ap["r11_moderate"]) - published)
    if difference > PER_CLASS_PUBLISHED_AP_TOLERANCE:
        raise PerClassStop(
            "%s moderate 3D AP@R11 %.4f differs from published %.2f by %.4f"
            % (class_name, ap["r11_moderate"], published, difference)
        )
    ap["published_moderate"] = published
    ap["difference"] = difference
    return ap


# ---------------------------------------------------------------------------
# Definitions file and volume cuts
# ---------------------------------------------------------------------------


def read_definition_blocks(path):
    """Return class blocks already stored in the shared definitions file."""
    path = Path(path)
    if not path.exists():
        return {}
    blocks = {}
    current = None
    buffer = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("class: "):
            if current is not None:
                blocks[current] = "\n".join(buffer).strip() + "\n"
            current = line.split("class: ", 1)[1].strip()
            buffer = [line]
        elif current is not None:
            buffer.append(line)
    if current is not None:
        blocks[current] = "\n".join(buffer).strip() + "\n"
    return blocks


def cuts_from_block(block, class_name):
    """Read a previously written volume cut. Missing fields stop the run."""
    low = None
    high = None
    step = None
    for line in block.splitlines():
        if line.startswith("volume_low_m3:"):
            low = float(line.split(":", 1)[1].strip())
        elif line.startswith("volume_high_m3:"):
            high = float(line.split(":", 1)[1].strip())
        elif line.startswith("volume_step_m3:"):
            step = float(line.split(":", 1)[1].strip())
    if low is None or high is None or high <= low:
        raise PerClassStop("%s definitions block has no usable volume cuts" % class_name)
    return low, high, step


def resolve_volume_cuts(class_name, volumes, stored, results_started):
    """Use the stored cuts once a result row exists. Otherwise use the rule."""
    computed = choose_volume_cuts(volumes)
    if stored is None:
        return computed
    same = abs(stored[0] - computed[0]) < 1.0e-9 and abs(stored[1] - computed[1]) < 1.0e-9
    if same:
        return computed
    counts = volume_bin_counts(volumes, stored[0], stored[1])
    if results_started:
        raise PerClassStop(
            "%s volume cuts are locked at %s and %s because result rows exist"
            % (class_name, format_m3(stored[0]), format_m3(stored[1]))
        )
    if min(counts) == 0:
        print("replacing an empty stored volume cut for %s" % class_name, flush=True)
        return computed
    print("keeping stored volume cuts for %s" % class_name, flush=True)
    return stored[0], stored[1], stored[2], counts


def protocol_header():
    """Shared definitions. Class blocks carry the volume cuts."""
    return "\n".join(
        [
            "Per-class definitions",
            "detector: PointPillars %s" % DEFAULT_CKPT.name,
            "config: tools/cfgs/kitti_models/pointpillar.yaml",
            "dataset: KITTI validation split, %d frames" % EXPECTED_FRAMES,
            "classes: Pedestrian and Cyclist, reported separately",
            "predictions: saved result.pkl, no new test.py run",
            "official 3D overlap: %.2f for Pedestrian and for Cyclist" % PER_CLASS_OFFICIAL_OVERLAP,
            "association overlap: %.2f to the original predicted box of the same class"
            % ASSOC_IOU,
            "eligibility: score >= %.2f and interior points >= %d" % (SCORE_FLOOR, MIN_POINTS),
            "ground-truth match: best 3D IoU to the same class at %.2f, not required"
            % MATCH_IOU_THRESH,
            "range bins: 0-20 m, 20-40 m, 40 m or farther",
            "interior-point bins: 0-19, 20-99, 100 or more",
            "car volume cuts are not used",
            "volume rule: coarsest step in %s m3 whose rounded one-third and two-thirds ranks leave three nonempty bins"
            % ", ".join(format_m3(step) for step in VOLUME_STEPS),
            "fractions: %s" % ", ".join(FRACTION_LABELS),
            "seed: %d" % SEED,
            'draw token: sha256("%d|<class>|<condition>|<frame_id>|<pred_idx>|<fraction>")' % SEED,
            "num_removed: Python round(fraction * region_points), half even",
            "eval batch size: %d" % EVAL_BATCH_SIZE,
            "conditions: interior, same-size empty-region placebo, context",
            "placebo obstacles: every predicted box and every non-DontCare ground-truth box",
            "retained confidence: score_after / score_before on association, otherwise 0",
            "score survival: association and score_after >= %.2f" % SURVIVAL_SCORE,
            "published moderate 3D AP@R11: Pedestrian %.2f, Cyclist %.2f"
            % (PER_CLASS_PUBLISHED_MODERATE_R11["Pedestrian"], PER_CLASS_PUBLISHED_MODERATE_R11["Cyclist"]),
            "AP@R40 is recorded and is not compared with the published R11 numbers",
            "",
        ]
    )


def class_block(class_name, ap, report, stats, cuts):
    """One class section, including the cuts that later forwards must keep."""
    low, high, step, counts = cuts
    labels = class_size_labels(low, high)
    volumes = stats["volumes"]
    lines = [
        "class: %s" % class_name,
        "official 3D overlap: %.2f" % PER_CLASS_OFFICIAL_OVERLAP,
        "published moderate 3D AP@R11: %.2f" % ap["published_moderate"],
        "reproduced 3D AP@R11 easy/moderate/hard: %.4f / %.4f / %.4f"
        % (ap["r11_easy"], ap["r11_moderate"], ap["r11_hard"]),
        "reproduced 3D AP@R40 easy/moderate/hard: %.4f / %.4f / %.4f"
        % (ap["r40_easy"], ap["r40_moderate"], ap["r40_hard"]),
        "moderate R11 absolute difference: %.4f" % ap["difference"],
        "prediction rows: %d" % report["rows"],
        "prediction rows matched at %.2f: %d" % (MATCH_IOU_THRESH, report["matched"]),
        "eligible: %d" % stats["eligible"],
        "eligible gt_matched: %d" % stats["eligible_matched"],
        "eligible by range: %s"
        % ", ".join(
            "%s %d" % (label, stats["range_counts"][index])
            for index, label in enumerate(RANGE_LABELS)
        ),
        "eligible by points: %s"
        % ", ".join(
            "%s %d" % (label, stats["point_counts"][index])
            for index, label in enumerate(POINT_LABELS)
        ),
        "volume_low_m3: %s" % format_m3(low),
        "volume_high_m3: %s" % format_m3(high),
        "volume_step_m3: %s" % format_m3(step) if step is not None else "volume_step_m3: ",
        "volume labels: %s" % " | ".join(labels),
        "eligible by volume: %s"
        % ", ".join("%s %d" % (label, counts[index]) for index, label in enumerate(labels)),
        "eligible volume min/median/max m3: %.4f / %.4f / %.4f"
        % (min(volumes), statistics.median(volumes), max(volumes)),
    ]
    return "\n".join(lines) + "\n"


def write_definitions(output_dir, blocks):
    """Rewrite the shared definitions file without dropping another class."""
    parts = [protocol_header()]
    for class_name in CLASSES:
        if class_name in blocks:
            parts.append(blocks[class_name].strip() + "\n")
    atomic_write(Path(output_dir) / DEFINITIONS_NAME, "\n".join(parts))


# ---------------------------------------------------------------------------
# Targets and sidecar
# ---------------------------------------------------------------------------


def per_class_eligible_targets(rows, low, high):
    """Score and interior filters only. Counts are recorded, not matched to Car."""
    kept = []
    for row in rows:
        if float(row["score"]) < SCORE_FLOOR or int(row["num_points_in_box"]) < MIN_POINTS:
            continue
        kept.append(row)
    if not kept:
        raise PerClassStop(
            "no row passed score >= %.2f and interior points >= %d" % (SCORE_FLOOR, MIN_POINTS)
        )
    targets = [annotate_class_row(row, low, high) for row in kept]
    targets.sort(key=lambda row: (row["frame_id"], int(row["pred_idx"])))
    seen = set()
    for target in targets:
        identity = (target["frame_id"], int(target["pred_idx"]))
        if identity in seen:
            raise PerClassStop("duplicate eligible identity %s" % (identity,))
        seen.add(identity)
    return targets, population_stats(targets, low, high)


def population_stats(targets, low, high):
    """Counts for the targets in this run. A max-targets prefix replaces the full census."""
    labels = class_size_labels(low, high)
    return {
        "eligible": len(targets),
        "eligible_matched": sum(1 for target in targets if target["gt_matched"]),
        "range_counts": tuple(
            sum(1 for target in targets if target["range_bin"] == label) for label in RANGE_LABELS
        ),
        "point_counts": tuple(
            sum(1 for target in targets if target["num_points_bin"] == label)
            for label in POINT_LABELS
        ),
        "size_counts": tuple(
            sum(1 for target in targets if target["size_bin"] == label) for label in labels
        ),
        "volumes": [float(target["size_m3"]) for target in targets],
    }


def sidecar_text(class_name, targets, stats, cuts, max_targets):
    """Census and placebo placements. A restart has to reproduce this text."""
    low, high, step, _counts = cuts
    labels = class_size_labels(low, high)
    lines = [
        "Per-class sidecar",
        "class: %s" % class_name,
        "seed: %d" % SEED,
        'draw token: sha256("%d|<class>|<condition>|<frame_id>|<pred_idx>|<fraction>")' % SEED,
        "fractions: %s" % ", ".join(FRACTION_LABELS),
        "conditions: %s" % ", ".join(CONDITIONS),
        "num_removed: Python round(fraction * region_points), half even",
        "eval batch: %d. Only the target frame is edited." % EVAL_BATCH_SIZE,
        "association class: %s" % class_name,
        "association bar: %.2f" % ASSOC_IOU,
        "survival score threshold: %.2f" % SURVIVAL_SCORE,
        "eligible filter: score >= %.2f and num_points_in_box >= %d" % (SCORE_FLOOR, MIN_POINTS),
        "eligible rows: %d" % stats["eligible"],
        "eligible by range: %s"
        % ", ".join(
            "%s %d" % (label, stats["range_counts"][index])
            for index, label in enumerate(RANGE_LABELS)
        ),
        "eligible gt_matched: %d" % stats["eligible_matched"],
        "volume_low_m3: %s" % format_m3(low),
        "volume_high_m3: %s" % format_m3(high),
        "volume_step_m3: %s" % ("" if step is None else format_m3(step)),
        "order: frame_id, then pred_idx",
        "placebo: same length, width, height, yaw, and z",
        "placebo obstacles: all predicted boxes and all non-DontCare ground-truth boxes",
        "placebo applied: %d" % stats["placebo_applied"],
        "placebo unavailable: %d" % stats["placebo_unavailable"],
        "max_targets: %s" % ("none" if max_targets is None else str(int(max_targets))),
        "joint counts:",
    ]
    for range_label in RANGE_LABELS:
        for point_label in POINT_LABELS:
            for size_label in labels:
                key = (range_label, point_label, size_label)
                lines.append(
                    "  %s n=%d"
                    % (joint_label(range_label, point_label, size_label), stats["joint_counts"][key])
                )
    lines.append("identity_table:")
    lines.append(",".join(IDENTITY_COLUMNS))
    text = "\n".join(lines) + "\n"
    identity_lines = []
    for target in targets:
        identity_lines.append(",".join(float32_identity_record(target)))
    return text + "\n".join(identity_lines) + "\n"


def require_sidecar_header(path, class_name, low, high):
    """Stop unless the sidecar names this class and these volume cuts. Returns parsed rows."""
    text = Path(path).read_text(encoding="utf-8")
    required = (
        "class: %s" % class_name,
        "volume_low_m3: %s" % format_m3(low),
        "volume_high_m3: %s" % format_m3(high),
    )
    missing = [line for line in required if line not in text.splitlines()]
    if missing:
        raise PerClassStop("existing sidecar does not match this class draw: %s" % missing)
    try:
        return parse_sidecar_identities(path)
    except ValueError as exc:
        raise PerClassStop("existing sidecar cannot be read: %s" % exc) from exc


def confirm_sidecar(path, class_name, targets, low, high):
    """Refuse a CSV whose sidecar was drawn with different bins or placements."""
    saved = require_sidecar_header(path, class_name, low, high)
    fresh = [float32_identity_record(target) for target in targets]
    if saved != fresh:
        raise PerClassStop("existing sidecar does not match the deterministic draw")


def restore_placebos(path, class_name, targets, low, high):
    """Load the locked placements. A restart does not search for them again."""
    saved = require_sidecar_header(path, class_name, low, high)
    if len(saved) != len(targets):
        raise PerClassStop("sidecar has %d rows and this draw has %d" % (len(saved), len(targets)))
    for saved_row, target in zip(saved, targets):
        record = dict(zip(IDENTITY_COLUMNS, saved_row))
        if record["frame_id"] != target["frame_id"] or int(record["pred_idx"]) != int(target["pred_idx"]):
            raise PerClassStop(
                "sidecar identity %s pred %s does not match the eligible list"
                % (record["frame_id"], record["pred_idx"])
            )
        if record["range_bin"] != target["range_bin"] or record["num_points_bin"] != target["num_points_bin"]:
            raise PerClassStop("sidecar bins changed for %s pred %s" % (record["frame_id"], record["pred_idx"]))
        if record["size_bin"] != target["size_bin"]:
            raise PerClassStop("sidecar volume bin changed for %s pred %s" % (record["frame_id"], record["pred_idx"]))
        if record["score"] != "%.6f" % float(target["score"]):
            raise PerClassStop("sidecar score changed for %s pred %s" % (record["frame_id"], record["pred_idx"]))
        if int(record["num_points_in_box"]) != int(target["num_points_in_box"]):
            raise PerClassStop(
                "sidecar interior count changed for %s pred %s" % (record["frame_id"], record["pred_idx"])
            )
        status = record["placebo_status"]
        if status == "applied":
            target["placebo_status"] = "applied"
            target["placebo_points"] = int(record["placebo_points"])
            target["placebo_box"] = np.asarray(
                [np.float32(record[field]) for field in PLACEBO_BOX_FIELDS], dtype=np.float32
            )
        elif status == "unavailable":
            if record["placebo_points"] != "" or any(record[field] != "" for field in PLACEBO_BOX_FIELDS):
                raise PerClassStop(
                    "unavailable sidecar row stores a box at %s pred %s"
                    % (record["frame_id"], record["pred_idx"])
                )
            target["placebo_status"] = "unavailable"
            target["placebo_points"] = None
            target["placebo_box"] = None
        else:
            raise PerClassStop("unknown placebo status %s" % status)
    # The restored placements must serialize back to the same identity rows.
    confirm_sidecar(path, class_name, targets, low, high)


def results_started(path):
    """True when any result row is on disk. Volume cuts are then locked."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return False
    return len(read_result_rows(path)) > 0


# ---------------------------------------------------------------------------
# Forwards: the shared run loop plus a live unmodified probe
# ---------------------------------------------------------------------------


def class_draw_seed(class_name):
    """Bind the class name into the per-class draw seed for the shared loop."""

    def draw_seed(condition, frame_id, pred_idx, fraction):
        """Per-class seed of one cell."""
        return class_condition_draw_seed(class_name, condition, frame_id, pred_idx, fraction)

    return draw_seed


def run_spec(args, class_name, obstacles):
    """The per-class run: batch 4, all-class obstacles, class-labelled stops."""
    return RunSpec(
        velodyne_dir=args.velodyne_dir,
        infos_pkl=args.infos_pkl,
        cfg_file=args.cfg_file,
        data_root=args.data_root,
        ckpt=args.ckpt,
        batch_size=EVAL_BATCH_SIZE,
        restart_after_forwards=RESTART_AFTER_FORWARDS,
        obstacle_by_frame=obstacles,
        class_name=class_name,
        label=class_name,
        draw_seed=class_draw_seed(class_name),
        edit_error=PerClassStop,
        f0_error=PerClassStop,
        interior_source="metadata",
    )


def probe_choices(targets):
    """One eligible target from each range bin that contains one."""
    chosen = []
    for label in RANGE_LABELS:
        for target in targets:
            if target["range_bin"] == label:
                chosen.append(target)
                break
    if not chosen:
        raise PerClassStop("no eligible target for the unmodified probe")
    return chosen


def preflight_is_current(path, targets):
    """True when this eligible set already has a passing batch-size-4 probe."""
    path = Path(path)
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    required = (
        "eval batch size: %d" % EVAL_BATCH_SIZE,
        "correctness failures: 0",
        "decision: correctness passed",
    )
    if any(line not in text.splitlines() for line in required):
        return False
    eligible = {(target["frame_id"], int(target["pred_idx"])) for target in targets}
    found = False
    for line in text.splitlines():
        if not line.startswith("probed:"):
            continue
        found = True
        parts = line.split()
        if len(parts) < 3:
            return False
        identity = (parts[1], int(parts[2]))
        if identity not in eligible:
            return False
    return found


def probe_unmodified(args, class_name, targets):
    """Live unmodified forwards before the edited run. Batch size stays 4."""
    paths = class_paths(args.output_dir, class_name)
    chosen = probe_choices(targets)
    if preflight_is_current(paths["preflight"], targets):
        print("%s unmodified probe already passed" % class_name, flush=True)
        return
    detector = load_runtime(args.infos_pkl, args.cfg_file, args.data_root, args.ckpt, EVAL_BATCH_SIZE)
    lines = [
        "Per-class unmodified probe",
        "class: %s" % class_name,
        "targets: %d" % len(chosen),
        "eval batch size: %d" % EVAL_BATCH_SIZE,
    ]
    failures = []
    for target in chosen:
        frame_id = target["frame_id"]
        points = load_velodyne(args.velodyne_dir, frame_id)
        try:
            target_interior(points, target, PerClassStop, "metadata")
            pred_dict = detector.forward(frame_id, points)
            calib = detector.calib(frame_id)
            best_score, best_iou, survived = associate(
                pred_dict, box_from_row(target), calib, class_name
            )
            check_f0_forward(
                target,
                best_score,
                best_iou,
                survived,
                class_name=class_name,
                label=class_name,
                error=PerClassStop,
            )
            lines.append(
                "probed: %s %d %s iou %.4f"
                % (frame_id, int(target["pred_idx"]), target["range_bin"], float(best_iou))
            )
        except RunStop as exc:
            failures.append(str(exc))
            lines.append(
                "probed: %s %d %s failed" % (frame_id, int(target["pred_idx"]), target["range_bin"])
            )
    lines.append("correctness failures: %d" % len(failures))
    if failures:
        lines.extend("failure: %s" % item for item in failures)
        lines.append("decision: INVALID")
    else:
        lines.append("decision: correctness passed")
    atomic_write(paths["preflight"], "\n".join(lines) + "\n")
    # Free the probe model before the run loop loads its own copy.
    del detector
    torch.cuda.empty_cache()
    if failures:
        raise PerClassStop("%s unmodified probe failed: %s" % (class_name, failures[0]))
    print("%s unmodified probe passed on %d targets" % (class_name, len(chosen)), flush=True)


def initialize_or_check_stamps(args):
    """Record the input stamps once, then compare them on every restart."""
    print("stamping velodyne, checkpoint, and result.pkl", flush=True)
    now = current_stamps(args.result_pkl, args.ckpt, args.velodyne_dir)
    return check_stamp_file(Path(args.output_dir) / STAMP_NAME, now, BASE_KEYS, STAMP_WORDING)


# ---------------------------------------------------------------------------
# Summary, copies, and the class driver
# ---------------------------------------------------------------------------


def summary_text(class_name, ap, stats, cuts, failures, applied, file_note, max_targets):
    """Correctness first. Rates are omitted when a check failed."""
    low, high, _step, counts = cuts
    labels = class_size_labels(low, high)
    lines = [
        "Per-class summary",
        "class: %s" % class_name,
        "detector: PointPillars",
        "3D AP@R11 easy/moderate/hard: %.4f / %.4f / %.4f"
        % (ap["r11_easy"], ap["r11_moderate"], ap["r11_hard"]),
        "published moderate 3D AP@R11: %.2f  absolute difference %.4f"
        % (ap["published_moderate"], ap["difference"]),
        "3D AP@R40 easy/moderate/hard: %.4f / %.4f / %.4f"
        % (ap["r40_easy"], ap["r40_moderate"], ap["r40_hard"]),
        "eligible: %d (score >= %.2f, interior points >= %d)"
        % (stats["eligible"], SCORE_FLOOR, MIN_POINTS),
        "eligible gt_matched: %d" % stats["eligible_matched"],
        "eligible by range: %s"
        % ", ".join(
            "%s %d" % (label, stats["range_counts"][index])
            for index, label in enumerate(RANGE_LABELS)
        ),
        "eligible by points: %s"
        % ", ".join(
            "%s %d" % (label, stats["point_counts"][index])
            for index, label in enumerate(POINT_LABELS)
        ),
        "volume cuts m3: %s, %s" % (format_m3(low), format_m3(high)),
        "eligible by volume: %s"
        % ", ".join("%s %d" % (label, counts[index]) for index, label in enumerate(labels)),
        "placebo applied: %d" % stats["placebo_applied"],
        "placebo unavailable: %d" % stats["placebo_unavailable"],
        "max_targets: %s" % ("none" if max_targets is None else str(int(max_targets))),
        "files: %s" % file_note,
        "correctness failures: %d" % len(failures),
    ]
    if failures:
        lines.append("decision: INVALID")
        lines.extend("failure: %s" % item for item in failures[:30])
        lines.append("")
        return "\n".join(lines)
    lines.append("decision: correctness passed")
    lines.extend(marginal_lines(applied, labels, per_class=True, error=PerClassStop))
    lines.append("")
    return "\n".join(lines)


def class_is_finished(paths, n_targets):
    """True when this class already has a passing summary and a complete CSV."""
    if not paths["results"].exists() or not paths["summary"].exists() or not paths["table"].exists():
        return False
    rows = read_result_rows(paths["results"])
    expected = n_targets * len(CONDITIONS) * len(FRACTION_LABELS)
    if len(rows) != expected:
        return False
    text = paths["summary"].read_text(encoding="utf-8")
    return "decision: correctness passed" in text.splitlines()


def copy_outputs(output_dir, copy_dir):
    """Copy the concise files. Full per-detection and per-forward CSVs stay put."""
    copy_named_outputs(output_dir, copy_dir, COPY_NAMES)


def write_stop_summary(paths, class_name, message):
    """Record an early stop without rate lines."""
    text = "\n".join(
        [
            "Per-class summary",
            "class: %s" % class_name,
            "decision: INVALID",
            "stopped: %s" % message,
            "",
        ]
    )
    atomic_write(paths["summary"], text)


def prepare_class(args, class_name, val_ids, result_by_id, info_by_id):
    """Metadata, AP, volume cuts, and the eligible list. No forwards."""
    paths = class_paths(args.output_dir, class_name)
    rows, report = build_or_load_metadata(args, class_name, val_ids, result_by_id, info_by_id)
    ap = load_or_score_ap(args, class_name, val_ids, result_by_id, info_by_id)
    volumes = [
        size_m3(row["box_l"], row["box_w"], row["box_h"])
        for row in rows
        if float(row["score"]) >= SCORE_FLOOR and int(row["num_points_in_box"]) >= MIN_POINTS
    ]
    # Cuts already written to the definitions file win once results exist.
    blocks = read_definition_blocks(Path(args.output_dir) / DEFINITIONS_NAME)
    stored = cuts_from_block(blocks[class_name], class_name) if class_name in blocks else None
    cuts = resolve_volume_cuts(class_name, volumes, stored, results_started(paths["results"]))
    targets, stats = per_class_eligible_targets(rows, cuts[0], cuts[1])
    labels = class_size_labels(cuts[0], cuts[1])
    if tuple(stats["size_counts"]) != tuple(cuts[3]):
        raise PerClassStop(
            "%s volume counts %s do not match the cut counts %s"
            % (class_name, stats["size_counts"], cuts[3])
        )
    if min(stats["size_counts"]) <= 0:
        raise PerClassStop("%s volume bins are %s; refusing an empty bin" % (class_name, labels))
    blocks[class_name] = class_block(class_name, ap, report, stats, cuts)
    write_definitions(args.output_dir, blocks)
    print(
        "%s eligible %d  volume cuts %s %s m3  bins %s"
        % (class_name, len(targets), format_m3(cuts[0]), format_m3(cuts[1]), stats["size_counts"]),
        flush=True,
    )
    return paths, ap, targets, stats, cuts


def run_class(args, class_name, val_ids, result_by_id, info_by_id):
    """One class from metadata through the audited table."""
    paths = class_paths(args.output_dir, class_name)
    try:
        _run_class(args, class_name, val_ids, result_by_id, info_by_id, paths)
    except RestartChunk:
        raise
    except (RunStop, ValueError) as exc:
        # Keep an audit summary if one was written; otherwise record the stop.
        existing = paths["summary"].read_text(encoding="utf-8") if paths["summary"].exists() else ""
        if "correctness failures:" not in existing:
            write_stop_summary(paths, class_name, str(exc))
            if args.max_targets is None:
                copy_outputs(args.output_dir, args.copy_dir)
        raise


def _run_class(args, class_name, val_ids, result_by_id, info_by_id, paths):
    """The class body. run_class records a stop if this raises before the audit summary."""
    _paths, ap, targets, stats, cuts = prepare_class(
        args, class_name, val_ids, result_by_id, info_by_id
    )
    if _paths != paths:
        raise PerClassStop("class paths changed during preparation")
    if args.max_targets is not None:
        targets = targets[: int(args.max_targets)]
        stats = population_stats(targets, cuts[0], cuts[1])
    if args.max_targets is None and class_is_finished(paths, len(targets)):
        print("%s already passed; leaving its table in place" % class_name, flush=True)
        copy_outputs(args.output_dir, args.copy_dir)
        return

    # Placebos: restore from the sidecar when it exists, else search and lock.
    obstacles = build_all_class_obstacles(targets, result_by_id, info_by_id)
    if paths["sidecar"].exists():
        print("restoring %s placebo boxes from the sidecar" % class_name, flush=True)
        restore_placebos(paths["sidecar"], class_name, targets, cuts[0], cuts[1])
        applied = sum(1 for target in targets if target["placebo_status"] == "applied")
        unavailable = len(targets) - applied
    else:
        print("placing placebo boxes for %d %s targets" % (len(targets), class_name), flush=True)
        applied, unavailable = attach_placebos_with_obstacles(targets, obstacles, args.velodyne_dir)
    stats["placebo_applied"] = applied
    stats["placebo_unavailable"] = unavailable
    stats["joint_counts"] = joint_census(targets, class_size_labels(cuts[0], cuts[1]), PerClassStop)
    estimated = (applied * 13) + (unavailable * 9)
    print(
        "%s placebo applied %d  unavailable %d  estimated forwards for a fresh run %d"
        % (class_name, applied, unavailable, estimated),
        flush=True,
    )
    if not paths["sidecar"].exists():
        atomic_write(
            paths["sidecar"], sidecar_text(class_name, targets, stats, cuts, args.max_targets)
        )
        confirm_sidecar(paths["sidecar"], class_name, targets, cuts[0], cuts[1])
    if args.max_targets is None:
        copy_outputs(args.output_dir, args.copy_dir)
    if args.draw_only:
        print("%s draw-only stop" % class_name, flush=True)
        return

    # Stamps before and after the live probe, then the resumable forwards.
    file_note, stamp_failures = initialize_or_check_stamps(args)
    if stamp_failures:
        raise PerClassStop("%s: %s" % (file_note, "; ".join(stamp_failures)))
    probe_unmodified(args, class_name, targets)
    file_note, stamp_failures = initialize_or_check_stamps(args)
    if stamp_failures:
        raise PerClassStop("%s after the probe: %s" % (file_note, "; ".join(stamp_failures)))

    spec = run_spec(args, class_name, obstacles)
    existing = read_result_rows(paths["results"])
    done = result_finished_keys(existing)
    print("%s finished cells %d" % (class_name, len(done)), flush=True)
    pending = any(target_has_pending(target, done) for target in targets)
    if pending:
        forwarded = run_forwards(spec, targets, paths["results"], done)
        print("%s forwards this process %d" % (class_name, forwarded), flush=True)
    else:
        print("%s has no pending cells" % class_name, flush=True)

    # Audit the stored rows and recompute every fraction-1 edit.
    file_note, stamp_failures = initialize_or_check_stamps(args)
    finished = read_result_rows(paths["results"])
    print("auditing %s" % class_name, flush=True)
    failures = list(stamp_failures)
    failures.extend(audit_retention_csv_rules(finished, targets))
    failures.extend(audit_f1_edits(spec, targets, info_by_id))
    applied_rows = select_applied_rows(finished) if not failures else []
    text = summary_text(
        class_name, ap, stats, cuts, failures, applied_rows, file_note, args.max_targets
    )
    atomic_write(paths["summary"], text)
    if not failures:
        write_table(paths["table"], build_table_rows(applied_rows, class_size_labels(cuts[0], cuts[1])))
    if args.max_targets is None:
        copy_outputs(args.output_dir, args.copy_dir)
    print(text, flush=True)
    if failures:
        raise PerClassStop("%s correctness failed" % class_name)


def main():
    """Prepare both classes, then forward whichever cells are still open."""
    args = parse_args()
    self_check_protocol()
    if args.self_check:
        print("per-class self-check passed", flush=True)
        return
    refuse_preflight_on_official_dir(args)
    if not Path(args.val_txt).exists():
        raise FileNotFoundError("val split missing: %s" % args.val_txt)
    confirm_locked_artifacts(args)
    car_rows = read_detection_rows(args.detection_csv)
    confirm_detection_counts(car_rows, args.walked_txt)
    val_ids = load_val_ids(args.val_txt)
    if len(val_ids) != EXPECTED_FRAMES:
        raise PerClassStop("val split has %d frames, expected %d" % (len(val_ids), EXPECTED_FRAMES))
    result_by_id = index_results(load_pickle(args.result_pkl))
    info_by_id = index_infos(load_pickle(args.infos_pkl))
    missing = [frame_id for frame_id in val_ids if frame_id not in result_by_id or frame_id not in info_by_id]
    if missing:
        raise PerClassStop("val frames missing from the saved predictions or infos, e.g. %s" % missing[:5])
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    print("per-class classes: %s" % ", ".join(selected_classes(args)), flush=True)
    try:
        for class_name in selected_classes(args):
            run_class(args, class_name, val_ids, result_by_id, info_by_id)
    except RestartChunk as exc:
        print("chunk stop: %s" % exc, flush=True)
        print("rerun the same command to continue", flush=True)
        raise SystemExit(RESTART_EXIT_CODE)
    except (RunStop, ValueError) as exc:
        print("stopped: %s" % exc, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
