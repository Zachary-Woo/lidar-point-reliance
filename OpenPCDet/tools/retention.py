"""Full stratified retention run on the locked pilot metrics (retention stage).

Every eligible Car is forwarded under three in-memory edits: interior
removal, a matched-volume empty-region placebo, and removal of points
outside the box. This driver does not train, does not edit velodyne bins,
and does not overwrite result.pkl.

Long runs end every 20000 new forwards with exit code 75 so a shell loop
can restart the process; finished rows are kept and resumed.
"""

import argparse
from pathlib import Path

from point_reliance import runtime

# pcdet reads a git commit at import time from the current directory, so
# this stage changes into tools/ before any pcdet import. Relative paths on
# the command line therefore resolve from OpenPCDet/tools.
runtime.enter_tools_dir()

from point_reliance.audits import (  # noqa: E402
    applied_rows,
    audit_retention_csv_rules,
    confirm_detection_counts,
    confirm_harness_smoke,
    confirm_locked_artifacts,
    file_change_note,
)
from point_reliance.bins import POINT_LABELS, RANGE_LABELS, SIZE_LABELS, joint_census, joint_label  # noqa: E402
from point_reliance.config import (  # noqa: E402
    ASSOC_IOU,
    CONDITIONS,
    FRACTION_LABELS,
    MIN_POINTS,
    PLACEBO_MAX_M,
    POINTPILLARS,
    RESTART_EXIT_CODE,
    SCORE_FLOOR,
    SEED,
    SURVIVAL_SCORE,
)
from point_reliance.errors import RestartChunk, RunStop  # noqa: E402
from point_reliance.kitti_io import index_infos, load_pickle, read_detection_rows  # noqa: E402
from point_reliance.paths import (  # noqa: E402
    DEFAULT_BASELINE_SUMMARY,
    DEFAULT_CFG,
    DEFAULT_CKPT,
    DEFAULT_DATA_ROOT,
    DEFAULT_DETECTION_CSV,
    DEFAULT_HARNESS_DIR,
    DEFAULT_INFOS,
    DEFAULT_RESULT,
    DEFAULT_VELODYNE,
    DEFAULT_WALKED,
    results_dir,
    stage_output_dir,
)
from point_reliance.placebo import attach_placebos, self_check_counts_and_shifts  # noqa: E402
from point_reliance.results_io import (  # noqa: E402
    IDENTITY_COLUMNS,
    atomic_write,
    copy_outputs,
    parse_sidecar_identities,
    read_result_rows,
    result_finished_keys,
    retention_identity_record,
)
from point_reliance.runner import RunSpec, audit_f1_edits, run_forwards  # noqa: E402
from point_reliance.stamps import file_stamp, stamp_tree, velodyne_bin_paths  # noqa: E402
from point_reliance.tables import build_table_rows, marginal_lines, write_table  # noqa: E402
from point_reliance.targets import retention_eligible_targets  # noqa: E402

EVAL_BATCH_SIZE = POINTPILLARS.eval_batch_size

DEFAULT_OUTPUT = stage_output_dir("retention")
DEFAULT_COPY = results_dir("retention")
COPY_NAMES = (
    "results.csv",
    "sidecar.txt",
    "summary.txt",
    "table.csv",
)


def parse_args():
    """Parse CLI paths. Defaults are inside this repository."""
    parser = argparse.ArgumentParser(description="Stratified retention run")
    parser.add_argument("--result-pkl", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--infos-pkl", type=Path, default=DEFAULT_INFOS)
    parser.add_argument("--detection-csv", type=Path, default=DEFAULT_DETECTION_CSV)
    parser.add_argument("--walked-txt", type=Path, default=DEFAULT_WALKED)
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument("--harness-dir", type=Path, default=DEFAULT_HARNESS_DIR)
    parser.add_argument("--velodyne-dir", type=Path, default=DEFAULT_VELODYNE)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--cfg-file", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--copy-dir", type=Path, default=DEFAULT_COPY)
    parser.add_argument(
        "--draw-only",
        action="store_true",
        help="Write the sidecar and stop before any forward",
    )
    parser.add_argument(
        "--max-targets",
        type=int,
        default=None,
        help="Preflight only. Refuses the official output directory.",
    )
    return parser.parse_args()


def sidecar_text(targets, stats, max_targets):
    """Census, placebo rule, and one identity row per target."""
    lines = [
        "Retention sidecar",
        "seed: %d" % SEED,
        "fractions: %s" % ", ".join(FRACTION_LABELS),
        "conditions: %s" % ", ".join(CONDITIONS),
        "draw token: sha256(\"%d|<condition>|<frame_id>|<pred_idx>|<fraction>\")" % SEED,
        "num_removed: Python round(fraction * region_points), half even",
        "eval batch: %d. Only the target frame is edited." % EVAL_BATCH_SIZE,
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
        "order: frame_id, then pred_idx",
        "placebo: same length, width, height, yaw, and z",
        "placebo step: box width, lateral then longitudinal, positive then negative",
        "placebo lateral: (-sin yaw, cos yaw)",
        "placebo longitudinal: (cos yaw, sin yaw)",
        "placebo max distance m: %.1f" % PLACEBO_MAX_M,
        "placebo applied: %d" % stats["placebo_applied"],
        "placebo unavailable: %d" % stats["placebo_unavailable"],
        "max_targets: %s" % ("none" if max_targets is None else str(int(max_targets))),
        "joint counts:",
    ]
    for range_label in RANGE_LABELS:
        for point_label in POINT_LABELS:
            for size_label in SIZE_LABELS:
                key = (range_label, point_label, size_label)
                lines.append(
                    "  %s n=%d" % (joint_label(range_label, point_label, size_label), stats["joint_counts"][key])
                )
    lines.append("identity_table:")
    lines.append(",".join(IDENTITY_COLUMNS))
    for target in targets:
        fields = list(retention_identity_record(target))
        if len(fields) != len(IDENTITY_COLUMNS):
            raise RuntimeError("identity row width does not match the header")
        lines.append(",".join(fields))
    lines.append("")
    return "\n".join(lines)


def summary_text(stats, failures, applied, file_note, max_targets):
    """Correctness first. Rates are omitted when a check failed."""
    lines = [
        "Retention summary",
        "eligible: %d (score >= %.2f, num_points_in_box >= %d)"
        % (stats["eligible"], SCORE_FLOOR, MIN_POINTS),
        "eligible by range: %s"
        % ", ".join(
            "%s %d" % (label, stats["range_counts"][index])
            for index, label in enumerate(RANGE_LABELS)
        ),
        "eligible gt_matched: %d" % stats["eligible_matched"],
        "targets: %d" % stats["eligible"] if max_targets is None else "targets: %d (preflight)" % max_targets,
        "placebo applied: %d" % stats["placebo_applied"],
        "placebo unavailable: %d" % stats["placebo_unavailable"],
        "seed: %d" % SEED,
        "fractions: %s" % " ".join(FRACTION_LABELS),
        "conditions: %s" % " ".join(CONDITIONS),
        "association bar: %.2f" % ASSOC_IOU,
        "score survival threshold: %.2f" % SURVIVAL_SCORE,
        "eval batch size: %d" % EVAL_BATCH_SIZE,
        "definitions: locked by the pilot",
        "correctness:",
        "  failures: %d" % len(failures),
        "  %s" % file_note,
    ]
    for failure in failures:
        lines.append("  %s" % failure)
    if failures:
        lines.append("decision: INVALID")
        lines.append("")
        return "\n".join(lines)
    lines.append("decision: correctness passed")
    lines.extend(marginal_lines(applied))
    lines.append("joint rates: table.csv")
    lines.append("")
    return "\n".join(lines)


def write_stop_summary(output_dir, message):
    """Record an early stop without rate lines."""
    text = "\n".join(
        [
            "Retention summary",
            "decision: INVALID",
            "stopped: %s" % message,
            "",
        ]
    )
    atomic_write(Path(output_dir) / "summary.txt", text)


def refuse_preflight_on_official_dir(args):
    """A short run must not overwrite the official sidecar or CSV."""
    if args.max_targets is None:
        return
    if int(args.max_targets) <= 0:
        raise RuntimeError("max-targets must be positive")
    if Path(args.output_dir).resolve() == Path(DEFAULT_OUTPUT).resolve():
        raise RuntimeError("max-targets cannot write the official retention output directory")


def run_spec(args):
    """The PointPillars Car run: eval batch 4, Car obstacles from the detection table."""
    return RunSpec(
        velodyne_dir=args.velodyne_dir,
        infos_pkl=args.infos_pkl,
        cfg_file=args.cfg_file,
        data_root=args.data_root,
        ckpt=args.ckpt,
        batch_size=EVAL_BATCH_SIZE,
        obstacle_csv=args.detection_csv,
    )


def main():
    """Place the full eligible set, forward unfinished cells, then write the table."""
    args = parse_args()
    refuse_preflight_on_official_dir(args)
    self_check_counts_and_shifts()
    confirm_locked_artifacts(args)
    confirm_harness_smoke(args.harness_dir)
    rows = read_detection_rows(args.detection_csv)
    confirm_detection_counts(rows, args.walked_txt)
    infos = load_pickle(args.infos_pkl)
    targets, stats = retention_eligible_targets(rows)
    if args.max_targets is not None:
        targets = targets[: int(args.max_targets)]
    print("placing placebo boxes for %d targets" % len(targets), flush=True)
    applied, unavailable = attach_placebos(targets, rows, infos, args.velodyne_dir)
    stats["joint_counts"] = joint_census(targets)
    stats["placebo_applied"] = applied
    stats["placebo_unavailable"] = unavailable
    print(
        "targets %d  placebo applied %d  unavailable %d"
        % (len(targets), applied, unavailable),
        flush=True,
    )

    # An existing sidecar must name the same targets and placements as a fresh draw.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = output_dir / "sidecar.txt"
    results_path = output_dir / "results.csv"
    fresh = [retention_identity_record(target) for target in targets]
    if sidecar_path.exists():
        saved = parse_sidecar_identities(sidecar_path)
        if saved != fresh:
            raise ValueError("existing sidecar does not match the deterministic draw")
    atomic_write(sidecar_path, sidecar_text(targets, stats, args.max_targets))
    print("sidecar %s identities %d" % (sidecar_path, len(targets)), flush=True)
    if args.max_targets is None:
        copy_outputs(output_dir, args.copy_dir, COPY_NAMES)
    if args.draw_only:
        print("draw-only stop", flush=True)
        return

    existing = read_result_rows(results_path)
    done = result_finished_keys(existing)
    print("finished cells %d" % len(done), flush=True)
    print("stamping velodyne and result.pkl", flush=True)
    before_bins = stamp_tree(velodyne_bin_paths(args.velodyne_dir))
    before_result = file_stamp(args.result_pkl)
    print("stamp done, %d velodyne files" % len(before_bins), flush=True)
    spec = run_spec(args)
    try:
        forwarded = run_forwards(spec, targets, results_path, done)
        print("forwards this process %d" % forwarded, flush=True)
    except RestartChunk as exc:
        print("chunk stop: %s" % exc, flush=True)
        raise SystemExit(RESTART_EXIT_CODE)
    except RunStop as exc:
        write_stop_summary(output_dir, str(exc))
        if args.max_targets is None:
            copy_outputs(output_dir, args.copy_dir, COPY_NAMES)
        print("stopped: %s" % exc, flush=True)
        raise SystemExit(1)

    # Every cell is stored: audit the CSV, redo the f=1 edits, then aggregate.
    finished = read_result_rows(results_path)
    info_by_id = index_infos(infos)
    print("auditing fraction 1 deletes", flush=True)
    failures = []
    failures.extend(audit_retention_csv_rules(finished, targets))
    failures.extend(audit_f1_edits(spec, targets, info_by_id))
    after_bins = stamp_tree(velodyne_bin_paths(args.velodyne_dir))
    after_result = file_stamp(args.result_pkl)
    file_note, file_failures = file_change_note(before_bins, after_bins, before_result, after_result)
    failures.extend(file_failures)
    applied = applied_rows(finished) if not failures else []
    text = summary_text(stats, failures, applied, file_note, args.max_targets)
    atomic_write(output_dir / "summary.txt", text)
    if not failures:
        write_table(output_dir / "table.csv", build_table_rows(applied))
    if args.max_targets is None:
        copy_outputs(output_dir, args.copy_dir, COPY_NAMES)
    print(text, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
