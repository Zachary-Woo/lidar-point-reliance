"""CSV columns, readers, writers, sidecar parsers, and results copies.

Every column list here is a locked header: resumable runs refuse a CSV
whose header differs. Writers keep the line terminator each output was
first written with (the detection and baseline tables use the csv module
default CRLF; every resumable CSV uses LF), so rewritten files stay
byte-identical.
"""

import csv
import os
import shutil
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Locked column lists
# ---------------------------------------------------------------------------

DETECTION_COLUMNS = [
    "frame_id",
    "pred_idx",
    "score",
    "box_x",
    "box_y",
    "box_z",
    "box_l",
    "box_w",
    "box_h",
    "box_yaw",
    "range_m",
    "num_points_in_box",
    "gt_matched",
    "gt_idx",
    "iou_3d",
]

GT_COLUMNS = [
    "frame_id",
    "gt_idx",
    "range_m",
    "num_points",
    "size_m3",
    "box_l",
    "box_w",
    "box_h",
    "range_bin",
    "num_points_bin",
    "size_bin",
]

AP_BIN_COLUMNS = [
    "axis",
    "bin",
    "n_gt",
    "ap_r11_easy",
    "ap_r11_moderate",
    "ap_r11_hard",
    "ap_r40_easy",
    "ap_r40_moderate",
    "ap_r40_hard",
]

CONFIDENCE_COLUMNS = [
    "axis",
    "bin",
    "n_pred",
    "n_matched_iou07",
    "mean_score",
    "median_score",
    "max_score",
    "ece",
]

SMOKE_COLUMNS = [
    "frame_id",
    "pred_idx",
    "slot",
    "fraction",
    "score_before",
    "num_points_before",
    "num_removed",
    "num_points_after",
    "outside_unchanged",
    "score_after",
    "iou_to_original",
    "survived_iou05",
    "n_deleted_in_fov",
]

PILOT_COLUMNS = [
    "frame_id",
    "pred_idx",
    "range_bin",
    "num_points_bin",
    "size_bin",
    "fraction",
    "score_before",
    "num_points_before",
    "num_removed",
    "best_iou",
    "best_score",
    "survived_iou05",
    "score_after",
    "retained",
    "survived_score05",
]

PILOT_IDENTITY_COLUMNS = [
    "frame_id",
    "pred_idx",
    "rank_token",
    "rank",
    "score",
    "range_m",
    "num_points_in_box",
    "size_m3",
    "range_bin",
    "num_points_bin",
    "size_bin",
    "gt_matched",
]

RESULT_COLUMNS = [
    "frame_id",
    "pred_idx",
    "range_bin",
    "num_points_bin",
    "size_bin",
    "condition",
    "fraction",
    "score_before",
    "num_points_before",
    "region_points",
    "num_removed",
    "placebo_status",
    "best_iou",
    "best_score",
    "survived_iou05",
    "score_after",
    "retained",
    "survived_score05",
]

TABLE_COLUMNS = [
    "condition",
    "stratum_type",
    "stratum",
    "fraction",
    "n",
    "mean_region_points",
    "mean_num_removed",
    "mean_retained",
    "score_survival_hits",
    "score_survival",
    "iou_survival_hits",
    "iou_survival",
]

IDENTITY_COLUMNS = [
    "frame_id",
    "pred_idx",
    "range_bin",
    "num_points_bin",
    "size_bin",
    "score",
    "num_points_in_box",
    "placebo_status",
    "placebo_points",
    "placebo_x",
    "placebo_y",
    "placebo_z",
    "placebo_l",
    "placebo_w",
    "placebo_h",
    "placebo_yaw",
]

PLACEBO_BOX_FIELDS = (
    "placebo_x",
    "placebo_y",
    "placebo_z",
    "placebo_l",
    "placebo_w",
    "placebo_h",
    "placebo_yaw",
)

AP_COLUMNS = (
    "r11_easy",
    "r11_moderate",
    "r11_hard",
    "r40_easy",
    "r40_moderate",
    "r40_hard",
)

COMPARISON_COLUMNS = (
    "detector",
    "architecture",
    "condition",
    "stratum_type",
    "stratum",
    "fraction",
    "n",
    "mean_retained",
    "score_survival",
    "iou_survival",
)

# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------


def bool_text(flag):
    """CSV bool spelling used by every table: true or false."""
    return "true" if flag else "false"


def score_text(score):
    """Six-decimal score, or an empty string when no box was returned."""
    if score is None:
        return ""
    return "%.6f" % float(score)


def float32_text(value):
    """Nine significant digits. This round-trips every finite float32 value."""
    return format(float(np.float32(value)), ".9g")


def write_text(path, text):
    """Write a UTF-8 text file, creating parents if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def atomic_write(path, text):
    """Replace path in one step so a crash cannot leave a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(str(temporary), str(path))


# ---------------------------------------------------------------------------
# Whole-file CSV writers
# ---------------------------------------------------------------------------


def write_rows_csv(path, fieldnames, rows, lineterminator="\r\n", extrasaction="raise"):
    """Write dict rows with a stable header.

    The default CRLF terminator is what csv.DictWriter writes when none is
    given; the detection and baseline tables were written that way.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(fieldnames),
            extrasaction=extrasaction,
            lineterminator=lineterminator,
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_detection_csv(path, rows):
    """Write a per-detection table with the locked column order (CRLF)."""
    write_rows_csv(path, DETECTION_COLUMNS, rows)


def write_dict_csv(path, fieldnames, rows):
    """Write dictionaries with LF newlines. Extra keys are ignored."""
    write_rows_csv(path, fieldnames, rows, lineterminator="\n", extrasaction="ignore")


def write_csv_atomic(path, columns, rows):
    """Write LF rows to a temporary file, then replace path. Missing keys are blank."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    os.replace(str(temporary), str(path))


def replace_result_rows(results_path, rows):
    """Rewrite a resumable results CSV through a temporary file."""
    temporary = Path(results_path).with_suffix(".csv.tmp")
    write_dict_csv(temporary, RESULT_COLUMNS, rows)
    os.replace(str(temporary), str(results_path))


# ---------------------------------------------------------------------------
# Resumable CSVs: append, flush, repair, reload
# ---------------------------------------------------------------------------


def repair_trailing_partial(path):
    """Drop a last line that was not finished with a newline."""
    path = Path(path)
    if not path.exists():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    head, separator, _tail = data.rpartition(b"\n")
    if separator:
        path.write_bytes(head + b"\n")
    else:
        path.write_bytes(b"")


def read_locked_rows(path, columns, header_message, width_message, error=ValueError):
    """Load finished rows of a resumable CSV. A missing or empty file is [].

    A trailing partial line is repaired first. A header that differs from
    columns, or a row of the wrong width, raises error with the given
    message.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    repair_trailing_partial(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(columns):
            raise error(header_message)
        rows = []
        for raw in reader:
            if None in raw or any(raw[column] is None for column in columns):
                raise error(width_message)
            rows.append(raw)
    return rows


def read_pilot_rows(path):
    """Load finished pilot rows."""
    return read_locked_rows(
        path,
        PILOT_COLUMNS,
        "pilot CSV header does not match the locked columns",
        "pilot CSV has a row with the wrong width",
    )


def read_result_rows(path):
    """Load finished condition-result rows (retention, cross-detector, per class)."""
    return read_locked_rows(
        path,
        RESULT_COLUMNS,
        "results CSV header does not match the locked columns",
        "results CSV has a row with the wrong width",
    )


def pilot_finished_keys(rows):
    """Set of (frame_id, pred_idx, fraction label) already stored in the pilot CSV."""
    keys = set()
    for row in rows:
        key = (row["frame_id"], int(row["pred_idx"]), row["fraction"])
        if key in keys:
            raise ValueError(
                "duplicate pilot row %s pred %s fraction %s" % (key[0], key[1], key[2])
            )
        keys.add(key)
    return keys


def result_finished_keys(rows):
    """Set of (frame_id, pred_idx, condition, fraction) already stored."""
    keys = set()
    for row in rows:
        key = (row["frame_id"], int(row["pred_idx"]), row["condition"], row["fraction"])
        if key in keys:
            raise ValueError(
                "duplicate result %s pred %s %s %s" % (key[0], key[1], key[2], key[3])
            )
        keys.add(key)
    return keys


def open_append_writer(path, fieldnames, already_has_rows):
    """Append LF rows. Write the header only when the file is still empty."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
    if not already_has_rows:
        writer.writeheader()
        handle.flush()
        os.fsync(handle.fileno())
    return handle, writer


def file_has_rows(path):
    """True when path exists and is not empty (a header is already written)."""
    path = Path(path)
    return path.exists() and path.stat().st_size > 0


def append_row(handle, writer, row):
    """Write one finished cell and flush it before the next forward."""
    writer.writerow(row)
    handle.flush()
    os.fsync(handle.fileno())


# ---------------------------------------------------------------------------
# Sidecar identity tables. Two parsers with different return shapes.
# ---------------------------------------------------------------------------


def sidecar_identity_reader(path, columns):
    """Return a DictReader over the identity table of one sidecar."""
    text = Path(path).read_text(encoding="utf-8")
    marker = "identity_table:\n"
    if marker not in text:
        raise ValueError("sidecar has no identity_table: %s" % path)
    table = text.split(marker, 1)[1]
    reader = csv.DictReader(table.splitlines())
    if reader.fieldnames != list(columns):
        raise ValueError("sidecar identity header does not match the locked columns")
    return reader


def parse_pilot_sidecar_identities(path):
    """Return (frame_id, pred_idx) pairs in pilot sidecar order."""
    reader = sidecar_identity_reader(path, PILOT_IDENTITY_COLUMNS)
    return [(raw["frame_id"], int(raw["pred_idx"])) for raw in reader]


def parse_sidecar_identities(path):
    """Return 16-field identity tuples (strings) in condition-sidecar order."""
    reader = sidecar_identity_reader(path, IDENTITY_COLUMNS)
    return [tuple(raw[column] for column in IDENTITY_COLUMNS) for raw in reader]


def format_box_field(box, index):
    """Six-decimal sidecar coordinate. Empty when this target has no placebo box."""
    if box is None:
        return ""
    return "%.6f" % float(box[index])


def float32_box_field(box, index):
    """Lossless float32 sidecar coordinate. Empty when there is no placebo box."""
    if box is None:
        return ""
    return float32_text(box[index])


def _identity_record(target, box_field):
    """Identity tuple of one target; box_field formats the placebo coordinates."""
    box = target["placebo_box"]
    points_text = "" if target["placebo_points"] is None else str(int(target["placebo_points"]))
    return (
        target["frame_id"],
        str(int(target["pred_idx"])),
        target["range_bin"],
        target["num_points_bin"],
        target["size_bin"],
        "%.6f" % float(target["score"]),
        str(int(target["num_points_in_box"])),
        target["placebo_status"],
        points_text,
    ) + tuple(box_field(box, index) for index in range(7))


def retention_identity_record(target):
    """Identity tuple with six-decimal placebo coordinates (PointPillars Car sidecar)."""
    return _identity_record(target, format_box_field)


def float32_identity_record(target):
    """Identity tuple with float32 round-trip placebo coordinates.

    Used by the PV-RCNN and per-class sidecars.
    """
    return _identity_record(target, float32_box_field)


# ---------------------------------------------------------------------------
# Results copies
# ---------------------------------------------------------------------------


def copy_outputs(output_dir, copy_dir, names, image_names=(), require_all=False):
    """Copy concise output files into a results folder.

    copy_dir None means no copy. By default a missing copy-dir parent skips
    the copy and missing files are skipped. With require_all, the folder is
    created and a missing file raises FileNotFoundError before anything is
    copied. image_names are copied into copy_dir/images.
    """
    if copy_dir is None:
        return
    output_dir = Path(output_dir)
    copy_dir = Path(copy_dir)
    if require_all:
        missing = [name for name in names if not (output_dir / name).exists()]
        if missing:
            raise FileNotFoundError("cannot copy incomplete outputs: %s" % missing)
    elif not copy_dir.parent.exists():
        print("skip copy; parent missing: %s" % copy_dir.parent, flush=True)
        return
    copy_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = output_dir / name
        if source.exists():
            shutil.copy2(str(source), str(copy_dir / name))
    if image_names:
        image_dir = copy_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        for name in image_names:
            source = output_dir / name
            if source.exists():
                shutil.copy2(str(source), str(image_dir / name))
    print("copied outputs to %s" % copy_dir, flush=True)
