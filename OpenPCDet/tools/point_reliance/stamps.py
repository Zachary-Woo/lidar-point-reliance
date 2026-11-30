"""Size-and-mtime stamps proving that locked inputs did not change.

Torch-free. A stamp is (size, mtime_ns); clouds are never hashed. The
long runs persist one JSON baseline with the keys result_pkl, checkpoint,
optionally retention_results, and velodyne, then compare it on every
restart. Each stage keeps its own wording in the summary note, so the
wording is a parameter here.
"""

import json
from pathlib import Path

from point_reliance.results_io import atomic_write

BASE_KEYS = ("result_pkl", "checkpoint", "velodyne")
WITH_RESULTS_KEYS = ("result_pkl", "checkpoint", "retention_results", "velodyne")


def file_stamp(path):
    """Size and mtime for an unchanged-file check. Does not hash the file."""
    stat = Path(path).stat()
    return (int(stat.st_size), int(stat.st_mtime_ns))


def stamp_tree(paths):
    """Map path string to (size, mtime_ns) for each existing path."""
    stamped = {}
    for path in paths:
        stamped[str(path)] = file_stamp(path)
    return stamped


def velodyne_bin_paths(velodyne_dir):
    """Every .bin in the training velodyne directory, sorted by name."""
    root = Path(velodyne_dir)
    return sorted(root.glob("*.bin"))


def current_stamps(result_pkl, ckpt, velodyne_dir, retention_results=None):
    """Stamps of the saved predictions, the checkpoint, and every Velodyne file.

    retention_results adds the retention results CSV (ablations and gallery).
    """
    now = {
        "result_pkl": list(file_stamp(result_pkl)),
        "checkpoint": list(file_stamp(ckpt)),
    }
    if retention_results is not None:
        now["retention_results"] = list(file_stamp(retention_results))
    now["velodyne"] = {
        path.name: list(file_stamp(path)) for path in velodyne_bin_paths(velodyne_dir)
    }
    return now


class StampWording:
    """Per-stage wording of a stamp check, as it appears in summaries.

    changed: format with one %s for the stamp key.
    unchanged: format with one %d for the Velodyne file count.
    """

    def __init__(self, changed, mismatch, unchanged, unrecorded="", indent_json=False):
        """Store the stage's messages and its JSON layout choice."""
        self.changed = changed
        self.mismatch = mismatch
        self.unchanged = unchanged
        self.unrecorded = unrecorded
        self.indent_json = indent_json

    def dump(self, now):
        """JSON text of one baseline, in the layout this stage first wrote."""
        if self.indent_json:
            return json.dumps(now, indent=2, sort_keys=True) + "\n"
        return json.dumps(now) + "\n"


def check_stamp_file(path, now, keys, wording, record_if_missing=True):
    """Record the baseline once, then compare it. Returns (note, failures).

    With record_if_missing False and no baseline on disk, nothing is
    written and the wording's unrecorded note is returned.
    """
    path = Path(path)
    if not path.exists():
        if not record_if_missing:
            return wording.unrecorded, []
        atomic_write(path, wording.dump(now))
        return "input baseline recorded (%d Velodyne files)" % len(now["velodyne"]), []
    saved = json.loads(path.read_text(encoding="utf-8"))
    failures = [wording.changed % key for key in keys if saved.get(key) != now.get(key)]
    if failures:
        return wording.mismatch, failures
    return wording.unchanged % len(now["velodyne"]), []
