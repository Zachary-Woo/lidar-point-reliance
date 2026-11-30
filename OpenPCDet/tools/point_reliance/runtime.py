"""Process setup that has to happen before any pcdet import.

OpenPCDet's tools/_init_path.py does sys.path.insert(0, '../') relative to
the current working directory, and pcdet/__init__.py looks for a git
checkout at import time. Every entry script therefore calls one of the two
functions below first, then imports the torch/pcdet modules of this
package.

The later stages (retention, cross_detector, per_class, ablations, gallery)
change into OpenPCDet/tools, so their relative command-line paths resolve
from there. The early stages (detection_table, baseline, harness_check,
pilot) never changed directory, so their relative paths still resolve from
the caller's working directory.
"""

import os
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]


def use_tools_path():
    """Make tools/ and OpenPCDet/ importable without changing directory."""
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    # _init_path inserts '../' relative to the current working directory.
    # It must run before pcdet is imported, so it is imported here.
    import _init_path  # noqa: F401


def enter_tools_dir():
    """Change into OpenPCDet/tools, then make tools/ and OpenPCDet/ importable.

    Mirrors the old per-script prologue: os.chdir(tools), put tools/ on
    sys.path, then import _init_path so '../' (OpenPCDet) is on sys.path.
    """
    os.chdir(TOOLS_DIR)
    use_tools_path()
