"""Shared library for the LiDAR point-reliance study on KITTI val.

The entry scripts in OpenPCDet/tools (detection_table.py through
gallery.py, plus verify_outputs.py and make_figures.py) import from this
package. Importing a module here has no side effects: nothing changes the
working directory, loads a model, or writes a file at import time.

Torch-free modules (safe on a CPU-only machine without torch or pcdet):
    config, paths, errors, bins, seeds, kitti_io, results_io, stamps,
    audits, tables, texts, strategies, gallery_rules, plotting

Modules that import torch or pcdet at the top (GPU box only). An entry
script must call runtime.enter_tools_dir() before importing any of them:
    edits, placebo, detector, association, kitti_eval, runner
"""
