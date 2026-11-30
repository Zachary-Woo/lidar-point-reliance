"""Default input and output locations for every stage of the study.

All paths are absolute and computed from this file's location:
OpenPCDet/tools/point_reliance/paths.py, so parents[2] is OpenPCDet.
Each stage writes its full output to OpenPCDet/output/<stage> and copies
its concise, committed files to results/<stage> at the repository root.
Stage names: detection_table, baseline, harness_check, pilot, retention,
cross_detector, per_class, ablations, gallery.
"""

from pathlib import Path

OPENPCDET_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = OPENPCDET_ROOT / "tools"
REPO_ROOT = OPENPCDET_ROOT.parent
RESULTS_ROOT = REPO_ROOT / "results"

# Locked detector inputs.
DEFAULT_RESULT = (
    OPENPCDET_ROOT
    / "output/kitti_models/pointpillar/default/eval/epoch_7728/val/default/result.pkl"
)
DEFAULT_PVRCNN_RESULT = (
    OPENPCDET_ROOT
    / "output/kitti_models/pv_rcnn/default/eval/epoch_8369/val/default/result.pkl"
)
DEFAULT_CKPT = OPENPCDET_ROOT / "checkpoints/pointpillar_7728.pth"
DEFAULT_PVRCNN_CKPT = OPENPCDET_ROOT / "checkpoints" / "pv_rcnn_8369.pth"
DEFAULT_CFG = OPENPCDET_ROOT / "tools/cfgs/kitti_models/pointpillar.yaml"
DEFAULT_PVRCNN_CFG = OPENPCDET_ROOT / "tools/cfgs/kitti_models/pv_rcnn.yaml"

# KITTI data.
DEFAULT_DATA_ROOT = OPENPCDET_ROOT / "data/kitti"
DEFAULT_INFOS = OPENPCDET_ROOT / "data/kitti/kitti_infos_val.pkl"
DEFAULT_VAL_TXT = OPENPCDET_ROOT / "data/kitti/ImageSets/val.txt"
DEFAULT_VELODYNE = OPENPCDET_ROOT / "data/kitti/training/velodyne"
DEFAULT_IMAGES = OPENPCDET_ROOT / "data/kitti/training/image_2"
DEFAULT_CALIB = OPENPCDET_ROOT / "data/kitti/training/calib"


def stage_output_dir(stage):
    """Full-output folder for one stage, e.g. 'retention' or 'cross_detector_preflight'."""
    return OPENPCDET_ROOT / "output" / stage


def results_dir(stage):
    """Committed results folder for one stage, e.g. results/retention."""
    return RESULTS_ROOT / stage


# Artifacts written by earlier stages and read by later ones.
DEFAULT_DETECTION_CSV = stage_output_dir("detection_table") / "per_detection_car.csv"
DEFAULT_WALKED = stage_output_dir("detection_table") / "walked_frames.txt"
DEFAULT_BASELINE_SUMMARY = stage_output_dir("baseline") / "summary.txt"
DEFAULT_HARNESS_DIR = stage_output_dir("harness_check")
DEFAULT_RETENTION_DIR = stage_output_dir("retention")
DEFAULT_POINTPILLARS_TABLE = stage_output_dir("retention") / "table.csv"
DEFAULT_PREFLIGHT_SUMMARY = stage_output_dir("cross_detector_preflight") / "pvrcnn_summary.txt"
