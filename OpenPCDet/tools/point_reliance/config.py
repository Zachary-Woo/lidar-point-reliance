"""Locked constants for the study. Each value has exactly one definition.

These values were fixed before the runs whose outputs are committed under
results/. Changing any of them changes the
draws, the eligible populations, or the locked text that later runs
compare byte-for-byte, so they must not be edited.
"""

from dataclasses import dataclass
from pathlib import Path

from point_reliance import paths

# ---------------------------------------------------------------------------
# Draw mechanics and fractions
# ---------------------------------------------------------------------------

SEED = 6908
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
FRACTION_LABELS = tuple("%.2f" % fraction for fraction in FRACTIONS)

# ---------------------------------------------------------------------------
# Detection table (KITTI val, PointPillars result.pkl)
# ---------------------------------------------------------------------------

CLASS_NAME = "Car"
# range_m = sqrt(box_x^2 + box_y^2) in OpenPCDet lidar coordinates.
RANGE_DEFINITION = "horizontal_lidar_xy"
# Official KITTI 3D Car AP uses 0.7; the detection table uses a 0.5 match flag.
# Raw iou_3d is stored so the baseline can rematch at 0.7 without rebuilding.
MATCH_IOU_THRESH = 0.5
DETECTOR_SCORE_THRESHOLD = 0.1
# Each prediction takes the single highest-IoU Car GT. Predictions may share a GT.
# Unmatched rows store iou_3d = 0 and an empty gt_idx.
MATCH_RULE = "independent_best_iou"
# Near, high-confidence Cars should contain LiDAR points if the cloud loaded.
NEAR_RANGE_M = 15.0
HIGH_SCORE = 0.7
EXPECTED_ROWS = 33133
EXPECTED_MATCHED = 13458
EXPECTED_FRAMES = 3769

# ---------------------------------------------------------------------------
# Baseline stratification
# ---------------------------------------------------------------------------

EXPECTED_UNSTRAT_MOD_R11 = 77.2898
EXPECTED_AP_TOKEN = "77.2898"
EXPECTED_PRED_ROWS = 33133
AP_IOU = 0.7
MIN_GT_PER_BIN = 100
SCORE_THRESHOLD = DETECTOR_SCORE_THRESHOLD
CONF_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# ---------------------------------------------------------------------------
# Intervention harness and association
# ---------------------------------------------------------------------------

ASSOC_IOU = 0.5
F0_IOU_MIN = 0.99
F0_SCORE_TOL = 0.01
MASK_DEFINITION = "points_in_boxes_cpu on the full velodyne cloud"
OPERATION_NOTE = (
    "Removal and thinning are the same random delete of interior points. "
    "Farthest-point and voxel-wise stay in the ablations."
)

# ---------------------------------------------------------------------------
# Pilot sample. Do not lower the floor to fill a bin.
# ---------------------------------------------------------------------------

SCORE_FLOOR = 0.7
MIN_POINTS = 1
SURVIVAL_SCORE = 0.5
QUOTAS = (67, 67, 66)
EXPECTED_ELIGIBLE = 11125
EXPECTED_RANGE_COUNTS = (4864, 4868, 1393)
EXPECTED_ELIGIBLE_MATCHED = 10478
EXPECTED_NEAR_AT_LEAST_100 = 4825
EXPECTED_NEAR_UNDER_20 = 0
EXPECTED_SMOKE_FORWARDS = 25
EXPECTED_SMOKE_PASSED = 152
PILOT_N = 200

# ---------------------------------------------------------------------------
# Stratified retention (interior, placebo, context)
# ---------------------------------------------------------------------------

CONDITIONS = ("interior", "placebo", "context")
PLACEBO_MAX_M = 40.0
RETAINED_TOL = 2.0e-6
# A long process has crashed once. Exit cleanly so the shell can resume.
RESTART_AFTER_FORWARDS = 20000
RESTART_EXIT_CODE = 75
EXPECTED_FORWARDS_PER_TARGET = 1 + 4 * 3

# ---------------------------------------------------------------------------
# Cross-detector comparison (PV-RCNN)
# ---------------------------------------------------------------------------

PVRCNN_MODEL_NAME = "PV-RCNN"
PVRCNN_ARCHITECTURE = "two-stage"
PVRCNN_CHECKPOINT_NAME = "pv_rcnn_8369.pth"
PVRCNN_CHECKPOINT_SOURCE = (
    "https://drive.google.com/file/d/"
    "1lIOq4Hxr0W3qsX83ilQv0nk1Cls6KAr-/view"
)
PVRCNN_PUBLISHED_MODERATE_R11 = 83.61
PVRCNN_PUBLISHED_AP_TOLERANCE = 0.20

# ---------------------------------------------------------------------------
# Per-class run (Pedestrian, Cyclist)
# ---------------------------------------------------------------------------

PER_CLASS_CLASSES = ("Pedestrian", "Cyclist")
PER_CLASS_PUBLISHED_MODERATE_R11 = {"Pedestrian": 52.29, "Cyclist": 62.68}
PER_CLASS_PUBLISHED_AP_TOLERANCE = 0.20
PER_CLASS_OFFICIAL_OVERLAP = 0.50
VOLUME_STEPS = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01)

# ---------------------------------------------------------------------------
# Ablations. Written into the definitions file before any forward.
# ---------------------------------------------------------------------------

SURVIVAL_THRESHOLDS = (0.3, 0.5, 0.7)
ELIGIBILITY_FLOORS = (0.5, 0.7, 0.9)
LOW_FLOOR = 0.5
ASSOCIATION_BARS = (0.3, 0.5, 0.7)
ALT_SCORE_BAR = 0.5
CENTER_RADIUS_M = 2.0
ASSOC_FRACTION_LABELS = ("0.25", "0.50", "0.75", "1.00")


@dataclass(frozen=True)
class DetectorSpec:
    """One frozen detector: config, checkpoint, saved predictions, eval batch.

    eval_batch_size is the test.py batch that wrote result.pkl. Edited
    forwards are rebuilt inside that same batch so unedited predictions
    reproduce the stored boxes.
    """

    name: str
    cfg: Path
    ckpt: Path
    result_pkl: Path
    eval_batch_size: int


# result.pkl was written by test.py --batch_size 4. A batch of 1 does not
# reproduce every stored box, so each forward uses that same batch.
POINTPILLARS = DetectorSpec(
    name="PointPillars",
    cfg=paths.DEFAULT_CFG,
    ckpt=paths.DEFAULT_CKPT,
    result_pkl=paths.DEFAULT_RESULT,
    eval_batch_size=4,
)
PVRCNN = DetectorSpec(
    name=PVRCNN_MODEL_NAME,
    cfg=paths.DEFAULT_PVRCNN_CFG,
    ckpt=paths.DEFAULT_PVRCNN_CKPT,
    result_pkl=paths.DEFAULT_PVRCNN_RESULT,
    eval_batch_size=2,
)
