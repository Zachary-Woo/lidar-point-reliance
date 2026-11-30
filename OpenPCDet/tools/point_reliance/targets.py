"""The locked PointPillars Car target population.

Torch-free. The retention run forwards every target returned here; the
ablation and gallery runs reuse the same list (and its order) to join
against the committed retention results. The PV-RCNN and per-class runs
have their own populations with different locked counts and live in
their entry scripts.
"""

from point_reliance.audits import require_equal
from point_reliance.bins import RANGE_LABELS, annotate_car_row
from point_reliance.config import (
    EXPECTED_ELIGIBLE,
    EXPECTED_ELIGIBLE_MATCHED,
    EXPECTED_NEAR_AT_LEAST_100,
    EXPECTED_NEAR_UNDER_20,
    EXPECTED_RANGE_COUNTS,
    MIN_POINTS,
    SCORE_FLOOR,
)


def retention_eligible_targets(rows):
    """Every score-and-point eligible Car row, ordered by frame_id then pred_idx.

    The locked pilot counts are checked here. Placebo boxes are not searched
    yet. Returns (targets, stats).
    """
    eligible = [
        annotate_car_row(row)
        for row in rows
        if float(row["score"]) >= SCORE_FLOOR and int(row["num_points_in_box"]) >= MIN_POINTS
    ]
    eligible.sort(key=lambda row: (row["frame_id"], int(row["pred_idx"])))
    seen = set()
    for row in eligible:
        key = (row["frame_id"], int(row["pred_idx"]))
        if key in seen:
            raise ValueError("duplicate eligible identity %s pred %s" % key)
        seen.add(key)
    # Any drift from the locked population stops before a forward.
    require_equal("eligible rows", len(eligible), EXPECTED_ELIGIBLE)
    range_counts = []
    for label in RANGE_LABELS:
        range_counts.append(sum(1 for row in eligible if row["range_bin"] == label))
    for index, label in enumerate(RANGE_LABELS):
        require_equal("eligible %s" % label, range_counts[index], EXPECTED_RANGE_COUNTS[index])
    matched = sum(1 for row in eligible if row["gt_matched"])
    require_equal("eligible gt_matched", matched, EXPECTED_ELIGIBLE_MATCHED)
    near = [row for row in eligible if row["range_bin"] == RANGE_LABELS[0]]
    near_dense = sum(1 for row in near if int(row["num_points_in_box"]) >= 100)
    near_sparse = sum(1 for row in near if int(row["num_points_in_box"]) < 20)
    require_equal("near eligible with >=100 points", near_dense, EXPECTED_NEAR_AT_LEAST_100)
    require_equal("near eligible with <20 points", near_sparse, EXPECTED_NEAR_UNDER_20)
    stats = {
        "eligible": len(eligible),
        "eligible_matched": matched,
        "range_counts": tuple(range_counts),
    }
    return eligible, stats
