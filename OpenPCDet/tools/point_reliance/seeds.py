"""Seed tokens and draw mechanics. Every token string here is locked.

Each run has its own token format. Formats look alike but are not
interchangeable: the harness token has no condition, the retention token
has one, the per-class token adds the class name, and so on. Never merge
two of them. A draw always sorts the candidate indices first, then calls
numpy default_rng(seed).choice without replacement, so the seed (not
point storage order) decides the subset.

Run this module directly for the golden-value self-test:

    python -m point_reliance.seeds
"""

import hashlib
import math

import numpy as np

from point_reliance.config import PLACEBO_MAX_M, SEED

# ---------------------------------------------------------------------------
# Hash helpers
# ---------------------------------------------------------------------------


def token_seed(token):
    """32-bit seed from the first four sha256 bytes, little endian."""
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def token_digest(token):
    """Lowercase sha256 hex digest of a token. Used as a sort key."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Harness and pilot deletes: "6908|<frame_id>|<pred_idx>|<fraction>"
# ---------------------------------------------------------------------------


def harness_token(frame_id, pred_idx, fraction):
    """Token for one (frame, prediction, fraction) harness or pilot delete."""
    return "%d|%s|%d|%.2f" % (SEED, frame_id, int(pred_idx), float(fraction))


def harness_draw_seed(frame_id, pred_idx, fraction):
    """Stable 32-bit seed for one (frame, prediction, fraction) draw.

    The base seed is mixed with the target identity so each cell is
    reproducible and independent of the order the rows are visited.
    """
    return token_seed(harness_token(frame_id, pred_idx, fraction))


# ---------------------------------------------------------------------------
# Pilot ranking: "6908|<range bin display label>|<frame_id>|<pred_idx>"
# ---------------------------------------------------------------------------


def pilot_rank_token(range_label, frame_id, pred_idx):
    """Hash input for one eligible pilot row. The label is e.g. '0-20 m'."""
    return "%d|%s|%s|%d" % (SEED, range_label, frame_id, int(pred_idx))


def rank_digest(token):
    """Lowercase sha256 hex of a rank token. Sort order is this string."""
    return token_digest(token)


# ---------------------------------------------------------------------------
# Retention and cross-detector: "6908|<condition>|<frame_id>|<pred_idx>|<fraction>"
# ---------------------------------------------------------------------------


def condition_token(condition, frame_id, pred_idx, fraction):
    """Token for one Car condition cell."""
    return "%d|%s|%s|%d|%.2f" % (SEED, condition, frame_id, int(pred_idx), float(fraction))


def condition_draw_seed(condition, frame_id, pred_idx, fraction):
    """32-bit seed for one Car condition cell. Independent of visit order."""
    return token_seed(condition_token(condition, frame_id, pred_idx, fraction))


# ---------------------------------------------------------------------------
# Per class: "6908|<class>|<condition>|<frame_id>|<pred_idx>|<fraction>"
# ---------------------------------------------------------------------------


def class_condition_token(class_name, condition, frame_id, pred_idx, fraction):
    """Token for one Pedestrian or Cyclist condition cell."""
    return "%d|%s|%s|%s|%d|%.2f" % (
        SEED,
        class_name,
        condition,
        frame_id,
        int(pred_idx),
        float(fraction),
    )


def class_condition_draw_seed(class_name, condition, frame_id, pred_idx, fraction):
    """32-bit seed. The class name keeps Pedestrian and Cyclist from sharing a subset."""
    return token_seed(class_condition_token(class_name, condition, frame_id, pred_idx, fraction))


# ---------------------------------------------------------------------------
# Ablation strategies. random_token equals the retention interior token.
# ---------------------------------------------------------------------------

NEW_STRATEGIES = ("fps", "voxel")


def random_token(frame_id, pred_idx, fraction):
    """The retention interior token. The random strategy keeps it unchanged."""
    return "%d|%s|%s|%d|%.2f" % (SEED, "interior", frame_id, int(pred_idx), float(fraction))


def strategy_token(strategy, frame_id, pred_idx, fraction):
    """Ablation token for a new strategy. The strategy name is part of it."""
    if strategy not in NEW_STRATEGIES:
        raise ValueError("strategy token is only for %s, got %s" % (NEW_STRATEGIES, strategy))
    return "%d|%s|interior|%s|%d|%.2f" % (SEED, strategy, frame_id, int(pred_idx), float(fraction))


def random_seed(frame_id, pred_idx, fraction):
    """Seed of the random strategy (the retention interior seed)."""
    return token_seed(random_token(frame_id, pred_idx, fraction))


def strategy_seed(strategy, frame_id, pred_idx, fraction):
    """Seed of one fps or voxel strategy cell."""
    return token_seed(strategy_token(strategy, frame_id, pred_idx, fraction))


# ---------------------------------------------------------------------------
# Gallery order: "6908|gallery|<A/B/C>|<frame_id>|<pred_idx>"
# ---------------------------------------------------------------------------

GALLERY_CATEGORIES = ("A", "B", "C")


def gallery_token(category, frame_id, pred_idx):
    """Order key for one gallery candidate. Lower hex digest is drawn first."""
    if category not in GALLERY_CATEGORIES:
        raise ValueError("unknown category %s" % category)
    text = "%d|gallery|%s|%s|%d" % (SEED, category, frame_id, int(pred_idx))
    return token_digest(text)


# ---------------------------------------------------------------------------
# Counts and draws
# ---------------------------------------------------------------------------


def num_to_remove(num_points, fraction):
    """How many points a fraction deletes. Python round, half even."""
    return int(round(float(fraction) * int(num_points)))


def choose_delete_indices(interior_idx, num_removed, seed):
    """Pick num_removed indices without replacement.

    Indices are sorted before the draw so the seed, not point storage
    order, decides the subset. An empty draw returns an empty array.
    """
    interior_idx = np.sort(np.asarray(interior_idx, dtype=np.int64))
    if num_removed < 0 or num_removed > int(interior_idx.size):
        raise ValueError(
            "num_removed %d is outside interior count %d" % (num_removed, interior_idx.size)
        )
    if num_removed == 0:
        return np.zeros((0,), dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(interior_idx, size=int(num_removed), replace=False)
    return np.sort(np.asarray(chosen, dtype=np.int64))


def apply_delete(points, delete_idx):
    """Return a copy of points with delete_idx rows removed. Order is kept."""
    if delete_idx.size == 0:
        return np.array(points, copy=True)
    keep = np.ones(points.shape[0], dtype=bool)
    keep[delete_idx] = False
    return points[keep]


# ---------------------------------------------------------------------------
# Placebo search order (deterministic, no hashing)
# ---------------------------------------------------------------------------


def iter_placebo_shifts(box):
    """Yield shifted copies of box in the locked order, out to 40 m.

    Step length is the box width. At each step, lateral comes before
    longitudinal, and the positive axis comes before the negative axis.
    """
    step = float(box[4])
    if step <= 0.0:
        return
    yaw = float(box[6])
    axes = (
        (-math.sin(yaw), math.cos(yaw)),
        (math.cos(yaw), math.sin(yaw)),
    )
    max_k = int(math.floor((PLACEBO_MAX_M + 1.0e-9) / step))
    for k in range(1, max_k + 1):
        distance = k * step
        for unit in axes:
            for sign in (1.0, -1.0):
                shifted = np.array(box, dtype=np.float32, copy=True)
                shifted[0] = float(box[0]) + sign * distance * unit[0]
                shifted[1] = float(box[1]) + sign * distance * unit[1]
                yield shifted


# ---------------------------------------------------------------------------
# Golden-value self-test
# ---------------------------------------------------------------------------

# Values computed from the original per-stage scripts before the refactor.
# Each entry is (function arguments, expected value).
GOLDEN_TOKENS = (
    (harness_token, ("000002", 0, 0.25), "6908|000002|0|0.25"),
    (pilot_rank_token, ("0-20 m", "006853", 5), "6908|0-20 m|006853|5"),
    (condition_token, ("placebo", "007169", 6, 1.0), "6908|placebo|007169|6|1.00"),
    (
        class_condition_token,
        ("Cyclist", "context", "001996", 2, 0.5),
        "6908|Cyclist|context|001996|2|0.50",
    ),
    (random_token, ("000002", 0, 0.25), "6908|interior|000002|0|0.25"),
    (strategy_token, ("fps", "000002", 0, 0.25), "6908|fps|interior|000002|0|0.25"),
    (strategy_token, ("voxel", "003174", 13, 0.75), "6908|voxel|interior|003174|13|0.75"),
)
GOLDEN_SEEDS = (
    (harness_draw_seed, ("000002", 0, 0.25), 2431962397),
    (harness_draw_seed, ("006853", 5, 1.0), 1001182228),
    (condition_draw_seed, ("interior", "000002", 0, 0.25), 3792320216),
    (condition_draw_seed, ("placebo", "007169", 6, 0.5), 111691873),
    (condition_draw_seed, ("context", "001996", 2, 0.75), 3425002767),
    (class_condition_draw_seed, ("Pedestrian", "interior", "001996", 2, 1.0), 2599712649),
    (class_condition_draw_seed, ("Cyclist", "placebo", "003174", 13, 0.25), 613687771),
    (random_seed, ("007169", 6, 0.5), 3155583607),
    (strategy_seed, ("fps", "000002", 0, 0.25), 2689132578),
    (strategy_seed, ("voxel", "006853", 5, 0.75), 174153855),
)
GOLDEN_DIGESTS = (
    (
        rank_digest,
        ("6908|0-20 m|006853|5",),
        "80d7feebbe97791aed09269e7266b6b232167b5481373f86f623a22918aaa547",
    ),
    (
        gallery_token,
        ("A", "000002", 0),
        "e2b2c9af2a16fe9399528205978dcdcf43b5fb3916d7c86cd4e09935afa2b9d9",
    ),
    (
        gallery_token,
        ("C", "007480", 13),
        "4c6abceeea106dc6a934ad22df8bb1a886fb3cfd60d0aabc77ad44708719a833",
    ),
)


def self_test():
    """Check every token format and seed against the pre-refactor goldens."""
    for function, args, expected in GOLDEN_TOKENS + GOLDEN_SEEDS + GOLDEN_DIGESTS:
        got = function(*args)
        if got != expected:
            raise AssertionError(
                "%s%s returned %r, golden is %r" % (function.__name__, args, got, expected)
            )
    if random_seed("007169", 6, 0.5) != condition_draw_seed("interior", "007169", 6, 0.5):
        raise AssertionError("random strategy seed is not the retention interior seed")
    if harness_token("000002", 0, 0.25) == condition_token("interior", "000002", 0, 0.25):
        raise AssertionError("harness and retention tokens must differ")
    if num_to_remove(1, 0.5) != 0 or num_to_remove(3, 0.5) != 2:
        raise AssertionError("Python round half-even is not the locked num_removed rule")
    shifts = list(iter_placebo_shifts(np.array([0, 0, 0, 4.0, 2.0, 1.5, 0.0], dtype=np.float32)))
    if len(shifts) != 80:
        raise AssertionError("placebo shift count is %d, expected 80" % len(shifts))
    return True


if __name__ == "__main__":
    self_test()
    print("point_reliance.seeds self-test passed")
