"""Unit tests for reading the ACHIEVED structure back out of brick poses.

These run in plain pytest -- no Kit, no simulator. They build a synthetic grid
on a tilted, translated plate, put bricks on it, and check that the cells come
back out.

Each test pins a way the extraction could be silently wrong, which matters
because a wrong cell reads as a plausible score rather than as an error:
  1. perfect placement must score full marks (no false negatives)
  2. a ONE STUD shift must cost exactly one brick -- the whole point, and the
     case the oracle gate and are_parts_connected both miss
  3. a 90 degree turn of a non-square brick must cost a brick
  4. an ejected brick must not match anything
  5. plate drift must cancel -- the plate moves ~12 mm over a build (SS88), so a
     score that moved with it would be meaningless
  6. a grid model that does not fit must RAISE, never return quiet garbage
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.achieved import (MAX_FIT_RESIDUAL_M, build_achieved,  # noqa: E402
                           centre_cell, degenerate_axes, fit_grid)
from eval.scorer import correct_bricks  # noqa: E402

STUD = 0.008
COURSE = 0.0096

# A tiny stand-in library so these tests do not depend on bricksim's asset data.
LIB = {
    "3": {"height": 2, "width": 6},
    "6": {"height": 1, "width": 6},
    "9": {"height": 1, "width": 2},
    "12": {"height": 2, "width": 2},
}

GOAL = {
    "1": {"x": 0, "y": 0, "z": 0, "ori": 0, "brick_id": 3, "color": "Red"},
    "2": {"x": 2, "y": 0, "z": 0, "ori": 0, "brick_id": 3, "color": "Red"},
    "3": {"x": 0, "y": 0, "z": 1, "ori": 0, "brick_id": 6, "color": "Blue"},
    "4": {"x": 1, "y": 0, "z": 1, "ori": 0, "brick_id": 3, "color": "Blue"},
    "5": {"x": 4, "y": 0, "z": 1, "ori": 0, "brick_id": 9, "color": "Green"},
    "6": {"x": 0, "y": 2, "z": 2, "ori": 0, "brick_id": 12, "color": "Green"},
}


def _rotz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    R = np.eye(4)
    R[:2, :2] = [[c, -s], [s, c]]
    return R


def _plate():
    """A plate that is rotated and translated, so no test passes by accident."""
    T = _rotz(90.0)
    T[:3, 3] = [0.11, -0.34, 0.55]
    return T


def _scene(goal=GOAL, plate=None):
    """Ideal poses for `goal` on `plate`, in the robot frame."""
    plate = _plate() if plate is None else plate
    ideal = {}
    for pid, b in goal.items():
        c = centre_cell(b, LIB)
        p_plate = np.array([c[0] * STUD, c[1] * STUD, c[2] * COURSE])
        T = np.eye(4)
        T[:3, 3] = p_plate
        ideal[int(pid)] = plate @ T
    return plate, ideal


def _score(actual, goal=GOAL, plate=None, ideal=None):
    plate = _plate() if plate is None else plate
    if ideal is None:
        _, ideal = _scene(goal, plate)
    achieved, info = build_achieved(goal, plate, ideal, actual, LIB)
    return correct_bricks(goal, achieved, LIB), achieved, info


def test_perfect_placement_scores_every_brick():
    plate, ideal = _scene()
    n, achieved, info = _score(dict(ideal))
    assert info["fit_residual_mm"] < MAX_FIT_RESIDUAL_M * 1000
    assert n == len(GOAL), f"perfect build scored {n}/{len(GOAL)}: {achieved}"


def test_one_stud_shift_costs_exactly_one_brick():
    """The case the oracle gate and are_parts_connected both miss (SS88)."""
    plate, ideal = _scene()
    actual = dict(ideal)
    shifted = actual[2].copy()
    shifted[:3, 3] = shifted[:3, 3] + plate[:3, :3] @ np.array([STUD, 0.0, 0.0])
    actual[2] = shifted

    n, achieved, _ = _score(actual)
    assert n == len(GOAL) - 1, f"one-stud shift scored {n}, expected {len(GOAL)-1}"
    assert achieved["2"]["x"] == GOAL["2"]["x"] + 1


def test_ninety_degree_turn_costs_a_brick():
    """A 2x6 turned 90 degrees covers different cells, so it must not match."""
    plate, ideal = _scene()
    actual = dict(ideal)
    actual[1] = ideal[1] @ _rotz(90.0)
    n, achieved, _ = _score(actual)
    assert achieved["1"]["ori"] == 1
    assert n == len(GOAL) - 1


def test_square_brick_survives_a_ninety_degree_turn():
    """A 2x2 covers the same cells either way -- turning it must NOT cost a brick."""
    plate, ideal = _scene()
    actual = dict(ideal)
    actual[6] = ideal[6] @ _rotz(90.0)
    n, _, _ = _score(actual)
    assert n == len(GOAL)


def test_ejected_brick_matches_nothing():
    plate, ideal = _scene()
    actual = dict(ideal)
    gone = actual[5].copy()
    gone[:3, 3] = gone[:3, 3] + np.array([0.40, -0.15, 0.0])
    actual[5] = gone
    n, _, _ = _score(actual)
    assert n == len(GOAL) - 1


def test_plate_drift_cancels_out():
    """Move the plate AND the bricks together: the structure is unchanged."""
    plate, ideal = _scene()
    drift = _rotz(4.0)
    drift[:3, 3] = [0.012, -0.031, 0.0]
    moved_plate = drift @ plate
    moved = {pid: drift @ T for pid, T in ideal.items()}
    _, ideal_moved = _scene(GOAL, moved_plate)
    n, _, _ = _score(moved, plate=moved_plate, ideal=ideal_moved)
    assert n == len(GOAL)


def test_drift_that_moves_only_the_bricks_does_lose_bricks():
    """Guard against a fit that cancels EVERYTHING and always returns full marks."""
    plate, ideal = _scene()
    moved = {}
    for pid, T in ideal.items():
        T2 = T.copy()
        T2[:3, 3] = T2[:3, 3] + plate[:3, :3] @ np.array([2 * STUD, 0.0, 0.0])
        moved[pid] = T2
    n, _, _ = _score(moved)
    assert n < len(GOAL)


def test_bad_grid_model_raises_rather_than_returning_garbage():
    plate, ideal = _scene()
    bent = dict(ideal)
    bent[3] = ideal[3].copy()
    bent[3][:3, 3] = bent[3][:3, 3] + np.array([0.05, 0.0, 0.0])
    with pytest.raises(ValueError, match="grid fit residual"):
        build_achieved(GOAL, plate, bent, dict(ideal), LIB)


def test_unassembled_parts_are_left_out():
    plate, ideal = _scene()
    achieved, _ = build_achieved(GOAL, plate, ideal, dict(ideal), LIB,
                                 assembled={1, 2, 3})
    assert set(achieved) == {"1", "2", "3"}


def test_fit_needs_enough_reference_bricks():
    with pytest.raises(ValueError, match="need >= 2"):
        fit_grid([[0, 0, 0]], [[0, 0, 0]])


def test_a_flat_reference_set_is_rejected_not_guessed():
    """The bug that scored type2/143 as 0/39 with a 0.000 mm residual.

    Every brick of a PLAN_LIMIT plan shared y=0. A freely fitted 3x3 reproduced
    those poses exactly while leaving the y axis unconstrained, so the residual
    check passed and every cell came back wrong. With the axis-constrained model
    the flat set is DETECTED as ambiguous instead.
    """
    # type2/143's first 13 bricks: all at y=0 and all 6 studs wide, so the
    # centre y is the same constant for every one of them.
    flat = {
        "1": {"x": 0, "y": 0, "z": 0, "ori": 0, "brick_id": 3, "color": "Red"},
        "2": {"x": 2, "y": 0, "z": 0, "ori": 0, "brick_id": 3, "color": "Red"},
        "3": {"x": 0, "y": 0, "z": 1, "ori": 0, "brick_id": 6, "color": "Red"},
        "4": {"x": 4, "y": 0, "z": 1, "ori": 0, "brick_id": 3, "color": "Red"},
        "5": {"x": 6, "y": 0, "z": 2, "ori": 0, "brick_id": 6, "color": "Red"},
    }
    plate, ideal = _scene(flat)
    # A flat set leaves the y sign unconstrained. That is only a PROBLEM if the
    # tied orientations disagree about where bricks land. Here every brick sits
    # at the same y, so they agree and scoring is legitimate -- the first
    # version of this guard counted the fits instead and rejected 4 of 8 real
    # tasks in a sweep (walls one brick deep).
    achieved, info = build_achieved(flat, plate, ideal, dict(ideal), LIB)
    # §145 UPDATED THIS CONTRACT. The y-flip pair still ties, but a tie confined
    # to an axis the reference cannot resolve is a coordinate convention, not
    # information, so `fit_grid` now COLLAPSES it to the positive direction and
    # reports one fit. Refusing instead cost a whole task (type2/11: 15 of 22
    # bricks placed, scored zero). What must hold is that scoring SUCCEEDS and is
    # correct -- not that the tie is still visible.
    assert degenerate_axes([centre_cell(b, LIB) for b in flat.values()])[1] is True
    assert info["n_fits"] == 1, "the degenerate y-flip must be collapsed, not offered"
    assert correct_bricks(flat, achieved, LIB) == len(flat)


def test_ambiguity_that_DOES_change_the_answer_still_raises():
    """The guard must still fire when a tie is NOT explained by degeneracy.

    §145 narrowed this guard: a tie whose orientations differ only by flipping an
    axis the reference cannot resolve is now settled by convention. So a flat
    reference set no longer reaches the guard at all -- that is the fix, not a
    regression. The guard must still fire for a tie that degeneracy does NOT
    explain, which is what this test now forces by telling `fit_grid` that every
    axis is well spanned while handing it a genuinely tied reference set.
    """
    import eval.achieved as A

    real_cell_of, real_deg = A.cell_of, A.degenerate_axes
    calls = {"n": 0}

    def fake_cell_of(pose, ideal_pose, brick, library, Amat, b):
        cell, err = real_cell_of(pose, ideal_pose, brick, library, Amat, b)
        calls["n"] += 1
        if calls["n"] > len(GOAL):          # make the 2nd orientation disagree
            cell = dict(cell, x=cell["x"] + 1)
        return cell, err

    A.cell_of = fake_cell_of
    A.degenerate_axes = lambda cells: (False, False, False)
    try:
        flat = {k: dict(v, y=0, brick_id=3) for k, v in GOAL.items()}
        p2, i2 = _scene(flat)
        with pytest.raises(ValueError, match="changes the answer"):
            build_achieved(flat, p2, i2, dict(i2), LIB)
    finally:
        A.cell_of, A.degenerate_axes = real_cell_of, real_deg
    assert calls["n"] > len(GOAL), "the guard must have compared TWO orientations"


# --- cross-check against the organizers' own extractor ----------------------
# BrickSim canonicalises every brick so its long side runs along +x and encodes
# the rotation in the connection. Getting this wrong is not hypothetical: a
# naive walk using raw goal x/y reported a false one-stud error on the single
# edge with mismatched footprints (§90).

from eval.achieved import (canonical_origin, cross_check_export,  # noqa: E402
                           expected_connection)


def test_canonical_origin_long_side_already_along_x():
    """L >= W: no rotation, origin is the goal cell."""
    b = {"x": 3, "y": 4, "z": 0, "ori": 1, "brick_id": 3}   # 2x6 -> ori1 -> 6x2
    assert canonical_origin(b, LIB) == ((3, 4), 0)


def test_canonical_origin_long_side_along_y_shifts_by_L():
    """L < W: yaw 1 and the origin shifts by L, per voxel_grid.py:152-158."""
    b = {"x": 3, "y": 4, "z": 0, "ori": 0, "brick_id": 3}   # 2x6 -> L=2, W=6
    assert canonical_origin(b, LIB) == ((3 + 2, 4), 1)


def test_the_mismatched_footprint_edge_that_fooled_the_naive_walk():
    """type2/143 part 7 (2x6 at x=5) -> part 9 (1x6 at x=6).

    The raw goal x differs by 1, so a naive walk expects offset (1,0) and calls
    the real build wrong. The canonical origins are BOTH (7,0), so the true
    answer is offset [0,0] yaw 0 -- which is exactly what export_lego recorded.
    """
    stud = {"x": 5, "y": 0, "z": 3, "ori": 0, "brick_id": 3}   # 2x6
    hole = {"x": 6, "y": 0, "z": 4, "ori": 0, "brick_id": 6}   # 1x6
    assert canonical_origin(stud, LIB)[0] == (7, 0)
    assert canonical_origin(hole, LIB)[0] == (7, 0)
    assert expected_connection(stud, hole, LIB) == ([0, 0], 0)


def test_cross_check_passes_on_a_faithful_export():
    goal = {"7": {"x": 5, "y": 0, "z": 3, "ori": 0, "brick_id": 3},
            "9": {"x": 6, "y": 0, "z": 4, "ori": 0, "brick_id": 6}}
    topo = {"connections": [{"stud_id": 7, "hole_id": 9,
                             "offset": [0, 0], "yaw": 0}]}
    r = cross_check_export(topo, goal, LIB)
    assert r == {"checked": 1, "agree": True, "mismatches": []}


def test_cross_check_catches_a_real_one_stud_error():
    """A brick genuinely snapped one stud over must be reported, not smoothed."""
    goal = {"7": {"x": 5, "y": 0, "z": 3, "ori": 0, "brick_id": 3},
            "9": {"x": 6, "y": 0, "z": 4, "ori": 0, "brick_id": 6}}
    topo = {"connections": [{"stud_id": 7, "hole_id": 9,
                             "offset": [0, 1], "yaw": 0}]}
    r = cross_check_export(topo, goal, LIB)
    assert r["checked"] == 1 and r["agree"] is False
    assert r["mismatches"][0]["stud"] == 7 and r["mismatches"][0]["hole"] == 9


def test_cross_check_skips_baseplate_edges():
    """The structure's origin on the plate is a free constant; skip those."""
    goal = {"1": {"x": 0, "y": 0, "z": 0, "ori": 0, "brick_id": 3}}
    topo = {"connections": [{"stud_id": 0, "hole_id": 1,
                             "offset": [20, 13], "yaw": 1}]}
    assert cross_check_export(topo, goal, LIB) == {
        "checked": 0, "agree": True, "mismatches": []}
