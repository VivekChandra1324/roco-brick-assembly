"""run/phase1/press_support.py: the grasp offset over a brick's support."""
import importlib.util
import math
import os

import pytest

_p = os.path.join(os.path.dirname(__file__), "..", "run", "phase1", "press_support.py")
_s = importlib.util.spec_from_file_location("ps", _p)
ps = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ps)

# type2/18 (from the task file, plate frame): a 4x2 pinwheel
T18 = [
    {"part": 1, "layer": 0, "rx": 0.0, "ry": -0.008, "yaw": 90.0},
    {"part": 2, "layer": 1, "rx": 0.008, "ry": 0.0, "yaw": 0.0},
    {"part": 3, "layer": 2, "rx": 0.0, "ry": 0.008, "yaw": 90.0},
    {"part": 4, "layer": 3, "rx": -0.008, "ry": 0.0, "yaw": 0.0},
]
SIZES = {k: (4, 2) for k in range(1, 5)}


def _off(part):
    s = T18[part - 1]
    below = [b for b in T18 if b["layer"] == s["layer"] - 1]
    return ps.support_offset(s, 4, 2, below, SIZES)


def test_layer_zero_is_held_at_the_centre():
    assert _off(1) == 0.0


def test_pinwheel_bricks_are_held_over_their_supported_half():
    # each upper brick rests on the layer below over 4 of 8 studs, one half
    assert _off(2) == pytest.approx(-0.008)
    assert _off(3) == pytest.approx(-0.008)
    assert _off(4) == pytest.approx(+0.008)


def test_full_support_gives_no_shift_and_the_clip_holds():
    s = {"part": 9, "layer": 1, "rx": 0.0, "ry": 0.0, "yaw": 0.0}
    base = [{"part": 8, "layer": 0, "rx": 0.0, "ry": 0.0, "yaw": 0.0}]
    assert ps.support_offset(s, 4, 2, base, {8: (4, 2)}) == 0.0
    # an 8x1 resting on one end stud only: the centroid is 28 mm off, clipped to 3 studs
    tip = [{"part": 7, "layer": 0, "rx": 0.028, "ry": 0.0, "yaw": 0.0}]
    assert ps.support_offset(s, 8, 1, tip, {7: (1, 1)}) == pytest.approx(0.024)


def test_seat_variant_takes_the_smaller_turn():
    assert ps.seat_variant(90.0, 80.0) == 0.0
    assert ps.seat_variant(90.0, -80.0) == math.pi


def test_min_gap_keeps_half_supported_bricks_at_the_centre():
    # Oct 31: the type2/18 pinwheel bricks rest on one half; their supported
    # studs reach 4 mm from the centre. Shifting them broke type2/18 (1 of 4).
    s = T18[1]
    below = [b for b in T18 if b["layer"] == s["layer"] - 1]
    assert ps.support_offset(s, 4, 2, below, SIZES, min_gap=0.008) == 0.0


def test_min_gap_still_shifts_an_overhanging_brick():
    # type2/2 part 5: a 6x2 resting on one end row only (20 mm from its centre)
    s = {"part": 5, "layer": 1, "rx": 0.0, "ry": 0.0, "yaw": 0.0}
    end = [{"part": 4, "layer": 0, "rx": -0.020, "ry": 0.0, "yaw": 90.0}]
    assert ps.support_offset(s, 6, 2, end, {4: (2, 1)}, min_gap=0.008) == pytest.approx(-0.016)


def test_supported_studs_half_supported_pinwheel():
    # type2/18: every upper brick rests on half of the brick below (4 of 8 studs)
    for part in (2, 3, 4):
        s = T18[part - 1]
        below = [b for b in T18 if b["layer"] == s["layer"] - 1]
        assert ps.supported_studs(s, 4, 2, below, SIZES) == 4


def test_supported_studs_zero_for_a_hanging_brick():
    # type2/C part 8 (Nov 14): a 2x2 on layer 5 with nothing on layer 4 under it
    hang = {"part": 8, "layer": 5, "rx": 0.0, "ry": -0.032, "yaw": 0.0}
    other = {"part": 6, "layer": 4, "rx": 0.0, "ry": 0.0, "yaw": 0.0}
    assert ps.supported_studs(hang, 2, 2, [other], {6: (2, 2), 8: (2, 2)}) == 0
    assert ps.supported_studs(hang, 2, 2, [], {8: (2, 2)}) == 0


def test_supported_studs_counts_only_the_given_bricks():
    # the support exists in the task but is not placed: pass only placed bricks
    s = T18[1]
    assert ps.supported_studs(s, 4, 2, [T18[0]], SIZES) == 4
    assert ps.supported_studs(s, 4, 2, [], SIZES) == 0
