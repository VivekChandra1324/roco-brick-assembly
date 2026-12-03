"""run/phase1/bin_rescue.py: a brick on a dead spot goes to the nearest free spot with an anchor."""
import importlib.util
import math
import os

_p = os.path.join(os.path.dirname(__file__), "..", "run", "phase1", "bin_rescue.py")
_s = importlib.util.spec_from_file_location("brs", _p)
brs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(brs)


def dead(x, y, yaw):          # the measured dead spot: x 0.44-0.47, y above 0.40
    return not (0.44 <= x <= 0.47 and y >= 0.40)


def test_a_brick_with_an_anchor_is_not_moved():
    moves, stuck = brs.plan({1: (0.60, 0.30, 0.0, 6, 2)}, dead)
    assert moves == {} and stuck == []


def test_the_dead_brick_moves_to_the_nearest_allowed_free_spot():
    bricks = {17: (0.456, 0.43, 0.0, 2, 1), 5: (0.50, 0.43, 0.0, 6, 2)}
    moves, stuck = brs.plan(bricks, dead)
    assert stuck == [] and list(moves) == [17]
    x, y = moves[17]
    assert dead(x, y, 0.0) and y > 0                       # has an anchor, same arm
    assert brs.allowed(x, y, brs.radius(2, 1))             # in the bin, out of the keep-outs
    r = brs.radius(2, 1) + brs.radius(6, 2) + 0.016
    assert math.hypot(x - 0.50, y - 0.43) >= r             # clear of the other brick
    assert math.hypot(x - 0.456, y - 0.43) <= 0.045        # and near


def test_no_spot_is_reported_not_guessed():
    moves, stuck = brs.plan({3: (0.456, 0.43, 0.0, 2, 1)}, lambda x, y, yaw: False)
    assert moves == {} and stuck == [3]


def test_keep_out_and_bin_edge():
    assert not brs.allowed(0.40, 0.30, 0.01)               # shoulder keep-out box
    assert not brs.allowed(0.42, 0.00, 0.01)               # plate
    assert not brs.allowed(0.50, 0.47, 0.01)               # outside the bin
    assert brs.allowed(0.60, 0.30, 0.02)
