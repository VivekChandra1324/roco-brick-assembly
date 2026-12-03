"""Tests for run/phase1/plate_lock.py.

The frame maths is checked with numbers the simulator itself produced; the
last test reads a real task file through bricksim (no Kit needed)."""
import importlib.util
import os
import sys

import pytest

_d = os.path.join(os.path.dirname(__file__), "..", "run", "phase1")
sys.path.insert(0, _d)
_s = importlib.util.spec_from_file_location("pl", os.path.join(_d, "plate_lock.py"))
pl = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pl)

BASE = (0.0, -0.6)          # Robot_Base_Frame position, turned +90 deg


def test_frames_round_trip():
    # the old plate reference: world (-0.09, -0.34) is robot (0.26, +0.09)
    assert pl.world_to_robot_xy((-0.09, -0.34), BASE) == pytest.approx((0.26, 0.09))
    assert pl.robot_to_world_xy((0.26, 0.09), BASE) == pytest.approx((-0.09, -0.34))


def test_type2_18_matches_the_simulator():
    # measured: with the old Position, type2/18's four bricks centre at robot
    # (0.2840, 0.1140), and its plate hint is (0.024, 0.024)
    c = pl.plate_centre_robot([-0.09, -0.34, 0.0], BASE, (0.024, 0.024))
    assert c == pytest.approx((0.284, 0.114))


def test_lock_y_puts_every_plate_on_the_centre_line():
    for hint in [(0.0, 0.008), (0.024, 0.024), (0.072, 0.032), (0.088, 0.072)]:
        pos = pl.locked_position([0.027, -0.34, 0.0], BASE, hint, lock_y=0.0)
        cx, cy = pl.plate_centre_robot(pos, BASE, hint)
        assert cy == pytest.approx(0.0, abs=1e-9)
        # x is not locked: the plate still moves forward by its own hint
        assert cx == pytest.approx(0.26 + hint[0])
        assert pos[2] == 0.0


def test_lock_both_axes():
    pos = pl.locked_position([0.027, -0.34, 0.0], BASE, (0.072, 0.032),
                             lock_x=0.38, lock_y=0.0)
    assert pl.plate_centre_robot(pos, BASE, (0.072, 0.032)) == pytest.approx((0.38, 0.0))


def test_non_yaw90_orientation_is_refused():
    with pytest.raises(ValueError):
        pl._check_yaw90([1.0, 0.0, 0.0, 0.0], "Base_Plate")


def test_env_disables_and_overrides(monkeypatch):
    plate = {"Lock_Centre_Robot_Y": 0.0}
    monkeypatch.setenv("PLATE_LOCK_Y", "off")
    assert pl._lock_value(plate, "Lock_Centre_Robot_Y", "PLATE_LOCK_Y") is None
    monkeypatch.setenv("PLATE_LOCK_Y", "0.01")
    assert pl._lock_value(plate, "Lock_Centre_Robot_Y", "PLATE_LOCK_Y") == 0.01
    monkeypatch.delenv("PLATE_LOCK_Y")
    assert pl._lock_value(plate, "Lock_Centre_Robot_Y", "PLATE_LOCK_Y") == 0.0


def test_real_task_file_hint():
    root = os.path.join(os.path.dirname(__file__), "..")
    task = os.path.join(root, "Multiple_Tasks", "tasks", "type2", "18")
    if not os.path.exists(task):
        pytest.skip("task files not present")
    try:
        hint = pl.plate_hint(task, "2", [32, 32])
    except ImportError:
        pytest.skip("bricksim not importable here")
    assert hint == pytest.approx((0.024, 0.024))
