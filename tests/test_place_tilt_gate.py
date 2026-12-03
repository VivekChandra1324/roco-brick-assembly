"""PLACE_TILT_MAX_DEG: a placed brick tilted more than N deg counts as failed (pure, no Kit)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "phase1"))
import press_control as pcl  # noqa: E402


def test_off_never_rejects():
    assert not pcl.place_tilt_rejected(9.5, 0)


def test_single_brick_over_limit_rejected():
    assert pcl.place_tilt_rejected(7.9, 5)     # 145 brick 22 in b1
    assert pcl.place_tilt_rejected(5.2, 5)     # 15 brick 21 in b1


def test_single_brick_at_or_under_limit_kept():
    assert not pcl.place_tilt_rejected(5.0, 5)
    assert not pcl.place_tilt_rejected(0.9, 5)


def test_missing_tilt_not_rejected():
    assert not pcl.place_tilt_rejected(None, 5)
