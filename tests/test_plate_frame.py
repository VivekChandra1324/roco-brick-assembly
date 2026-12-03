"""run/phase1/plate_frame.py: seats follow the plate's full pose."""
import importlib.util
import math
import os

import numpy as np
import pytest

_p = os.path.join(os.path.dirname(__file__), "..", "run", "phase1", "plate_frame.py")
_s = importlib.util.spec_from_file_location("pf", _p)
pf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pf)

SEAT = {"rx": 0.040, "ry": -0.016, "z": 0.5532, "yaw": 90.0}
C0 = np.array([0.42, 0.0, 0.55])


def _pose(x, y, z, yaw):
    T = np.eye(4)
    T[:3, :3] = pf.rz(yaw)
    T[:3, 3] = [x, y, z]
    return T


def test_unmoved_plate_gives_the_start_seat():
    T0 = _pose(0.3, 0.1, 0.5, 90.0)
    T = pf.seat_now(T0, T0, C0, SEAT)
    assert np.allclose(T[:3, 3], [0.46, -0.016, 0.5532])
    assert pf.yaw_deg(T) == pytest.approx(90.0)


def test_translation_only_moves_every_seat_the_same():
    T0 = _pose(0.3, 0.1, 0.5, 90.0)
    T1 = _pose(0.3065, 0.101, 0.5, 90.0)
    T = pf.seat_now(T1, T0, C0, SEAT)
    assert np.allclose(T[:3, 3], [0.46 + 0.0065, -0.016 + 0.001, 0.5532])


def test_a_turned_plate_turns_the_seat_about_the_plate_origin():
    # plate prim origin at the plate centre; the plate turns 2 deg about it
    T0 = _pose(C0[0], C0[1], C0[2], 0.0)
    T1 = _pose(C0[0], C0[1], C0[2], 2.0)
    T = pf.seat_now(T1, T0, C0, SEAT)
    a = math.radians(2.0)
    exp = C0[:2] + np.array([math.cos(a) * 0.040 + math.sin(a) * 0.016,
                             math.sin(a) * 0.040 - math.cos(a) * 0.016])
    assert np.allclose(T[:2, 3], exp, atol=1e-9)
    assert pf.yaw_deg(T) == pytest.approx(92.0)
    # 2 deg at 43 mm from the centre is a 1.5 mm error if only translated
    assert np.linalg.norm(T[:2, 3] - (C0[:2] + [0.040, -0.016])) > 0.0014


def test_box_turns_with_the_plate():
    T0 = _pose(C0[0], C0[1], C0[2], 0.0)
    T1 = _pose(C0[0] + 0.005, C0[1], C0[2], 3.0)
    c, R, dims = pf.box_now(T1, T0, C0 - [0.128, 0.128, 0.002], C0 + [0.128, 0.128, 0.002])
    assert np.allclose(c, C0 + [0.005, 0, 0])
    assert np.allclose(dims, [0.256, 0.256, 0.004])
    assert np.allclose(R, pf.rz(3.0))
