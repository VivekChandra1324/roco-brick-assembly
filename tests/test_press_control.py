"""run/phase1/press_control.py: admittance law and lateral error."""
import importlib.util
import math
import os

import numpy as np
import pytest

_p = os.path.join(os.path.dirname(__file__), "..", "run", "phase1", "press_control.py")
_s = importlib.util.spec_from_file_location("pc", _p)
pc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pc)

DT = 1.0 / 60.0


def test_moves_down_below_target_and_up_above_it():
    assert pc.admittance_step(0.0, 0.0, DT) == pytest.approx(pc.V_DOWN * DT)
    assert pc.admittance_step(0.001, 1.6, DT) < 0.001
    assert pc.admittance_step(0.001, 1.0, DT) > 0.001


def test_back_off_is_capped_and_depth_is_clamped():
    z = pc.admittance_step(0.001, 100.0, DT)
    assert z == pytest.approx(0.001 - pc.V_UP * DT)
    assert pc.admittance_step(0.006, 0.0, DT) == pytest.approx(0.006)
    assert pc.admittance_step(-0.003, 50.0, DT) == pytest.approx(-0.003)


def test_settles_where_a_spring_gives_the_target_force():
    # a contact spring of 2000 N/m starting at depth 0: the law must settle
    # near F_TARGET / k = 0.75 mm and hold there
    z = 0.0
    for _ in range(3000):
        F = max(0.0, 2000.0 * z)
        z = pc.admittance_step(z, F, DT)
    assert 2000.0 * z == pytest.approx(pc.F_TARGET, abs=0.1)


def test_lateral_error_is_in_the_plate_frame():
    Ts = np.eye(4)
    a = math.radians(90.0)
    Ts[:3, :3] = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    Ts[:3, 3] = [0.4, 0.0, 0.55]
    Tb = Ts.copy()
    Tb[:3, 3] += [0.0, 0.004, 0.002]          # 4 mm along world y = seat x, 2 mm up
    e, n = pc.lateral_error(Ts, Tb)
    assert n == pytest.approx(0.004)
    assert np.allclose(e, [0.0, 0.004, 0.0], atol=1e-12)
