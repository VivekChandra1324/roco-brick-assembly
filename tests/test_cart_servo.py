"""Pure math of run/phase1/cart_servo.py (no robot model, no Kit)."""
import importlib.util
import math
import os
import sys

import numpy as np
import pytest

_d = os.path.join(os.path.dirname(__file__), "..", "run", "phase1")
sys.path.insert(0, _d)
_s = importlib.util.spec_from_file_location("cs", os.path.join(_d, "cart_servo.py"))
cs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(cs)


def test_damping_schedule_is_zero_away_from_a_singularity_and_capped_at_one():
    assert cs.damping(0.5) == 0.0
    assert cs.damping(cs.EPS) == 0.0
    assert cs.damping(0.0) == pytest.approx(cs.LAMBDA_MAX ** 2)
    assert 0 < cs.damping(cs.EPS / 2) < cs.LAMBDA_MAX ** 2


def test_dls_equals_pseudo_inverse_away_from_singularity():
    rng = np.random.default_rng(0)
    J = rng.normal(size=(6, 7))
    Jd, smin, lam2 = cs.dls_inverse(J)
    assert lam2 == 0.0 and smin > cs.EPS
    assert np.allclose(Jd, np.linalg.pinv(J), atol=1e-8)


def test_dls_is_bounded_at_a_singularity():
    J = np.zeros((6, 7)); J[:5, :5] = np.eye(5)          # rank 5: one task direction lost
    Jd, smin, lam2 = cs.dls_inverse(J)
    assert smin == pytest.approx(0.0) and lam2 == pytest.approx(cs.LAMBDA_MAX ** 2)
    assert np.isfinite(Jd).all() and np.abs(Jd).max() <= 1.0 + 1e-9


def test_null_projector_does_not_move_the_task():
    rng = np.random.default_rng(1)
    J = rng.normal(size=(6, 7))
    N = cs.null_projector(J)
    assert np.allclose(J @ N, 0.0, atol=1e-9)
    z = rng.normal(size=7)
    assert np.linalg.norm(N @ z) > 1e-6                    # the 1-D null space exists


def test_grad_mid_points_to_mid_range():
    lo, hi = np.array([-1.0, 0.0]), np.array([1.0, 2.0])
    g = cs.grad_mid(np.array([0.8, 0.2]), lo, hi)
    assert g[0] < 0 and g[1] > 0
    assert np.allclose(cs.grad_mid((lo + hi) / 2, lo, hi), 0.0)


def test_rot_log_round_trip():
    for axis, ang in (((0, 0, 1), 0.3), ((1, 0, 0), -1.2), ((0, 1, 0), math.pi - 1e-3)):
        a = np.array(axis, float) * ang
        th = np.linalg.norm(a); k = a / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        assert np.allclose(cs.rot_log(R), a, atol=1e-6)
    assert np.allclose(cs.rot_log(np.eye(3)), 0.0)


def test_pose_error_signs():
    T = np.eye(4); T[:3, 3] = [0.1, 0.2, 0.3]
    e = cs.pose_error(np.array([0.1, 0.2, 0.4]), np.eye(3), T)
    assert np.allclose(e[:3], [0, 0, 0.1]) and np.allclose(e[3:], 0.0)


class _Arm:
    lo = np.full(7, -1.0); hi = np.full(7, 1.0)


def test_rules():
    arm = _Arm()
    q_ok = np.array([0, 0, 0, -0.5, 0, 0, 0.0])
    assert cs.check_rules(arm, q_ok, q_ok, 0.0) == ""
    assert cs.check_rules(arm, np.array([0.99, 0, 0, -0.5, 0, 0, 0]), q_ok, 0.0) == "margin"
    assert cs.check_rules(arm, np.array([0, 0, 0, -0.1, 0, 0, 0]), q_ok, 0.0) == "elbow"
    far = q_ok.copy(); far[0] = 0.4
    assert cs.check_rules(arm, far, q_ok, 0.010) == "jump"
    assert cs.check_rules(arm, far, q_ok, 0.005) == ""        # not yet 10 mm of travel


def test_barrier_gradient_is_zero_at_mid_and_grows_near_a_stop():
    lo, hi = np.array([-1.0]), np.array([1.0])
    assert cs.grad_barrier(np.array([0.0]), lo, hi) == pytest.approx(0.0)
    g_near = cs.grad_barrier(np.array([0.96]), lo, hi)[0]
    g_mid = cs.grad_barrier(np.array([0.5]), lo, hi)[0]
    assert g_near < g_mid < 0                        # pushes back toward mid, harder near the stop
    assert abs(g_near) > 5 * abs(cs.grad_mid(np.array([0.96]), lo, hi)[0])
