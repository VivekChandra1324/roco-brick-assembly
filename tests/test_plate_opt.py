"""Pure-logic tests for run/phase1/plate_opt.py (no Kit, no IK)."""
import importlib.util
import os

import numpy as np
import pytest

_p = os.path.join(os.path.dirname(__file__), "..", "run", "phase1", "plate_opt.py")
_spec = importlib.util.spec_from_file_location("plate_opt", _p)
po = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(po)


def test_yoshikawa_known_values():
    assert po.yoshikawa(np.diag([2.0, 3.0])) == pytest.approx(6.0)
    # rank-deficient -> 0
    assert po.yoshikawa(np.array([[1.0, 0, 0], [2.0, 0, 0]])) == pytest.approx(0.0)
    # wide matrix: sqrt(det(J J^T))
    J = np.array([[1.0, 0, 1], [0, 1, 0]])
    assert po.yoshikawa(J) == pytest.approx(np.sqrt(2.0))


def test_inv_cond():
    assert po.inv_cond(np.diag([4.0, 2.0])) == pytest.approx(0.5)
    assert po.inv_cond(np.array([[1.0, 0], [0, 0]])) == pytest.approx(0.0)


def test_joint_margin():
    m, i = po.joint_margin([0.0, 0.95], [-1, -1], [1, 1])
    assert m == pytest.approx(0.05) and i == 1


def test_plate_points_are_the_8_corners():
    pts = po.plate_points(0.4, 0.0, 0.128, [("bottom", 0.55), ("top", 0.70)])
    assert len(pts) == 8
    xy = {(p[1], p[2]) for p in pts}
    assert xy == {(0.528, 0.128), (0.528, -0.128), (0.272, 0.128), (0.272, -0.128)}
    assert {p[3] for p in pts} == {0.55, 0.70}


def test_robot_to_world_matches_the_config_plate():
    # current plate reference: world (-0.09, -0.34, 0) == robot (0.26, 0.09, 0.55)
    assert po.robot_to_world(0.26, 0.09, 0.55) == pytest.approx((-0.09, -0.34, 0.0))


def test_score_candidate_rules():
    ok = {("a", "tip_l"): 0.3, ("a", "tip_r"): 0.2,
          ("b", "tip_l"): 0.1, ("b", "tip_r"): 0.4}
    valid, score, worst, _ = po.score_candidate(ok, 2)
    assert valid and score == pytest.approx(0.1) and worst == "b"
    bad = dict(ok)
    bad[("a", "tip_r")] = None
    assert po.score_candidate(bad, 2)[0] is False
    # refuses to call a candidate valid when points are missing
    assert po.score_candidate({("a", "tip_l"): 1, ("a", "tip_r"): 1}, 2)[0] is False


def test_choose_maximises_the_worst_point():
    rows = [{"valid": True, "score": 0.1, "xc": 0.3},
            {"valid": True, "score": 0.2, "xc": 0.4},
            {"valid": False, "score": None, "xc": 0.5}]
    assert po.choose(rows)["xc"] == 0.4
    assert po.choose([rows[2]]) is None
