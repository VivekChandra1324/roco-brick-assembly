"""Pure logic of run/phase1/bin_reach.py (no robot, no Kit)."""
import importlib.util
import os
import sys

import numpy as np
import pytest

_d = os.path.join(os.path.dirname(__file__), "..", "run", "phase1")
sys.path.insert(0, _d)
_s = importlib.util.spec_from_file_location("br", os.path.join(_d, "bin_reach.py"))
br = importlib.util.module_from_spec(_s)
_s.loader.exec_module(br)


def test_sample_heights_cover_the_chain_every_10mm_and_include_named_heights():
    hs = br.sample_heights(br.OFFSETS, 0.010)
    assert hs[0] == 0.0 and hs[-1] == pytest.approx(0.150)
    assert len(hs) == 17                      # 0, 10, ..., 150 mm plus the 38.4 mm pre-grasp
    assert 0.0384 in hs and 0.1 in hs and 0.15 in hs
    assert max(np.diff(hs)) <= 0.010 + 1e-9


def test_name_of_height():
    assert br.name_of(0.0) == "grasp"
    assert br.name_of(0.02) == "pregrasp"
    assert br.name_of(0.0384) == "pregrasp"
    assert br.name_of(0.05) == "liftout"
    assert br.name_of(0.12) == "transit"


def test_chain_stats_jump_roll_elbow():
    q0 = np.zeros(7)
    q1 = q0.copy(); q1[3] = -0.5; q1[4] = 0.1          # elbow bends, wrist j5 moves
    q2 = q1.copy(); q2[6] = 0.2                        # wrist j7 moves
    jump, roll, elbow = br.chain_stats([q0, q1, q2])
    assert jump == pytest.approx(0.5)
    assert roll == pytest.approx(0.3)                  # |dj5| + |dj7|
    assert elbow == pytest.approx(0.0)                 # q0 had a straight elbow


def test_boundary_misses_split():
    xs, ys = [0.0, 0.02, 0.04], [0.0, 0.02]
    ok = {}
    for x in xs:
        for y in ys:
            ok[(0.0, "tip_l", (0.0, 180.0), x, y)] = (x == 0.0)
    band, interior = br.boundary_misses(ok, xs, ys)
    assert sorted(k[3] for k in band) == [0.02, 0.02]          # next to the passing column
    assert sorted(k[3] for k in interior) == [0.04, 0.04]


def test_family_map_either_yaw_and_extra():
    rows = [dict(lift=0.0, arm="tip_l", x=0.3, y=0.0, yaw=0.0, ok=False),
            dict(lift=0.0, arm="tip_l", x=0.3, y=0.0, yaw=180.0, ok=True),
            dict(lift=0.0, arm="tip_l", x=0.3, y=0.0, yaw=90.0, ok=False),
            dict(lift=0.0, arm="tip_l", x=0.3, y=0.0, yaw=270.0, ok=False)]
    ok = br.family_map(rows)
    assert ok[(0.0, "tip_l", (0.0, 180.0), 0.3, 0.0)] is True
    assert ok[(0.0, "tip_l", (90.0, 270.0), 0.3, 0.0)] is False
    ok = br.family_map(rows, extra=[(0.0, "tip_l", (90.0, 270.0), 0.3, 0.0)])
    assert ok[(0.0, "tip_l", (90.0, 270.0), 0.3, 0.0)] is True


def test_no_local_name_shadows_a_module_function():
    funcs = {n for n, v in vars(br).items() if callable(v) and not n.startswith("__")}
    for f in (br.run, br.main, br.chain, br.row, br.recheck):
        clash = set(f.__code__.co_varnames + f.__code__.co_cellvars) & funcs
        assert not clash, f"{f.__name__} rebinds {clash}"


def test_flip_defaults_to_home_and_bounds_are_holdable():
    assert br.P["FLIP_FREE"] is False
    assert br.P["FLIP_MIN"] == 0.0 and br.P["FLIP_MAX"] == 0.84    # phase_0: droop 0.16, slips above ~0.84
    assert br.FLIP_JOINT == "torso_flip"


def test_tower_box_and_brick_box_geometry():
    b = br.tower_box(19, 0.0)
    assert b[:4] == pytest.approx((0.292, 0.548, -0.128, 0.128))
    assert b[4] == pytest.approx(0.55) and b[5] == pytest.approx(0.5532 + 19 * 0.0096)
    k = br.brick_box((0.30, 0.0, 0.5548), 0.0)          # tip 4.8 mm over a brick on the table
    assert (k[1] - k[0], k[3] - k[2], k[5] - k[4]) == pytest.approx((0.048, 0.016, 0.0096))
    assert k[4] == pytest.approx(0.55)                   # brick bottom on the table
    k90 = br.brick_box((0.30, 0.0, 0.5548), 270.0)
    assert (k90[1] - k90[0], k90[3] - k90[2]) == pytest.approx((0.016, 0.048))


def test_brick_beside_the_plate_clears_it_but_a_sphere_can_hit():
    tower = br.tower_box(19, 0.0)
    beside = br.brick_box((0.292 - 0.017 - 0.008, 0.0, 0.5548), 270.0)   # 17 mm gap, long side along y
    assert not br.boxes_overlap(beside, tower)
    over = br.brick_box((0.30, 0.0, 0.70), 0.0)                         # above the plate, inside the tower height
    assert br.boxes_overlap(over, tower)
    sph = np.array([[0.28, 0.0, 0.60, 0.02]])                            # 12 mm from the plate face, r 20 mm
    assert br.spheres_hit_box(sph, tower)
    assert not br.spheres_hit_box(np.array([[0.25, 0.0, 0.60, 0.02]]), tower)
