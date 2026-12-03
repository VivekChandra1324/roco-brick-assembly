"""Teacher perturbations (pure, no Kit): keyed RNG, grasp clamp, bin clearance."""
import os
import sys


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "phase1"))
import teacher_noise as tn  # noqa: E402


def draw(part, retry, kind="grasp", seed=7, task="type2/83"):
    return tn.rng_for(seed, task, part, retry, kind).uniform(-1, 1)


def test_brick_noise_does_not_depend_on_other_bricks_or_order():
    # brick 8 gets the same draw whether brick 7 was retried (drawn twice) or not
    a = draw(8, 0)
    draw(7, 0); draw(7, 1)
    assert draw(8, 0) == a


def test_retry_gets_fresh_noise():
    assert draw(8, 0) != draw(8, 1)
    assert draw(8, 1) != draw(8, 2)


def test_kinds_seeds_tasks_differ():
    assert draw(8, 0, "grasp") != draw(8, 0, "handover")
    assert draw(8, 0, seed=7) != draw(8, 0, seed=8)
    assert draw(8, 0, task="type2/83") != draw(8, 0, task="type2/79")


def test_grasp_cap_by_face_length():
    assert tn.grasp_cap_mm(8.0, 2.0) == 0.0     # 8 mm face (end grip of a 1xN)
    assert tn.grasp_cap_mm(16.0, 2.0) == 1.0    # 1x2, 2x2 long side
    assert tn.grasp_cap_mm(32.0, 2.0) == 2.0    # 2x4
    assert tn.grasp_cap_mm(48.0, 2.0) == 2.0    # 2x6


def test_pad_stays_on_the_face():
    # 1x2 / 2x2 (16 mm face), 2x4 (32), 2x6 (48): over many draws the pad centre stays inside
    for face in (16.0, 32.0, 48.0):
        room = face / 2 - tn.PAD_MM / 2 - tn.PAD_EDGE_MM
        for i in range(500):
            r = tn.rng_for(1, "t", i, 0, "grasp")
            du, dyaw = tn.grasp_noise(r, face, 2.0, 2.0)
            assert abs(du) <= tn.grasp_cap_mm(face, 2.0) + 1e-9
            assert abs(du) <= room + 1e-9
            assert abs(dyaw) <= 2.0


def test_pinch_already_shifted_is_limited_not_pushed_off():
    # a 2x4 pinched 9 mm toward one end (over its support): noise may not push the pad past the end
    room = 32.0 / 2 - tn.PAD_MM / 2 - tn.PAD_EDGE_MM      # 10.25 mm
    for i in range(500):
        du, _ = tn.grasp_noise(tn.rng_for(2, "t", i, 0, "grasp"), 32.0, 2.0, 0.0, u_now_mm=9.0)
        assert abs(9.0 + du) <= room + 1e-9


def test_eight_mm_face_gets_no_offset():
    du, _ = tn.grasp_noise(tn.rng_for(3, "t", 1, 0, "grasp"), 8.0, 2.0, 2.0)
    assert du == 0.0


def test_rect_gap():
    a = tn.rect_corners(0, 0, 0, 16, 8)
    b = tn.rect_corners(20, 0, 0, 16, 8)          # 4 mm apart along x
    assert abs(tn.rect_gap_mm(a, b) - 4.0) < 1e-9
    c = tn.rect_corners(10, 0, 0, 16, 8)          # overlaps a
    assert tn.rect_gap_mm(a, c) < 0
    assert tn.clear_of_others(a, [b], 1.0)
    assert not tn.clear_of_others(a, [b], 5.0)


def test_rect_gap_rotated():
    a = tn.rect_corners(0, 0, 0, 16, 8)
    b = tn.rect_corners(0, 0, 90, 16, 8)          # a cross: overlaps
    assert tn.rect_gap_mm(a, b) < 0
    d = tn.rect_corners(0, 30, 45, 16, 8)
    assert tn.rect_gap_mm(a, d) > 15
