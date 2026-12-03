import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "phase1"))
import camera_views as cv  # noqa: E402
import workspace_camera as wc  # noqa: E402


def test_design_frames_the_plate_and_tower():
    T, f = wc.design()
    uv, z = cv.project(T, wc.plate_box(), f, wc.W, wc.H)
    assert (z > 0).all() and cv.in_image(uv, wc.W, wc.H).all()
    assert 1000 < f < 2000                         # a narrow lens, about 20-30 deg wide
    # a 2x1 brick at the plate centre is much bigger than in a whole-bin view (2-9 px)
    _, px = cv.brick_pixels(T, (0.42, 0.0, wc.PLATE_Z), f, wc.W, wc.H)
    assert px > 15


def test_camera_sits_right_of_robot_and_looks_down_across():
    T, _ = wc.design()
    assert T[1, 3] < -0.5 and T[2, 3] > wc.PLATE_Z + 0.3
    fwd = T[:3, 2]
    assert fwd[1] > 0.7 and fwd[2] < -0.3           # looks toward +y (across the plate) and down


def test_usd_cv_round_trip_and_lens():
    T, f = wc.design()
    assert np.allclose(wc.cv_from_usd(wc.usd_from_cv(T)), T)
    U = wc.usd_from_cv(T)
    assert np.allclose(-U[:3, 2], T[:3, 2]) and np.allclose(U[:3, 1], -T[:3, 1])   # USD: -Z forward, +Y up
    lens = wc.usd_lens(f)
    assert np.isclose(wc.W * lens["focalLength"] / lens["horizontalAperture"], f)
    assert np.isclose(lens["horizontalAperture"] / lens["verticalAperture"], wc.W / wc.H)
