import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "phase1"))
import camera_views as cv  # noqa: E402


def test_look_at_projects_target_to_centre():
    T = cv.look_at((1.0, 0.0, 1.0), (0.4, 0.0, 0.55))
    uv, z = cv.project(T, np.array([[0.4, 0.0, 0.55]]))
    assert np.allclose(uv[0], (cv.W / 2, cv.H / 2), atol=1e-6) and z[0] > 0
    # robot +y (left) appears on the image RIGHT when looking back at the robot (-x)
    uv2, _ = cv.project(T, np.array([[0.4, 0.1, 0.55]]))
    assert uv2[0, 0] > cv.W / 2


def test_straight_down_view_is_defined():
    T = cv.look_at((0.4, 0.0, 1.5), (0.4, 0.0, 0.55))
    assert np.allclose(T[:3, 2], (0, 0, -1)) and abs(np.linalg.det(T[:3, :3]) - 1) < 1e-9


def test_points_behind_camera_are_not_in_image():
    T = cv.look_at((0.0, 0.0, 1.0), (1.0, 0.0, 1.0))
    uv, z = cv.project(T, np.array([[-1.0, 0.0, 1.0]]))
    assert z[0] < 0 and not cv.in_image(uv)[0]


def test_brick_pixels_scale_with_distance():
    # top face 16 x 8 mm seen straight down from 0.5 m at fx 466: 14.9 x 7.5 px
    T = cv.look_at((0.4, 0.0, 1.05), (0.4, 0.0, 0.55))
    full, small = cv.brick_pixels(T, (0.4, 0.0, 0.55))
    assert abs(full - (466.1 * 0.016 / 0.5) * (466.1 * 0.008 / 0.5)) < 0.5
    assert abs(small - full * (224 / 640) * (224 / 480)) < 1e-6
    far, _ = cv.brick_pixels(cv.look_at((0.4, 0.0, 1.55), (0.4, 0.0, 0.55)), (0.4, 0.0, 0.55))
    assert abs(far / full - 0.25) < 0.01                 # twice as far -> a quarter of the area


def test_ray_blocked():
    o, p = np.zeros(3), np.array([1.0, 0, 0])
    assert cv.ray_blocked(o, p, np.array([[0.5, 0.0, 0.0]]), np.array([0.05]))
    assert not cv.ray_blocked(o, p, np.array([[0.5, 0.2, 0.0]]), np.array([0.05]))
    # a sphere around the target itself (fingers holding the brick) does not block
    assert not cv.ray_blocked(o, p, np.array([[1.0, 0.0, 0.0]]), np.array([0.005]))
