import os
import sys

import numpy as np
import pytest

pytest.importorskip("cv2")   # mask_projection draws with OpenCV (full env)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "phase1"))
import camera_views as cv  # noqa: E402
import mask_projection as mp  # noqa: E402

W, H, F = 640, 480, 800.0


def seat(x, y, z, yaw_deg=0.0):
    a = np.radians(yaw_deg)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    T[:3, 3] = (x, y, z)
    return T


def test_box_corners_bottom_origin_and_axes():
    c = mp.box_corners(seat(0.4, 0.0, 0.55), 4, 2)
    assert np.isclose(c[:, 2].min(), 0.55) and np.isclose(c[:, 2].max(), 0.55 + mp.BRICK_H + mp.STUD_H)
    assert np.isclose(np.ptp(c[:, 0]), 0.032) and np.isclose(np.ptp(c[:, 1]), 0.016)    # L along x
    c90 = mp.box_corners(seat(0.4, 0.0, 0.55, 90), 4, 2)
    assert np.isclose(np.ptp(c90[:, 0]), 0.016) and np.isclose(np.ptp(c90[:, 1]), 0.032)


def test_mask_area_matches_projection_from_above():
    T_cam = cv.look_at((0.4, 0.0, 1.05), (0.4, 0.0, 0.55))
    t, s = mp.masks(T_cam, F, W, H, seat(0.4, 0.0, 0.55), (4, 2))
    # top face 32 x 16 mm at ~0.489 m -> about 52 x 26 px (sides add a little)
    area = (t > 0).sum()
    assert 1100 < area < 1800, area
    assert set(np.unique(t)) <= {0, 255} and (s == 0).all()          # no seat given


def test_depth_occluder_removes_pixels():
    T_cam = cv.look_at((0.4, 0.0, 1.05), (0.4, 0.0, 0.55))
    depth = np.full((H, W), 0.5)                    # the brick top is at ~0.489 m
    depth[:, : W // 2] = 0.30                       # a finger covers the left half of the image
    t, _ = mp.masks(T_cam, F, W, H, seat(0.4, 0.0, 0.55), (4, 2), depth=depth)
    assert (t[:, : W // 2] == 0).all() and (t[:, W // 2:] > 0).any()


def test_seat_kept_where_only_the_target_hides_it():
    T_cam = cv.look_at((0.4, 0.0, 1.05), (0.4, 0.0, 0.55))
    T_seat = seat(0.4, 0.0, 0.5532)
    T_held = seat(0.4, 0.0, 0.58)                   # held 2.7 cm above the seat, same footprint
    depth = np.full((H, W), 0.5)
    t_raw, _ = mp.masks(T_cam, F, W, H, T_held, (4, 2))
    depth[t_raw > 0] = 1.05 - 0.58 - mp.BRICK_H - mp.STUD_H     # the held brick top is what the camera sees
    t, s = mp.masks(T_cam, F, W, H, T_held, (4, 2), T_seat=T_seat, depth=depth)
    assert (s > 0).sum() > 0.8 * (mp.masks(T_cam, F, W, H, None, (4, 2), T_seat=T_seat)[1] > 0).sum()


def test_supports_found_by_height_and_overlap():
    T_seat = seat(0.42, 0.0, 0.5532 + mp.BRICK_H)
    placed = {1: (seat(0.42, 0.012, 0.5532), 4, 2),          # under the seat, overlapping
              2: (seat(0.42, 0.100, 0.5532), 4, 2),          # same layer, far away
              3: (seat(0.42, 0.0, 0.5532 - mp.BRICK_H), 4, 2)}   # one layer lower
    assert mp.supports(T_seat, 4, 2, placed) == [1]


def test_dim_keeps_inside_and_darkens_outside():
    rgb = np.full((50, 50, 3), 200, np.uint8)
    m = np.zeros((50, 50), np.uint8)
    m[20:30, 20:30] = 255
    out = mp.dim(rgb, m, level=0.25, edge_px=0)
    assert out[25, 25, 0] == 200 and out[0, 0, 0] == 50
