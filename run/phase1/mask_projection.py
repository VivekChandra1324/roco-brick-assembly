"""Brick masks drawn from known poses (Nov 7, 2026). Pure numpy + cv2, no Kit.

BrickCraft (arXiv 2605.07605) points the policy at the bricks of one assembly
step by dimming the workspace image outside two masks. We draw the masks from
geometry the scripted controller already knows, not from a segmentation model:
- `target`: the brick being placed (in the bin, then in the hand);
- `seat`: where it goes = the seat footprint + the support bricks under it
  (layer 0: the footprint on the plate).

Frames and units: robot frame, metres. A brick's pose origin is the centre of
its BOTTOM face, z up (checked on the type2/18 pilot: a bin brick sits at the
table height 0.550, layers step 9.6 mm, a snapped brick ends exactly on its
seat pose). L studs along the brick's local x, W along local y (checked on
the wrist frames, `validate` in camera_views.py style).

Camera: OpenCV convention (x right, y down, z forward), pose T_cam in the
robot frame, focal fx = fy = f, centre (w/2, h/2).

Occlusion: with a depth image (`distance_to_image_plane`, metres), a mask
pixel survives only if the rendered depth there is not much nearer than the
brick, so fingers and other bricks hide the mask as in the RGB image.
"""
from __future__ import annotations

import numpy as np

STUD = 0.008             # m, stud pitch
BRICK_H = 0.0096         # m, brick body height (one layer)
STUD_H = 0.0017          # m, stud height above the body


def box_corners(T, L, W, h0=0.0, h1=BRICK_H + STUD_H):
    """8 corners (robot frame) of an L x W stud box between heights h0..h1
    above the pose origin (the bottom face)."""
    hx, hy = L * STUD / 2, W * STUD / 2
    c = np.array([[sx * hx, sy * hy, z] for sx in (-1, 1) for sy in (-1, 1) for z in (h0, h1)])
    return c @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


def project(T_cam, pts, f, w, h):
    P = (np.asarray(pts, float) - T_cam[:3, 3]) @ T_cam[:3, :3]
    z = P[:, 2]
    uv = np.stack([f * P[:, 0] / z + w / 2, f * P[:, 1] / z + h / 2], axis=1)
    return uv, z


def hull_mask(uv, w, h):
    """Filled convex hull of projected points (uint8 0/1). Empty when no point
    is in front of the camera."""
    import cv2
    m = np.zeros((h, w), np.uint8)
    if len(uv) < 3 or not np.all(np.isfinite(uv)):
        return m
    pts = np.clip(np.round(uv), -10 * max(w, h), 10 * max(w, h)).astype(np.int32)
    cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
    return m


def box_mask(T_cam, f, w, h, corners, depth=None, tol=0.004):
    """Mask of a box given its 8 corners. With a depth image, pixels where the
    scene is nearer than the box's nearest corner minus `tol` are removed."""
    uv, z = project(T_cam, corners, f, w, h)
    if np.any(z <= 1e-4):
        return np.zeros((h, w), np.uint8)
    m = hull_mask(uv, w, h)
    if depth is not None:
        d = np.asarray(depth, float).reshape(h, w)
        m &= (np.nan_to_num(d, nan=np.inf, posinf=np.inf) >= z.min() - tol).astype(np.uint8)
    return m


def supports(T_seat, L, W, placed, z_tol=0.002, n=5):
    """Ids of placed bricks directly under the seat: their top face is at the
    seat height (+-z_tol) and they cover part of the seat footprint.
    placed: {id: (T, L, W)} in the robot frame."""
    hx, hy = L * STUD / 2, W * STUD / 2
    gx, gy = np.meshgrid(np.linspace(-hx * 0.9, hx * 0.9, n), np.linspace(-hy * 0.9, hy * 0.9, n))
    pts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size), np.ones(gx.size)], axis=1) @ np.asarray(T_seat).T
    out = []
    for k, (T, Lk, Wk) in placed.items():
        T = np.asarray(T)
        if abs((T[2, 3] + BRICK_H) - T_seat[2, 3]) > z_tol:
            continue
        loc = (pts[:, :3] - T[:3, 3]) @ T[:3, :3]
        if np.any((np.abs(loc[:, 0]) <= Lk * STUD / 2) & (np.abs(loc[:, 1]) <= Wk * STUD / 2)):
            out.append(k)
    return out


def masks(T_cam, f, w, h, T_target, LW, T_seat=None, support_list=(), depth=None, tol=0.004):
    """(target, seat) uint8 0/255 masks.
    target: the brick being placed (depth-tested).
    seat: the seat footprint (a thin slab on the seat plane) + the support bricks;
    pixels covered by the target brick count as seat too, so the seat does not
    vanish when the held brick hides it (the policy must still see where it goes)."""
    L, W = LW
    empty = np.zeros((h, w), np.uint8)
    tgt, tgt_raw = empty, empty
    if T_target is not None:
        corners = box_corners(T_target, L, W)
        tgt = box_mask(T_cam, f, w, h, corners, depth, tol)
        tgt_raw = box_mask(T_cam, f, w, h, corners, None)
    seat = empty.copy()
    if T_seat is not None:
        slab = box_corners(T_seat, L, W, 0.0, 0.0005)
        seat_vis = box_mask(T_cam, f, w, h, slab, depth, tol)
        seat_raw = box_mask(T_cam, f, w, h, slab, None)
        seat |= seat_vis | (seat_raw & tgt_raw)        # hidden only by the target brick: keep
        for (Tk, Lk, Wk) in support_list:
            seat |= box_mask(T_cam, f, w, h, box_corners(Tk, Lk, Wk), depth, tol)
    return tgt * 255, seat * 255


def dim(rgb, mask, level=0.25, edge_px=10):
    """BrickCraft dimming: pixels outside the mask at `level` brightness with a
    soft edge of about `edge_px` pixels. rgb uint8 (H, W, 3), mask (H, W) 0/255."""
    import cv2
    m = (np.asarray(mask) > 127).astype(np.float32)
    if edge_px > 0:
        k = 2 * int(edge_px) + 1
        m = cv2.GaussianBlur(m, (k, k), edge_px / 2.0)
    gain = level + (1.0 - level) * m
    return np.clip(np.asarray(rgb, np.float32) * gain[..., None], 0, 255).astype(np.uint8)
