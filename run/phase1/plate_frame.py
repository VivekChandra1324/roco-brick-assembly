"""Seats and the plate box in the PLATE frame (pure, no Kit).

The robot knocks the plate (CONTRIBUTING.md fact 5). A seat is fixed relative to
the plate, so its world pose must follow the plate's full pose (position AND
rotation), not only its translation. With T0 the plate prim's pose when the
task starts and T the pose now, the plate moved by D = T @ inv(T0), and
every seat and the plate box move by D:

    T_seat(now) = D @ T_seat(start)

Oct 1, type2/143: the plate moved 6.6 mm at part 18 and every later brick
failed to snap; the seats then followed the translation only.
"""
from __future__ import annotations

import math

import numpy as np


def rz(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def plate_motion(T_now, T0):
    """The plate's rigid motion since the start: D = T_now @ inv(T0)."""
    return np.asarray(T_now, float) @ np.linalg.inv(np.asarray(T0, float))


def seat_at_start(centre0, seat):
    """A seat's pose at the start: the plate centre measured then, plus the
    task's offset (rx, ry), the absolute height z and the yaw (deg)."""
    T = np.eye(4)
    T[:3, :3] = rz(seat["yaw"])
    T[:3, 3] = [centre0[0] + seat["rx"], centre0[1] + seat["ry"], seat["z"]]
    return T


def seat_now(T_now, T0, centre0, seat):
    """The seat's pose now, carried by the plate's full motion."""
    return plate_motion(T_now, T0) @ seat_at_start(centre0, seat)


def yaw_deg(T):
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))


def box_now(T_now, T0, mn0, mx0):
    """The plate box now: its centre carried by the motion, its rotation the
    motion's rotation, its size the size measured on the clean plate."""
    D = plate_motion(T_now, T0)
    c0 = (np.asarray(mn0, float) + np.asarray(mx0, float)) / 2.0
    c = D[:3, :3] @ c0 + D[:3, 3]
    return c, D[:3, :3], np.asarray(mx0, float) - np.asarray(mn0, float)
