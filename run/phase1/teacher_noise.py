"""Perturbations for the per-brick teacher (the demonstration data generator).

Pure logic, no Kit (tests/test_teacher_noise.py). Every switch that uses this is off by
default; the noise is on only when TEACHER_SEED is set.

Rules:
  * every random draw is keyed by (seed, task, brick, retry index, kind), never one shared
    sequential stream: brick k gets the same noise whether or not brick k-1 was retried, and a
    retry (retry index 1, 2) gets a fresh draw instead of repeating the failed one;
  * grasp-offset noise moves the pinch only along the gripped face (the brick's length; the
    jaws close across its width), capped by the face length so the pad stays on the brick:
    0 on an 8 mm face, 1 mm on a 16 mm face, the full amplitude on 32 mm and longer;
  * bin noise moves a loose bin brick only if it then stays clear of every other bin brick.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

STUD_MM = 8.0
PAD_MM = 9.5          # finger pad extent along the face (pad 8.8 x 7.2-9.5 mm; the larger, to be safe)
PAD_EDGE_MM = 1.0     # pad edge kept at least this far inside the face end
KINDS = {"bin": 1, "grasp": 2, "handover": 3}


def rng_for(seed, task, part, retry, kind):
    """A generator keyed by (seed, task, part, retry index, kind)."""
    key = [int(seed) & 0xFFFFFFFF, zlib.crc32(str(task).encode()) & 0xFFFFFFFF,
           int(part) & 0xFFFFFFFF, int(retry) & 0xFFFFFFFF, KINDS[kind]]
    return np.random.default_rng(np.random.SeedSequence(key))


def grasp_cap_mm(face_mm, amp_mm):
    """Largest grasp-offset noise (mm) along a gripped face of this length."""
    if face_mm <= 8.0 + 1e-6:
        return 0.0
    if face_mm <= 16.0 + 1e-6:
        return min(1.0, amp_mm)
    return amp_mm


def grasp_noise(rng, face_mm, amp_mm, yaw_amp_deg, u_now_mm=0.0):
    """(du_mm, dyaw_deg) for one grasp. du is uniform within the face cap, then limited so
    the pad (centred at u_now + du) stays PAD_EDGE_MM inside the face."""
    cap = grasp_cap_mm(face_mm, amp_mm)
    du = float(rng.uniform(-cap, cap)) if cap > 0 else 0.0
    room = max(face_mm / 2.0 - PAD_MM / 2.0 - PAD_EDGE_MM, 0.0)
    u = float(np.clip(u_now_mm + du, -room, room)) if abs(u_now_mm) <= room else u_now_mm
    dyaw = float(rng.uniform(-yaw_amp_deg, yaw_amp_deg)) if yaw_amp_deg > 0 else 0.0
    return u - u_now_mm, dyaw


def handover_noise(rng, amp_mm):
    """(dx_mm, dy_mm): a lateral offset of the handover pose, uniform in [-amp, amp] per axis."""
    if amp_mm <= 0:
        return 0.0, 0.0
    return float(rng.uniform(-amp_mm, amp_mm)), float(rng.uniform(-amp_mm, amp_mm))


def bin_noise(rng, amp_mm, amp_deg):
    """(dx_mm, dy_mm, dyaw_deg) for one bin brick."""
    dx, dy = handover_noise(rng, amp_mm)
    dyaw = float(rng.uniform(-amp_deg, amp_deg)) if amp_deg > 0 else 0.0
    return dx, dy, dyaw


def rect_corners(cx, cy, yaw_deg, length_mm, width_mm):
    """The four corners (mm) of a brick footprint centred at (cx, cy), length along yaw."""
    a = math.radians(yaw_deg)
    ux, uy = math.cos(a), math.sin(a)
    vx, vy = -uy, ux
    hl, hw = length_mm / 2.0, width_mm / 2.0
    return np.array([[cx + sx * hl * ux + sy * hw * vx, cy + sx * hl * uy + sy * hw * vy]
                     for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def rect_gap_mm(a, b):
    """Separating-axis gap (mm) between two convex footprints (corner arrays); <= 0 = overlap.
    It is the largest separation over the four edge normals: a lower bound of the true gap."""
    best = -1e9
    for P in (a, b):
        for i in range(4):
            e = P[(i + 1) % 4] - P[i]
            n = np.array([-e[1], e[0]]) / max(np.linalg.norm(e), 1e-12)
            pa, pb = a @ n, b @ n
            best = max(best, pb.min() - pa.max(), pa.min() - pb.max())
    return float(best)


def clear_of_others(rect, others, margin_mm):
    """True if the footprint keeps at least margin_mm from every other footprint."""
    return all(rect_gap_mm(rect, o) >= margin_mm for o in others)
