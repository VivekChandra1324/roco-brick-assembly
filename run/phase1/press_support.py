"""Where to hold a brick so the press goes through its support (pure, no Kit).

A brick on layer >= 1 may rest on the layer below over only part of its
length (type2/18 part 3: 4 of 8 studs, all on one half). The jaws hold the
brick at its centre, so the press pushes at the edge of the support and tips
the brick (Oct 1). The fix used by assembly cells is to push where the part is
supported. Here: hold the brick at the centroid of its SUPPORTED studs, along
its long axis (local x), clipped so the pads stay one stud inside the ends.

Seats are dicts with rx, ry (m), yaw (deg) and layer, as from
plate_x_lift.load_bricks; sizes map part -> (L, W) in studs, L along local x.
"""
from __future__ import annotations

import math

STUD = 0.008


def stud_centres(seat, L, W):
    """(x, y, u) of every stud: plate-frame centre and its local x coordinate u."""
    a = math.radians(seat["yaw"])
    c, s = math.cos(a), math.sin(a)
    out = []
    for i in range(L):
        for j in range(W):
            u = (i - (L - 1) / 2) * STUD
            v = (j - (W - 1) / 2) * STUD
            out.append((seat["rx"] + c * u - s * v, seat["ry"] + s * u + c * v, u))
    return out


def covers(seat, L, W, x, y):
    """True when the point (x, y) lies on the footprint of `seat`."""
    a = math.radians(seat["yaw"])
    c, s = math.cos(a), math.sin(a)
    dx, dy = x - seat["rx"], y - seat["ry"]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return abs(u) < L * STUD / 2 - 1e-4 and abs(v) < W * STUD / 2 - 1e-4


def supported_studs(seat, L, W, below, sizes):
    """How many studs of this brick rest on a brick of `below` (seats of the
    layer under it). 0 on layer >= 1 means nothing holds the brick from below:
    a press from above goes into empty space (Nov 14: type2/C part 8 hangs
    under part 9; 13 of 591 type2 bricks are like this)."""
    return sum(1 for x, y, u in stud_centres(seat, L, W)
               if any(covers(b, *sizes[b["part"]], x, y) for b in below))


def support_offset(seat, L, W, below, sizes, min_shift=0.5 * STUD, min_gap=0.0):
    """Grasp offset along the brick's local x (m): the centroid of the studs
    that rest on a brick of the layer below, clipped to +-(L/2 - 1) studs.
    0 on layer 0 (the plate supports everything), when nothing below supports
    it, or when the centroid is within `min_shift` of the centre.
    `min_gap` (Oct 31): also 0 unless the brick's centre lies more than this
    outside the supported studs, i.e. the brick hangs off its support (type2/2
    part 5: 20 mm). Half-supported bricks (type2/18: 4 mm) keep the centre."""
    if seat["layer"] == 0:
        return 0.0
    sup = [u for x, y, u in stud_centres(seat, L, W)
           if any(covers(b, *sizes[b["part"]], x, y) for b in below)]
    if not sup:
        return 0.0
    gap = 0.0 if min(sup) <= 0.0 <= max(sup) else min(abs(min(sup)), abs(max(sup)))
    if min_gap > 0.0 and gap <= min_gap:
        return 0.0
    d = sum(sup) / len(sup)
    if abs(d) < min_shift:
        return 0.0
    lim = max(0.0, (L / 2 - 1) * STUD)
    return max(-lim, min(lim, d))


def seat_variant(seat_yaw, brick_yaw):
    """The seat variant (0 or pi) with the smaller wrist turn, predicted before
    the pick: the brick turns by seat_yaw + extra - brick_yaw."""
    def turn(extra):
        t = math.radians(seat_yaw - brick_yaw) + extra
        return abs(math.atan2(math.sin(t), math.cos(t)))
    return 0.0 if turn(0.0) <= turn(math.pi) else math.pi
