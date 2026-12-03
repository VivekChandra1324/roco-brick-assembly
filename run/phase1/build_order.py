"""Build order within a layer that keeps the fingers clear (pure, no Kit).

The jaws close across a brick's short side, so each finger sits just outside
one long side of the brick. A brick ALREADY on the plate in that zone is hit
by the finger on the way down (Oct 1, type2/44: placing part 3 moved parts 1
and 2 by ~2 mm during the descent, before any press). Bricks of one layer all
rest on the layer below, so their order is free; assembly-sequence planners
use that freedom for gripper access. Here: a greedy order that places a brick
while its finger zones are still empty.

Seats are dicts with part, rx, ry (m), yaw (deg), layer; sizes map
part -> (L, W) in studs, L along the brick's local x.
"""
from __future__ import annotations

import math

STUD = 0.008
ZONE_ALONG = 0.012     # m: half-length of a finger zone along the long axis
ZONE_OUT = 0.009       # m: how far outside the long side a finger reaches


def _studs(seat, L, W):
    a = math.radians(seat["yaw"])
    c, s = math.cos(a), math.sin(a)
    for i in range(L):
        for j in range(W):
            u = (i - (L - 1) / 2) * STUD
            v = (j - (W - 1) / 2) * STUD
            yield seat["rx"] + c * u - s * v, seat["ry"] + s * u + c * v


def in_finger_zone(seat, size, other, osize):
    """True when a stud of `other` lies in a finger zone of `seat`."""
    a = math.radians(seat["yaw"])
    ux, uy = math.cos(a), math.sin(a)
    half_w = size[1] * STUD / 2
    for x, y in _studs(other, *osize):
        dx, dy = x - seat["rx"], y - seat["ry"]
        lu, lv = ux * dx + uy * dy, -uy * dx + ux * dy
        if abs(lu) < ZONE_ALONG and half_w <= abs(lv) <= half_w + ZONE_OUT:
            return True
    return False


def lower_zone(seat, size, placed, sizes):
    """Placed bricks ONE LAYER BELOW `seat` with a stud in its finger zone.

    Their free studs stand 1.7 mm up into the zone the pads sweep: the pads
    reach ~1 mm above the brick's bottom, so a seated brick's finger overlaps
    such a stud by ~0.7 mm (Oct 31, type2/17 part 12: the finger pushed part 1
    with 3.5 N while part 12 itself pushed with 0.006 N)."""
    return [q["part"] for q in placed if q["layer"] == seat["layer"] - 1
            and in_finger_zone(seat, size, q, sizes[q["part"]])]


def raise_pinch(size, lower, min_len):
    """Pinch higher (FINGER_LOWER_DZ) when a lower-layer stud is under a finger
    (`lower` from lower_zone) AND the brick is at least `min_len` studs long.
    Nov 1: 2-stud bricks slid 6-8 mm in the jaws with the higher pinch
    (type2/17 parts 12, 22); 4+ stud bricks need it (type2/18 part 3)."""
    return bool(lower) and max(size) >= min_len


def touching(seat, size, placed, sizes):
    """Which ends and sides of `seat` touch a placed brick of the SAME layer.

    Returns (ends, sides): sorted lists out of -1 / +1, along the brick's long
    axis (ends) and across it (sides). Bricks have no clearance: a held brick
    0.14 mm off along its length, tilted 0.6 deg, lands with one end ON the
    end neighbour (Nov 14, type2/44 part 7: first contact 10.9 mm above its
    seat, then it turns 11 deg in the jaws)."""
    a = math.radians(seat["yaw"])
    ux, uy = math.cos(a), math.sin(a)
    half_l, half_w = size[0] * STUD / 2, size[1] * STUD / 2
    ends, sides = set(), set()
    for q in placed:
        if q["layer"] != seat["layer"] or q["part"] == seat.get("part"):
            continue
        for x, y in _studs(q, *sizes[q["part"]]):
            dx, dy = x - seat["rx"], y - seat["ry"]
            lu, lv = ux * dx + uy * dy, -uy * dx + ux * dy
            if abs(lv) < half_w and half_l < abs(lu) < half_l + STUD:
                ends.add(1 if lu > 0 else -1)
            if abs(lu) < half_l and half_w < abs(lv) < half_w + STUD:
                sides.add(1 if lv > 0 else -1)
    return sorted(ends), sorted(sides)


def clear_shift(ends, sides, end_m, side_m):
    """Aim shift (along the long axis, across it) in m that moves the brick away
    from a neighbour it touches on ONE end / ONE side. No shift on an axis with
    no neighbour or with neighbours on both sides (nowhere to go)."""
    du = -ends[0] * end_m if len(ends) == 1 else 0.0
    dv = -sides[0] * side_m if len(sides) == 1 else 0.0
    return du, dv


def clashes(order, seats, sizes):
    """Number of bricks that have an EARLIER brick of their layer in a finger zone."""
    n = 0
    for i, k in enumerate(order):
        if any(seats[j]["layer"] == seats[k]["layer"]
               and in_finger_zone(seats[k], sizes[k], seats[j], sizes[j]) for j in order[:i]):
            n += 1
    return n


def gripper_order(seats, sizes):
    """Layer by layer; within a layer, next the brick with the MOST remaining
    bricks in its finger zones (place it while they are absent); ties keep the
    task's part order."""
    out = []
    for layer in sorted({s["layer"] for s in seats.values()}):
        rest = sorted(k for k, s in seats.items() if s["layer"] == layer)
        while rest:
            def crowd(k):
                return sum(in_finger_zone(seats[k], sizes[k], seats[j], sizes[j]) for j in rest if j != k)
            k = max(rest, key=lambda k: (crowd(k), -k))
            out.append(k)
            rest.remove(k)
    return out


def boxed(order, seats, sizes):
    """Number of bricks that have EARLIER bricks of their layer touching BOTH ends
    (no end shift is possible: the brick must enter a gap of exactly its length)."""
    n = 0
    for i, k in enumerate(order):
        ends, _ = touching(seats[k], sizes[k], [seats[j] for j in order[:i]], sizes)
        n += len(ends) == 2
    return n


def _risk_order(seats, sizes):
    """Layer by layer; within a layer the brick most at risk goes next (Nov 15).

    Risk of waiting, for a brick k not yet placed:
      * every remaining brick in a finger zone of k (as gripper_order): once it
        is placed, a finger of k lands on it;
      * its ends: one end neighbour is placed and the other is still to come
        (the next one boxes k in) counts 2; both still to come counts 1.
    A brick that is already boxed in or already has a placed brick in a finger
    zone has nothing left to lose and waits. Ties keep the task's part order.
    BrickSim bricks have no clearance, so a boxed brick lands on a neighbour
    (rec2: 2 of 6 placed); other systems choose the order by free tool space.
    """
    out = []
    for layer in sorted({s["layer"] for s in seats.values()}):
        rest = sorted(k for k, s in seats.items() if s["layer"] == layer)
        done = []
        while rest:
            def risk(k):
                crowd = sum(in_finger_zone(seats[k], sizes[k], seats[j], sizes[j]) for j in rest if j != k)
                e_done, _ = touching(seats[k], sizes[k], [seats[j] for j in done], sizes)
                e_rest, _ = touching(seats[k], sizes[k], [seats[j] for j in rest if j != k], sizes)
                e_rest = [e for e in e_rest if e not in e_done]
                ends = 2 if (len(e_done) == 1 and len(e_rest) == 1) else (1 if len(e_rest) == 2 else 0)
                return crowd, ends
            k = max(rest, key=lambda k: (10 * risk(k)[0] + risk(k)[1], -k))
            out.append(k)
            done.append(k)
            rest.remove(k)
    return out


def free_space_order(seats, sizes):
    """Per layer: the risk order (above) when it has FEWER finger clashes + boxed
    bricks than gripper_order, else gripper_order unchanged. Offline on the 40
    type2 tasks (Nov 15) the risk order alone removed 9 of 23 boxed bricks but
    added 3 finger clashes and reordered 10 tasks for no gain; chosen per layer
    it never makes a layer worse and leaves a layer alone when it cannot help."""
    def cost(order, ss):
        return clashes(order, ss, sizes) + boxed(order, ss, sizes)
    out = []
    for layer in sorted({s["layer"] for s in seats.values()}):
        ss = {k: s for k, s in seats.items() if s["layer"] == layer}
        g, r = gripper_order(ss, sizes), _risk_order(ss, sizes)
        out += r if cost(r, ss) < cost(g, ss) else g
    return out
