"""Move a bin brick that cannot be picked to the nearest spot where it can (pure, no Kit).

Nov 15, 2026: rec2/rec3 lost four tasks to ONE bin spot (robot x 0.456,
y 0.41-0.43): the left arm fails its joint-margin rule there at every jaw yaw,
with and without the torso tilt (36 of 36 picks refused). The packer does not
know the robot's reach. `plan` finds, for every brick without a pick anchor,
the nearest free spot that has one. The caller moves the brick BEFORE the
simulation plays (the same way a spawn map or a snapshot sets poses), so it is
a change of the bin layout, not a robot action.

Frames and units: robot frame, metres, yaw in degrees.
"""
from __future__ import annotations

import math

STUD = 0.008
BIN = (0.24, 0.66, -0.45, 0.45)                                   # x0, x1, y0, y1 (bin_plan.md)
KEEP = [(0.22, 0.43, 0.22, 0.50), (0.22, 0.43, -0.50, -0.22),      # user_config KeepOut_Boxes_Robot
        (0.262, 0.578, -0.158, 0.158)]                            # plate + 30 mm


def radius(L, W):
    """Half diagonal of a brick's footprint."""
    return 0.5 * STUD * math.hypot(L, W)


def allowed(x, y, r, bin_box=BIN, keep=KEEP):
    """The spot is inside the bin and a circle of radius r stays out of every keep-out box."""
    if not (bin_box[0] <= x <= bin_box[1] and bin_box[2] <= y <= bin_box[3]):
        return False
    return not any(b[0] - r < x < b[1] + r and b[2] - r < y < b[3] + r for b in keep)


def free(x, y, r, others, gap):
    """No other brick (x, y, radius) closer than the two radii plus gap."""
    return all(math.hypot(x - ox, y - oy) >= r + orr + gap for ox, oy, orr in others)


def offsets(step=0.02, reach=0.10):
    """Grid offsets around a spot, nearest first (the spot itself is not included)."""
    n = int(round(reach / step))
    out = [(i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1) if (i, j) != (0, 0)]
    return sorted(out, key=lambda d: (round(math.hypot(*d), 6), abs(d[1]), d))


def plan(bricks, has_anchor, gap=0.016, step=0.02, reach=0.10):
    """bricks: {id: (x, y, yaw, L, W)} of the bricks still in the bin.
    has_anchor(x, y, yaw) -> bool: the pick-anchor search of the run.
    Returns {id: (x_new, y_new)} for the bricks that had no anchor and got a
    spot, and the list of ids with no anchor and no spot. A moved brick keeps
    its yaw and stays on its side of the robot (same arm)."""
    moves, stuck = {}, []
    pos = {k: (v[0], v[1]) for k, v in bricks.items()}
    for k in sorted(bricks):
        x, y, yaw, L, W = bricks[k]
        if has_anchor(x, y, yaw):
            continue
        r = radius(L, W)
        others = [(pos[j][0], pos[j][1], radius(bricks[j][3], bricks[j][4])) for j in bricks if j != k]
        for dx, dy in offsets(step, reach):
            xn, yn = round(x + dx, 4), round(y + dy, 4)
            if (yn >= 0) != (y >= 0):
                continue
            if allowed(xn, yn, r) and free(xn, yn, r, others, gap) and has_anchor(xn, yn, yaw):
                moves[k] = (xn, yn)
                pos[k] = (xn, yn)
                break
        else:
            stuck.append(k)
    return moves, stuck
