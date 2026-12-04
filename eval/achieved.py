"""Read the ACHIEVED structure out of a finished run — OFFLINE ONLY.

`eval/scorer.py` implements the competition metric, but it needs an `achieved`
structure in `structure.json` form (`x`, `y`, `z`, `ori`, `brick_id`, `color`).
This module produces it from the final brick poses of a run.

Why a run's own per-brick checks are not the competition's number
------------------------------------------------------------------
A "connected" check (`are_parts_connected`) only asks whether two parts are
joined at all. Bricks are up to 6 studs long, so a brick shifted by one stud
still touches its planned partner and passes. The competition compares the
*structure*: `brick_signature` keys on the SET OF CELLS a brick covers, so a
one-stud shift scores zero. (Measured on type2/143: 11 bricks connected, 10
correct.)

How the cell of a placed brick is recovered
-------------------------------------------
The grid is fixed to the baseplate, so the map from cell to plate-frame position
is a constant affine transform `p = A @ c + b`. We fit it by least squares from
the parts whose cell we know (the plan) against the poses the controller derives for
them, then invert it to read the cell of any brick from its measured pose.

Both sides are expressed in the PLATE frame, so any plate drift during the run
cancels out — which matters, because the plate moves ~12 mm over a build.

A brick's `x, y, z` names its ORIGIN cell but its pose names its CENTRE, so the
fit runs on the centre cell `x + (h-1)/2, y + (w-1)/2, z` (`h`/`w` swapped when
`ori == 1`, matching `brick_signature`). Checked against measured data: parts
11 (2x6 at x=1) and 12 (1x6 at x=0) of type2/143 differ by 1.5 studs = 12.0 mm,
which is exactly the separation measured in the sim.

Offline tooling: a competition policy must not import it.
"""
from __future__ import annotations

import math

import numpy as np

# Fit quality gate. The grid is rigid, so a correct fit is limited only by
# floating point; anything near a millimetre means the model is wrong and the
# cells it produces would be silently garbage. Fail loudly instead.
MAX_FIT_RESIDUAL_M = 5e-4


def brick_extent(brick: dict, library) -> tuple[int, int]:
    """(h, w) in studs, with ori == 1 swapping them — as `brick_signature` does."""
    bt = library[str(brick["brick_id"])]
    h, w = int(bt["height"]), int(bt["width"])
    if int(brick["ori"]) == 1:
        h, w = w, h
    return h, w


def centre_cell(brick: dict, library) -> np.ndarray:
    """The brick's CENTRE in cell units; its x/y/z name the origin corner."""
    h, w = brick_extent(brick, library)
    return np.array([int(brick["x"]) + (h - 1) / 2.0,
                     int(brick["y"]) + (w - 1) / 2.0,
                     int(brick["z"])], dtype=float)


STUD = 0.008        # m per stud
COURSE = 0.0096     # m per course (brick height without studs)


def _candidate_axes():
    """Every way the grid axes can sit on the plate axes.

    The grid is glued to the plate, so `A` is NOT nine free numbers: grid z is
    the plate's up axis (bricks stack up) and grid x/y are the plate's x/y in
    some order and sign. That is 2 orders x 4 sign pairs = 8 candidates.

    Fitting `A` freely instead looks fine and is a trap. On a truncated plan
    where every reference brick shares one y, the free fit is under-determined:
    it reproduces the data EXACTLY -- residual 0.000 mm -- while the y axis is
    unconstrained garbage. That scored type2/143 as 0/39 with a perfect-looking
    residual. Constraining the model makes the degenerate case harmless.
    """
    for order in ((0, 1), (1, 0)):
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                A = np.zeros((3, 3))
                A[order[0], 0] = sx * STUD
                A[order[1], 1] = sy * STUD
                A[2, 2] = COURSE
                yield A


def degenerate_axes(centre_cells):
    """Which axes does the reference fail to pin down?

    An axis along which every reference brick has the SAME cell carries no
    information about that axis's direction: flipping its sign is absorbed
    entirely by `b`, and the fit residual is identical. type2/11 is a wall one
    brick deep (x is 2.5 for all 22 bricks), so its x sign is unresolvable.

    Returns a (dx, dy, dz) tuple of booleans.
    """
    c = np.asarray(centre_cells, dtype=float)
    if c.ndim != 2 or c.shape[0] == 0:
        return (True, True, True)
    return tuple(bool(len(np.unique(np.round(c[:, i], 6))) < 2) for i in range(3))


def fit_grid(centre_cells, positions):
    """Fit `p = A @ c + b` with `A` restricted to a real grid orientation.

    Returns (A, b, max_residual_m, ok_fits). Only `b` is fitted; `A` is chosen
    from the eight physically possible orientations by whichever fits best.

    Ties that lie ONLY in a DEGENERATE axis are resolved here, not passed up as
    an ambiguity. The sign of an axis the reference cannot resolve is not
    information -- it is a coordinate convention -- so it is fixed to POSITIVE,
    which is the plate frame's own direction. (Refusing to score instead once
    scored a 15-of-22 wall as zero: its x-flip pair both fitted at 0.0000 mm and
    disagreed about bricks that had drifted off the wall plane.)

    A tie along an axis the reference DOES span is a real ambiguity and is still
    returned in `ok_fits` for the caller to refuse.
    """
    c = np.asarray(centre_cells, dtype=float)
    p = np.asarray(positions, dtype=float)
    if c.shape[0] < 2:
        raise ValueError(f"need >= 2 reference bricks to fit the grid, got {c.shape[0]}")
    fits = []
    for A in _candidate_axes():
        b = (p - c @ A.T).mean(axis=0)
        resid = float(np.abs(p - (c @ A.T + b)).max())
        fits.append((A, b, resid))
    fits.sort(key=lambda f: f[2])
    ok = [(A, b) for A, b, r in fits if r <= MAX_FIT_RESIDUAL_M]

    # collapse ties that differ only in a degenerate axis's SIGN
    deg = degenerate_axes(c)
    if any(deg) and len(ok) > 1:
        def canonical(A_):
            """True when every degenerate axis takes the positive direction."""
            return all((not deg[i]) or A_[i, i] > 0 for i in range(3))

        def same_up_to_degenerate(A1, A2):
            """Do these two differ ONLY by flipping degenerate axes?"""
            for i in range(3):
                for j in range(3):
                    if i != j and abs(A1[i, j] - A2[i, j]) > 1e-12:
                        return False
            for i in range(3):
                if not deg[i] and abs(A1[i, i] - A2[i, i]) > 1e-12:
                    return False
            return True

        keep = [f for f in ok if canonical(f[0])]
        if keep and all(same_up_to_degenerate(keep[0][0], f[0]) for f in ok):
            ok = keep[:1]

    A, b, resid = fits[0]
    if len(ok) == 1 and not np.allclose(A, ok[0][0]):
        A, b = ok[0]                 # return the RESOLVED orientation
    return A, b, resid, ok


def _yaw(R) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def cell_of(pose_plate, ideal_pose_plate, brick: dict, library, A, b):
    """The cell a brick actually occupies, from its measured pose.

    `ori` is recovered from the yaw turned relative to the planned pose: an odd
    multiple of 90 degrees swaps the footprint, which changes the cells covered
    and so must change the signature.

    Returns (cell_dict, lattice_error_cells) — the second value says how far the
    brick is from any lattice point at all, so a caller can tell a clean
    one-stud shift from a brick lying in the rubble.
    """
    quarter = int(round((_yaw(pose_plate[:3, :3])
                         - _yaw(ideal_pose_plate[:3, :3])) / (math.pi / 2.0)))
    ori = (int(brick["ori"]) + quarter) % 2
    turned = dict(brick, ori=ori)
    h, w = brick_extent(turned, library)

    c_eff = np.linalg.solve(A, pose_plate[:3, 3] - b)
    origin = np.array([c_eff[0] - (h - 1) / 2.0,
                       c_eff[1] - (w - 1) / 2.0,
                       c_eff[2]])
    cell = np.round(origin)
    return ({"x": int(cell[0]), "y": int(cell[1]), "z": int(cell[2]),
             "ori": ori, "brick_id": brick["brick_id"],
             "color": brick.get("color")},
            float(np.abs(origin - cell).max()))


def build_achieved(goal: dict, plate_T, ideal_T: dict, actual_T: dict,
                   library, assembled=None):
    """Assemble the `achieved` structure that `eval/scorer.py` consumes.

    goal      structure.json (the goal); supplies each part's type/colour/ori
    plate_T   4x4 pose of the baseplate at measurement time (robot frame)
    ideal_T   part_id -> 4x4 planned pose, computed against that SAME plate pose
    actual_T  part_id -> 4x4 measured final pose
    assembled optional set of part ids that are physically joined to the
              structure; parts outside it are left out, because a brick that is
              not attached is not part of the assembled structure

    Returns (achieved, info).
    """
    inv_plate = np.linalg.inv(plate_T)
    ref_cells, ref_pos, ref_ids = [], [], []
    for pid, T in ideal_T.items():
        if str(pid) not in goal:
            continue
        ref_cells.append(centre_cell(goal[str(pid)], library))
        ref_pos.append((inv_plate @ T)[:3, 3])
        ref_ids.append(pid)
    A, b, resid, ok_fits = fit_grid(ref_cells, ref_pos)
    if resid > MAX_FIT_RESIDUAL_M:
        raise ValueError(
            f"grid fit residual {resid * 1000:.3f} mm exceeds "
            f"{MAX_FIT_RESIDUAL_M * 1000:.3f} mm — the grid model does not "
            f"describe these poses, so any cell read from it is meaningless")

    def cells_under(A_, b_):
        out, lat = {}, {}
        for pid, T in actual_T.items():
            key = str(pid)
            if key not in goal:
                continue
            if assembled is not None and pid not in assembled:
                continue
            if key not in {str(i) for i in ideal_T}:
                continue
            cell, err = cell_of(inv_plate @ T, inv_plate @ ideal_T[pid],
                                goal[key], library, A_, b_)
            out[key] = cell
            lat[key] = err
        return out, lat

    achieved, lattice = cells_under(A, b)

    # Several orientations can fit equally well WITHOUT that mattering. A wall
    # one brick deep has a constant y, so flipping the y axis changes nothing --
    # `b` absorbs it and every brick lands in the same cell. Counting the fits
    # and refusing (the first version of this guard) rejected 4 of 8 real tasks
    # in a sweep. What matters is whether the tied orientations DISAGREE about
    # the answer, so ask them.
    for A2, b2 in ok_fits[1:]:
        other, _ = cells_under(A2, b2)
        if other != achieved:
            differing = [k for k in achieved if other.get(k) != achieved[k]]
            raise ValueError(
                f"grid orientation is ambiguous AND it changes the answer: "
                f"{len(ok_fits)} orientations fit the {len(ref_ids)} reference "
                f"bricks within {MAX_FIT_RESIDUAL_M * 1000:.3f} mm and they "
                f"disagree on part(s) {differing[:6]}. The reference bricks do "
                f"not span enough of the grid (a run cut short does this). "
                f"Score a full run instead")

    return achieved, {"fit_residual_mm": resid * 1000,
                      "n_reference": len(ref_ids),
                      "n_fits": len(ok_fits),
                      "lattice_error_cells": lattice}


# ---------------------------------------------------------------------------
# Independent cross-check against the organizers' own extractor.
#
# `bricksim` is the competition organizers' simulator (CMU Intelligent Control
# Lab). `export_lego(env_id)` dumps the built assembly as a TOPOLOGY: which
# parts are snap-connected, and with what stud/hole offset and yaw. That is a
# completely different derivation from ours (we read cells from poses), so
# agreement between the two is real evidence rather than a restatement.
#
# The offset convention is NOT "goal x,y difference". BrickSim canonicalises
# every brick so its long side runs along +x, and encodes the rotation in the
# connection (topology/voxel_grid.py:143-167):
#
#     L, W = footprint along x, y      (swapped when ori == 1)
#     L >= W  ->  yaw = 0, origin = (x, y)
#     L <  W  ->  yaw = 1, origin = (x + L, y)
#     offset  = C4_rotate(-yaw_stud, O_hole - O_stud)
#     yaw     = (yaw_hole - yaw_stud) % 4
#
# Getting this wrong is not hypothetical: a naive walk using the raw goal x/y
# reported a false one-stud error on exactly the one edge with mismatched
# footprints (a 1x6 on a 2x6).


def _c4_rotate(k, vx, vy):
    k %= 4
    return [(vx, vy), (-vy, vx), (-vx, -vy), (vy, -vx)][k]


def canonical_origin(brick: dict, library):
    """BrickSim's canonical interface origin and C4 yaw for one goal brick."""
    L, W = brick_extent(brick, library)          # L along x, W along y
    x, y = int(brick["x"]), int(brick["y"])
    return ((x, y), 0) if L >= W else ((x + L, y), 1)


def expected_connection(stud: dict, hole: dict, library):
    """The (offset, yaw) BrickSim should record for this goal stud/hole pair."""
    (os_, ys), (oh, yh) = canonical_origin(stud, library), canonical_origin(hole, library)
    return list(_c4_rotate(-ys, oh[0] - os_[0], oh[1] - os_[1])), (yh - ys) % 4


def cross_check_export(topology, goal, library):
    """Do the organizers' recorded connections match the goal?

    Returns {"checked", "agree", "mismatches"}. Baseplate edges (stud_id 0) are
    skipped: the structure's origin on the plate is a free constant, so those
    carry no information about correctness.
    """
    conns = (topology or {}).get("connections") or []
    checked, mismatches = 0, []
    for c in conns:
        s, h = str(c.get("stud_id")), str(c.get("hole_id"))
        if s not in goal or h not in goal:
            continue                              # baseplate or unknown part
        checked += 1
        off, yaw = expected_connection(goal[s], goal[h], library)
        if list(c.get("offset") or []) != off or int(c.get("yaw", -1)) != yaw:
            mismatches.append({"stud": int(s), "hole": int(h),
                               "export": [c.get("offset"), c.get("yaw")],
                               "goal": [off, yaw]})
    return {"checked": checked, "agree": not mismatches, "mismatches": mismatches}
