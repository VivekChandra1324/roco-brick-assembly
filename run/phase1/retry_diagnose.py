#!/usr/bin/env python3
"""The retry attempts for a failed brick, chosen from its failure (pure logic).

  retry_diagnose.py <run dir> <part>      prints "<class>|<attempt>;<attempt>"

The `[place]` record of the failed brick names the failure class; each class gets exactly two attempts (one when
it has a single fix), each with its own noise draw (RETRY_IDX=1, 2). A borderline failure (it may not repeat)
gets a plain restart first, then the class's first fix; a failure that repeats by nature (the geometry or the
planner refuses, or the brick lands on a neighbour) gets the class's first two fixes.

  class          what the record shows                                   attempts
  pick_refused   no pick anchor: the bin spot is out of reach            BIN_RESCUE
  carry_refused  the planner refused the carry                           the other seat turn; the other jaw yaw
  not_held       not held at the lift, or lost in the carry              plain; the other jaw yaw
  finger_hit     the structure moved in the descent, or a placed brick
                 is in a finger zone                                     plain; aim 0.4 mm away from the side
  on_neighbour   arrives tilted / high with a brick at its end or side   aim 0.4 mm away; the normal pinch height
  slides         arrives level, slides in the jaws, force stays low      plain; the normal pinch height
  placed_tilted  snapped, but tilted more than PLACE_TILT_MAX_DEG        plain; plain
  other          everything else                                         plain; aim 0.4 mm away from the side
"""
from __future__ import annotations

import ast
import os
import sys

PLAIN = "RETRY_PLAIN=1"
ATTEMPTS = {
    "pick_refused": ["BIN_RESCUE=1"],
    "carry_refused": ["CARRY_FLIP_RETRY=1 BLOCK_RETRY=2", "PICK_YAW_ALT={k}"],
    "not_held": [PLAIN, "PICK_YAW_ALT={k}"],
    "finger_hit": [PLAIN, "SEAT_CLEAR_SIDE_MM=0.4"],
    "on_neighbour": ["SEAT_CLEAR_SIDE_MM=0.4", "FINGER_LOWER_DZ=0"],
    "slides": [PLAIN, "FINGER_LOWER_DZ=0"],
    "placed_tilted": [PLAIN, PLAIN],
    "other": [PLAIN, "SEAT_CLEAR_SIDE_MM=0.4"],
}


def classify(r):
    """The failure class of one failed `[place]` record."""
    stage = r.get("stage")
    if stage == "done" and str(r.get("reason", "")).startswith("placed tilted"):
        return "placed_tilted"
    if stage == "pick_anchor":
        return "pick_refused"
    if stage == "6_carry":
        return "carry_refused"
    if stage in ("5_lift", "6_lost_in_carry"):
        return "not_held"
    if stage == "7_descend_contact":
        return "finger_hit"
    pt = r.get("press_trace") or []
    if stage != "done" or not pt:
        return "other"
    t0 = pt[0]
    tilt0 = 57.3 * (t0.get("tilt") or 0.0)
    arrived_bad = tilt0 > 3.0 or (t0.get("slip_mm") or 0.0) > 2.5 or (t0.get("dz_mm") or 0.0) > 3.0
    touch = r.get("touching") or {}
    if arrived_bad and (touch.get("ends") or touch.get("sides")):
        return "on_neighbour"
    if r.get("finger_zone_neighbours"):
        return "finger_hit"
    if not arrived_bad:
        fmax = (r.get("guarded") or {}).get("fmax")
        slid = (pt[-1].get("slip_mm") or 0.0) > 3.0
        if slid and (fmax is None or fmax < 1.8):
            return "slides"
    return "other"


def attempts(cls):
    """The attempts for a failure class, each tagged with its retry index (its noise draw)."""
    return [f"{m} RETRY_IDX={i + 1}" for i, m in enumerate(ATTEMPTS[cls])]


def record(run_dir, part):
    """The last `[place]` record of `part` in the run's log, or None."""
    last = None
    for line in open(os.path.join(run_dir, "run.log"), errors="replace"):
        if line.startswith("[place] {"):
            try:
                r = ast.literal_eval(line[8:].strip())
            except (ValueError, SyntaxError):
                continue
            if r.get("part") == part:
                last = r
    return last


def main():
    r = record(sys.argv[1], int(sys.argv[2]))
    cls = "other" if r is None else classify(r)      # no record: do not guess
    print(cls + "|" + ";".join(attempts(cls)))


if __name__ == "__main__":
    main()
