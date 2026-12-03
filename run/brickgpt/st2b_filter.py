#!/usr/bin/env python3
"""Step 2 (Nov 26, 2026): offline build checks on tier1_0group structures. No simulator.

    python run/brickgpt/st2b_filter.py [tier1 jsonl] [out jsonl]

Every structure is built bottom-up, layer by layer; inside a layer the order is build_order.free_space_order
(what the controller uses). In that order "clear above" holds by construction (nothing above a brick exists yet
when it is placed). Per structure it counts:

  reach      bricks outside the proven reach envelope: a brick is proven reachable when some brick of a type2 task
             that we COMPLETED at least once was at least as high (layer) and at least as far from the plate centre
             (straight-line distance in studs; the starter centres the plate under the structure's bounding box)
  clash      bricks with an EARLIER brick of their layer in a finger zone (build_order.clashes): a finger lands on it
  boxed      bricks whose two ends both touch earlier bricks (build_order.boxed): a gap of exactly its length
  jaw        bricks wider than the open jaws (43.05 mm at GRIPPER_OPEN q=0.2; gap = -0.00017 + 0.2161 q); 0 for our
             library (the widest grip is 2 studs = 16 mm), kept as a check
  cantilever bricks above layer 0 whose centre (the press point) is outside the span of the studs under them
             along either axis: a 1 N press there tips the brick about its support edge
  lowstud    bricks with a lower-layer stud under a finger (build_order.lower_zone): handled by the controller
             (raise_pinch), reported only

The same counts are printed for the completed type2 tasks, as the calibration: a count that a completed task
also has is not by itself a reason to reject.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "run", "phase1"))
import build_order as bo  # noqa: E402

STUD = bo.STUD
JAW_OPEN_MM = 1000 * (-0.00017 + 0.2161 * 0.2)       # 43.05 mm


def seats_of(bricks):
    """[[h, w, x, y, z], ...] (h along x) -> (seats, sizes) in build_order's form, centred on the bounding box.
    Part ids are 1..n in input order. L is the long side (local x); yaw 90 when the long side runs along y."""
    xs = [x for h, w, x, y, z in bricks] + [x + h for h, w, x, y, z in bricks]
    ys = [y for h, w, x, y, z in bricks] + [y + w for h, w, x, y, z in bricks]
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    seats, sizes = {}, {}
    for k, (h, w, x, y, z) in enumerate(bricks, 1):
        seats[k] = {"part": k, "rx": (x + h / 2.0 - cx) * STUD, "ry": (y + w / 2.0 - cy) * STUD,
                    "yaw": 0.0 if h >= w else 90.0, "layer": z}
        sizes[k] = (max(h, w), min(h, w))
    return seats, sizes


def cells(b):
    h, w, x, y, _ = b
    return [(x + i, y + j) for i in range(h) for j in range(w)]


def stud_points(bricks):
    """(layer, |dx|, |dy|) of every stud centre, in studs from the bounding-box centre."""
    xs = [x for h, w, x, y, z in bricks] + [x + h for h, w, x, y, z in bricks]
    ys = [y for h, w, x, y, z in bricks] + [y + w for h, w, x, y, z in bricks]
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    return [(b[4], abs(i + 0.5 - cx), abs(j + 0.5 - cy)) for b in bricks for i, j in cells(b)]


def envelope(points):
    """(layer, |dx|, |dy|) studs -> Pareto front of (layer, r), r = distance from the plate centre in studs.
    Nov 26: the first version compared |x| and |y| separately; the completed tasks are long and thin, so a stud
    3 x 2.5 studs out on layer 2 counted as unreachable while the same tasks reached 8.5 studs out at that height."""
    pts = sorted({(p[0], (p[1] ** 2 + p[2] ** 2) ** 0.5) for p in points}, reverse=True)
    front = []
    for p in pts:
        if not any(q[0] >= p[0] and q[1] >= p[1] for q in front):
            front.append(p)
    return front


def reachable(point, front):
    """A (layer, |dx|, |dy|) stud is proven reachable when a completed stud was at least as high and as far out."""
    r = (point[1] ** 2 + point[2] ** 2) ** 0.5
    return any(q[0] >= point[0] and q[1] >= r - 1e-9 for q in front)


def cantilevers(bricks):
    """Bricks above layer 0 whose centre lies outside the x or y span of their supported studs."""
    occ = {}
    for b in bricks:
        for c in cells(b):
            occ[(c[0], c[1], b[4])] = True
    n = 0
    for b in bricks:
        h, w, x, y, z = b
        if z == 0:
            continue
        sup = [c for c in cells(b) if (c[0], c[1], z - 1) in occ]
        if not sup:
            n += 1                       # hanging (tier1 has none)
            continue
        mx, my = x + (h - 1) / 2.0, y + (w - 1) / 2.0
        if not (min(c[0] for c in sup) <= mx <= max(c[0] for c in sup)
                and min(c[1] for c in sup) <= my <= max(c[1] for c in sup)):
            n += 1
    return n


def check(bricks, front):
    seats, sizes = seats_of(bricks)
    order = bo.free_space_order(seats, sizes)
    placed, low = [], 0
    for k in order:
        if bo.lower_zone(seats[k], sizes[k], placed, sizes):
            low += 1
        placed.append(seats[k])
    far = 0
    for b in bricks:
        if not all(reachable((b[4], abs(p[1]), abs(p[2])), front) for p in stud_points([b] + bricks)[:len(cells(b))]):
            far += 1
    return {"reach": far, "clash": bo.clashes(order, seats, sizes), "boxed": bo.boxed(order, seats, sizes),
            "jaw": sum(1 for k in sizes if sizes[k][1] * STUD * 1000 > JAW_OPEN_MM),
            "cantilever": cantilevers(bricks), "lowstud": low, "order": order}


def task_bricks(path, library):
    """A type2 structure.json -> [[h, w, x, y, z], ...] with h along x (ori 1 swaps, as eval/achieved.py)."""
    g = json.load(open(path))
    out = []
    for v in g.values():
        bt = library[str(v["brick_id"])]
        h, w = int(bt["height"]), int(bt["width"])
        if int(v["ori"]) == 1:
            h, w = w, h
        out.append([h, w, int(v["x"]), int(v["y"]), int(v["z"])])
    return out


def completed_tasks():
    """The starter type2 tasks of the reach envelope (envelope_tasks.json): the ones the controller had built
    completely in one run when the structures were generated. Fixed, so the generators repeat exactly."""
    return json.load(open(os.path.join(HERE, "envelope_tasks.json"), encoding="utf-8"))["tasks"]


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "datasets/stabletext2brick/tier1_0group.jsonl")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "datasets/stabletext2brick/tier1_checked.jsonl")
    library = json.load(open(os.path.join(REPO, "config", "lego_library.json")))
    done = completed_tasks()
    if len(done) < 10:
        sys.exit(f"only {len(done)} completed type2 tasks found: no reach envelope, stop")
    tb = {t: task_bricks(os.path.join(REPO, "Multiple_Tasks", "tasks", "type2", t, "structure.json"), library)
          for t in done}
    front = envelope([p for b in tb.values() for p in stud_points(b)])
    print(f"reach envelope from {len(done)} completed type2 tasks: (layer, max distance in studs) "
          f"{[(z, round(r, 1)) for z, r in sorted(front)]}")

    keys = ["reach", "clash", "boxed", "jaw", "cantilever", "lowstud"]
    cal = {t: check(b, front) for t, b in tb.items()}
    print("\ncalibration (completed type2 tasks): tasks with count > 0 per check")
    for k in keys:
        bad = {t: c[k] for t, c in cal.items() if c[k]}
        print(f"  {k:10s} {len(bad):2d} of {len(cal)}  {dict(sorted(bad.items()))}")

    rows = [json.loads(l) for l in open(src)]
    for r in rows:
        r["checks"] = {k: v for k, v in check(r["bricks"], front).items() if k != "order"}
    print(f"\n{len(rows)} tier1 structures: structures with count > 0 per check")
    for k in keys:
        print(f"  {k:10s} {sum(1 for r in rows if r['checks'][k]):4d}")
    strict = [r for r in rows if all(r["checks"][k] == 0 for k in ("reach", "clash", "boxed", "jaw", "cantilever"))]
    print(f"\npass all (reach, clash, boxed, jaw, cantilever = 0): {len(strict)} "
          f"(train {sum(r['split'] == 'train' for r in strict)}, test {sum(r['split'] == 'test' for r in strict)})")
    for k in ("clash", "boxed", "cantilever"):
        others = [x for x in ("reach", "clash", "boxed", "jaw", "cantilever") if x != k]
        print(f"  if {k} were allowed: {sum(1 for r in rows if all(r['checks'][x] == 0 for x in others))}")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
