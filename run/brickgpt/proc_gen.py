#!/usr/bin/env python3
"""Procedural 0-group training structures from our 7 brick sizes (Nov 26, 2026). OFFLINE, no simulator.

    python run/brickgpt/proc_gen.py [--n 80] [--seed 0] [--out datasets/procedural/proc_structures.jsonl]

Why: StableText2Brick packs its layers flush, so only 44 of its structures pass our gripper rules and 35 of those
are guitars. The plan (Nov 26): procedural structures for
training, the BrickGPT ones as an out-of-distribution test only.

Archetypes (outline per layer, in studs): wall (1 or 2 studs thick, running bond), L-corner, U-shape, stepped
pyramid (a hollow square ring that shrinks by one stud per side per layer), platform (a square; bricks along x on
even layers and along y on odd layers). Above layer 0 a placement resting on two or more bricks is preferred
(staggered bond).

Rules applied WHILE a brick is placed (so every structure is buildable one brick at a time, bottom-up):
  * inside the outline, no overlap;
  * above layer 0: at least one stud on a brick below, and the brick centre (the press point) within the span
    of those studs on both axes (no cantilever);
  * no brick of its layer in its finger zones, and it is in nobody's finger zone (build_order.in_finger_zone);
  * no brick of the layer ends up touching other bricks at BOTH ends (build_order.touching).
At each free spot the least-used size (so far, in all kept structures) is tried first, in a random orientation,
so all 7 sizes appear. A structure outside the reach envelope is tried once more turned 90 deg.
Then the whole structure must pass st2b_filter.check (reach envelope, finger clash, boxed, jaw, cantilever all 0),
have no hanging brick, 10-25 bricks and at most 10 layers (no tall towers).
Output rows have the same form as tier1_0group.jsonl (bricks [[h, w, x, y, z]], h along x).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "run", "phase1"))
import build_order as bo  # noqa: E402
import st2b_extract as sx  # noqa: E402
import st2b_filter as sf  # noqa: E402

SIZES = [(2, 4), (2, 6), (2, 2), (1, 2), (1, 4), (1, 6), (1, 8)]     # (short, long), config/lego_library.json
MIN_N, MAX_N, MAX_LAYERS = 10, 25, 10
ARCHETYPES = ["wall", "corner", "ushape", "pyramid", "platform"]
HELD_OUT_PER_KIND = 2


# ---------- outlines: archetype -> list of cell sets, one per layer
def outline(kind, rng):
    if kind == "wall":
        L, t, H = rng.randint(10, 16), rng.choice([1, 2]), rng.randint(3, 7)
        return [{(i, j) for i in range(L) for j in range(t)}] * H
    if kind == "corner":
        L1, L2, t, H = rng.randint(8, 12), rng.randint(6, 9), rng.choice([1, 2]), rng.randint(2, 5)
        cells = {(i, j) for i in range(L1) for j in range(t)} | {(i, j) for i in range(t) for j in range(L2)}
        return [cells] * H
    if kind == "ushape":
        W, D, t, H = rng.randint(8, 14), rng.randint(6, 10), rng.choice([1, 2]), rng.randint(2, 4)
        cells = ({(i, j) for i in range(W) for j in range(t)} | {(i, j) for i in range(t) for j in range(D)}
                 | {(i, j) for i in range(W - t, W) for j in range(D)})
        return [cells] * H
    if kind == "pyramid":
        S, t = rng.randint(10, 14), 2
        layers = []
        for z in range(MAX_LAYERS):
            a, b = z, S - z
            if b - a < 2 * t + 2:
                break
            layers.append({(i, j) for i in range(a, b) for j in range(a, b)
                           if i < a + t or i >= b - t or j < a + t or j >= b - t})
        return layers
    if kind == "platform":
        S, H = rng.randint(8, 12), rng.randint(2, 4)
        return [{(i, j) for i in range(S) for j in range(S)}] * H
    raise ValueError(kind)


def seat(b):
    """build_order seat (uncentred; only relative positions matter here) and its (L, W) size."""
    h, w, x, y, z = b
    return ({"rx": (x + h / 2.0) * bo.STUD, "ry": (y + w / 2.0) * bo.STUD, "yaw": 0.0 if h >= w else 90.0,
             "layer": z}, (max(h, w), min(h, w)))


def fits(b, layer_bricks, below, cells_in):
    """The placement rules for brick b against the bricks already in its layer."""
    h, w, x, y, z = b
    cs = sf.cells(b)
    if not all(c in cells_in for c in cs):
        return False
    occ = {c for q in layer_bricks for c in sf.cells(q)}
    if any(c in occ for c in cs):
        return False
    if z > 0:
        sup = [c for c in cs if c in below]
        if not sup:
            return False
        mx, my = x + (h - 1) / 2.0, y + (w - 1) / 2.0
        if not (min(c[0] for c in sup) <= mx <= max(c[0] for c in sup)
                and min(c[1] for c in sup) <= my <= max(c[1] for c in sup)):
            return False
    s, sz = seat(b)
    for q in layer_bricks:
        sq, szq = seat(q)
        if bo.in_finger_zone(s, sz, sq, szq) or bo.in_finger_zone(sq, szq, s, sz):
            return False
    group = layer_bricks + [b]
    seats = {k: dict(seat(q)[0], part=k) for k, q in enumerate(group)}
    sizes = {k: seat(q)[1] for k, q in enumerate(group)}
    for k in seats:
        ends, _ = bo.touching(seats[k], sizes[k], list(seats.values()), sizes)
        if len(ends) == 2:
            return False
    return True


def build(kind, rng, uses, tries_per_layer=400):
    layers = outline(kind, rng)
    bricks, below, below_id = [], None, {}
    for z, cells_in in enumerate(layers):
        lay = []
        # spots to try: above layer 0 only cells over a brick (a brick may still span a gap: fits() asks for
        # support and the centre over it, not for every stud to be supported)
        free = sorted(c for c in cells_in if z == 0 or c in below)
        for _ in range(tries_per_layer):
            if not free or len(bricks) + len(lay) >= MAX_N:
                break
            cx, cy = rng.choice(free)
            # the least-used size first (small bricks fit more often, so a weighted draw alone lets them win)
            for short, long_ in sorted(SIZES, key=lambda s: (uses[s] + sum(1 for q in bricks + lay
                                                                            if (min(q[:2]), max(q[:2])) == s),
                                                             rng.random())):
                # every placement of this size (both turns) that covers the chosen spot, in random order
                cand = [[h, w, cx - i, cy - j, z] for h, w in ((long_, short), (short, long_))
                        for i in range(h) for j in range(w)]
                rng.shuffle(cand)
                # prefer a brick that bridges two or more bricks below (staggered bond: it ties them together);
                # on a platform, bricks along x on even layers and along y on odd layers (crossing beams)
                cand.sort(key=lambda q: (-min(2, len({below_id[c] for c in sf.cells(q) if c in below_id})),
                                         kind == "platform" and (q[0] >= q[1]) != (z % 2 == 0)))
                b = next((q for q in cand if fits(q, lay, below, cells_in)), None)
                if b:
                    lay.append(b)
                    free = [c for c in free if c not in set(sf.cells(b))]
                    break
        if not lay:
            break
        bricks += lay
        below = {c for q in lay for c in sf.cells(q)}
        below_id = {c: k for k, q in enumerate(lay) for c in sf.cells(q)}
        if len(bricks) >= MAX_N:
            break
    return bricks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attempts", type=int, default=6000)
    ap.add_argument("--out", default=os.path.join("datasets", "procedural", "proc_structures.jsonl"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    library = json.load(open(os.path.join("config", "lego_library.json")))
    done = sf.completed_tasks()
    front = sf.envelope([p for t in done for p in sf.stud_points(
        sf.task_bricks(os.path.join("Multiple_Tasks", "tasks", "type2", t, "structure.json"), library))])
    uses = collections.Counter()
    per_kind = a.n // len(ARCHETYPES)
    kept, seen, why = collections.defaultdict(list), set(), collections.Counter()
    for i in range(a.attempts):
        kind = ARCHETYPES[i % len(ARCHETYPES)]
        if len(kept[kind]) >= per_kind:
            if all(len(kept[k]) >= per_kind for k in ARCHETYPES):
                break
            continue
        b = build(kind, rng, uses)
        n, layers = len(b), (1 + max(q[4] for q in b)) if b else 0
        if not MIN_N <= n <= MAX_N or layers > MAX_LAYERS or layers < 2:
            why["size"] += 1
            continue
        if sx.hanging(b):
            why["hanging"] += 1
            continue
        c = sf.check(b, front)
        if c["reach"]:                     # the envelope is not symmetric in x / y: try the structure turned 90 deg
            bt = [[w, h, y, x, z] for h, w, x, y, z in b]
            ct = sf.check(bt, front)
            if not ct["reach"]:
                b, c = bt, ct
        bad = [k for k in ("reach", "clash", "boxed", "jaw", "cantilever") if c[k]]
        if bad:
            why["check:" + "+".join(bad)] += 1
            continue
        key = tuple(sorted(map(tuple, b)))
        if key in seen:
            why["duplicate"] += 1
            continue
        seen.add(key)
        sizes = collections.Counter(f"{min(h, w)}x{max(h, w)}" for h, w, *_ in b)
        for h, w, *_ in b:
            uses[(min(h, w), max(h, w))] += 1
        kept[kind].append({"id": f"proc_{kind}_{len(kept[kind]):03d}", "category": kind, "split": "train",
                           "source": "procedural", "seed": a.seed, "bricks": b, "n": n, "layers": layers,
                           "sizes": dict(sizes), "checks": {k: v for k, v in c.items() if k != "order"}})
    # held-out split: the last 2 structures of each archetype -> 70 train / 10 test
    for k in ARCHETYPES:
        for r in kept[k][-HELD_OUT_PER_KIND:]:
            r["split"] = "test"
    rows = [r for k in ARCHETYPES for r in kept[k]]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tot = collections.Counter()
    for r in rows:
        tot.update(r["sizes"])
    print(f"kept {len(rows)}: " + ", ".join(f"{k} {len(kept[k])}" for k in ARCHETYPES))
    print(f"rejected: {dict(why.most_common())}")
    print(f"bricks {sum(r['n'] for r in rows)}; per structure min {min(r['n'] for r in rows)}, "
          f"max {max(r['n'] for r in rows)}; layers max {max(r['layers'] for r in rows)}")
    print(f"bricks per size: {dict(sorted(tot.items()))}")
    print(f"structures using each size: {dict(sorted(collections.Counter(s for r in rows for s in r['sizes']).items()))}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
