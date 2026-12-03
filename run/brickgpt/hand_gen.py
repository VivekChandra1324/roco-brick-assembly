#!/usr/bin/env python3
"""Hand-style structure families with random sizes (Nov 29, 2026). OFFLINE.

    python run/brickgpt/hand_gen.py [--per 6] [--seed 0] [--out datasets/brickgpt_showcase/hand_gen.jsonl]

Why: more training structures of the hand-made style, for data collection in the simulator.
hand_designs.py has 4 fixed designs; this script makes families of the same style (pyramid, tower, house, castle
gate, arch, robot, table, stairs, wall with windows) with random sizes, and keeps a design only when it passes
the rules of hand_designs.py:
  - library sizes, no overlap, no 1x2; every brick above layer 0 on >= 4 studs (MINSUP), centre supported
    (cantilever 0), support risk 0, no thin high wall;
  - gen_brickgpt.design_checks ok (8..50 bricks, reach envelope, jaw), boxed 0, finger clash <= MAX_CLASH
    (0; see MAX_CLASH below);
  - <= MAX_N bricks (30: the locomotive's bin-edge stop came with 35 bricks in the bin).
A design that fails reach is tried turned 90 deg (the envelope is not symmetric, as proc_gen.py).

Split: the last 2 designs of each family are "test (held out, hand family)"; the others are
"train candidate (hand family, Nov 29)": training structures.
Rows: id hand_<family>_<nn>, prompt (a caption), seed, ok, bricks [h, w, x, y, z], checks, support, params.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gen_brickgpt as gb    # noqa: E402
import support_risk as sr    # noqa: E402

LIB = {(2, 4), (2, 6), (1, 8), (1, 4), (1, 6), (2, 2)}           # 1x2 left out on purpose
MINSUP, MAX_N, HELD_OUT = 4, 30, 2
# MAX_CLASH (Nov 29): first 12 (the chair's count). The hand-made show3 builds then showed that 7 of their 8
# placement failures (castle 21/23/25, pyramid 10/14/18, arch 4) were finger-clash bricks: the descent pushed the
# placed neighbour 2-12 mm. So 0, as the procedural training structures (proc_gen.py).
MAX_CLASH = int(os.environ.get("MAX_CLASH", "0"))


# ---------- building blocks (bricks [h, w, x, y, z]: h studs along x, w along y)
def ring(a, b, x0, y0, z, flip):
    """2-stud-wide rectangular ring a x b (a, b in 4, 6, 8) from 4 bricks in a pinwheel; flip turns the
    pinwheel the other way (alternate it per layer so the corners bond)."""
    if not flip:
        return [[a - 2, 2, x0, y0, z], [2, b - 2, x0 + a - 2, y0, z], [a - 2, 2, x0 + 2, y0 + b - 2, z],
                [2, b - 2, x0, y0 + 2, z]]
    return [[2, b - 2, x0, y0, z], [a - 2, 2, x0, y0 + b - 2, z], [2, b - 2, x0 + a - 2, y0 + 2, z],
            [a - 2, 2, x0 + 2, y0, z]]




# ---------- families: rng -> (caption, bricks, params)
def pyramid(r):
    a, b = r.choice([(8, 8), (8, 6), (6, 6), (8, 4)])
    reps = [r.choice([1, 2]) for _ in range(3)]
    out, z, x0, y0, t = [], 0, 0, 0, 0
    while a >= 4 and b >= 4:
        for _ in range(reps[min(t, 2)]):
            out += ring(a, b, x0, y0, z, z % 2 == 1)
            z += 1
        a, b, x0, y0, t = a - 2, b - 2, x0 + 1, y0 + 1, t + 1
    cap = r.choice(["2x2", "2x4", "none"])
    if cap != "none" and out:
        top = [q for q in out if q[4] == z - 1]
        cx = min(q[2] for q in top) + (max(q[2] + q[0] for q in top) - min(q[2] for q in top)) // 2 - 1
        cy = min(q[3] for q in top) + (max(q[3] + q[1] for q in top) - min(q[3] for q in top)) // 2 - 1
        out.append([2, 2, cx, cy, z] if cap == "2x2" else [4, 2, cx - 1, cy, z])
    return "A stepped pyramid with hollow tiers.", out, {"reps": reps, "cap": cap}


def tower(r):
    a, b = r.choice([(4, 4), (6, 6), (6, 4), (8, 6), (6, 8), (8, 8)])
    h = r.randint(4, 8)
    out = [q for z in range(h) for q in ring(a, b, 0, 0, z, z % 2 == 1)]
    if r.random() < 0.7 and a >= 6 and b >= 6:
        out += [[2, 2, 0, 0, h], [2, 2, a - 2, b - 2, h]] + ([[2, 2, a - 2, 0, h], [2, 2, 0, b - 2, h]]
                                                           if r.random() < 0.5 else [])
    return f"A square tower, {h} layers high, with battlements.", out, {"a": a, "b": b, "h": h}


def house(r):
    """Ring walls, then a roof of 2x6 slats across the walls with 2-stud gaps (side-by-side slats clash)."""
    a, b = r.choice([(8, 8), (8, 6), (6, 8), (6, 6)])
    h = r.randint(2, 5)
    out = [q for z in range(h) for q in ring(a, b, 0, 0, z, z % 2 == 1)]
    if a == 6 or r.random() < 0.5:                     # slats along x, resting on the y-side walls
        L = 6 if a <= 6 else r.choice([6])
        out += [[L, 2, (a - L) // 2, y, h] for y in range(0, b - 1, 4)]
    else:                                              # slats along y
        out += [[2, 6, x, (b - 6) // 2, h] for x in range(0, a - 1, 4)]
    return "A small house with walls and a slatted roof.", out, {"a": a, "b": b, "h": h}


def castle(r):
    """Two ring towers (6x6), a gate between them: 2x2 pillars at the towers' feet, a 2x4 lintel on the
    pillars (it touches no tower), battlements."""
    h = r.randint(3, 5)
    ph = r.randint(1, min(2, h - 1))
    out = []
    for tx in (0, 12):
        out += [q for z in range(h) for q in ring(6, 6, tx, 0, z, z % 2 == 1)]
        if r.random() < 0.7:
            out += [[2, 2, tx, 0, h], [2, 2, tx + 4, 4, h]]
    for z in range(ph):
        out += [[2, 2, 6, 2, z], [2, 2, 10, 2, z]]
    out.append([4, 2, 7, 2, ph])
    return "A castle gate with two towers, a door and a lintel.", out, {"h": h, "pillar": ph}


def arch(r):
    """Corbel arch, one row: each layer steps one stud inward, a 2x6 keystone; optional cap."""
    s = r.choice([2, 3])
    L = r.choice([4, 6])
    W = 2 * (s - 1) + 2 * L + 2
    out = []
    for i in range(s):
        out += [[L, 2, i, 0, i], [L, 2, W - L - i, 0, i]]
    out.append([6, 2, (W - 6) // 2, 0, s])
    if r.random() < 0.7:
        out.append([2, 2, W // 2 - 1, 0, s + 1])
    return "A stone arch with a keystone.", out, {"steps": s, "L": L}


def robot(r):
    """2x2 leg columns, one 2x6 hip, a 2x4 or 2x2 body, 2x6 shoulders (arms out), a head."""
    lh, bh = r.randint(2, 5), r.randint(2, 3)
    body = r.choice(["2x4", "2x2"])
    out = []
    for z in range(lh):
        out += [[2, 2, 0, 0, z], [2, 2, 0, 4, z]]
    out.append([2, 6, 0, 0, lh])
    for z in range(lh + 1, lh + 1 + bh):
        out.append([2, 4, 0, 1, z] if body == "2x4" else [2, 2, 0, 2, z])
    z = lh + 1 + bh
    out.append([2, 6, 0, 0, z])
    out.append(r.choice([[2, 2, 0, 2, z + 1], [2, 4, 0, 1, z + 1]]))
    return "A standing robot with legs, a body, arms out and a head.", out, {"legs": lh, "body": bh, "b": body}


def table(r):
    """2x2 legs at the corners, 2x6 beams on the legs, two 2x6 top slats with a gap, optional back rest."""
    lh = r.randint(2, 6)
    out = []
    for z in range(lh):
        out += [[2, 2, lx, ly, z] for lx in (0, 4) for ly in (0, 4)]
    out += [[2, 6, 0, 0, lh], [2, 6, 4, 0, lh]]
    out += [[6, 2, 0, y, lh + 1] for y in (0, 4)]
    if r.random() < 0.5:
        out += [[6, 2, 0, 4, lh + 2 + k] for k in range(r.randint(1, 3))]
    return "A table with four legs and a slatted top.", out, {"legs": lh}


def uwall(r):
    """L- or U-shaped 2-wide walls; corners bond by swapping which wall runs through, layer by layer."""
    a, b = r.choice([(6, 6), (8, 6), (6, 8), (8, 8)])
    h = r.randint(3, 7)
    shape = r.choice(["L", "U"])
    out = []
    for z in range(h):
        f = z % 2 == 1
        if shape == "L":
            out += [[a, 2, 0, 0, z] if a in (4, 6) else [a - 2, 2, 2 * f, 0, z]] if not f else []
            out += ([[2, b - 2, 0, 2, z], [a - 2, 2, 0, 0, z]] if not f else [[2, b - 2, 0, 0, z], [a - 2, 2, 2, 0, z]])
        else:
            out += ring(a, b, 0, 0, z, f)[:3]
    out = [q for q in out if q[0] > 0 and q[1] > 0]
    seen, uniq = set(), []
    for q in out:
        if tuple(q) not in seen:
            seen.add(tuple(q)); uniq.append(q)
    return f"An {shape}-shaped wall, {h} layers high.", uniq, {"a": a, "b": b, "h": h, "shape": shape}


def wall(r):

    L = r.choice([10, 12])
    h = r.randint(3, 5)
    out = []
    for z in range(h):
        if z % 2 == 0:                                 # windows: 1-stud gaps between 2x4s
            x = 0
            while x + 4 <= L:
                out.append([4, 2, x, 0, z])
                x += 5 if x + 9 <= L else 4
        else:
            out += [[6, 2, 0, 0, z], [L - 6, 2, 6, 0, z]] if L - 6 in (4, 6) else [[6, 2, 0, 0, z]]
    return "A thick wall with small windows.", out, {"L": L, "h": h}


FAMILIES = {"pyramid": pyramid, "tower": tower, "house": house, "castle": castle, "arch": arch,
            "robot": robot, "table": table, "uwall": uwall, "wall": wall}


def judge(bricks, front):
    """-> (ok, why, checks, support); why names the first failed rule."""
    occ = {}
    for b in bricks:
        if tuple(sorted(b[:2])) not in LIB:
            return False, "size", None, None
        for c in gb.sf.cells(b):
            if (c[0], c[1], b[4]) in occ:
                return False, "overlap", None, None
            occ[(c[0], c[1], b[4])] = 1
    sup = [sum((c[0], c[1], b[4] - 1) in occ for c in gb.sf.cells(b)) for b in bricks if b[4] > 0]
    if sup and min(sup) < MINSUP:
        return False, "support<4", None, None
    s = sr.risk(bricks)
    if s["risk"] or s["thin_high"]:
        return False, "support_risk", None, s
    c = gb.design_checks(bricks, front)
    for k, bad in (("design_checks", not c["ok"]), ("n>30", c["n"] > MAX_N), ("boxed", c["boxed"]),
                   ("cantilever", c["cantilever"]), ("clash", c["clash"] > MAX_CLASH)):
        if bad:
            return False, k, c, s
    return True, "", c, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=6, help="designs per family")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tries", type=int, default=400, help="attempts per family")
    ap.add_argument("--out", default=os.path.join(REPO, "datasets", "brickgpt_showcase", "hand_gen.jsonl"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    front = gb.reach_front()
    rows, why = [], {}
    for fam, fn in FAMILIES.items():
        kept, seen = [], set()
        for _ in range(a.tries):
            if len(kept) >= a.per:
                break
            cap, b, params = fn(rng)
            ok, w, c, s = judge(b, front)
            if not ok and w == "design_checks" and c and c.get("reach"):
                bt = [[q[1], q[0], q[3], q[2], q[4]] for q in b]          # turned 90 deg
                ok, w, c, s = judge(bt, front)
                b = bt if ok else b
            key = tuple(sorted(map(tuple, b)))
            if not ok or key in seen:
                why[f"{fam}:{w or 'duplicate'}"] = why.get(f"{fam}:{w or 'duplicate'}", 0) + 1
                continue
            seen.add(key)
            kept.append({"id": f"hand_{fam}_{len(kept):02d}", "prompt": cap, "seed": a.seed, "ok": True,
                         "bricks": b, "checks": {k: v for k, v in c.items()}, "support": s, "params": params,
                         "family": fam})
        for k, r in enumerate(kept):
            r["split"] = "test" if k >= len(kept) - HELD_OUT and len(kept) > HELD_OUT else "train"
        rows += kept
        print(f"{fam:8} kept {len(kept)}: " + ", ".join(f"{r['checks']['n']}b/{r['checks']['layers']}L/"
                                                       f"c{r['checks']['clash']}" for r in kept))
    print(f"rejected: {dict(sorted(why.items()))}")
    print(f"{len(rows)} designs, {sum(r['checks']['n'] for r in rows)} bricks")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {os.path.relpath(a.out, REPO)}")


if __name__ == "__main__":
    main()
