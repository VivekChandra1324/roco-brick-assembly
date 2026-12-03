#!/usr/bin/env python3
"""Hand-made showcase structures (Nov 29, 2026). OFFLINE.

    python run/brickgpt/hand_designs.py [--out datasets/brickgpt_showcase/designs_hand.jsonl] [--show]

Why: BrickGPT designs stop where the press pushes a narrow support down (1x2 stacks, bricks on 2 studs;
support_risk.py). These hand-made designs
structures follow what the completed builds (chair, table, sofa) and the failures taught us:
  - no 1x2 brick; every brick above layer 0 rests on >= 4 studs, its centre inside the supported span
    (no cantilever), and on a 2-stud-wide brick (no thin columns; legs are 2x2 / 2x4 stacks, as the table's
    6-layer 2x2 legs that built);
  - no one-stud-wide wall high up (thin_high);
  - <= 30 bricks (the locomotive's bin-edge stop came with 35 bricks in the bin);
  - inside the proven reach envelope (st2b_filter.check, as gen_brickgpt.py).
Rows have the designs_*.jsonl form (prompt, seed, ok, bricks [h, w, x, y, z], checks), so make_tasks.py
showcase reads them through showcase_pick.json ("file": "designs_hand.jsonl").
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gen_brickgpt as gb   # noqa: E402  (design_checks, reach_front; loading it does not load BrickGPT)
import support_risk as sr   # noqa: E402

LIB = {(2, 4), (2, 6), (1, 8), (1, 4), (1, 6), (1, 2), (2, 2)}   # config/lego_library.json, (short, long)


def pyramid():
    """Stepped pyramid: two 8x8 rings, two 6x6 rings (pinwheels turning opposite ways, so corners bond),
    a 4x4 top, a 2x2 cap."""
    b = [[6, 2, 0, 0, 0], [2, 6, 6, 0, 0], [6, 2, 2, 6, 0], [2, 6, 0, 2, 0],
         [2, 6, 0, 0, 1], [6, 2, 0, 6, 1], [2, 6, 6, 2, 1], [6, 2, 2, 0, 1],
         [4, 2, 1, 1, 2], [2, 4, 5, 1, 2], [4, 2, 3, 5, 2], [2, 4, 1, 3, 2],
         [2, 4, 1, 1, 3], [4, 2, 1, 5, 3], [2, 4, 5, 3, 3], [4, 2, 3, 1, 3],
         [4, 2, 2, 2, 4], [4, 2, 2, 4, 4],
         [2, 2, 3, 3, 5]]
    return "A stepped pyramid with hollow square tiers.", b


def pyramid2():
    """The pyramid with a new top (Nov 29, after show3): the old top tier was two 2x4 side by side on one layer;
    the second one was pressed in tilted 14.8 deg (one finger lands on its neighbour, finger clash) and pushed the
    structure 11-12 mm, so no retry could place it. Now one 2x4 bridges the 6x6 ring (4 studs, one row at each
    end, centre over the span) and the 2x2 cap sits on its middle: no two bricks side by side on the top layers."""
    _, b = pyramid()
    b = b[:16] + [[2, 4, 3, 2, 4], [2, 2, 3, 3, 5]]
    return "A stepped pyramid with hollow square tiers and a single-brick top.", b


def arch():
    """Corbel arch: each layer steps one stud inward (centre stays over its support), a 2x6 keystone joins the
    two sides; two rows side by side, tied by a 2x4 across both rows on top."""
    b = []
    for y in (0, 2):
        b += [[4, 2, 0, y, 0], [4, 2, 10, y, 0],
              [4, 2, 1, y, 1], [4, 2, 9, y, 1],
              [4, 2, 2, y, 2], [4, 2, 8, y, 2],
              [6, 2, 4, y, 3]]
    b += [[2, 4, 6, 0, 4]]
    return "A stone arch bridge with a keystone.", b


def castle():
    """Castle gate: two solid 4x4 towers (2x4 pairs, crossing direction every layer), a gate wall with a door
    and a lintel, battlements (2x2) on the towers. The gap between the towers (7) is one stud longer than the
    lintel (6), so the lintel touches only one tower (a gap of exactly its length is 'boxed')."""
    b = []
    for tx in (0, 11):
        for z in range(5):
            if z % 2 == 0:
                b += [[4, 2, tx, 0, z], [4, 2, tx, 2, z]]
            else:
                b += [[2, 4, tx, 0, z], [2, 4, tx + 2, 0, z]]
        b += [[2, 2, tx, 0, 5], [2, 2, tx + 2, 2, 5]]
    for z in (0, 1):
        b += [[2, 2, 4, 1, z], [2, 2, 9, 1, z]]
    b += [[6, 2, 4, 1, 2]]
    return "A castle gate with two towers and battlements.", b


def robot():
    """Standing robot: two 2x4 legs (4 layers), wide hips, a 2x4 body, wide shoulders (arms out), a head."""
    b = []
    for z in range(4):
        b += [[4, 2, 0, 0, z], [4, 2, 0, 4, z]]
    b += [[2, 6, 0, 0, 4], [2, 6, 2, 0, 4]]
    b += [[4, 2, 0, 2, z] for z in (5, 6, 7)]
    b += [[2, 6, 0, 0, 8], [2, 6, 2, 0, 8]]
    b += [[2, 2, 1, 2, 9]]
    return "A standing robot with legs, a body, arms out and a head.", b


DESIGNS = {"pyramid": pyramid, "pyramid2": pyramid2, "arch": arch, "castle": castle, "robot": robot}


def basic(bricks):
    """Overlaps, library sizes, unsupported bricks: a design error stops here."""
    occ = {}
    for k, b in enumerate(bricks):
        if tuple(sorted(b[:2])) not in LIB:
            sys.exit(f"brick {k} {b}: size not in the library")
        for c in gb.sf.cells(b):
            if (c[0], c[1], b[4]) in occ:
                sys.exit(f"brick {k} {b} overlaps brick {occ[(c[0], c[1], b[4])]}")
            occ[(c[0], c[1], b[4])] = k
    return min((sum((c[0], c[1], b[4] - 1) in occ for c in gb.sf.cells(b)) for b in bricks if b[4] > 0),
               default=99)


def show(bricks):
    X = max(b[2] + b[0] for b in bricks)
    Y = max(b[3] + b[1] for b in bricks)
    for z in sorted({b[4] for b in bricks}):
        lay = [b for b in bricks if b[4] == z]
        g = [["." for _ in range(Y)] for _ in range(X)]
        for k, (h, w, x, y, _) in enumerate(lay):
            for i in range(h):
                for j in range(w):
                    g[x + i][y + j] = "abcdefghijklmnop"[k]
        print(f"  layer {z}: {[f'{h}x{w}' for h, w, *_ in lay]}")
        print("\n".join("    " + "".join(r) for r in g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "datasets", "brickgpt_showcase", "designs_hand.jsonl"))
    ap.add_argument("--show", action="store_true", help="print the layer maps")
    a = ap.parse_args()
    front = gb.reach_front()
    rows = []
    print(f"{'design':8} {'n':>3} {'lay':>3} {'minsup':>6} {'reach':>5} {'clash':>5} {'boxed':>5} {'cant':>4} "
          f"{'risk':>4} {'thin':>4}  ok")
    for name, fn in DESIGNS.items():
        prompt, bricks = fn()
        minsup = basic(bricks)
        c = gb.design_checks(bricks, front)
        s = sr.risk(bricks)
        ok = c["ok"] and c["cantilever"] == 0 and minsup >= 4 and s["risk"] == 0 and c["n"] <= 30
        print(f"{name:8} {c['n']:3d} {c['layers']:3d} {minsup:6d} {c['reach']:5d} {c['clash']:5d} {c['boxed']:5d} "
              f"{c['cantilever']:4d} {s['risk']:4d} {s['thin_high']:4d}  {ok}")
        if a.show:
            show(bricks)
        rows.append({"prompt": prompt, "seed": 0, "ok": ok, "bricks": bricks, "checks": c, "support": s,
                     "design": name})
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {os.path.relpath(a.out, REPO)}")


if __name__ == "__main__":
    main()
