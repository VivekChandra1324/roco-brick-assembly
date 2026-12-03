#!/usr/bin/env python3
"""Support risk of BrickGPT designs (Nov 28, 2026). OFFLINE.

    python run/brickgpt/support_risk.py designs.jsonl [--top N] [--out ranked.jsonl]

Why: the first showcase builds (show_bench, show_coffee_table, show_stepped_tower) stopped at 11-14 bricks. 7 of the
8 failed bricks were 1x2; the clearest record (show_bench part 14) was pressed 6 mm, ended 3.2 mm BELOW its seat, and
the brick under it tilted 1.6 deg: the press pushed a narrow support down instead of snapping the brick. BrickGPT
builds legs and walls from stacks of 1x2 bricks (2 studs per layer), which bend under the press.

Per design (bricks [h, w, x, y, z]; only bricks above layer 0 count, layer 0 sits on the plate):
  up_1x2      1x2 bricks above layer 0
  weak        bricks above layer 0 with <= 2 of their studs supported by the layer below
  on_narrow   bricks above layer 0 whose every supporting brick is a 1x2 (they rest on a 1x2 column)
  risk        up_1x2 + weak + on_narrow (a brick can count more than once: it is worse)
  thin_high   (reported apart, not in risk) bricks on layer >= 3 that are one stud wide with no brick of their
              layer beside their long side: a single-thickness wall high up, which may tip sideways under the
              press (as hard task 11's tower). Nov 28: the SUPPORT_MIN=3 designs build walls from 1x4 / 1x6.
"""
from __future__ import annotations

import argparse
import json


def cells(b):
    h, w, x, y, z = b
    return [(x + i, y + j) for i in range(h) for j in range(w)]


def risk(bricks):
    occ = {}
    for k, b in enumerate(bricks):
        for c in cells(b):
            occ[(c[0], c[1], b[4])] = k
    up = weak = narrow = thin = 0
    for b in bricks:
        if b[4] == 0:
            continue
        if b[4] >= 3 and min(b[0], b[1]) == 1:
            h, w, x, y, z = b
            # cells on both sides of the long side (h == 1: long along y, sides at x-1 and x+1)
            side = ([(x - 1, y + j) for j in range(w)] + [(x + 1, y + j) for j in range(w)] if h == 1
                    else [(x + i, y - 1) for i in range(h)] + [(x + i, y + 1) for i in range(h)])
            thin += not any((c[0], c[1], z) in occ for c in side)
        small = sorted(b[:2]) == [1, 2]
        under = [occ.get((c[0], c[1], b[4] - 1)) for c in cells(b)]
        sup = [k for k in under if k is not None]
        up += small
        weak += len(sup) <= 2
        narrow += bool(sup) and all(sorted(bricks[k][:2]) == [1, 2] for k in set(sup))
    return {"up_1x2": up, "weak": weak, "on_narrow": narrow, "risk": up + weak + narrow, "thin_high": thin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("designs")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.designs, encoding="utf-8")]
    rows = [r for r in rows if r.get("ok") and r["bricks"]]
    for r in rows:
        r["support"] = risk(r["bricks"])
    rows.sort(key=lambda r: (r["support"]["risk"], r["checks"]["clash"] + r["checks"]["boxed"], -r["checks"]["n"]))
    print(f"{len(rows)} usable designs, sorted by support risk")
    print(f"{'risk':>4} {'1x2up':>5} {'weak':>4} {'narr':>4} {'thin':>4} {'n':>3} {'lay':>3} {'cl+bx':>5}  seed  prompt")
    for r in rows[:a.top]:
        s, c = r["support"], r["checks"]
        print(f"{s['risk']:4d} {s['up_1x2']:5d} {s['weak']:4d} {s['on_narrow']:4d} {s['thin_high']:4d} {c['n']:3d} {c['layers']:3d} "
              f"{c['clash'] + c['boxed']:5d}  {r['seed']:4d}  {r['prompt'][:55]}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
