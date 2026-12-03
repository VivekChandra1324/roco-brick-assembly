#!/usr/bin/env python3
"""Structure rows -> type2 task folders (Nov 26, 2026). OFFLINE.

    python run/brickgpt/make_tasks.py proc  [--ids a,b,...]   # datasets/procedural/proc_structures.jsonl
    python run/brickgpt/make_tasks.py ood   [--ids a,b,...]   # BrickGPT out-of-distribution test set
    python run/brickgpt/make_tasks.py showcase                 # Nov 28 showcase picks (showcase_pick.json)
    python run/brickgpt/make_tasks.py hand                     # Nov 29 hand families (hand_gen.py)

Writes Multiple_Tasks/tasks/type2_gen/<id>/structure.json (the organizers' type2 format: one entry per brick with
x, y, z, ori, brick_id, color) and source.json (where it came from, its offline check counts). The folder path
contains "type2", so oracle_run / sim_place_gate treat it as a type2 task (empty plate, every brick from the bin),
and `run/phase1/run_task.sh type2_gen/<id> <label>` runs it unchanged (run folders: run/tasks/type2_gen_<id>/).
The simulator packs the bricks into the bin itself (as for every type2 task); our structures have 7-27 bricks,
the type2 tasks up to 39.

Conventions (checked by a round trip): a row brick [h, w, x, y, z] has h studs along x, w along y, (x, y) its
corner stud, z its layer -- the same as the task file, where brick_id names (height, width) in
config/lego_library.json and ori = 1 swaps them (eval/achieved.py brick_extent). Coordinates are shifted so the
smallest x and y are 0. Part order: by layer, then the row's order.

OOD set (Nov 26): the BrickGPT tier1 structures that pass reach, finger clash, boxed and jaw
(st2b_filter.py), without the 18-layer guitars (thin towers that tip): 9 structures. They are a test set only.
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
import st2b_filter as sf  # noqa: E402

OUT_ROOT = os.path.join(REPO, "Multiple_Tasks", "tasks", "type2_gen")
COLORS = ["Blue", "Red", "Yellow", "Green", "Orange", "Lime"]   # seen in the type2 tasks (Black left out: dark)


def brick_ids(library):
    """(h, w) studs along (x, y) -> (brick_id, ori)."""
    out = {}
    for bid, d in library.items():
        h, w = int(d["height"]), int(d["width"])
        out.setdefault((h, w), (int(bid), 0))
        out.setdefault((w, h), (int(bid), 1))
    return out


def to_structure(bricks, library, rng):
    ids = brick_ids(library)
    x0, y0 = min(b[2] for b in bricks), min(b[3] for b in bricks)
    order = sorted(range(len(bricks)), key=lambda i: (bricks[i][4], i))
    g = {}
    for k, i in enumerate(order, 1):
        h, w, x, y, z = bricks[i]
        if (h, w) not in ids:
            raise ValueError(f"brick {h}x{w} is not in config/lego_library.json")
        bid, ori = ids[(h, w)]
        g[str(k)] = {"x": x - x0, "y": y - y0, "z": z, "ori": ori, "brick_id": bid, "color": rng.choice(COLORS)}
    return g


def select(kind):
    if kind == "showcase":
        # Showcase set (Nov 28): BrickGPT designs picked by eye from the radius run (gen_brickgpt.py,
        # REACH_R=10.5) -> run/brickgpt/showcase_pick.json. Built by the teacher for the presentation and used as an
        # extra test for the policies; never training data (use "test (showcase)" -> to_lerobot.test_task refuses).
        # A pick names its design file ("file", default the radius run designs_r.jsonl; the Nov 28 evening picks
        # come from the SUPPORT_MIN=3 run designs_s.jsonl; the Nov 29 hand-made ones from hand_designs.py,
        # designs_hand.jsonl).
        files = {}
        out = []
        for p in json.load(open(os.path.join(HERE, "showcase_pick.json"))):
            fn = p.get("file", "designs_r.jsonl")
            if fn not in files:
                files[fn] = [json.loads(l) for l in open(os.path.join(REPO, "datasets", "brickgpt_showcase", fn),
                                                         encoding="utf-8")]
            rows = files[fn]
            m = [r for r in rows if r["prompt"] == p["prompt"] and r["seed"] == p["seed"]]
            if len(m) != 1 or not m[0]["ok"]:
                sys.exit(f"{p['id']}: {len(m)} rows for prompt+seed (need 1 usable): stop")
            r = m[0]
            sizes = {}
            for b in r["bricks"]:
                k = f"{max(b[0], b[1])}x{min(b[0], b[1])}"
                sizes[k] = sizes.get(k, 0) + 1
            src = ("BrickGPT (support rule SUPPORT_MIN=3, Nov 28)" if fn == "designs_s.jsonl"
                   else "hand-made (hand_designs.py, Nov 29)" if fn == "designs_hand.jsonl"
                   else "BrickGPT (radius run, Nov 28)")
            out.append({"id": p["id"], "source": src, "category": p["id"][5:],
                        "caption": r["prompt"], "seed": r["seed"], "bricks": r["bricks"], "n": r["checks"]["n"],
                        "layers": r["checks"]["layers"], "sizes": sizes,
                        "checks": {k: v for k, v in r["checks"].items() if k not in ("n", "layers", "ok")}})
        return out
    if kind == "hand":
        # Hand families (Nov 29, hand_gen.py): split "test" (the last 2 per family) -> "test (held out, hand
        # family)"; the others "train candidate" (training structures).
        rows = [json.loads(l) for l in open(os.path.join(REPO, "datasets", "brickgpt_showcase", "hand_gen.jsonl"),
                                            encoding="utf-8")]
        out = []
        for r in rows:
            sizes = {}
            for b in r["bricks"]:
                k = f"{max(b[0], b[1])}x{min(b[0], b[1])}"
                sizes[k] = sizes.get(k, 0) + 1
            out.append({"id": r["id"], "source": "hand family (hand_gen.py, Nov 29)", "category": r["family"],
                        "caption": r["prompt"], "seed": r["seed"], "bricks": r["bricks"], "n": r["checks"]["n"],
                        "layers": r["checks"]["layers"], "sizes": sizes, "split": r["split"],
                        "checks": {k: v for k, v in r["checks"].items() if k not in ("n", "layers", "ok")}})
        return out
    if kind == "proc":
        return [json.loads(l) for l in open(os.path.join(REPO, "datasets", "procedural", "proc_structures.jsonl"))]
    rows = [json.loads(l) for l in open(os.path.join(REPO, "datasets", "stabletext2brick", "tier1_checked.jsonl"))]
    ok = [r for r in rows if all(r["checks"][k] == 0 for k in ("reach", "clash", "boxed", "jaw"))
          and r["category"] != "guitar"]
    for r in ok:
        r["id"] = f"ood_{r['category']}_{r['object_id'][:8]}"
        r["source"] = "StableText2Brick"
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["proc", "ood", "showcase", "hand"])
    ap.add_argument("--ids", default="", help="comma list of ids (default: all)")
    ap.add_argument("--seed", type=int, default=0, help="colour draw")
    a = ap.parse_args()
    library = json.load(open(os.path.join(REPO, "config", "lego_library.json")))
    rows = select(a.kind)
    if a.ids:
        want = set(a.ids.split(","))
        rows = [r for r in rows if r["id"] in want]
        if len(rows) != len(want):
            sys.exit(f"unknown ids: {sorted(want - {r['id'] for r in rows})}")
    for r in rows:
        rng = random.Random(f"{a.seed}:{r['id']}")
        g = to_structure(r["bricks"], library, rng)
        d = os.path.join(OUT_ROOT, r["id"])
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "structure.json")
        with open(p, "w") as f:
            json.dump(g, f, indent=4)
        # round trip: the task file must read back to the same bricks (shifted)
        back = sorted(map(tuple, sf.task_bricks(p, library)))
        x0, y0 = min(b[2] for b in r["bricks"]), min(b[3] for b in r["bricks"])
        want = sorted((h, w, x - x0, y - y0, z) for h, w, x, y, z in r["bricks"])
        if back != want:
            sys.exit(f"{r['id']}: round trip differs: stop")
        src = {k: r.get(k) for k in ("id", "source", "category", "split", "object_id", "caption", "n", "layers",
                                       "sizes", "checks", "seed")}
        src["use"] = ("test (showcase)" if a.kind == "showcase"
                      else ("test (held out, hand family)" if r.get("split") == "test"
                            else "train candidate (hand family, Nov 29)") if a.kind == "hand"
                      else "test (out of distribution)" if a.kind == "ood"
                      else "test (held out, same generator)" if r.get("split") == "test" else "train")
        with open(os.path.join(d, "source.json"), "w") as f:
            json.dump(src, f, indent=2)
    print(f"wrote {len(rows)} task folders under {os.path.relpath(OUT_ROOT, REPO)} "
          f"({sum(r['n'] for r in rows)} bricks); round trip ok")


if __name__ == "__main__":
    main()
