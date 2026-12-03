#!/usr/bin/env python3
"""Generate showcase structures with BrickGPT under our robot's rules (Nov 28, 2026). OFFLINE, no simulator.

    <BrickGPT venv python> run/brickgpt/gen_brickgpt.py prompts.txt out.jsonl [--seeds 8] [--max-bricks 45]

Runs BrickGPT (github.com/AvaLovelace1/BrickGPT, LLaMA-3.2-1B fine-tune; gated base model: HF_TOKEN needed) once
per prompt and seed, as Prompt-to-Product's "BrickGPT++" (8 seeds per prompt, keep the best; arXiv 2508.21063).

Our rules go INTO BrickGPT's brick-by-brick rejection sampling (a rejected brick is resampled by the model), so the
model adapts the design instead of us cutting it afterwards:
  - no 1x1 (not in our library; BrickGPT's library has it as id 10) -> 'not_in_library'
  - footprint inside a centred BOX x BOX square of the 20x20 grid (default 14: corner 9.9 studs from the
    centre, inside the 10.5-stud reach of our completed tasks) and below MAX_LAYERS (default 10) -> 'out_of_bounds'
  - a brick above layer 0 must rest on a brick below (no hanging brick: we build bottom-up, no subassembly)
    -> 'hanging'
  - GRIP=1 (OFF by default): proc_gen.fits, the gripper rule of our procedural structures (finger zones clear
    both ways, not boxed, centre over its support) -> 'gripper'. Measured Nov 28: with it (and a 10x10 area) the
    designs pass every check but lose their shape (a "bench" and a "boat" became stacks of 1x2 towers, 545-1026
    resampled bricks); the model is trained on flush layers. Without it a bench keeps its shape (9 clashes, 6
    boxed). Our robot completed type2 tasks with clashes (9 of 32 tasks, up to 18) and boxed bricks (5), so the
    designs are RANKED by clash + boxed instead of rejected, and the best are tried in the simulator.
BrickGPT adds the last brick even after max_brick_rejections, so every finished design is checked again.

Then the offline build checks of st2b_filter.py (reach envelope of our completed tasks, finger clash, boxed, jaw,
cantilever, in build_order.free_space_order) and the bin limit (<= MAX_N bricks). One JSON row per design.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import st2b_filter as sf  # noqa: E402

BOX = int(os.environ.get("BOX", "14"))
MAX_LAYERS = int(os.environ.get("MAX_LAYERS", "10"))
MAX_N = int(os.environ.get("MAX_N", "50"))          # bin: type2 tasks go to 39; ~44 of the largest, 55 mixed fit
REACH_R = float(os.environ.get("REACH_R", "0"))      # >0: radius rule instead of the BOX square
GRIP = os.environ.get("GRIP", "0") == "1"            # the per-brick gripper rule below (proc_gen.fits); off
# SUPPORT_MIN (Nov 28; 0 = off): a brick above layer 0 must rest on at least this many studs of the layer below.
# SUPPORT_MIN=3 also excludes every 1x2 above layer 0 (2 studs). Why: the first showcase builds stopped where the
# press pushed a narrow support (1x2 stacks, bricks on 2 studs) down instead of snapping (support_risk.py).
SUPPORT_MIN = int(os.environ.get("SUPPORT_MIN", "0"))
LO = (20 - BOX) // 2
HI = LO + BOX
ALL_CELLS = {(i, j) for i in range(20) for j in range(20)}
import proc_gen as pg  # noqa: E402


def rule(brick, bricks):
    """Our extra rejection reason for a BrickGPT brick (h along x), or '' when it is allowed."""
    h, w, x, y, z = brick.h, brick.w, brick.x, brick.y, brick.z
    if h == 1 and w == 1:
        return "not_in_library"
    if REACH_R > 0:
        # REACH_R (Nov 28): every stud within REACH_R studs of the grid centre (our reach is a radius, 10.5
        # studs at layer 9); a long thin object (boat, bench, train) keeps its length. The square BOX made the
        # model resample long objects into stacks of 1x2 towers (first pass, Nov 28).
        far = max(((i + 0.5 - 10) ** 2 + (j + 0.5 - 10) ** 2) ** 0.5
                  for i in range(x, x + h) for j in range(y, y + w))
        if far > REACH_R or z >= MAX_LAYERS:
            return "out_of_bounds"
    elif not (LO <= x and x + h <= HI and LO <= y and y + w <= HI and z < MAX_LAYERS):
        return "out_of_bounds"
    if z > 0 and not bricks.voxel_occupancy[x:x + h, y:y + w, z - 1].any():
        return "hanging"
    if SUPPORT_MIN and z > 0 and int(bricks.voxel_occupancy[x:x + h, y:y + w, z - 1].sum()) < SUPPORT_MIN:
        return "weak_support"
    if GRIP:
        # proc_gen.fits (the rule our 80 procedural structures were built with): no brick of the layer in this
        # brick's finger zones and this brick in no one's (both ways, so any order inside the layer works), no
        # brick boxed at both ends, and the press point (centre) over the studs that carry it
        mine = [h, w, x, y, z]
        layer = [[q.h, q.w, q.x, q.y, q.z] for q in bricks.bricks if q.z == z]
        below = {c for q in bricks.bricks if q.z == z - 1 for c in pg.sf.cells([q.h, q.w, q.x, q.y, q.z])}
        if not pg.fits(mine, layer, below, ALL_CELLS):
            return "gripper"
    return ""


def patch(BrickGPT, Brick):
    orig = BrickGPT._try_adding_brick

    def _try(brick_str, bricks, rejected_bricks):
        r = orig(brick_str, bricks, rejected_bricks)
        if r != "success":
            return r
        return rule(Brick.from_txt(brick_str), bricks) or "success"

    BrickGPT._try_adding_brick = staticmethod(_try)


def design_checks(rows_bricks, front):
    """Bricks [[h, w, x, y, z], ...] -> counts; 'ok' when the design passes everything."""
    n = len(rows_bricks)
    layers = 1 + max(b[4] for b in rows_bricks) if rows_bricks else 0
    one = sum(1 for b in rows_bricks if b[0] == 1 and b[1] == 1)
    occ = {}
    for b in rows_bricks:
        for c in sf.cells(b):
            occ[(c[0], c[1], b[4])] = 1
    hang = sum(1 for b in rows_bricks if b[4] > 0 and not any((c[0], c[1], b[4] - 1) in occ for c in sf.cells(b)))
    c = {k: v for k, v in sf.check(rows_bricks, front).items() if k != "order"} if n else {}
    # ok = buildable in principle (clash and boxed are ranked, not rejected: completed tasks have them)
    ok = (8 <= n <= MAX_N and layers <= MAX_LAYERS and one == 0 and hang == 0
          and all(c.get(k, 1) == 0 for k in ("reach", "jaw")))
    return {"n": n, "layers": layers, "one_by_one": one, "hanging": hang, **c, "ok": ok}


def reach_front():
    library = json.load(open(os.path.join(REPO, "config", "lego_library.json")))
    done = sf.completed_tasks()
    if len(done) < 10:
        sys.exit(f"only {len(done)} completed type2 tasks found: no reach envelope, stop")
    tb = [sf.task_bricks(os.path.join(REPO, "Multiple_Tasks", "tasks", "type2", t, "structure.json"), library)
          for t in done]
    return sf.envelope([p for b in tb for p in sf.stud_points(b)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", help="one prompt per line; '#' lines are comments")
    ap.add_argument("out", help="jsonl, appended (a prompt+seed already in it is skipped)")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--max-bricks", type=int, default=MAX_N + 5)
    ap.add_argument("--use-gurobi", type=int, default=0)
    ap.add_argument("--max-regenerations", type=int, default=100)
    a = ap.parse_args()

    front = reach_front()
    print(f"reach envelope (layer, studs): {[(z, round(r, 1)) for z, r in sorted(front)]}")
    area = f"within {REACH_R} studs of the centre" if REACH_R > 0 else f"footprint {BOX}x{BOX} (grid {LO}..{HI - 1})"
    print(f"rules: no 1x1, {area}, layers < {MAX_LAYERS}, no hanging"
          f"{f', >= {SUPPORT_MIN} supported studs above layer 0' if SUPPORT_MIN else ''}; "
          f"keep <= {MAX_N} bricks", flush=True)

    from transformers import set_seed
    from brickgpt.models import BrickGPT, BrickGPTConfig
    from brickgpt.data import Brick
    patch(BrickGPT, Brick)
    model = BrickGPT(BrickGPTConfig(max_bricks=a.max_bricks, use_gurobi=bool(a.use_gurobi),
                                    max_regenerations=a.max_regenerations))

    prompts = [p.strip() for p in open(a.prompts, encoding="utf-8") if p.strip() and not p.startswith("#")]
    done = set()
    if os.path.exists(a.out):
        done = {(r["prompt"], r["seed"]) for r in map(json.loads, open(a.out, encoding="utf-8"))}
    # seed by seed (every prompt once, then again): a stopped run still covers every prompt
    for seed in range(a.seeds):
        for p in prompts:
            if (p, seed) in done:
                continue
            set_seed(seed)
            t0 = time.time()
            try:
                res = model(p)
            except ValueError as e:
                # BrickGPT's own connectivity score can raise on a structure with colliding bricks (Nov 28: seed 7 of a
                # prompt stopped the whole run at 146 of 152). Record it as failed and go on.
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"prompt": p, "seed": seed, "secs": round(time.time() - t0, 1), "bricks": [],
                                        "error": str(e)[:200], "checks": {}, "ok": False}) + "\n")
                print(f"ERR {p[:50]:50s} seed {seed}: {str(e)[:80]}", flush=True)
                continue
            bricks = [[b.h, b.w, b.x, b.y, b.z] for b in res["bricks"].bricks]
            chk = design_checks(bricks, front)
            row = {"prompt": p, "seed": seed, "secs": round(time.time() - t0, 1), "bricks": bricks,
                   "truncated": len(bricks) >= a.max_bricks, "regenerations": res["n_regenerations"],
                   "rejections": dict(res["rejection_reasons"]), "checks": chk,
                   "ok": chk["ok"] and len(bricks) < a.max_bricks}
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{'OK ' if row['ok'] else '-- '} {p[:50]:50s} seed {seed}: {chk['n']:3d} bricks, "
                  f"{chk['layers']} layers, clash {chk.get('clash')}, boxed {chk.get('boxed')}, "
                  f"reach {chk.get('reach')}, {row['secs']} s", flush=True)


if __name__ == "__main__":
    main()
