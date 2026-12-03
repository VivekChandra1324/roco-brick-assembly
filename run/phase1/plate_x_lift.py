#!/usr/bin/env python3
"""Plate X and torso lift, searched together (plate Y is locked at 0.000).

Offline, pure Pinocchio (the IK the oracle runs), no Kit, no GPU.

WHAT IS HELD FIXED
  * plate centre robot y = 0.000 (the plate lock, `plate_lock.py`)
  * torso_flip at its home value (from the config); only the Lift is searched
  * the torso is held still for the whole task -- only the 7 arm joints move,
    exactly as the oracle moves today
  * no old run results are used anywhere (scope rule, Sep 21)

WHAT IS SEARCHED
  plate centre x  and  torso Lift, on a grid.

TWO TESTS PER (x, Lift)
  (A) REAL BRICKS -- every brick of the 49 task files (600), placed on a plate
      centred at (x, 0), each at its own height and its own direction.
  (B) FULL PLATE  -- a 9 x 9 stud grid covering the whole plate (+-0.12 m), at
      the layers in LAYERS_B, both brick directions. (B) is the promise that
      ANY structure that fits on the plate can be built at that layer.

  A brick / grid point PASSES when at least one arm solves all three tip
  heights of a placement -- hover (seat + 4.8 + 38.4 mm), seat (seat + 4.8 mm)
  and press (seat + 4.8 - 6 mm) -- with the brick's yaw or yaw + 180 deg (the
  same jaw line). "Solves" means: IK converges, every arm joint keeps
  MARGIN_FRAC of its range from its stops, no self-collision, arm links above
  the table.

HOW EACH POSE IS SOLVED (so a "no" means "no", not "unlucky")
  (A) hover from cold restarts (home first), then seat seeded from the hover
      answer, then press seeded from the seat answer (a fallback to cold
      restarts if the chain fails).
  (B) rows swept along x with seed propagation: each point starts from its
      neighbour's answer; cold restarts only when that fails.
  Every failure that can change a verdict is re-tested with SEEDS_VERIFY
  restarts before the verdict is written (`--verify`).

OUTPUT: OUT (default run/phase1/results/plate_x_lift/<stamp>/)
  config.json          every parameter, git sha, URDF sha, lift/flip used
  test_a.jsonl.gz      one row per (x, lift, brick): ok, arm, yaw, heights
  test_b.jsonl.gz      one row per (lift, column, layer, height, arm, yaw)
  cells.csv            one row per (x, lift): A ok/600, tasks ok/49, B per layer
  summary.json / summary.md

Usage:
  uv run python run/phase1/plate_x_lift.py                      # coarse grid
  XS=0.30:0.44:0.01 LIFTS=0.15:0.25:0.01 uv run python ...      # refine
  VERIFY_X=0.38 VERIFY_LIFT=0.20 uv run python ... --verify     # verify one point
  OUT=<dir> REUSE=A,B uv run python ...     # re-score a finished scan in <dir>
                                            # (refuses if its grid differs)
"""
from __future__ import annotations

import csv
import glob
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plate_opt as po  # noqa: E402  (worker init, collision checks)

# ------------------------------------------------------------------ geometry
SEAT_Z0 = 0.5532          # first-layer seat (brick origin), measured
LAYER_H = 0.0096          # one brick layer
GRASP_H = 0.0048          # tip above the brick origin (GRASP_HEIGHT_FRAC 0.5)
HOVER = 0.0384            # preplace above the seat
PRESS = 0.006             # press below the seat
STUD = 0.008


def _rng(spec):
    """'a:b:s' -> inclusive grid; 'a,b,c' -> list."""
    if ":" in spec:
        a, b, s = (float(v) for v in spec.split(":"))
        n = int(round((b - a) / s))
        return [round(a + i * s, 4) for i in range(n + 1)]
    return [round(float(v), 4) for v in spec.split(",")]


P = {
    "XS": _rng(os.environ.get("XS", "0.26:0.44:0.02")),
    "LIFTS": _rng(os.environ.get("LIFTS", "0.00:0.40:0.05")),
    "LAYERS_B": [int(v) for v in os.environ.get("LAYERS_B", "0,4,8,12,16,19").split(",")],
    "CLOUD_HALF": float(os.environ.get("CLOUD_HALF", "0.12")),
    "CLOUD_N": int(os.environ.get("CLOUD_N", "9")),
    "MARGIN_FRAC": float(os.environ.get("MARGIN_FRAC", "0.02")),
    "SEEDS": int(os.environ.get("SEEDS", "8")),          # scan restarts
    "SEEDS_VERIFY": int(os.environ.get("SEEDS_VERIFY", "256")),
    # re-check pass: in a cell with at most RECHECK_MAX misses (per layer for B,
    # in total for A), every miss is re-tested with SEEDS_RECHECK restarts
    # before the cell is scored, so a verdict never rests on an unlucky solve
    "RECHECK_MAX": int(os.environ.get("RECHECK_MAX", "12")),
    "SEEDS_RECHECK": int(os.environ.get("SEEDS_RECHECK", "96")),
    # cells with MORE misses than RECHECK_MAX: re-test a sample of this size;
    # if any sampled miss turns out solvable, re-test ALL misses of that cell
    "RECHECK_SAMPLE": int(os.environ.get("RECHECK_SAMPLE", "20")),
    "MAX_ITERS": int(os.environ.get("MAX_ITERS", "3000")),
    "PERTURB": float(os.environ.get("PERTURB", "0.010")),
    "TESTS": os.environ.get("TESTS", "A,B").split(","),
    "WORKERS": po.P["WORKERS"],
}


# ------------------------------------------------------------ pure functions
def layer_z(k):
    return round(SEAT_Z0 + LAYER_H * k, 5)


def tip_heights(seat_z):
    """(hover, seat, press) tip heights for a brick whose origin sits at seat_z."""
    t = seat_z + GRASP_H
    return (round(t + HOVER, 5), round(t, 5), round(t - PRESS, 5))


def grid_offsets(half, n):
    v = [round(-half + 2 * half * i / (n - 1), 4) for i in range(n)]
    return [(a, b) for a in v for b in v]


def brick_rel(b, L, W, hint):
    """Brick seat relative to the PLATE CENTRE, plus its height and yaw.

    Verified Sep 21 against real placements: seat = reference + grid centre,
    plate centre = reference + hint, so seat - plate centre = grid centre - hint.
    ori 0 -> the brick's long side along robot y, yaw 90; ori 1 -> along x, yaw 0.
    """
    ex, ey = (W, L) if b["ori"] == 0 else (L, W)
    rx = STUD * (b["x"] + ex / 2.0) - hint[0]
    ry = STUD * (b["y"] + ey / 2.0) - hint[1]
    return (round(rx, 5), round(ry, 5), layer_z(b["z"]),
            90.0 if b["ori"] == 0 else 0.0)


def recheck_plan(misses_by_cell, max_all, sample):
    """Which misses to re-test first, per cell.

    A cell with at most `max_all` misses: all of them. A cell with more: an
    evenly spread, deterministic sample of `sample` (first, last and between),
    so even a clearly failing cell carries evidence for its verdict."""
    plan = {}
    for cell, misses in misses_by_cell.items():
        if not misses:
            continue
        if len(misses) <= max_all or len(misses) <= sample:
            plan[cell] = list(misses)
        else:
            step = (len(misses) - 1) / (sample - 1)
            plan[cell] = [misses[int(round(i * step))] for i in range(sample)]
    return plan


def ceiling(ok_by_layer):
    """Highest sampled layer such that every sampled layer up to it is fully
    covered; -1 when the lowest sampled layer already fails."""
    best = -1
    for k in sorted(ok_by_layer):
        if not ok_by_layer[k]:
            break
        best = k
    return best




FAMILIES = ((0.0, 180.0), (90.0, 270.0))


# ---------------------------------------------------------- task-file bricks
def load_bricks(tasks_glob="Multiple_Tasks/tasks/type*/*"):
    """Every brick to be placed, relative to its plate centre (task files only)."""
    import plate_lock as pl
    from bricksim.topology.legolization import legolization_json_to_topology_json
    out = []
    for tdir in sorted(glob.glob(tasks_glob)):
        typ = "2" if ("/type2/" in tdir or "/type2_gen/" in tdir) else "1"   # Nov 27: generated tasks are type2
        goal = json.load(open(os.path.join(
            tdir, "structure.json" if typ == "2" else "structure_goal.json")))
        topo = legolization_json_to_topology_json(goal, include_base_plate=True,
                                                  base_plate_size=[32, 32])
        size = {p["id"]: (p["payload"]["L"], p["payload"]["W"]) for p in topo["parts"]}
        hint = pl.plate_hint(tdir, typ, [32, 32])
        skip = set()
        if typ == "1" and os.path.exists(os.path.join(tdir, "structure_start.json")):
            skip = set(json.load(open(os.path.join(tdir, "structure_start.json"))).keys())
        task = tdir.split("tasks/")[-1].replace("/", "_")
        for k, b in goal.items():
            if k in skip:
                continue
            L, W = size[int(k)]
            rx, ry, z, yaw = brick_rel(b, L, W, hint)
            out.append({"task": task, "part": int(k), "rx": rx, "ry": ry,
                        "z": z, "layer": int(b["z"]), "yaw": yaw})
    return out


# ------------------------------------------------------------- worker side
def _prep(ee, lift):
    """Robot with the torso Lift set; the IK fills non-moving joints from home_q."""
    if "home0" not in po._W:
        po._W["home0"] = po._W["robot"].home_q.copy()
    r = po._W["robot"]
    m = r.pin_model
    r.home_q = po._W["home0"].copy()
    r.home_q[m.joints[m.getJointId("Lift")].idx_q] = lift
    names = po.ARM_JOINTS[ee]
    idx = po._arm_idx(r, names)
    return r, m, names, idx, m.lowerPositionLimit[idx], m.upperPositionLimit[idx]


def _target(x, y, z, yaw_deg):
    a = np.radians(yaw_deg)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


def _try(r, m, names, idx, lo, hi, T, q0, ee, max_iters, need):
    """One IK attempt. Returns (arm q, margin fraction) or (None, reason)."""
    q, log = r.IK({ee: T}, q0, names, MAX_ITERS=max_iters)
    if not log["success"]:
        return None, "no_ik"
    d = np.minimum(q[idx] - lo, hi - q[idx])
    if (d < need).any():
        return None, "margin"
    if po._self_hit(r, q, ee):
        return None, "self"
    if po._table_hit(r, q, ee):
        return None, "table"
    return (q[idx].copy(), float((d / (hi - lo)).min())), ""


def _solve(ee, lift, T, seeds, key, warm=None, max_iters=None):
    """Warm seed first (if given), then home, then random restarts."""
    r, m, names, idx, lo, hi = _prep(ee, lift)
    need = P["MARGIN_FRAC"] * (hi - lo)
    mi = max_iters or P["MAX_ITERS"]
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
    why = "no_ik"
    starts = ([warm] if warm is not None else []) + [None] + [0] * max(0, seeds - 1)
    for s in starts:
        q0 = r.home_q.copy()
        if s is None:
            pass                                  # home
        elif isinstance(s, np.ndarray):
            q0[idx] = s                           # warm
        else:
            q0[idx] = rng.uniform(lo, hi)         # random
        sol, why = _try(r, m, names, idx, lo, hi, T, q0, ee, mi, need)
        if sol is not None:
            return sol, ""
    return None, why


def _solve_all(ee, lift, T, seeds, key, warm=None, min_sep=0.2):
    """Every DISTINCT solution (largest joint difference > min_sep rad) from the
    warm seed, home and `seeds` random starts, in that order. _solve returns
    the first one only; a pose has several elbow branches, and the gate's
    straight-descent rules (cart_servo.run_line) pass on some and fail on
    others (Nov 18, type2/12 part 14: "elbow" at every carry height)."""
    r, m, names, idx, lo, hi = _prep(ee, lift)
    need = P["MARGIN_FRAC"] * (hi - lo)
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
    out = []
    for s in ([warm] if warm is not None else []) + [None] + [0] * seeds:
        q0 = r.home_q.copy()
        if isinstance(s, np.ndarray):
            q0[idx] = s
        elif s is not None:
            q0[idx] = rng.uniform(lo, hi)
        sol, _ = _try(r, m, names, idx, lo, hi, T, q0, ee, P["MAX_ITERS"], need)
        if sol is not None and all(float(np.abs(sol[0] - o_[0]).max()) > min_sep for o_ in out):
            out.append(sol)
    return out




def _brick_arm(x, y, z_seat, yaw, ee, lift, seeds, tag):
    """All three heights for one arm and one yaw, chained hover -> seat -> press."""
    heights = tip_heights(z_seat)
    warm, margins = None, []
    for h, z in zip(("hover", "seat", "press"), heights):
        sol, why = _solve(ee, lift, _target(x, y, z, yaw), seeds,
                          f"{tag},{ee},{yaw},{h},{x:.5f},{y:.5f},{z:.5f},{lift:.4f}",
                          warm=warm)
        if sol is None:
            return False, h, why, None
        warm, _ = sol
        margins.append(sol[1])
    return True, "", "", min(margins)


def brick_row(t):
    """Test A as a ROW: one brick, one lift, one arm, one yaw, swept along the
    plate-x grid. Each x starts its hover solve from the previous x's hover
    answer (seed propagation, the fix that removed the noise from the map);
    seat and press are chained from the hover as always."""
    b, lift, ee, yaw, xs, seeds = t
    out, warm = [], None
    for xp in xs:
        x, y = round(xp + b["rx"], 5), round(b["ry"], 5)
        heights = tip_heights(b["z"])
        chain, margins, ok, failed_at, why = warm, [], True, "", ""
        first_q = None
        for h, z in zip(("hover", "seat", "press"), heights):
            sol, why = _solve(ee, lift, _target(x, y, z, yaw), seeds,
                              f"AR,{ee},{yaw},{h},{x:.5f},{y:.5f},{z:.5f},{lift:.4f}",
                              warm=chain)
            if sol is None:
                ok, failed_at = False, h
                break
            chain = sol[0]
            if h == "hover":
                first_q = sol[0]
            margins.append(sol[1])
        warm = first_q if first_q is not None else warm
        out.append({"task": b["task"], "part": b["part"], "layer": b["layer"],
                    "x_plate": xp, "lift": lift, "arm": ee, "yaw": yaw, "ok": ok,
                    "margin": round(min(margins), 5) if ok else None,
                    "fail": "" if ok else f"{failed_at}:{why}"})
    return out


def check_brick(t):
    """Test A: one brick at one (x, lift). Nearer arm first; yaw, then yaw+180."""
    b, x_plate, lift, seeds, push = t
    x = round(x_plate + b["rx"] + push[0], 5)
    y = round(b["ry"] + push[1], 5)
    z = round(b["z"] + push[2], 5)
    arms = ("tip_l", "tip_r") if y >= 0 else ("tip_r", "tip_l")
    fails = []
    for ee in arms:
        for yaw in (b["yaw"], (b["yaw"] + 180.0) % 360.0):
            ok, h, why, mg = _brick_arm(x, y, z, yaw, ee, lift, seeds, "A")
            if ok:
                return dict(b, x_plate=x_plate, lift=lift, push=list(push), ok=True,
                            arm=ee, yaw_used=yaw, margin=round(mg, 5))
            fails.append(f"{ee}/{int(yaw)}:{h}:{why}")
    return dict(b, x_plate=x_plate, lift=lift, push=list(push), ok=False,
                arm=None, yaw_used=None, margin=None, fails=";".join(fails))


def recheck_point(t):
    """Test B re-check: can ANY arm serve this grid point in this direction
    family, all three heights chained, with many restarts?"""
    lift, x, y, layer, fam, seeds = t
    z = layer_z(layer)
    arms = ("tip_l", "tip_r") if y >= 0 else ("tip_r", "tip_l")
    for ee in arms:
        for yaw in fam:
            ok, _, _, _ = _brick_arm(x, y, z, yaw, ee, lift, seeds, "RB")
            if ok:
                return {"lift": lift, "x": x, "y": y, "layer": layer,
                        "fam": list(fam), "ok": True, "arm": ee, "yaw": yaw}
    return {"lift": lift, "x": x, "y": y, "layer": layer, "fam": list(fam), "ok": False}


def row_b(t):
    """Test B: one row (lift, y, layer, height, arm, yaw) swept along x."""
    lift, y, layer, hname, z, ee, yaw, xs, seeds = t
    out, warm = [], None
    for x in xs:
        sol, why = _solve(ee, lift, _target(x, y, z, yaw), seeds,
                          f"B,{ee},{yaw},{x:.5f},{y:.5f},{z:.5f},{lift:.4f}", warm=warm)
        warm = sol[0] if sol is not None else None
        out.append({"lift": lift, "x": x, "y": y, "layer": layer, "h": hname,
                    "arm": ee, "yaw": yaw, "ok": sol is not None,
                    "margin": None if sol is None else round(sol[1], 5), "why": why})
    return out


# ---------------------------------------------------------------- driver
def _csv(path, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


WORKER_GIB = 1.1        # measured Sep 22: each worker holds ~1.08 GiB (Pinocchio model)


def mem_capped_workers(want, avail_gib, per_worker=WORKER_GIB, keep=8.0):
    """Workers that fit in memory, leaving `keep` GiB free.

    Sep 21: three runs of this tool at 46 workers each (138 processes, ~149 GiB)
    filled the 176 GiB machine and the kernel killed the whole session. Every
    pool now sizes itself from the memory that is actually free, so a second run
    started next to a first one shrinks instead of killing both."""
    return max(1, min(want, int((avail_gib - keep) / per_worker)))


def _avail_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576.0
    return float("inf")


def _pool():
    from multiprocessing import Pool
    n = mem_capped_workers(P["WORKERS"], _avail_gib())
    if n < P["WORKERS"]:
        print(f"[xl] memory: {_avail_gib():.0f} GiB free -> {n} workers "
              f"instead of {P['WORKERS']} (~{WORKER_GIB} GiB each)", flush=True)
    return Pool(n, initializer=po._init_worker)


def served(ok, lift, x, y, L, fam, extra=None):
    """Is this point served in this direction family by some arm/yaw?"""
    if extra and (lift, x, y, L, tuple(fam)) in extra:
        return True
    for ee in ("tip_l", "tip_r"):
        for yaw in fam:
            if all(ok.get((lift, x, y, L, h, ee, yaw), False)
                   for h in ("hover", "seat", "press")):
                return True
    return False


def score_b(rows_b, xs_plate, offs, layers, extra=None):
    """Per (x_plate, lift, layer): grid points covered (both directions, one arm).

    `extra` = set of (lift, x, y, layer, family) proven served by the re-check."""
    ok = {}
    for r in rows_b:
        ok[(r["lift"], r["x"], r["y"], r["layer"], r["h"], r["arm"], r["yaw"])] = r["ok"]
    lifts = sorted({r["lift"] for r in rows_b})
    res = {}
    for lift in lifts:
        for xp in xs_plate:
            per_layer = {}
            for L in layers:
                cov = 0
                for dx, dy in offs:
                    x, y = round(xp + dx, 4), round(dy, 4)
                    cov += all(served(ok, lift, x, y, L, fam, extra) for fam in FAMILIES)
                per_layer[L] = cov
            res[(xp, lift)] = per_layer
    return res


def _reuse(which):
    """REUSE=A,B: read that test's saved scan (and re-check) from OUT instead of
    recomputing it. The saved grid must equal the requested grid, or we refuse."""
    return which in [v.strip() for v in os.environ.get("REUSE", "").split(",") if v.strip()]


def _read_gz(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def run_a(out, say, xs, lifts, cells, t0):
    """Test A: every real brick at every (x, lift). Fills cells[(x, lift)]."""
    bricks = load_bricks()
    say(f"[xl] test A: {len(bricks)} bricks x {len(xs)} x-values x "
        f"{len(lifts)} lifts = {len(bricks) * len(xs) * len(lifts)} checks")
    keys = ("task", "part", "rx", "ry", "z", "layer", "yaw")
    if _reuse("A"):
        res = _read_gz(f"{out}/test_a.jsonl.gz")
        again = _read_gz(f"{out}/test_a_recheck.jsonl.gz")
        got = {(r["task"], r["part"], r["x_plate"], r["lift"]) for r in res}
        want = {(b["task"], b["part"], x, L) for b in bricks for x in xs for L in lifts}
        if got != want or len(res) != len(want):
            raise SystemExit(f"[xl] REUSE A refused: saved {len(res)} rows / {len(got)} "
                             f"keys, requested grid needs {len(want)}")
        say(f"[xl] A reused from {out}: {len(res)} verdicts, {len(again)} re-checks")
    else:
        # phase 1: the NEARER arm (by y), both yaws of the brick's jaw line
        def near(b):
            return "tip_l" if b["ry"] >= 0 else "tip_r"

        def far(b):
            return "tip_r" if b["ry"] >= 0 else "tip_l"
        rows = []
        jobs = [(b, L, near(b), yaw, xs, P["SEEDS"]) for L in lifts for b in bricks
                for yaw in (b["yaw"], (b["yaw"] + 180.0) % 360.0)]
        say(f"[xl] A phase 1 (nearer arm): {len(jobs)} rows x {len(xs)} x-values")
        with _pool() as pool:
            for i, rr in enumerate(pool.imap_unordered(brick_row, jobs, chunksize=2)):
                rows.extend(rr)
                if (i + 1) % 2000 == 0 or i + 1 == len(jobs):
                    el = time.time() - t0
                    say(f"[xl] A1 {i + 1}/{len(jobs)}, {el:.0f}s, eta "
                        f"{el / (i + 1) * (len(jobs) - i - 1):.0f}s")
        ok_a = {(r["task"], r["part"], r["x_plate"], r["lift"]) for r in rows if r["ok"]}
        # phase 2: the FARTHER arm, only for (brick, lift) with an unserved x
        need = {}
        for b in bricks:
            for L in lifts:
                miss = [x for x in xs if (b["task"], b["part"], x, L) not in ok_a]
                if miss:
                    need[(b["task"], b["part"], L)] = (b, miss)
        jobs2 = [(b, L, far(b), yaw, xs, P["SEEDS"]) for (_, _, L), (b, _) in need.items()
                 for yaw in (b["yaw"], (b["yaw"] + 180.0) % 360.0)]
        say(f"[xl] A phase 2 (farther arm): {len(jobs2)} rows for {len(need)} "
            f"(brick, lift) pairs with an unserved x")
        with _pool() as pool:
            for i, rr in enumerate(pool.imap_unordered(brick_row, jobs2, chunksize=2)):
                rows.extend(rr)
                if (i + 1) % 2000 == 0 or i + 1 == len(jobs2):
                    el = time.time() - t0
                    say(f"[xl] A2 {i + 1}/{len(jobs2)}, {el:.0f}s")
        with gzip.open(f"{out}/test_a_rows.jsonl.gz", "wt") as fz:
            for r in rows:
                fz.write(json.dumps(r) + "\n")
        # one verdict per (brick, x, lift): served by any arm and any yaw of the line
        best = {}
        for r in rows:
            k = (r["task"], r["part"], r["x_plate"], r["lift"])
            if r["ok"] and (k not in best or not best[k]["ok"]):
                best[k] = r
            elif k not in best:
                best[k] = r
        res = []
        for b in bricks:
            for L in lifts:
                for x in xs:
                    r = best[(b["task"], b["part"], x, L)]
                    res.append(dict(b, x_plate=x, lift=L, push=[0.0, 0.0, 0.0],
                                    ok=r["ok"], arm=r["arm"] if r["ok"] else None,
                                    yaw_used=r["yaw"] if r["ok"] else None,
                                    margin=r["margin"],
                                    fails="" if r["ok"] else r["fail"]))
        with gzip.open(f"{out}/test_a.jsonl.gz", "wt") as fz:
            for r in res:
                fz.write(json.dumps(r) + "\n")
        # re-check (every failing cell): all misses when few, else a sample;
        # a cell whose sample contains ANY solver miss gets all misses re-tested
        misses = {}
        for r in res:
            if not r["ok"]:
                misses.setdefault((r["x_plate"], r["lift"]), []).append(r)
        plan = recheck_plan(misses, P["RECHECK_MAX"], P["RECHECK_SAMPLE"])

        def _redo(items):
            with _pool() as pool:
                return pool.map(check_brick, [({k: r[k] for k in keys}, r["x_plate"],
                                               r["lift"], P["SEEDS_RECHECK"],
                                               (0.0, 0.0, 0.0)) for r in items],
                                chunksize=1)
        first = [r for rr in plan.values() for r in rr]
        say(f"[xl] A re-check: {len(first)} misses over {len(plan)} failing cells "
            f"({P['SEEDS_RECHECK']} restarts)")
        again = _redo(first) if first else []
        flipped_cells = {(r["x_plate"], r["lift"]) for r in again if r["ok"]}
        done_ids = {(r["task"], r["part"], r["x_plate"], r["lift"]) for r in first}
        rest = [r for c in flipped_cells for r in misses[c]
                if (r["task"], r["part"], r["x_plate"], r["lift"]) not in done_ids]
        if rest:
            say(f"[xl] A re-check: {len(flipped_cells)} cells had a solver miss in "
                f"their sample -> re-testing their other {len(rest)} misses")
            again += _redo(rest)
        with gzip.open(f"{out}/test_a_recheck.jsonl.gz", "wt") as fz:
            for r in again:
                fz.write(json.dumps(r) + "\n")
    fixed = {(r["task"], r["part"], r["x_plate"], r["lift"]): r for r in again if r["ok"]}
    say(f"[xl] A re-check: {len(fixed)} of {len(again)} re-tested misses were "
        f"solver misses")
    res = [fixed.get((r["task"], r["part"], r["x_plate"], r["lift"]), r) for r in res]
    by_cell = {}
    for r in res:
        by_cell.setdefault((r["x_plate"], r["lift"]), []).append(r)
    for (x, L), c in cells.items():
        rr = by_cell.get((x, L), [])
        by_task = {}
        for r in rr:
            by_task.setdefault(r["task"], []).append(r["ok"])
        c["A_bricks_ok"] = sum(r["ok"] for r in rr)
        # bricks feasible only after the many-restart re-check: reachable, but
        # hard for a solver that tries few starts (like the oracle at run time)
        c["A_hard"] = sum((r["task"], r["part"], x, L) in fixed for r in rr)
        c["A_bricks"] = len(rr)
        c["A_tasks_ok"] = sum(all(v) for v in by_task.values())
        c["A_tasks"] = len(by_task)
        c["A_min_margin"] = min([r["margin"] for r in rr if r["ok"]], default=None)
        c["A_fail_layers"] = sorted({r["layer"] for r in rr if not r["ok"]})


def run_b(out, say, xs, lifts, layers, cells, t0, recheck_seeds=None, recheck_max=None,
          tag="test_b"):
    """Test B: the full-plate grid at each layer. Fills cells[(x, lift)].

    `recheck_seeds` / `recheck_max` default to the grid values; --verify raises
    both so every miss there is re-tested with SEEDS_VERIFY restarts."""
    recheck_seeds = recheck_seeds or P["SEEDS_RECHECK"]
    recheck_max = P["RECHECK_MAX"] if recheck_max is None else recheck_max
    offs = grid_offsets(P["CLOUD_HALF"], P["CLOUD_N"])
    xcols = sorted({round(x + dx, 4) for x in xs for dx, _ in offs})
    ycols = sorted({round(dy, 4) for _, dy in offs})
    jobs = []
    for L in lifts:
        for layer in layers:
            for hname, z in zip(("hover", "seat", "press"), tip_heights(layer_z(layer))):
                for y in ycols:
                    for ee in ("tip_l", "tip_r"):
                        for yaw in (0.0, 90.0, 180.0, 270.0):
                            jobs.append((L, y, layer, hname, z, ee, yaw, xcols,
                                         P["SEEDS"]))
    say(f"[xl] {tag}: {len(jobs)} rows x {len(xcols)} points = "
        f"{len(jobs) * len(xcols)} poses")
    if _reuse("B"):
        rows_b = _read_gz(f"{out}/{tag}.jsonl.gz")
        want = {(j[0], x, j[1], j[2], j[3], j[5], j[6]) for j in jobs for x in xcols}
        got = {(r["lift"], r["x"], r["y"], r["layer"], r["h"], r["arm"], r["yaw"])
               for r in rows_b}
        if got != want or len(rows_b) != len(want):
            raise SystemExit(f"[xl] REUSE B refused: saved {len(rows_b)} rows / "
                             f"{len(got)} keys, requested grid needs {len(want)}")
        say(f"[xl] B reused from {out}: {len(rows_b)} poses")
    else:
        rows_b = []
        with gzip.open(f"{out}/{tag}.jsonl.gz", "wt") as fz, _pool() as pool:
            for i, rr in enumerate(pool.imap_unordered(row_b, jobs, chunksize=1)):
                for r in rr:
                    fz.write(json.dumps(r) + "\n")
                rows_b.extend(rr)
                if (i + 1) % 500 == 0 or i + 1 == len(jobs):
                    el = time.time() - t0
                    say(f"[xl] B {i + 1}/{len(jobs)} rows, {el:.0f}s, eta "
                        f"{el / (i + 1) * (len(jobs) - i - 1):.0f}s")
    sb = score_b(rows_b, xs, offs, layers)
    # re-check: every unserved (point, direction) of a failing (x, lift, layer)
    # cell -- all of them when few, else a sample with escalation
    ok = {(r["lift"], r["x"], r["y"], r["layer"], r["h"], r["arm"], r["yaw"]): r["ok"]
          for r in rows_b}
    misses_b = {}
    for (xp, L), per_layer in sb.items():
        for layer, cov in per_layer.items():
            if cov < len(offs):
                lst = []
                for dx, dy in offs:
                    x, y = round(xp + dx, 4), round(dy, 4)
                    for fam in FAMILIES:
                        if not served(ok, L, x, y, layer, fam):
                            lst.append((L, x, y, layer, fam))
                misses_b[(xp, L, layer)] = lst
    plan_b = recheck_plan(misses_b, recheck_max, P["RECHECK_SAMPLE"])
    todo = sorted({t for lst in plan_b.values() for t in lst})
    say(f"[xl] B re-check: {len(todo)} (point, direction) cases over "
        f"{len(plan_b)} failing (x, lift, layer) cells, {recheck_seeds} restarts")
    again = []
    if todo:
        with _pool() as pool:
            again = pool.map(recheck_point, [t + (recheck_seeds,) for t in todo],
                             chunksize=1)
    good = {(r["lift"], r["x"], r["y"], r["layer"], tuple(r["fam"])) for r in again
            if r["ok"]}
    flipped = [c for c, lst in plan_b.items() if any(t in good for t in lst)]
    rest = sorted({t for c in flipped for t in misses_b[c]} - set(todo))
    if rest:
        say(f"[xl] B re-check: {len(flipped)} cells had a solver miss in their "
            f"sample -> re-testing their other {len(rest)} cases")
        with _pool() as pool:
            again += pool.map(recheck_point, [t + (recheck_seeds,) for t in rest],
                              chunksize=1)
    extra = {(r["lift"], r["x"], r["y"], r["layer"], tuple(r["fam"])) for r in again
             if r["ok"]}
    say(f"[xl] B re-check: {len(extra)} of {len(again)} re-tested cases were "
        f"solver misses")
    with gzip.open(f"{out}/{tag}_recheck.jsonl.gz", "wt") as fz:
        for r in again:
            fz.write(json.dumps(r) + "\n")
    sb = score_b(rows_b, xs, offs, layers, extra)
    for (x, L), c in cells.items():
        pl_ = sb[(x, L)]
        for layer in layers:
            c[f"B_L{layer}"] = pl_[layer]
        c["B_ceiling_layer"] = ceiling({k: v == len(offs) for k, v in pl_.items()})
        c["B_points"] = len(offs)


def run_grid(out, say):
    xs, lifts, layers = P["XS"], P["LIFTS"], P["LAYERS_B"]
    cells = {(x, L): {"x": x, "lift": L} for x in xs for L in lifts}
    t0 = time.time()
    if "A" in P["TESTS"]:
        run_a(out, say, xs, lifts, cells, t0)
    if "B" in P["TESTS"]:
        run_b(out, say, xs, lifts, layers, cells, t0)
    return list(cells.values())


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.environ.get("OUT", f"run/phase1/results/plate_x_lift/{stamp}")
    os.makedirs(out, exist_ok=True)
    log = open(f"{out}/run_summary.log", "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    cfg0 = json.load(open("config/user_config.json"))
    home = cfg0["Robot_Config"]["Joint_Home_Position"]
    cfg = {"params": P, "torso_flip_held_at": home[1],
           "plate_y_locked_at": cfg0["Task_Config"]["Base_Plate"].get("Lock_Centre_Robot_Y"),
           "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "urdf_sha": po._sha("./robot_assets/DexMate/vega_1u_gripper.urdf"),
           "rule": "task files only; no old run results; torso still; flip at home",
           "started": datetime.now().isoformat(timespec="seconds")}
    cfg["reuse"] = os.environ.get("REUSE", "")
    cfg["mode"] = "verify" if "--verify" in sys.argv else "grid"
    # a reuse run keeps the original run's config.json and adds its own
    name = "config.json" if not cfg["reuse"] else "config_reuse.json"
    if cfg["mode"] == "verify":
        name = "config_verify.json"
    json.dump(cfg, open(f"{out}/{name}", "w"), indent=1)
    say(f"[xl] OUT {out}; xs {P['XS'][0]}..{P['XS'][-1]} ({len(P['XS'])}), lifts "
        f"{P['LIFTS'][0]}..{P['LIFTS'][-1]} ({len(P['LIFTS'])}), B layers "
        f"{P['LAYERS_B']}, flip held at {home[1]}, tests {P['TESTS']}")

    if "--verify" in sys.argv:
        return verify(out, say)

    cells = run_grid(out, say)
    _csv(f"{out}/cells.csv", cells)
    json.dump({"out": out, "cells": cells}, open(f"{out}/summary.json", "w"), indent=1)
    with open(f"{out}/summary.md", "w") as f:
        f.write(f"# plate_x_lift {stamp}\n\n")
        cols = [k for k in cells[0].keys()]
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for c in cells:
            f.write("| " + " | ".join(str(c.get(k)) for k in cols) + " |\n")
    say(f"[xl] done. data in {out}")


def verify(out, say):
    """One (x, lift). Test A: every brick, nominal and pushed +-PERTURB along
    x, y and z; every scan failure re-tested at SEEDS_VERIFY restarts. Test B:
    the full plate at every layer 0..VERIFY_TOP_LAYER, every miss re-tested at
    SEEDS_VERIFY restarts (no sampling)."""
    x = float(os.environ["VERIFY_X"])
    L = float(os.environ["VERIFY_LIFT"])
    bricks = load_bricks()
    d = P["PERTURB"]
    pushes = [(0, 0, 0), (d, 0, 0), (-d, 0, 0), (0, d, 0), (0, -d, 0), (0, 0, d), (0, 0, -d)]
    jobs = [(b, x, L, P["SEEDS"], p) for p in pushes for b in bricks]
    say(f"[xl] VERIFY x {x} lift {L}: {len(bricks)} bricks x {len(pushes)} pushes")
    res = []
    with _pool() as pool:
        res = pool.map(check_brick, jobs, chunksize=4)
    bad = [r for r in res if not r["ok"]]
    say(f"[xl] verify scan: {len(res) - len(bad)}/{len(res)} ok; re-testing {len(bad)} "
        f"failures with {P['SEEDS_VERIFY']} restarts")
    with _pool() as pool:
        again = pool.map(check_brick, [(dict((k, r[k]) for k in
                                             ("task", "part", "rx", "ry", "z", "layer", "yaw")),
                                        x, L, P["SEEDS_VERIFY"], tuple(r["push"]))
                                       for r in bad], chunksize=1)
    still = [r for r in again if not r["ok"]]
    nominal = [r for r in res if r["push"] == [0, 0, 0]]
    nominal_bad = [r for r in still if r["push"] == [0, 0, 0]]
    summ = {"x": x, "lift": L, "bricks": len(bricks),
            "nominal_ok": len(nominal) - len(nominal_bad), "nominal": len(nominal),
            "pushed_ok": len(res) - len(still), "pushed": len(res),
            "scan_failures": len(bad), "real_failures": len(still),
            "real_failures_list": [{k: r[k] for k in ("task", "part", "layer", "push", "fails")
                                    if k in r} for r in still]}
    with gzip.open(f"{out}/verify_a.jsonl.gz", "wt") as fz:
        for r in res + again:
            fz.write(json.dumps(r) + "\n")
    say(f"[xl] VERIFY A: nominal {summ['nominal_ok']}/{summ['nominal']}, with "
        f"+-{d * 1000:.0f} mm pushes {summ['pushed_ok']}/{summ['pushed']}; "
        f"{len(bad)} scan failures, {len(still)} survive {P['SEEDS_VERIFY']} restarts")
    # test B at EVERY layer 0..VERIFY_TOP_LAYER, every miss re-tested at SEEDS_VERIFY
    top = int(os.environ.get("VERIFY_TOP_LAYER", "19"))
    layers = list(range(top + 1))
    cell = {(x, L): {"x": x, "lift": L}}
    run_b(out, say, [x], [L], layers, cell, time.time(),
          recheck_seeds=P["SEEDS_VERIFY"], recheck_max=10 ** 9, tag="verify_b")
    c = cell[(x, L)]
    summ["B_points"] = c["B_points"]
    summ["B_per_layer"] = {k: c[f"B_L{k}"] for k in layers}
    summ["B_ceiling_layer"] = c["B_ceiling_layer"]
    json.dump(summ, open(f"{out}/verify_summary.json", "w"), indent=1)
    say(f"[xl] VERIFY B: full plate ({c['B_points']} points, both directions) "
        f"covered at every layer up to {c['B_ceiling_layer']}; per layer "
        f"{summ['B_per_layer']}")
    return summ


if __name__ == "__main__":
    main()
