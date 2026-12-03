#!/usr/bin/env python3
"""Step 1 of the bin plan: the PICK reachability map of the table.

Offline, pure Pinocchio (the IK the oracle runs), no Kit, no GPU. For a brick
lying flat on the table at (x, y) with yaw in {0, 90, 180, 270} (the packer
produces 0 and 270; a jaw line is the same at yaw and yaw+180), and a torso
Lift, an ARM can PICK the brick when it completes the whole pick chain as a
STRAIGHT VERTICAL LINE:

    grasp (tip 4.8 mm above the brick origin)
      -> pre-grasp (+38.4 mm)  -> lift-out (+100 mm)  -> transit (+150 mm)

sampled every STEP (10 mm), every sample passing ALL of:
  * IK converges (each sample warm-started from the one below, as a
    Cartesian controller would move);
  * every arm joint keeps MARGIN_FRAC of its range from its stop;
  * no self-collision, no arm link under the table;
  * ELBOW gate: the elbow (j4, straight at 0) stays >= ELBOW_MIN rad bent;
  * JUMP gate: no joint moves more than JUMP_MAX rad between two samples
    (MoveIt's joint-jump rule -- a configuration change fails the path);
  * wrist travel (j5..j7, summed over the chain) is recorded; it is gated only
    if ROLL_MAX is set -- on a fixed-orientation line the wrist only
    compensates, and a singularity is caught by the JUMP gate.

A spot is "pickable by an arm in a direction family" when either yaw of that
family passes. The map records, per spot and arm: ok, the failing height and
reason, min joint margin, min elbow bend, max jump, wrist roll, the Yoshikawa
manipulability at the grasp (diagnostic only), and the transit joint vector
(the hand-off pose the carry planner will receive).

Anti-luck protocol, as in plate_x_lift.py: rows swept along x with the grasp
warm-started from the neighbour; then every miss ADJACENT to a pass (the
boundary band) is re-tested with SEEDS_RECHECK restarts, plus a spread sample
of the interior misses, with escalation when a sampled miss turns out solvable.
Pools are sized from free memory (~1.1 GiB per worker).

Usage:
  uv run python run/phase1/bin_reach.py                          # full map, torso flip at home
  FLIP=free uv run python run/phase1/bin_reach.py                # flip free at the grasp (<= 0.84), held for the chain
  GRID_X=0.30:0.50:0.02 GRID_Y=-0.1:0.3:0.02 GRID_LIFTS=0.0 uv run python ...  # small
  OUT=<dir> REUSE=1 uv run python run/phase1/bin_reach.py        # re-score
Output: OUT/config.json, rows.jsonl.gz, recheck.jsonl.gz, map_<lift>.csv,
        summary.json, summary.md, run_summary.log
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plate_opt as po        # noqa: E402  worker init, collision checks
import plate_x_lift as xl     # noqa: E402  _rng, _prep, _try, _target, pools, recheck_plan

BRICK_Z = 0.55                # brick origin on the table (measured, bin_spike)
GRASP_H = 0.0048              # tip above the brick origin (GRASP_HEIGHT_FRAC 0.5)
OFFSETS = {"grasp": 0.0, "pregrasp": 0.0384, "liftout": 0.100, "transit": 0.150}
ELBOW_JOINT = 4               # L/R_arm_j4: straight at q = 0, folded at -3.07
WRIST_JOINTS = (5, 6, 7)

P = {
    # GRID_* names: plate_opt / plate_x_lift parse XS, YS, LIFTS at import time
    "XS": xl._rng(os.environ.get("GRID_X", "0.20:0.80:0.02")),
    "YS": xl._rng(os.environ.get("GRID_Y", "-0.60:0.60:0.02")),
    "LIFTS": xl._rng(os.environ.get("GRID_LIFTS", "0.00:0.30:0.05")),
    "STEP": float(os.environ.get("STEP", "0.010")),
    "MARGIN_FRAC": float(os.environ.get("MARGIN_FRAC", "0.02")),
    "ELBOW_MIN": float(os.environ.get("ELBOW_MIN", "0.35")),      # rad from straight
    "JUMP_MAX": float(os.environ.get("JUMP_MAX", "0.30")),        # rad per 10 mm sample
    # wrist travel over the chain is RECORDED, not gated (default): on a straight
    # line with a fixed tool orientation the wrist joints only compensate, and a
    # singularity shows up as a per-sample JUMP, which is gated. Set ROLL_MAX to
    # gate it anyway.
    "ROLL_MAX": float(os.environ.get("ROLL_MAX", "99")),
    # a warm-started sample that lands inside a joint margin is retried from
    # small perturbations of the previous sample -- the jump gate still holds,
    # so continuity is kept; this stands in for a limit-aware IK
    "PERTURB_TRIES": int(os.environ.get("PERTURB_TRIES", "8")),
    "PERTURB_SIG": float(os.environ.get("PERTURB_SIG", "0.15")),   # rad
    "SEEDS": int(os.environ.get("SEEDS", "8")),
    "SEEDS_RECHECK": int(os.environ.get("SEEDS_RECHECK", "96")),
    "RECHECK_SAMPLE": int(os.environ.get("RECHECK_SAMPLE", "20")),
    "MAX_ITERS": int(os.environ.get("MAX_ITERS", "3000")),
    # FLIP=free: the torso flip (pitch) is a free IK joint at the GRASP, inside
    # [FLIP_MIN, FLIP_MAX], then HELD at that value for the whole straight chain
    # (the torso does not move during a descent). FLIP_MAX 0.84 is the pose the
    # torso can still hold under arm load (phase_0: it droops ~0.16 rad and a
    # grasp above ~0.84 slips during the lift). FLIP=home (default) holds 0.5.
    "FLIP_FREE": os.environ.get("FLIP", "home").lower() == "free",
    "FLIP_MIN": float(os.environ.get("FLIP_MIN", "0.0")),
    "FLIP_MAX": float(os.environ.get("FLIP_MAX", "0.84")),
    # TOWER_LAYERS >= 0: the plate (+ a tower that many layers tall) is an
    # OBSTACLE for the pick: every arm + gripper sphere, and a brick-sized box
    # hanging from the tip, must clear it at every sample of the chain. This
    # measures the keep-out ring instead of guessing it. -1 (default) = off.
    "TOWER_LAYERS": int(os.environ.get("TOWER_LAYERS", "-1")),
    "TOWER_CLEAR": float(os.environ.get("TOWER_CLEAR", "0.005")),   # m, extra gap
    "WORKERS": po.P["WORKERS"],
}
FLIP_JOINT = "torso_flip"
PLATE_RECT = (0.292, 0.548, -0.128, 0.128)     # plate footprint, robot frame (x 0.42, y 0)
PLATE_TOP = 0.5532                             # brick origin on the plate = plate top
LAYER_H = 0.0096
BRICK_HALF = (0.024, 0.008, 0.0048)            # 2x6 brick: half length, half width, half height


def tower_box(layers, clear=0.0):
    """AABB (xmin, xmax, ymin, ymax, zmin, zmax) of plate + tower, grown by clear."""
    x0, x1, y0, y1 = PLATE_RECT
    return (x0 - clear, x1 + clear, y0 - clear, y1 + clear,
            po.TABLE_Z - clear, PLATE_TOP + max(layers, 0) * LAYER_H + clear)


def brick_box(tip_xyz, yaw_deg):
    """AABB of the carried 2x6 brick. The brick origin is its bottom face and
    the tip sits 4.8 mm above it (GRASP_HEIGHT_FRAC 0.5), i.e. at the brick's
    mid-height; long side along x for yaw 0/180, along y for 90/270."""
    hx, hy, hz = BRICK_HALF
    if int(round(yaw_deg)) % 180 == 90:
        hx, hy = hy, hx
    cx, cy, cz = tip_xyz[0], tip_xyz[1], tip_xyz[2]
    return (cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz)


def boxes_overlap(a, b):
    return all(a[2 * i] < b[2 * i + 1] and b[2 * i] < a[2 * i + 1] for i in range(3))


def spheres_hit_box(sph, box):
    """Any sphere (x, y, z, r) inside or touching an AABB?"""
    if len(sph) == 0:
        return False
    lo = np.array(box[0::2]); hi = np.array(box[1::2])
    d = np.maximum(np.maximum(lo - sph[:, :3], 0.0), sph[:, :3] - hi)
    return bool((np.linalg.norm(d, axis=1) < sph[:, 3]).any())


def _tower_hit(r, q, ee, tip_xyz, yaw):
    from reach_envelope import ARM_LINKS, world_spheres
    box = tower_box(P["TOWER_LAYERS"], P["TOWER_CLEAR"])
    if boxes_overlap(brick_box(tip_xyz, yaw), box):
        return True
    sph = world_spheres(r, q, ARM_LINKS[ee], po._W["spheres"])
    return spheres_hit_box(sph, box)
YAWS = (0.0, 90.0, 180.0, 270.0)
FAMILIES = xl.FAMILIES        # ((0, 180), (90, 270))


# ------------------------------------------------------------ pure functions
def sample_heights(offsets=OFFSETS, step=0.010):
    """Every tip height offset of the chain, from the grasp up to the transit,
    every `step`, with the four named heights always included."""
    top = max(offsets.values())
    hs = {round(k * step, 6) for k in range(int(round(top / step)) + 1)}
    hs |= {round(v, 6) for v in offsets.values()}
    return sorted(hs)


def name_of(offset, offsets=OFFSETS):
    """The named height this sample belongs to (the first named height at or
    above it), for failure reporting."""
    for n, v in sorted(offsets.items(), key=lambda kv: kv[1]):
        if offset <= v + 1e-9:
            return n
    return "transit"


def chain_stats(qs, elbow_i=ELBOW_JOINT - 1, wrist_i=tuple(j - 1 for j in WRIST_JOINTS)):
    """(max joint jump between consecutive samples, total wrist travel,
    min elbow bend) over a list of 7-vectors."""
    qs = np.asarray(qs)
    if len(qs) < 2:
        return 0.0, 0.0, float(abs(qs[0][elbow_i])) if len(qs) else 0.0
    d = np.abs(np.diff(qs, axis=0))
    return float(d.max()), float(d[:, list(wrist_i)].sum()), float(np.abs(qs[:, elbow_i]).min())


def boundary_misses(ok_by_key, xs, ys):
    """Keys (lift, ee, fam, x, y) that failed but have a passing 4-neighbour:
    the band where a solver miss can change the map. Everything else that
    failed is 'interior'."""
    band, interior = [], []
    dx, dy = round(xs[1] - xs[0], 6) if len(xs) > 1 else 1.0, \
        round(ys[1] - ys[0], 6) if len(ys) > 1 else 1.0
    for (lift, ee, fam, x, y), ok in ok_by_key.items():
        if ok:
            continue
        nb = [(round(x + dx, 4), y), (round(x - dx, 4), y), (x, round(y + dy, 4)), (x, round(y - dy, 4))]
        if any(ok_by_key.get((lift, ee, fam, a, b), False) for a, b in nb):
            band.append((lift, ee, fam, x, y))
        else:
            interior.append((lift, ee, fam, x, y))
    return band, interior


# --------------------------------------------------------------- worker
def _manip(r, q, ee, idx):
    import pinocchio as pin
    m, d = r.pin_model, r.pin_data
    pin.computeJointJacobians(m, d, q)
    pin.updateFramePlacements(m, d)
    J = pin.getFrameJacobian(m, d, m.getFrameId(ee), pin.LOCAL_WORLD_ALIGNED)
    cols = [m.joints[m.getJointId(n)].idx_v for n in po.ARM_JOINTS[ee]]
    Ja = J[:, cols]
    return float(np.sqrt(max(np.linalg.det(Ja @ Ja.T), 0.0)))


def _prep_flip(ee, lift):
    """Like plate_x_lift._prep, with the torso flip appended as an IK joint,
    bounded to what the torso can hold."""
    r, m, names, idx, lo, hi = xl._prep(ee, lift)
    fj = m.joints[m.getJointId(FLIP_JOINT)].idx_q
    names = list(names) + [FLIP_JOINT]
    idx = list(idx) + [fj]
    lo = np.append(lo, max(P["FLIP_MIN"], m.lowerPositionLimit[fj]))
    hi = np.append(hi, min(P["FLIP_MAX"], m.upperPositionLimit[fj]))
    return r, m, names, idx, lo, hi, fj


def _solve_grasp_flip(ee, lift, T, seeds, key, warm=None):
    """Grasp with the flip free: warm (8-vector) first, then home, then random."""
    import hashlib
    r, m, names, idx, lo, hi, fj = _prep_flip(ee, lift)
    need = P["MARGIN_FRAC"] * (hi - lo)
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
    starts = ([warm] if warm is not None and len(warm) == len(idx) else []) + [None] + [0] * max(0, seeds - 1)
    why = "no_ik"
    for st in starts:
        q0 = r.home_q.copy()
        if isinstance(st, np.ndarray):
            q0[idx] = st
        elif st == 0:
            q0[idx] = rng.uniform(lo, hi)
        sol, why = xl._try(r, m, names, idx, lo, hi, T, q0, ee, P["MAX_ITERS"], need)
        if sol is not None:
            return sol, ""
    return None, why


def chain(ee, lift, x, y, yaw, seeds, warm=None):
    """One arm, one yaw, one spot: grasp then the straight line up to the
    transit. Returns a dict with ok, fail info, diagnostics, q_grasp, q_transit."""
    z0 = BRICK_Z + GRASP_H
    heights = sample_heights(OFFSETS, P["STEP"])
    key = f"G,{ee},{yaw},{x:.4f},{y:.4f},{lift:.3f}"
    out = {"ok": False, "fail_h": "grasp", "fail_why": "", "margin": None,
           "elbow": None, "jump": None, "roll": None, "manip": None, "flip": None,
           "q_grasp": None, "q_transit": None}
    flip = None
    if P["FLIP_FREE"]:
        sol, why = _solve_grasp_flip(ee, lift, xl._target(x, y, z0, yaw), seeds, key, warm=warm)
        if sol is None:
            out["fail_why"] = why
            return out
        q8, mg = sol
        flip, q_arm = float(q8[-1]), q8[:-1]
        r, m, names, idx, lo, hi = xl._prep(ee, lift)      # arm-only chain from here
        r.home_q[m.joints[m.getJointId(FLIP_JOINT)].idx_q] = flip   # torso HELD
    else:
        sol, why = xl._solve(ee, lift, xl._target(x, y, z0, yaw), seeds, key, warm=warm)
        if sol is None:
            out["fail_why"] = why
            return out
        q_arm, mg = sol
        r, m, names, idx, lo, hi = xl._prep(ee, lift)
    need = P["MARGIN_FRAC"] * (hi - lo)
    out["flip"] = None if flip is None else round(flip, 4)
    if P["TOWER_LAYERS"] >= 0:
        qf = r.home_q.copy(); qf[idx] = q_arm
        if _tower_hit(r, qf, ee, (x, y, z0), yaw):
            out["fail_why"] = "tower"
            return out
    if abs(q_arm[ELBOW_JOINT - 1]) < P["ELBOW_MIN"]:
        out.update(fail_why="elbow", elbow=float(abs(q_arm[ELBOW_JOINT - 1])))
        return out
    qs, margins = [q_arm], [mg]
    q0 = r.home_q.copy()
    import hashlib
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
    for h in heights[1:]:
        T = xl._target(x, y, z0 + h, yaw)
        q0[idx] = qs[-1]
        s2, why2 = xl._try(r, m, names, idx, lo, hi, T, q0, ee, P["MAX_ITERS"], need)
        jump = float(np.abs(s2[0] - qs[-1]).max()) if s2 is not None else None
        tries = 0
        while (s2 is None or jump > P["JUMP_MAX"]) and tries < P["PERTURB_TRIES"]:
            q0[idx] = np.clip(qs[-1] + rng.normal(0.0, P["PERTURB_SIG"], len(idx)), lo, hi)
            s3, why3 = xl._try(r, m, names, idx, lo, hi, T, q0, ee, P["MAX_ITERS"], need)
            tries += 1
            if s3 is not None and float(np.abs(s3[0] - qs[-1]).max()) <= P["JUMP_MAX"]:
                s2, why2 = s3, ""
                jump = float(np.abs(s2[0] - qs[-1]).max())
                break
        if s2 is None:
            out.update(fail_h=name_of(h), fail_why=why2)
            return out
        qa, mg2 = s2
        if jump > P["JUMP_MAX"]:
            out.update(fail_h=name_of(h), fail_why="jump", jump=jump)
            return out
        if P["TOWER_LAYERS"] >= 0:
            qf = r.home_q.copy(); qf[idx] = qa
            if _tower_hit(r, qf, ee, (x, y, z0 + h), yaw):
                out.update(fail_h=name_of(h), fail_why="tower")
                return out
        if abs(qa[ELBOW_JOINT - 1]) < P["ELBOW_MIN"]:
            out.update(fail_h=name_of(h), fail_why="elbow", elbow=float(abs(qa[ELBOW_JOINT - 1])))
            return out
        qs.append(qa)
        margins.append(mg2)
    jump, roll, elbow = chain_stats(qs)
    if roll > P["ROLL_MAX"]:
        out.update(fail_h="transit", fail_why="roll", roll=roll)
        return out
    qfull = r.home_q.copy()
    qfull[idx] = qs[0]
    qg = list(qs[0]) + ([flip] if flip is not None else [])
    out.update(ok=True, fail_h="", fail_why="", margin=round(min(margins), 5),
               elbow=round(elbow, 4), jump=round(jump, 4), roll=round(roll, 4),
               manip=round(_manip(r, qfull, ee, idx), 6),
               q_grasp=[round(float(v), 5) for v in qg],
               q_transit=[round(float(v), 5) for v in qs[-1]])
    return out


def row(t):
    """One row: (lift, y, ee, yaw, xs, seeds), swept along x, grasp warm-started
    from the previous x."""
    lift, y, ee, yaw, xs, seeds = t
    out, warm = [], None
    for x in xs:
        c = chain(ee, lift, x, y, yaw, seeds, warm=warm)
        warm = np.array(c["q_grasp"]) if c["ok"] else warm
        out.append(dict(lift=lift, x=x, y=y, arm=ee, yaw=yaw, **c))
    return out


def recheck(t):
    """(lift, ee, fam, x, y, seeds): any yaw of the family, cold, many restarts."""
    lift, ee, fam, x, y, seeds = t
    for yaw in fam:
        c = chain(ee, lift, x, y, yaw, seeds)
        if c["ok"]:
            return dict(lift=lift, x=x, y=y, arm=ee, yaw=yaw, fam=list(fam), **c)
    return dict(lift=lift, x=x, y=y, arm=ee, yaw=None, fam=list(fam), ok=False)


# --------------------------------------------------------------- driver
def family_map(rows, extra=()):
    """{(lift, ee, fam, x, y): ok} -- pickable if either yaw of the family."""
    ok = {}
    for r in rows:
        for fam in FAMILIES:
            if r["yaw"] in fam:
                k = (r["lift"], r["arm"], fam, r["x"], r["y"])
                ok[k] = ok.get(k, False) or r["ok"]
    for k in extra:
        ok[k] = True
    return ok


def run(out, say):
    xs, ys, lifts = P["XS"], P["YS"], P["LIFTS"]
    t0 = time.time()
    if os.environ.get("REUSE"):
        rows = xl._read_gz(f"{out}/rows.jsonl.gz")
        again = xl._read_gz(f"{out}/recheck.jsonl.gz") if os.path.exists(f"{out}/recheck.jsonl.gz") else []
        want = len(xs) * len(ys) * len(lifts) * 2 * len(YAWS)
        if len(rows) != want:
            raise SystemExit(f"[br] REUSE refused: {len(rows)} saved rows, grid needs {want}")
        say(f"[br] reused {len(rows)} rows and {len(again)} re-checks from {out}")
    else:
        jobs = [(L, y, ee, yaw, xs, P["SEEDS"]) for L in lifts for y in ys
                for ee in ("tip_l", "tip_r") for yaw in YAWS]
        say(f"[br] scan: {len(jobs)} rows x {len(xs)} x-values = {len(jobs) * len(xs)} spots "
            f"x up to {len(sample_heights(OFFSETS, P['STEP']))} samples each")
        rows = []
        with gzip.open(f"{out}/rows.jsonl.gz", "wt") as fz, xl._pool() as pool:
            for i, rr in enumerate(pool.imap_unordered(row, jobs, chunksize=1)):
                for r in rr:
                    fz.write(json.dumps(r) + "\n")
                rows.extend(rr)
                if (i + 1) % 200 == 0 or i + 1 == len(jobs):
                    el = time.time() - t0
                    say(f"[br] {i + 1}/{len(jobs)} rows, {el:.0f}s, eta "
                        f"{el / (i + 1) * (len(jobs) - i - 1):.0f}s")
        ok = family_map(rows)
        band, interior = boundary_misses(ok, xs, ys)
        by_lift = {}
        for k in interior:
            by_lift.setdefault(k[0], []).append(k)
        plan = xl.recheck_plan(by_lift, 0, P["RECHECK_SAMPLE"])
        todo = sorted(set(band) | {k for lst in plan.values() for k in lst})
        say(f"[br] re-check: {len(band)} boundary misses + {sum(len(v) for v in plan.values())} "
            f"sampled interior misses (of {len(interior)}), {P['SEEDS_RECHECK']} restarts")
        again = []
        # results are written as they arrive, so a stopped run keeps its pass
        fz_rc = gzip.open(f"{out}/recheck.jsonl.gz", "wt")
        if todo:
            with xl._pool() as pool:
                for i, rr in enumerate(pool.imap_unordered(
                        recheck, [k + (P["SEEDS_RECHECK"],) for k in todo], chunksize=1)):
                    again.append(rr)
                    fz_rc.write(json.dumps(rr) + "\n")
                    if (i + 1) % 500 == 0:
                        fz_rc.flush()
                        say(f"[br] re-check {i + 1}/{len(todo)}, {time.time() - t0:.0f}s")
        good = {(r["lift"], r["arm"], tuple(r["fam"]), r["x"], r["y"]) for r in again if r["ok"]}
        flipped_lifts = {k[0] for k in good if k in set().union(*plan.values()) if plan} if plan else set()
        rest = sorted({k for L in flipped_lifts for k in by_lift[L]} - set(todo))
        if rest:
            say(f"[br] re-check: an interior sample flipped at lift {sorted(flipped_lifts)} -> "
                f"re-testing the other {len(rest)} interior misses there")
            with xl._pool() as pool:
                for i, rr in enumerate(pool.imap_unordered(
                        recheck, [k + (P["SEEDS_RECHECK"],) for k in rest], chunksize=1)):
                    again.append(rr)
                    fz_rc.write(json.dumps(rr) + "\n")
                    if (i + 1) % 500 == 0:
                        fz_rc.flush()
                        say(f"[br] re-check escalation {i + 1}/{len(rest)}, {time.time() - t0:.0f}s")
        fz_rc.close()
        say(f"[br] re-check: {sum(r['ok'] for r in again)} of {len(again)} re-tested misses "
            f"were solver misses")
    extra = {(r["lift"], r["arm"], tuple(r["fam"]), r["x"], r["y"]) for r in again if r["ok"]}
    scan_ok = family_map(rows)
    ok = family_map(rows, extra)
    # "hard": pickable only thanks to the many-restart re-check (the oracle
    # tries few restarts at run time, so these spots are a real risk)
    hard = {k for k in ok if ok[k] and not scan_ok.get(k, False)}
    best = {}
    for r in rows + again:
        if r["ok"]:
            k = (r["lift"], r["arm"], r["x"], r["y"])
            if k not in best or (r.get("margin") or 0) > (best[k].get("margin") or 0):
                best[k] = r
    summary = {"out": out, "lifts": {}}
    for L in lifts:
        recs = []
        for y in ys:
            for x in xs:
                rec = {"x": x, "y": y}
                for ee, tag in (("tip_l", "L"), ("tip_r", "R")):
                    fams = [ok.get((L, ee, fam, x, y), False) for fam in FAMILIES]
                    rec[f"{tag}_ok"] = int(all(fams))
                    rec[f"{tag}_fam_x"] = int(fams[0])
                    rec[f"{tag}_fam_y"] = int(fams[1])
                    rec[f"{tag}_hard"] = int(any((L, ee, fam, x, y) in hard for fam in FAMILIES))
                    b = best.get((L, ee, x, y))
                    for f in ("margin", "elbow", "jump", "roll", "manip", "flip"):
                        rec[f"{tag}_{f}"] = b.get(f) if b else None
                rec["either_ok"] = int(rec["L_ok"] or rec["R_ok"])
                rec["hemi_ok"] = int((rec["L_ok"] if y >= 0 else rec["R_ok"]))
                recs.append(rec)
        xl._csv(f"{out}/map_{L:.2f}.csv", recs)
        n = len(recs)
        summary["lifts"][f"{L:.2f}"] = {
            "spots": n, "left_ok": sum(r["L_ok"] for r in recs),
            "right_ok": sum(r["R_ok"] for r in recs), "either_ok": sum(r["either_ok"] for r in recs),
            "hemisphere_ok": sum(r["hemi_ok"] for r in recs),
            "left_hard": sum(r["L_hard"] for r in recs), "right_hard": sum(r["R_hard"] for r in recs),
            "flip_free": P["FLIP_FREE"],
            "own_side_spots_needing_flip": sum(
                1 for r in recs if r["hemi_ok"] and (r["L_flip"] if r["y"] >= 0 else r["R_flip"]) is not None
                and abs((r["L_flip"] if r["y"] >= 0 else r["R_flip"]) - 0.5) > 0.05),
            "left_y_range": _rng_of([r["y"] for r in recs if r["L_ok"]]),
            "right_y_range": _rng_of([r["y"] for r in recs if r["R_ok"]]),
            "either_x_range": _rng_of([r["x"] for r in recs if r["either_ok"]])}
        say(f"[br] lift {L:.2f}: left {summary['lifts'][f'{L:.2f}']['left_ok']}/{n}, right "
            f"{summary['lifts'][f'{L:.2f}']['right_ok']}/{n}, hemisphere "
            f"{summary['lifts'][f'{L:.2f}']['hemisphere_ok']}/{n}")
    return summary


def _rng_of(v):
    return [min(v), max(v)] if v else None


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.environ.get("OUT", f"run/phase1/results/bin_reach/{stamp}")
    os.makedirs(out, exist_ok=True)
    log = open(f"{out}/run_summary.log", "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()
    cfg0 = json.load(open("config/user_config.json"))
    cfg = {"params": P, "offsets": OFFSETS, "brick_z": BRICK_Z, "grasp_h": GRASP_H,
           "tower": None if P["TOWER_LAYERS"] < 0 else tower_box(P["TOWER_LAYERS"], P["TOWER_CLEAR"]),
           "flip": "free in [%s, %s] at the grasp, held for the chain" % (P["FLIP_MIN"], P["FLIP_MAX"])
                   if P["FLIP_FREE"] else "held at home",
           "torso_flip_held_at": cfg0["Robot_Config"]["Joint_Home_Position"][1],
           "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "urdf_sha": po._sha("./robot_assets/DexMate/vega_1u_gripper.urdf"),
           "reuse": os.environ.get("REUSE", ""),
           "started": datetime.now().isoformat(timespec="seconds")}
    json.dump(cfg, open(f"{out}/config{'_reuse' if cfg['reuse'] else ''}.json", "w"), indent=1)
    say(f"[br] OUT {out}; xs {P['XS'][0]}..{P['XS'][-1]} ({len(P['XS'])}), ys {P['YS'][0]}.."
        f"{P['YS'][-1]} ({len(P['YS'])}), lifts {P['LIFTS']}, step {P['STEP']}, gates elbow>="
        f"{P['ELBOW_MIN']} jump<={P['JUMP_MAX']} roll<={P['ROLL_MAX']}")
    summ = run(out, say)
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1)
    with open(f"{out}/summary.md", "w") as f:
        f.write(f"# bin_reach {stamp}\n\n| lift | spots | left | right | either | hemisphere | "
                f"left y | right y | either x |\n|---|---|---|---|---|---|---|---|---|\n")
        for L, s in summ["lifts"].items():
            f.write(f"| {L} | {s['spots']} | {s['left_ok']} | {s['right_ok']} | {s['either_ok']} | "
                    f"{s['hemisphere_ok']} | {s['left_y_range']} | {s['right_y_range']} | "
                    f"{s['either_x_range']} |\n")
    say(f"[br] done. data in {out}")


if __name__ == "__main__":
    main()
