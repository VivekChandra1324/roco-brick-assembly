#!/usr/bin/env python3
"""Where should the base plate go? Worst-corner manipulability search.

Offline, pure Pinocchio, no Kit, no GPU. Implements the Sep 18, 2026 method
(the plate search):

  1. the plate centre sits on robot y = YC (the method locks y = 0; the current
     layout's y = +0.09 is run beside it as a reference row);
  2. the 8 critical points are the 4 plate corners (X +- HALF, Y +- HALF) at two
     heights, Z_BOTTOM (lowest press) and Z_TOP (highest preplace);
  3. X is swept in XSTEP steps;
  4. at every point, for BOTH arms, IK is solved from SEEDS seeds and every
     converged solution is kept and scored:
        w6    = sqrt(det(J J^T)), J the 6x7 arm Jacobian (the Yoshikawa index)
        wpos  = the same on the 3x7 position rows only (metres, unit-clean)
        icond = sigma_min / sigma_max of the 3x7 position rows (no units)
        margin= distance of the nearest arm joint to its stop (rad)
     A solution is FEASIBLE if it converged, keeps MARGIN rad on every arm
     joint, does not hit the robot's own body (collision spheres) and keeps the
     arm links above the table;
  5. a candidate X is VALID if every point has a feasible solution for BOTH arms;
     its score is min over points of min(w_left, w_right); the best X maximises it.

Tool orientation is the one the oracle really uses at the press: the tip z-axis
points UP (measured on 10,326 press rows of the 2651 baseline: z-axis (0,0,1.00),
yaw 0 deg or 90 deg). A brick can sit at either yaw, so a point needs a feasible
solution for yaw family A {0, 180} AND family B {90, 270}.

The torso is held at the home command (Lift 0.2, torso_flip 0.5), as the oracle
holds it; only the 7 arm joints move.

Everything is logged to OUT (default run/phase1/results/plate_opt/<stamp>/):
  config.json      every parameter, git sha, URDF/sphere-file sha256
  solves.jsonl.gz  one row per IK seed (converged or not) -- the raw data
  points.csv       one row per candidate x point x arm x yaw family: best solution
  candidates.csv   one row per candidate: valid?, why not, worst-point score
  summary.json     the winner(s) and counts
  summary.md       the same, readable

Usage:
  uv run python run/phase1/plate_opt.py            # defaults below
  XMIN=0.35 XMAX=0.45 YS=0.0 uv run python run/phase1/plate_opt.py
Frames: robot frame (x forward, y left, z up). World = Base_Plate config frame:
  world x = -robot y,  world y = robot x - 0.6,  world z = robot z - 0.55.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

# ------------------------------------------------------------------ constants
BRICK_UNIT = 0.0096          # planning.BRICK_UNIT
GRASP_H = 0.5 * BRICK_UNIT   # baseline GRASP_HEIGHT_FRAC=0.5: tip over brick origin
PREPLACE = 4 * BRICK_UNIT    # planning.PRE_PLACE_OFFSET
PRESS_DEPTH = 0.006          # baseline PRESS_DEPTH_OVR
SEAT_Z_LOW = 0.5532          # lowest seat (brick origin) in the 2651 traces
SEAT_Z_HIGH = 0.659          # highest seat in the 2651 traces (tallest structure)
TABLE_Z = 0.55               # table top, robot frame
PLATE_HALF = 0.128           # 32 studs x 8 mm / 2

ARM_JOINTS = {"tip_l": [f"L_arm_j{i}" for i in range(1, 8)],
              "tip_r": [f"R_arm_j{i}" for i in range(1, 8)]}
YAW_FAMILIES = {"A": (0.0, np.pi), "B": (np.pi / 2, -np.pi / 2)}


def _envf(k, d):
    return float(os.environ.get(k, d))


P = {
    "XMIN": _envf("XMIN", "0.25"),
    "XMAX": _envf("XMAX", "0.55"),
    "XSTEP": _envf("XSTEP", "0.005"),
    "YS": [float(v) for v in os.environ.get("YS", "0.0,0.09").split(",")],
    "HALF": _envf("HALF", str(PLATE_HALF)),
    # lowest press tip and highest preplace tip, derived from the real seats
    "Z_BOTTOM": _envf("Z_BOTTOM", str(round(SEAT_Z_LOW + GRASP_H - PRESS_DEPTH, 4))),
    "Z_TOP": _envf("Z_TOP", str(round(SEAT_Z_HIGH + GRASP_H + PREPLACE, 4))),
    "MARGIN": _envf("MARGIN", "0.05"),
    "SEEDS": int(_envf("SEEDS", "40")),
    "MAX_ITERS": int(_envf("MAX_ITERS", "10000")),   # the oracle's default
    "SELF_CLEAR": _envf("SELF_CLEAR", "0.005"),
    "WORKERS": int(_envf("WORKERS", str(max(1, (os.cpu_count() or 2) - 2)))),
    "TEXT_WINDOW": [0.35, 0.45],                      # the method's own X window
}


# ------------------------------------------------------------ pure functions
def yoshikawa(J):
    """sqrt(det(J J^T)); 0 at a singularity. J is m x n with m <= n."""
    J = np.asarray(J, dtype=float)
    d = float(np.linalg.det(J @ J.T))
    return float(np.sqrt(max(d, 0.0)))


def inv_cond(J):
    """sigma_min / sigma_max in [0, 1]; 0 at a singularity."""
    s = np.linalg.svd(np.asarray(J, dtype=float), compute_uv=False)
    return float(s[-1] / s[0]) if s[0] > 0 else 0.0


def joint_margin(q, lo, hi):
    """(smallest distance to a stop, index of that joint)."""
    q, lo, hi = (np.asarray(a, dtype=float) for a in (q, lo, hi))
    d = np.minimum(q - lo, hi - q)
    i = int(np.argmin(d))
    return float(d[i]), i


def plate_points(xc, yc, half, zs):
    """The 4 corners at each height: [(name, x, y, z)]."""
    out = []
    for zname, z in zs:
        for sx, sy, c in ((+1, +1, "far_left"), (+1, -1, "far_right"),
                          (-1, +1, "near_left"), (-1, -1, "near_right")):
            out.append((f"{c}@{zname}", round(xc + sx * half, 4),
                        round(yc + sy * half, 4), z))
    return out


def robot_to_world(x, y, z):
    """Robot frame -> the world frame `user_config.json` uses."""
    return (-y, x - 0.6, z - 0.55)


def score_candidate(cells, n_points):
    """Apply the method's rules to one candidate.

    `cells[(point, arm)]` = best feasible w6 over BOTH yaw families (the
    smaller of the two family bests), or None when either family has no
    feasible solution. Returns (valid, score, worst_point, why)."""
    arms = ("tip_l", "tip_r")
    pts = sorted({p for p, _ in cells})
    if len(pts) != n_points:
        return False, None, None, f"only {len(pts)} of {n_points} points evaluated"
    missing = [(p, a) for p in pts for a in arms if cells.get((p, a)) is None]
    if missing:
        return False, None, None, "no feasible IK: " + ", ".join(
            f"{p}/{a}" for p, a in missing)
    per_pt = {p: min(cells[(p, "tip_l")], cells[(p, "tip_r")]) for p in pts}
    worst = min(per_pt, key=per_pt.get)
    return True, per_pt[worst], worst, ""


def choose(rows):
    """The valid candidate with the largest worst-point score, or None."""
    valid = [r for r in rows if r["valid"]]
    return max(valid, key=lambda r: r["score"]) if valid else None


# ------------------------------------------------------------- worker side
_W = {}


def _init_worker():
    import yaml  # noqa: F401  (fail early if missing)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
    from rocobrick.robot.Robot import Robot_Pin
    from reach_envelope import load_spheres
    cfg = json.load(open("./config/user_config.json"))
    r = Robot_Pin("./robot_assets/DexMate/vega_1u_gripper.urdf",
                  "./robot_assets/DexMate")
    r.home_q = np.array(cfg["Robot_Config"]["Joint_Home_Position"], dtype=float)
    _W["robot"] = r
    _W["spheres"] = load_spheres(
        "./robot_assets/DexMate/vega_1u_gripper_collision.yaml")


def _arm_idx(r, names):
    return [r.pin_model.joints[r.pin_model.getJointId(n)].idx_q for n in names]


def _table_hit(r, q, ee):
    """True if any ARM link sphere (gripper excluded) dips below the table."""
    from reach_envelope import ARM_LINKS, world_spheres
    links = [l for l in ARM_LINKS[ee] if "gripper" not in l]
    s = world_spheres(r, q, links, _W["spheres"])
    return bool(len(s) and ((s[:, 2] - s[:, 3]) < TABLE_Z - 0.005).any())


def _self_hit(r, q, ee):
    import reach_envelope as re_
    re_.SELF_CLEAR = P["SELF_CLEAR"]
    return re_.self_collides(r, q, ee, _W["spheres"])


def solve_task(task):
    """All seeds for one (x, y, z, arm, yaw). Returns one row per seed."""
    import pinocchio as pin
    x, y, z, ee, yaw = task
    r = _W["robot"]
    m = r.pin_model
    names = ARM_JOINTS[ee]
    idx = _arm_idx(r, names)
    lo, hi = m.lowerPositionLimit[idx], m.upperPositionLimit[idx]
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    key = f"{x:.4f},{y:.4f},{z:.4f},{ee},{yaw:.4f}"
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
    fid = m.getFrameId(ee)
    rows = []
    for k in range(P["SEEDS"]):
        q0 = r.home_q.copy()
        if k > 0:                       # seed 0 = home, like the oracle's fallback
            q0[idx] = rng.uniform(lo, hi)
        t0 = time.time()
        q, log = r.IK({ee: T}, q0, names, MAX_ITERS=P["MAX_ITERS"])
        row = {"x": x, "y": y, "z": z, "arm": ee, "yaw_deg": round(np.degrees(yaw)),
               "seed": k, "converged": bool(log["success"]),
               "err": float(log["final_error_norm"]), "iters": int(log["iterations"]),
               "ms": round(1000 * (time.time() - t0), 1)}
        if log["success"]:
            pin.computeJointJacobians(m, r.pin_data, q)
            pin.updateFramePlacements(m, r.pin_data)
            J = pin.getFrameJacobian(m, r.pin_data, fid,
                                     pin.LOCAL_WORLD_ALIGNED)[:, idx]
            mg, mj = joint_margin(q[idx], lo, hi)
            row.update({
                "q_arm": [round(float(v), 5) for v in q[idx]],
                "w6": yoshikawa(J), "wpos": yoshikawa(J[:3]),
                "wrot": yoshikawa(J[3:]), "icond_pos": inv_cond(J[:3]),
                "icond6": inv_cond(J), "margin": mg, "margin_joint": names[mj],
                "self_hit": _self_hit(r, q, ee), "table_hit": _table_hit(r, q, ee),
            })
            row["feasible"] = bool(mg >= P["MARGIN"] and not row["self_hit"]
                                   and not row["table_hit"])
        else:
            row["feasible"] = False
        rows.append(row)
    return rows


# ---------------------------------------------------------------- driver
def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.environ.get("OUT", f"run/phase1/results/plate_opt/{stamp}")
    os.makedirs(out, exist_ok=True)
    zs = [("bottom", P["Z_BOTTOM"]), ("top", P["Z_TOP"])]
    xs = [round(v, 4) for v in np.arange(P["XMIN"], P["XMAX"] + 1e-9, P["XSTEP"])]
    cands = [(xc, yc) for yc in P["YS"] for xc in xs]
    cand_pts = {c: plate_points(c[0], c[1], P["HALF"], zs) for c in cands}
    tasks = sorted({(px, py, pz, ee, yaw)
                    for pts in cand_pts.values() for _, px, py, pz in pts
                    for ee in ARM_JOINTS for fam in YAW_FAMILIES.values()
                    for yaw in fam})
    cfg = {"params": P, "z_levels": dict(zs), "n_candidates": len(cands),
           "n_tasks": len(tasks), "n_ik_solves": len(tasks) * P["SEEDS"],
           "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
           "git_dirty": bool(subprocess.run(["git", "status", "--porcelain",
                                             "--", "src", "run/phase1/plate_opt.py"],
                                            capture_output=True, text=True).stdout.strip()),
           "urdf_sha": _sha("./robot_assets/DexMate/vega_1u_gripper.urdf"),
           "spheres_sha": _sha("./robot_assets/DexMate/vega_1u_gripper_collision.yaml"),
           "home_q": json.load(open("./config/user_config.json"))
           ["Robot_Config"]["Joint_Home_Position"],
           "tool": "tip z-axis up (as measured at the press), yaw families "
                   "A {0,180} and B {90,270}; torso held at home",
           "started": datetime.now().isoformat(timespec="seconds")}
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
    print(f"[plate_opt] OUT {out}", flush=True)
    print(f"[plate_opt] {len(cands)} candidates, {len(tasks)} IK tasks, "
          f"{cfg['n_ik_solves']} solves, {P['WORKERS']} workers; "
          f"z bottom {P['Z_BOTTOM']} top {P['Z_TOP']}", flush=True)

    best = {}                   # task -> list of rows
    t0 = time.time()
    if os.environ.get("FROM_SOLVES"):
        # Rebuild every table from a finished run's raw rows; no IK is solved.
        src = os.environ["FROM_SOLVES"]
        for line in gzip.open(src, "rt"):
            r = json.loads(line)
            best.setdefault((r["x"], r["y"], r["z"], r["arm"], r["yaw_deg"]),
                            []).append(r)
        print(f"[plate_opt] FROM_SOLVES {src}: {len(best)} tasks read "
              f"(expected {len(tasks)})", flush=True)
        if len(best) != len(tasks):
            sys.exit("[plate_opt] REFUSED: the raw file does not match these "
                     "parameters")
    else:
        _solve_all(tasks, out, best, t0)
    _tables(cands, cand_pts, best, out, stamp, cfg, t0)


def _solve_all(tasks, out, best, t0):
    from multiprocessing import Pool
    with gzip.open(f"{out}/solves.jsonl.gz", "wt") as fz, \
            Pool(P["WORKERS"], initializer=_init_worker) as pool:
        for i, rows in enumerate(pool.imap_unordered(solve_task, tasks, chunksize=1)):
            for row in rows:
                fz.write(json.dumps(row) + "\n")
            r0 = rows[0]
            best[(r0["x"], r0["y"], r0["z"], r0["arm"], r0["yaw_deg"])] = rows
            if (i + 1) % 100 == 0 or i + 1 == len(tasks):
                el = time.time() - t0
                print(f"[plate_opt] {i + 1}/{len(tasks)} tasks, {el:.0f}s, "
                      f"eta {el / (i + 1) * (len(tasks) - i - 1):.0f}s", flush=True)


def _tables(cands, cand_pts, best, out, stamp, cfg, t0):
    # per candidate x point x arm x family
    def fam_best(px, py, pz, ee, fam):
        feas = [r for yaw in YAW_FAMILIES[fam]
                for r in best[(px, py, pz, ee, round(np.degrees(yaw)))]
                if r["feasible"]]
        return max(feas, key=lambda r: r["w6"]) if feas else None

    prow, crow = [], []
    for c in cands:
        cells = {}
        for pname, px, py, pz in cand_pts[c]:
            for ee in ARM_JOINTS:
                fams = {f: fam_best(px, py, pz, ee, f) for f in YAW_FAMILIES}
                for f, b in fams.items():
                    allr = [r for yaw in YAW_FAMILIES[f]
                            for r in best[(px, py, pz, ee, round(np.degrees(yaw)))]]
                    conv = [r for r in allr if r["converged"]]
                    prow.append({"xc": c[0], "yc": c[1], "point": pname, "x": px,
                                 "y": py, "z": pz, "arm": ee, "family": f,
                                 "n_seeds": len(allr),
                                 "n_converged": len(conv),
                                 "n_margin_fail": sum(r["margin"] < P["MARGIN"] for r in conv),
                                 "n_self_hit": sum(r["self_hit"] for r in conv),
                                 "n_table_hit": sum(r["table_hit"] for r in conv),
                                 "n_feasible": sum(r["feasible"] for r in allr),
                                 "best_w6": b and round(b["w6"], 6),
                                 "best_wpos": b and round(b["wpos"], 6),
                                 "best_icond_pos": b and round(b["icond_pos"], 4),
                                 "best_margin": b and round(b["margin"], 4),
                                 "best_yaw": b and b["yaw_deg"],
                                 "best_seed": b and b["seed"]})
                cells[(pname, ee)] = (None if None in fams.values()
                                      else min(fams["A"]["w6"], fams["B"]["w6"]))
        valid, score, worst, why = score_candidate(cells, len(cand_pts[c]))
        wl = [v for (p, a), v in cells.items() if a == "tip_l" and v is not None]
        wr = [v for (p, a), v in cells.items() if a == "tip_r" and v is not None]
        crow.append({"xc": c[0], "yc": c[1], "in_text_window":
                     bool(P["TEXT_WINDOW"][0] <= c[0] <= P["TEXT_WINDOW"][1]),
                     "valid": bool(valid), "score": score, "worst_point": worst,
                     "left_ok_points": len(wl), "right_ok_points": len(wr),
                     "why_invalid": why,
                     "world_plate_centre": [round(v, 4) for v in
                                            robot_to_world(c[0], c[1], 0.55)]})

    for name, rows in (("points.csv", prow), ("candidates.csv", crow)):
        with open(f"{out}/{name}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    n_conv = sum(r["converged"] for rows in best.values() for r in rows)
    summ = {"out": out, "elapsed_s": round(time.time() - t0),
            "n_solves": cfg["n_ik_solves"], "n_converged": n_conv, "by_y": {}}
    if n_conv == 0:
        summ["verdict"] = "REFUSED: zero IK solves converged; nothing measured"
    for yc in P["YS"]:
        rows = [r for r in crow if r["yc"] == yc]
        win = choose(rows)
        tw = choose([r for r in rows if r["in_text_window"]])
        summ["by_y"][str(yc)] = {
            "n_candidates": len(rows), "n_valid": sum(r["valid"] for r in rows),
            "valid_x": [r["xc"] for r in rows if r["valid"]],
            "best": win, "best_in_text_window": tw}
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1)
    with open(f"{out}/summary.md", "w") as f:
        f.write(f"# plate_opt {stamp}\n\n{cfg['n_ik_solves']} IK solves, "
                f"{n_conv} converged, {summ['elapsed_s']} s.\n\n")
        for yc, s in summ["by_y"].items():
            b = s["best"]
            f.write(f"## y = {yc}\n\nvalid {s['n_valid']} of {s['n_candidates']}"
                    f" candidates: {s['valid_x']}\n\n")
            f.write(f"best: {b and b['xc']} score {b and b['score']} "
                    f"(worst point {b and b['worst_point']})\n\n")
            f.write(f"best inside the text window {P['TEXT_WINDOW']}: "
                    f"{s['best_in_text_window'] and s['best_in_text_window']['xc']}\n\n")
    print(open(f"{out}/summary.md").read(), flush=True)
    print(f"[plate_opt] done. data in {out}", flush=True)


if __name__ == "__main__":
    main()
