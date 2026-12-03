#!/usr/bin/env python3
"""Robust reach envelope for grasping bricks off the table. Offline, no GPU.

This supersedes the coarse first pass in run/phase1/reach_sweep.py, which
had three weaknesses that made its min/max unreliable:

  1. single-start IK from home_q  -> false negatives (a pose is reachable
     but IK did not converge from that one seed);
  2. it solved every pose with the torso FREE, but the oracle pins the
     torso for the pregrasp and transit poses -> it overstated the band;
  3. no collision model  -> it marked near poses reachable that actually
     drive the arm through the torso.

This tool fixes all three:

  * MULTI-START IK: each pose is tried from home plus several random seeds
    (early exit on the first success), so a "no" means genuinely no
    solution found, not a bad seed.
  * THE REAL ORACLE CONSTRAINT is the primary result. A cell is "reliable"
    only if: the grasp solves with the torso free AND is holdable
    (torso_flip <= FLIP_HOLD), AND both via points -- pregrasp at
    PRE_GRASP_OFFSET and transit at ABOVE_OFFSET -- solve ARM-ONLY with
    the torso pinned at the grasp posture (Oracle.py:417).
  * SELF-COLLISION: the grasp arm's collision spheres (from the Lula
    yaml) are checked against the torso, base, head and the other arm.

What is still NOT modelled, on purpose:
  * environment collision (plate, bin walls) -- it depends on the very
    layout we are choosing, so it is measured per candidate in sim with
    run/phase1/bin_probe.py, not here;
  * droop is a fixed FLIP_DROOP rule, not a per-pose dynamics sweep.

Frames (measured, run/phase1/frame_probe.py):
  robot x = world y + 0.6  (DEPTH, the reach-critical axis)
  robot y = -world x       (LATERAL)

Usage:  uv run python run/phase1/reach_envelope.py
        SEEDS=6 XSTEP=0.025 uv run python run/phase1/reach_envelope.py
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import yaml

from rocobrick.robot.Robot import Robot_Pin
from rocobrick.utils import load_json, rot_z, trans_z

BRICK_UNIT = 0.0096                   # m, one brick course (Env.brick_unit_height)
PRE_GRASP_OFFSET = 4 * BRICK_UNIT     # m, pre-grasp height over the brick origin
GRASP_OFFSET = 0.97 * BRICK_UNIT      # m, grasp height over the brick origin (as NaivePolicy)
ABOVE_OFFSET = 0.15                   # m, vertical entry/exit height over the bin

# Robot-frame z of the grasp plane. Default is the table top (a brick lying
# in the bin); raise it with ZTOP to map the PLACING side, where the target
# sits on the plate and on whatever bricks are already assembled.
BRICK_Z = float(os.environ.get("ZTOP", "0.550"))
FLIP_LIMIT = 1.0         # torso_flip upper joint limit
# rad the drive gives up under load (measured in sim). Overridable so the
# reliable band can be stress-tested against a worse droop than measured.
FLIP_DROOP = float(os.environ.get("FLIP_DROOP", "0.16"))
FLIP_HOLD = FLIP_LIMIT - FLIP_DROOP      # 0.84: above this the grasp slips
SELF_CLEAR = 0.005       # m; sphere gap below which we call it a collision

TORSO = ["Lift", "torso_flip"]
ALL_ARMS = {"tip_l": [f"L_arm_j{i}" for i in range(1, 8)],
            "tip_r": [f"R_arm_j{i}" for i in range(1, 8)]}
FLIP_Q = 1               # index of torso_flip in the full q vector

SEEDS = int(os.environ.get("SEEDS", "5"))
MAX_ITERS = int(os.environ.get("MAX_ITERS", "200"))
XSTEP = float(os.environ.get("XSTEP", "0.025"))
YSTEP = float(os.environ.get("YSTEP", "0.05"))
# ARMS restricts the sweep to one arm. The default (both) answers "can the
# robot reach here at all"; a single arm answers "is this cell THAT arm's
# territory", which is what a bimanual layout has to be built on -- the
# left arm sits at +robot_y, the right arm at -robot_y (measured FK).
ARM = {k: v for k, v in ALL_ARMS.items()
       if k in os.environ.get("ARMS", "tip_l,tip_r").split(",")}


# --------------------------------------------------------------- collision
def load_spheres(path):
    """link name -> array of (cx, cy, cz, r) in that link's frame."""
    doc = yaml.safe_load(open(path))
    out = {}
    for entry in doc["collision_spheres"]:
        for link, spheres in entry.items():
            arr = np.array([[*s["center"], s["radius"]] for s in spheres])
            out.setdefault(link, []).append(arr)
    return {k: np.vstack(v) for k, v in out.items()}


# Which links form each grasp arm (checked AGAINST the body), and which
# body links to test them against. The two arm links nearest the shoulder
# are allowed to sit close to the torso, so they are excluded.
ARM_LINKS = {
    "tip_r": ["R_arm_l3", "R_arm_l4", "R_arm_l5", "vega_1u_R_arm_l6",
              "R_arm_l7", "R_arm_l8", "R_ee_link_gripper_active_link",
              "R_ee_link_gripper_link", "R_ee_link_gripper_passive_link"],
    "tip_l": ["L_arm_l3", "L_arm_l4", "L_arm_l5", "vega_1u_L_arm_l6",
              "L_arm_l7", "L_arm_l8", "L_ee_link_gripper_active_link",
              "L_ee_link_gripper_link", "L_ee_link_gripper_passive_link"],
}
BODY_LINKS = ["vega_1u_lift_link", "torso_flip_link", "vega_1u_head_l1",
              "vega_1u_head_l2", "vega_1u_head_l3"]
OTHER_ARM = {"tip_r": "tip_l", "tip_l": "tip_r"}


def world_spheres(pin_robot, q, links, spheres):
    """Stack of world-frame spheres (N,4) for the given link names."""
    import pinocchio as pin
    pin.framesForwardKinematics(pin_robot.pin_model, pin_robot.pin_data, q)
    out = []
    for link in links:
        if link not in spheres:
            continue
        fid = pin_robot.pin_model.getFrameId(link)
        T = pin_robot.pin_data.oMf[fid]
        loc = spheres[link]
        cw = (T.rotation @ loc[:, :3].T).T + T.translation
        out.append(np.hstack([cw, loc[:, 3:4]]))
    return np.vstack(out) if out else np.zeros((0, 4))


def self_collides(pin_robot, q, ee, spheres):
    """True if the grasp arm's spheres overlap the body / other arm."""
    arm = world_spheres(pin_robot, q, ARM_LINKS[ee], spheres)
    body = world_spheres(pin_robot, q,
                         BODY_LINKS + ARM_LINKS[OTHER_ARM[ee]], spheres)
    if len(arm) == 0 or len(body) == 0:
        return False
    d = np.linalg.norm(arm[:, None, :3] - body[None, :, :3], axis=-1)
    gap = d - arm[:, None, 3] - body[None, :, 3]
    return bool((gap < -SELF_CLEAR).any())


# --------------------------------------------------------------------- IK
def multi_ik(pin_robot, ee, target, moving, base_q, rng):
    """First converged IK over several seeds; None if all fail."""
    for k in range(SEEDS):
        q0 = base_q.copy()
        if k > 0:                       # perturb only the moving joints
            for name in moving:
                jid = pin_robot.pin_model.getJointId(name)
                iq = pin_robot.pin_model.joints[jid].idx_q
                lo = pin_robot.pin_model.lowerPositionLimit[iq]
                hi = pin_robot.pin_model.upperPositionLimit[iq]
                q0[iq] = rng.uniform(lo, hi)
        q, log = pin_robot.IK({ee: target}, q0, moving, MAX_ITERS=MAX_ITERS)
        if log["success"]:
            return q
    return None


def grasp_target(x, y, z, yaw):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    T = T @ trans_z(GRASP_OFFSET)
    return T @ rot_z(yaw)


RANK = {"no": 0, "kinematic": 1, "holdable": 2, "reliable": 3}
# A brick spawns at yaw 0 (ori 0) or 90 deg (ori 1). A top-down grasp of
# each needs the gripper aligned to that axis; yaw + 180 deg is the same
# jaw line. So orientation 0 is served by yaws {0, pi}, orientation 1 by
# {pi/2, -pi/2}. A cell is only CONSERVATIVELY reliable if BOTH orientations
# can be grasped there -- that is the number bin placement should trust.
YAW_PAIRS = {0: (0.0, np.pi), 1: (np.pi / 2, -np.pi / 2)}


def _best_for_yaws(pin_robot, spheres, x, y, z, yaws, rng):
    """Best (status, flip, lift) reachable using any of these gripper yaws."""
    best = ("no", None, None)
    for ee in ARM:
        for yaw in yaws:
            T = grasp_target(x, y, z, yaw)
            qg = multi_ik(pin_robot, ee, T, TORSO + ARM[ee],
                          pin_robot.home_q, rng)
            if qg is None:
                continue
            flip, lift = qg[FLIP_Q], qg[0]
            status = "kinematic"
            if flip <= FLIP_HOLD and not self_collides(pin_robot, qg, ee,
                                                       spheres):
                status = "holdable"
                ok = True                      # torso pinned; via arm-only
                for dz in (PRE_GRASP_OFFSET, ABOVE_OFFSET):
                    Tv = T.copy()
                    Tv[2, 3] = z + GRASP_OFFSET + dz
                    qv = multi_ik(pin_robot, ee, Tv, ARM[ee], qg, rng)
                    if qv is None or self_collides(pin_robot, qv, ee, spheres):
                        ok = False
                        break
                if ok:
                    status = "reliable"
            if RANK[status] > RANK[best[0]]:
                best = (status, flip, lift)
                if status == "reliable":
                    return best
    return best


def classify(pin_robot, spheres, x, y, rng, z=BRICK_Z):
    """Reach status at (x, y) for each brick orientation.

    Returns (conservative, optimistic, flip, lift):
      conservative = worse of the two orientations (brick could be either)
      optimistic   = better of the two orientations
    Status ladder: 'reliable' > 'holdable' > 'kinematic' > 'no'.
      reliable  = holdable grasp + both via points solve arm-only, no self-hit
      holdable  = grasp solves torso-free, flip<=FLIP_HOLD, no self-hit
      kinematic = grasp solves at all (torso free)
    """
    r0 = _best_for_yaws(pin_robot, spheres, x, y, z, YAW_PAIRS[0], rng)
    r1 = _best_for_yaws(pin_robot, spheres, x, y, z, YAW_PAIRS[1], rng)
    cons, opt = (r0, r1) if RANK[r0[0]] <= RANK[r1[0]] else (r1, r0)
    return cons[0], opt[0], cons[1], cons[2]


# ------------------------------------------------------------------- sweep
def main():
    cfg = load_json("./config/user_config.json")
    pin_robot = Robot_Pin("./robot_assets/DexMate/vega_1u_gripper.urdf",
                          "./robot_assets/DexMate")
    pin_robot.home_q = np.array(cfg["Robot_Config"]["Joint_Home_Position"])
    spheres = load_spheres(
        "./robot_assets/DexMate/vega_1u_gripper_collision.yaml")
    rng = np.random.default_rng(0)

    print(f"seeds={SEEDS} max_iters={MAX_ITERS} grid x-step={XSTEP} "
          f"y-step={YSTEP}  holdable flip<= {FLIP_HOLD:.2f}")
    print(f"arms={','.join(ARM)}  grasp plane robot z={BRICK_Z:.3f}")
    print("map shows the CONSERVATIVE status (brick of either orientation)")
    print("legend  R reliable(oracle)  H holdable  K kinematic-only  . none")

    xmin = float(os.environ.get("XMIN", "0.15"))
    xmax = float(os.environ.get("XMAX", "0.85"))
    ymin = float(os.environ.get("YMIN", "-0.50"))
    ymax = float(os.environ.get("YMAX", "0.50"))
    xs = np.round(np.arange(xmin, xmax + 1e-6, XSTEP), 3)
    ys = np.round(np.arange(ymin, ymax + 1e-6, YSTEP), 3)
    code = {"reliable": "R", "holdable": "H", "kinematic": "K", "no": "."}

    print("\n2-D map    columns = robot y (lateral), rows = robot x (depth)")
    print("      y: " + " ".join(f"{y:+.2f}"[:5] for y in ys))
    grid = {}
    cons_pts, opt_pts, holdable_pts = [], [], []
    lifts, flips = [], []
    for x in xs:
        row = []
        for y in ys:
            cons, opt, flip, lift = classify(pin_robot, spheres, x, y, rng)
            grid[(float(x), float(y))] = cons
            row.append(code[cons])
            if cons == "reliable":
                cons_pts.append((x, y))
                lifts.append(lift)
                flips.append(flip)
            if opt == "reliable":
                opt_pts.append((x, y))
            if cons in ("reliable", "holdable"):
                holdable_pts.append((x, y))
        print(f"x {x:4.2f}: " + "   ".join(row))

    def band(pts, axis):
        v = sorted({round(p[axis], 3) for p in pts})
        return (v[0], v[-1]) if v else (None, None)

    full_depth_lo = full_depth_hi = None
    print("\n--- CONSERVATIVE reliable envelope (brick of EITHER orientation)")
    print("    this is the number to place the bin against")
    if cons_pts:
        rx = band(cons_pts, 0)
        ry = band(cons_pts, 1)
        cols = {}
        for x, y in cons_pts:
            cols.setdefault(round(y, 3), []).append(x)
        full_depth_lo = max(min(v) for v in cols.values())
        full_depth_hi = min(max(v) for v in cols.values())
        print(f"depth  robot x: {rx[0]:.3f} .. {rx[1]:.3f} m")
        print(f"lateral robot y: {ry[0]:+.3f} .. {ry[1]:+.3f} m")
        print(f"depth band covering EVERY lateral column: "
              f"{full_depth_lo:.3f} .. {full_depth_hi:.3f} m")
        print(f"Lift used: {min(lifts):.3f} .. {max(lifts):.3f} m "
              f"(limit 0..0.40)")
        print(f"torso_flip used: {min(flips):.3f} .. {max(flips):.3f} rad "
              f"(hold <= {FLIP_HOLD:.2f})")
    else:
        print("none")

    if opt_pts:
        ox = band(opt_pts, 0)
        oy = band(opt_pts, 1)
        print("\n--- OPTIMISTIC reliable (brick of a KNOWN good orientation)")
        print(f"depth  robot x: {ox[0]:.3f} .. {ox[1]:.3f} m   "
              f"lateral robot y: {oy[0]:+.3f} .. {oy[1]:+.3f} m")

    print("\n--- holdable envelope (grasp only, ignores via points)")
    if holdable_pts:
        hx = band(holdable_pts, 0)
        hy = band(holdable_pts, 1)
        print(f"depth  robot x: {hx[0]:.3f} .. {hx[1]:.3f} m")
        print(f"lateral robot y: {hy[0]:+.3f} .. {hy[1]:+.3f} m")

    # fine 1-D depth sweep on a few lateral lines to pin the edges to 1 cm
    print("\n--- fine depth edges (1 cm steps), reliable band per line")
    fine = {}
    for y in [float(v) for v in os.environ.get(
            "FINE_Y", "-0.30,0.0,0.30").split(",")]:
        ok = [x for x in np.round(np.arange(0.10, 0.851, 0.01), 3)
              if classify(pin_robot, spheres, x, y, rng)[0] == "reliable"]
        fine[y] = (round(min(ok), 2), round(max(ok), 2)) if ok else None
        s = f"{min(ok):.2f} .. {max(ok):.2f} m" if ok else "none"
        print(f"  y={y:+.2f}: reliable robot x {s}")

    # fine 1-D LATERAL sweep: with a side-by-side layout the lateral edge is
    # what decides whether the bin and the plate both fit, so pin it to 1 cm.
    print("\n--- fine lateral edges (1 cm steps), reliable band per depth")
    fine_lat = {}
    for x in [float(v) for v in os.environ.get(
            "FINE_X", "0.30,0.40,0.50").split(",")]:
        ok = [y for y in np.round(np.arange(ymin, ymax + 1e-6, 0.01), 3)
              if classify(pin_robot, spheres, x, y, rng)[0] == "reliable"]
        fine_lat[x] = (round(min(ok), 2), round(max(ok), 2)) if ok else None
        s = f"{min(ok):+.2f} .. {max(ok):+.2f} m" if ok else "none"
        print(f"  x={x:.2f}: reliable robot y {s}")

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "params": {"seeds": SEEDS, "max_iters": MAX_ITERS,
                   "flip_hold": FLIP_HOLD, "xstep": XSTEP, "ystep": YSTEP,
                   "arms": list(ARM), "z": BRICK_Z},
        "conservative_depth_full_lateral":
            [round(full_depth_lo, 3), round(full_depth_hi, 3)]
            if cons_pts else None,
        "conservative_reliable_bbox":
            [list(band(cons_pts, 0)), list(band(cons_pts, 1))]
            if cons_pts else None,
        "optimistic_reliable_bbox":
            [list(band(opt_pts, 0)), list(band(opt_pts, 1))]
            if opt_pts else None,
        "reliable_lift_range": [round(min(lifts), 3), round(max(lifts), 3)]
            if cons_pts else None,
        "reliable_flip_range": [round(min(flips), 3), round(max(flips), 3)]
            if cons_pts else None,
        "fine_edges": {str(k): v for k, v in fine.items()},
        "fine_lateral_edges": {str(k): v for k, v in fine_lat.items()},
        "grid": {f"{x:.3f},{y:.3f}": s for (x, y), s in grid.items()},
    }
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(out_dir, f"reach_envelope_{stamp}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {out}")
    print("NOTE: environment collision (plate, bin walls) is NOT in this "
          "model — confirm a chosen layout in sim with bin_probe.py.")


if __name__ == "__main__":
    main()
