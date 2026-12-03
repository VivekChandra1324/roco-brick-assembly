#!/usr/bin/env python3
"""Motion helpers of the controller (used by sim_place_gate.py as `spg`).

  movej     a free-space move planned by cuRobo to a joint configuration (MoveJ), with a staged retry
  movel     a straight line of the fingertip, run by the Cartesian servo (MoveL; cart_servo.py)
  hold      keep a joint command for n physics steps
  go_home   back to the home anchor (MoveJ; a hard reset if planning fails and RECOVER is on)
  read_q, apply, base_cmd, yaw_of, tilt_deg, make_cfg: joint state, commands, poses, the run's config

The servo runs as a velocity integrated into the position target, with the
error measured every physics step (1/60 s) -- integral action, so the arm's
sag is corrected continuously; |q_cmd - q_meas| is clamped (anti-windup).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from rocobrick.utils import load_json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "curobo"))

JOINT_NAMES = ["Lift", "torso_flip",
               "L_arm_j1", "L_arm_j2", "L_arm_j3", "L_arm_j4", "L_arm_j5", "L_arm_j6", "L_arm_j7",
               "L_gripper_joint", "L_gripper_joint_01",
               "R_arm_j1", "R_arm_j2", "R_arm_j3", "R_arm_j4", "R_arm_j5", "R_arm_j6", "R_arm_j7",
               "R_gripper_joint", "R_gripper_joint_01",
               "head_j1", "head_j2", "head_j3"]
ARM = {"tip_l": [f"L_arm_j{i}" for i in range(1, 8)], "tip_r": [f"R_arm_j{i}" for i in range(1, 8)]}
GRIP = {"tip_l": "L_gripper_joint", "tip_r": "R_gripper_joint"}
DT = 1.0 / 60.0
STUD = 0.008
GRIPPER_OPEN = 0.2
GUARD_EVERY = int(os.environ.get("GUARD_EVERY", "1"))   # steps between guard checks (was 6)
WINDUP = 0.05                               # rad, |q_cmd - q_meas| clamp
GRASP_DZ = float(os.environ.get("GRASP_DZ", "0.0025"))  # raise the pinch point (m): the
                                              # revolute pads swing down as they close
RECOVER = os.environ.get("RECOVER", "1") == "1"       # never start a brick away from home


def make_cfg(repo_root, out_dir, task_path, tag):
    cfg = load_json(os.path.join(repo_root, "config", "user_config.json"))
    cfg["Task_Config"]["Task_Path"] = task_path
    cfg["Task_Config"]["Task_Type"] = "1" if os.path.exists(
        os.path.join(task_path, "structure_start.json")) else "2"
    from plate_lock import apply_plate_lock
    apply_plate_lock(cfg, task_path, cfg["Task_Config"]["Task_Type"])
    dst = os.path.join(out_dir, f"_gate_user_config_{tag}.json")
    json.dump(cfg, open(dst, "w"), indent=4)
    return dst, cfg


def read_q(env):
    raw = env.robot.get_joint_positions()
    q = np.zeros(len(JOINT_NAMES))
    for i, n in enumerate(JOINT_NAMES):
        if n in env.robot.dof_names:
            q[i] = raw[env.robot.dof_names.index(n)]
    return q


def yaw_of(T):
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))


def tilt_deg(T):
    return math.degrees(math.acos(float(np.clip(T[2, 2], -1.0, 1.0))))


DIAG_STATE = {}
VIA = None          # set in main(): (ee, q_arm) -> the same posture 10 cm higher, or None
VIA_COUNT = {}


# The persistent command target (Oct 1). Building every command from the
# MEASURED joints re-commands the joints that are NOT moving (torso lift,
# torso flip, head, the parked arm) at their sagged values, so they ratchet
# down under gravity: the lift read 0.200 -> 0.178 -> 0.156 in one task run.
# When TARGET["on"], those joints keep their last COMMANDED value; only the
# moving arm and its gripper start from the measurement.
TARGET = {"on": False, "q": None}


def apply(env, q_cmd):
    if TARGET["on"]:
        TARGET["q"] = np.array(q_cmd, float).copy()
    env.robot_apply_action(q_cmd)


def base_cmd(env, ee, keep_grip=False):
    q = read_q(env)
    if TARGET["on"] and TARGET["q"] is not None:
        live = set(ARM[ee]) | ({GRIP[ee] + "_01"} if keep_grip else {GRIP[ee], GRIP[ee] + "_01"})
        live |= set(v for v in os.environ.get("HOLD_EXCLUDE", "").split(",") if v)
        for i, n in enumerate(JOINT_NAMES):
            if n not in live:
                q[i] = TARGET["q"][i]
    return q


async def hold(env, q_cmd, n):
    for _ in range(n):
        apply(env, q_cmd)
        await env.step()


async def movej(env, cli, ee, q_goal_arm, world, tag):
    """cuRobo plan_cspace from the measured q to the arm configuration q_goal_arm."""
    q = read_q(env)
    moving = set(ARM[ee])
    lock = {n: float(q[i]) for i, n in enumerate(JOINT_NAMES) if n not in moving}
    q_goal = q.copy()
    for k, n in enumerate(ARM[ee]):
        q_goal[JOINT_NAMES.index(n)] = q_goal_arm[k]
    path = cli.plan_transit(JOINT_NAMES, ee, q, lock, q_goal=q_goal, straight=False,
                            world=world, tag=tag)
    if not path and (DIAG_STATE.get("done") is None or os.environ.get("DIAG_ALL") == "1"):
        # first refusal of the run: is it the WORLD? retry with the plate only,
        # then name the obstacle by adding the bricks back one at a time
        DIAG_STATE["done"] = True
        plate_only = [o for o in world if o["name"] == "base_plate"]
        ok0 = bool(cli.plan_transit(JOINT_NAMES, ee, q, lock, q_goal=q_goal, straight=False,
                                    world=plate_only, tag=tag + "_diag_plate"))
        culprit = None
        if ok0:
            for o in world:
                if o["name"] == "base_plate":
                    continue
                if not cli.plan_transit(JOINT_NAMES, ee, q, lock, q_goal=q_goal, straight=False,
                                        world=plate_only + [o], tag=tag + "_diag_" + o["name"]):
                    culprit = o
                    break
        DIAG_STATE["result"] = {"tag": tag, "plans_with_plate_only": ok0,
                                "culprit": culprit}
        print(f"[gate] DIAG first refusal {tag}: plate-only plans={ok0}; culprit={culprit}", flush=True)
    if not path and VIA is not None:
        # retry through a RAISED via-configuration: the anchor's own IK solution
        # 10 cm higher (same branch, warm-started), so the planner solves two
        # shorter, different problems instead of repeating a pinned-seed failure
        via = VIA(ee, q_goal_arm)
        if via is not None:
            q_via = q.copy()
            for k, n in enumerate(ARM[ee]):
                q_via[JOINT_NAMES.index(n)] = via[k]
            p1 = cli.plan_transit(JOINT_NAMES, ee, q, lock, q_goal=q_via, straight=False,
                                  world=world, tag=tag + "_via1")
            if p1:
                lock2 = dict(lock)
                p2 = cli.plan_transit(JOINT_NAMES, ee, q_via, lock2, q_goal=q_goal, straight=False,
                                      world=world, tag=tag + "_via2")
                if p2:
                    path = list(p1) + list(p2)
                    VIA_COUNT["used"] = VIA_COUNT.get("used", 0) + 1
    if not path and os.environ.get("STAGED_MOVEJ", "1") == "1":
        # a STAGED joint move: first the wrist (j5-j7) to its goal values, then
        # the rest; or the shoulder/elbow (j1-j4) first. Oct 1 replay of a
        # refused home move (wrist turn 169 deg): refused with NO obstacles,
        # the straight joint line is blocked between 0.5 and 0.75 of the way,
        # and both staged orders plan.
        for first in (ARM[ee][4:], ARM[ee][:4]):
            v = q.copy()
            for n in first:
                v[JOINT_NAMES.index(n)] = q_goal[JOINT_NAMES.index(n)]
            p1 = cli.plan_transit(JOINT_NAMES, ee, q, lock, q_goal=v, straight=False,
                                  world=world, tag=tag + "_stg1")
            if not p1:
                continue
            p2 = cli.plan_transit(JOINT_NAMES, ee, v, lock, q_goal=q_goal, straight=False,
                                  world=world, tag=tag + "_stg2")
            if p2:
                path = list(p1) + list(p2)
                VIA_COUNT["staged"] = VIA_COUNT.get("staged", 0) + 1
                break
    if not path:
        return False, "movej refused"
    idx = [JOINT_NAMES.index(n) for n in ARM[ee]]
    q_cmd = base_cmd(env, ee)
    for row in path:
        row = np.asarray(row, float)
        q_cmd[idx] = row if len(row) == 7 else row[idx]
        apply(env, q_cmd)
        await env.step()
    await hold(env, q_cmd, 30)
    d = read_q(env)[idx] - np.asarray(q_goal_arm)
    err = float(np.abs(d).max())
    j = int(np.abs(d).argmax())
    return err < 0.05, f"movej end error {err:.3f} rad at {ARM[ee][j]} (meas-goal {d[j]:+.3f})"


async def hard_reset_home(env, home):
    """Test-harness reset: put the robot's joints at home directly, then hold
    home as the target. Not a physical move -- it exists so that one failed
    brick cannot spoil the next (the Oct 1 pile-up). Counted in the summary."""
    pos = np.zeros(len(env.robot.dof_names))
    for i, n in enumerate(env.robot.dof_names):
        if n in JOINT_NAMES:
            pos[i] = home[JOINT_NAMES.index(n)]
    env.robot.set_joint_positions(pos)
    env.robot.set_joint_velocities(np.zeros_like(pos))
    if TARGET["on"]:
        TARGET["q"] = home.copy()
    await hold(env, home.copy(), 30)


async def go_home(env, cli, cs, arm, ee, home, world, tag, rec):
    """Return home with guarded recovery: MoveJ; if refused, MoveL straight up
    to a ceiling and MoveJ again; if still refused, hard-reset (counted)."""
    idx = [JOINT_NAMES.index(n) for n in ARM[ee]]
    ok, why = await movej(env, cli, ee, home[idx], world, tag)
    if ok or not RECOVER:
        return ok
    T, _ = arm.fk_jac(read_q(env))
    ceil = np.array([T[0, 3], T[1, 3], max(T[2, 3] + 0.10, 0.85)])
    await movel(env, arm, cs, ceil, T[:3, :3].copy())
    ok, why = await movej(env, cli, ee, home[idx], world, tag + "_ceil")
    if ok:
        rec["home_recovered"] = "ceiling"
        return True
    await hard_reset_home(env, home)
    rec["home_recovered"] = "hard_reset"
    return True


async def movel(env, arm, cs, p1, R, v=0.05, max_steps=2400, keep_grip=False, guard=None):
    """The Cartesian servo in the simulator, closed on the measured joints."""
    q_meas = read_q(env)
    q_cmd = base_cmd(env, arm.ee, keep_grip)
    T0, _ = arm.fk_jac(q_meas)
    p0 = T0[:3, 3].copy()
    L = float(np.linalg.norm(p1 - p0))
    s = 0.0
    idx = arm.iq
    qa_cp, p_cp = q_meas[idx].copy(), p0.copy()
    stats = dict(dev_mm=0.0, rot_deg=0.0, min_margin=1.0)
    u = (p1 - p0) / L if L > 0 else np.zeros(3)
    for k in range(max_steps):
        target = p0 + s * (p1 - p0)
        qdot, e, _, _ = cs.servo_step(arm, q_meas, target, R)
        q_cmd[idx] = q_cmd[idx] + qdot * DT
        q_cmd[idx] = np.clip(q_cmd[idx], q_meas[idx] - WINDUP, q_meas[idx] + WINDUP)
        apply(env, q_cmd)
        await env.step()
        q_meas = read_q(env)
        T, _ = arm.fk_jac(q_meas)
        qa = q_meas[idx]
        d = T[:3, 3] - p0
        stats["dev_mm"] = max(stats["dev_mm"], 1000 * float(np.linalg.norm(d - np.dot(d, u) * u)) if L > 0 else 0.0)
        rot = float(np.linalg.norm(cs.rot_log(R @ T[:3, :3].T)))
        stats["rot_deg"] = max(stats["rot_deg"], math.degrees(rot))
        rng = arm.hi - arm.lo
        stats["min_margin"] = min(stats["min_margin"], float((np.minimum(qa - arm.lo, arm.hi - qa) / rng).min()))
        travelled = float(np.linalg.norm(T[:3, 3] - p_cp))
        why = cs.check_rules(arm, qa, qa_cp, travelled)
        if why:
            return False, why, stats
        # an optional guard, checked every 6 steps: a non-empty string stops
        # the line (e.g. the structure moved during a descent)
        if guard is not None and k % GUARD_EVERY == GUARD_EVERY - 1:
            gw = guard()
            if gw:
                return False, gw, stats
        if travelled >= cs.STEP_M:
            qa_cp, p_cp = qa.copy(), T[:3, 3].copy()
        pos_err = float(np.linalg.norm(target - T[:3, 3]))
        if pos_err < cs.TRACK_ADVANCE and L > 0:
            s = min(1.0, s + v * DT / L)
        if s >= 1.0 and pos_err <= cs.END_POS and rot <= cs.END_ROT:
            return True, "", stats
    return False, "timeout", stats
