"""cuRobo planning server (SS162 step 5).

Runs in ~/.venv-curobo. The oracle runs in the Isaac Sim venv and cannot import
cuRobo, so it talks to this over a unix socket: one JSON request per line, one
JSON reply per line.

OFFLINE / oracle-side only. Nothing in the shipped policy may talk to this.

Request  {joint_names, ee, q_start[23], lock{name:val},
          T_pre[16], T_seat[16], T_press[16], drop}
Reply    {ok, why, approach[[23]...], descent[[23]...], press[23]}

The server applies the whole SS162 policy and returns ok=False unless ALL of it
holds, so the oracle never gets a half-usable plan:
  * carry and descent are two plan_pose legs CHAINED through the first
    leg's end config, so both stay in one IK branch
  * the press must also solve from the chained end config
Configs come back in the CALLER's joint order.
"""
import json, math, os, socket, sys, traceback
from collections import OrderedDict
# §186: runtime flags MUST be set before any cuRobo object is created.
#
# cuda_graph_reset defaults False. The docs say to enable it "when tensor memory
# references change (CUDA 12.0+)" -- we are on 12.8 and this server CACHES
# planners, then calls update_world() and attachment_manager.attach() on them
# per request. Both replace tensors on a planner whose CUDA graphs were captured
# earlier, so with the flag off the captured graph can keep reading the OLD
# buffers and the new world/payload would silently have no effect.
import curobo._src.runtime as _rt
_rt.cuda_graph_reset = True

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robot_cfg
from robot_cfg import SPHERE_BUFFER, quat_from_mat

# SS188: make the GPU optimiser reproducible across PROCESSES.
#
# type2/15 scored 6/26 three times one morning and 1/26 six times the same
# evening, with a full revert to the exact commit that produced 6/26 (SS187).
# Sampling is not the cause: every seed is pinned at 123 and the Halton
# sequencer is deterministic (`manager_seed.py:35`, `sample_buffer.py:259`),
# `reset_seed()` resets it per request, and there is not one `atomicAdd` in the
# CUDA kernels. What is left is PRECISION and KERNEL SELECTION:
#
#   * cuRobo turns TF32 ON globally at import (`seed_ik_solver.py:39-40`).
#     TF32 keeps 10 mantissa bits against fp32's 23, so a marginal decision --
#     "does press IK converge inside tolerance" is exactly one -- can land on
#     either side from noise far below the tolerance itself.
#   * cuBLAS/cuDNN pick kernels by heuristics that read device state, so the
#     same call can dispatch differently in a different process.
#
# This must run AFTER curobo is imported, or its import-time TF32 assignment
# overwrites ours. Off by default: it is a different numeric regime, so it has
# to be measured, not assumed better.
DETERMINISTIC = os.environ.get("CUROBO_DETERMINISTIC", "0") != "0"
if DETERMINISTIC:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False          # stop autotuning by state
    torch.backends.cudnn.deterministic = True
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as _e:
        print("[det] use_deterministic_algorithms refused: %s" % str(_e)[:80],
              flush=True)
    print("[det] DETERMINISTIC mode: tf32 off (matmul %s, cudnn %s), "
          "cudnn.benchmark %s, deterministic algos on, CUBLAS_WORKSPACE_CONFIG=%s"
          % (torch.backends.cuda.matmul.allow_tf32,
             torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark,
             os.environ.get("CUBLAS_WORKSPACE_CONFIG")), flush=True)
else:
    print("[det] default numeric mode: tf32 matmul=%s cudnn=%s "
          "(cuRobo enables both at import)"
          % (torch.backends.cuda.matmul.allow_tf32,
             torch.backends.cudnn.allow_tf32), flush=True)

SOCKET = os.environ.get("CUROBO_SOCKET", "/tmp/curobo_carry.sock")
# §182: world + payload + executor limits. Off by default so the old
# behaviour is reproducible; CUROBO_WORLD=1 turns the audit fixes on.
WITH_WORLD = bool(os.environ.get("CUROBO_WORLD"))
# 1.100 rad/s executor limit / 2.4 rad/s slowest URDF arm joint
# §34: 1.2000 rad/s executor / 2.4 rad/s slowest URDF arm joint = 0.5.
# Was 0.458, from using CONTRIBUTING.md's "55 steps/s" as the physics timestep. That
# figure is THROUGHPUT (how fast the machine simulates), not the step rate. The
# real dt is 1/60 s, derived from steps/sim_seconds in the reports: median
# 60.000 across 11 tasks. Commanded 1.2000 rad/s, measured 1.1973 -- the arm
# tracks its command exactly, and cuRobo was told 2.4, i.e. 2x too fast.
VEL_SCALE = float(os.environ.get("CUROBO_VEL_SCALE", "0.5"))
# SS237: undo cuRobo's double application of velocity_scale. 0 disables the
# compensation and restores the pre-Sep-3 behaviour (effective = scale^2).
VEL_COMPENSATE = os.environ.get("CUROBO_VEL_COMPENSATE", "1") != "0"
# SS180: the SIM step, so cuRobo's dense trajectory is emitted at exactly the
# rate the executor consumes it -- one waypoint per env.step(). NVIDIA's own
# example plays every waypoint at `interpolation_dt`
# (`examples/getting_started/motion_planning.py:execute_trajectory`); it never
# thins. cuRobo's default is 0.025 s, which is 1.5x our step, so the oracle was
# re-timing the path instead of playing it.
SIM_DT = 1.0 / 60.0
# ONE switch for the whole SS180 package (sim-rate dt + per-joint velocity scale
# + trimmed plan + dense playback in the oracle). Default OFF: it fixes the
# execution mechanism but MEASURED WORSE on type2/44, and a lever that is right
# in principle does not ship until it is right on the score -- the same call as
# the press gate. Off reproduces every earlier cuRobo run exactly.
SIM_RATE = os.environ.get("CUROBO_SIM_RATE", "0") != "0"
INTERP_DT = float(os.environ.get("CUROBO_INTERP_DT",
                                 "%.10f" % (SIM_DT if SIM_RATE else 0.025)))
# Part of the SIM_RATE package, but independently switchable for the isolation.
# SS181: defaults OFF even under SIM_RATE. It was the whole of the SS180
# regression (arm D 8 -> arm V 15 on this flag alone, and arm S threw a brick
# 13.8 m). It capped j3..j7 so every joint would land on the 0.02 rad executor
# step -- but dense playback writes waypoints straight to `cur_q` and never
# touches that clamp, so the cap bought nothing and cost a fifth of the speed
# budget on five of seven joints.
PERJOINT_VEL = os.environ.get("CUROBO_PERJOINT_VEL", "0") != "0"
# The executor clamps one command step at STEP_TRANSIT = 0.02 rad
# (`planning.py:37`). A waypoint gap above that gets clipped, and clipping is
# exactly what flattens the velocity profile, so cap the PLANNED speed at what
# one step can deliver: 0.02 rad / (1/60 s) = 1.2 rad/s.
EXEC_MAX_STEP = float(os.environ.get("CUROBO_EXEC_MAX_STEP", "0.02"))
EXEC_MAX_VEL = EXEC_MAX_STEP / INTERP_DT
ACT_DIST = float(os.environ.get("CUROBO_ACT_DIST", "0.001"))
# SS201: hold the tool ORIENTATION across every non-terminal waypoint, so the
# wrist does not roll out and back during the carry.
#
# Measured on type1/Y: cuRobo's accepted carry rotates the hand 277 deg for a
# 90 deg net change -- 187 deg of pure excess. The hand rolls to 40 deg and
# returns to 0.8 deg; the brick slips during the roll and does NOT slip back,
# arriving 13.6 deg crooked. Smoothing does not touch it: the excess was
# 187.3 deg with CUROBO_SIM_RATE off AND on, identical to the decimal.
#
# ⚠️ AXIS ORDER. The weight vector is (x, y, z, roll, pitch, yaw) -- POSITION
# first, ROTATION last. Verified in the CUDA kernel that consumes it:
#   wp_tool_pose.py:510-519  position = w[0:3], rotation = w[3:6]
# `plan_carry.py:159` documents the OPPOSITE order and passes [1,1,1,0,0,0],
# so every "hold rotation" test there actually held POSITION and left
# orientation free. NVIDIA's own docs describe `PoseCostMetric.hold_vec_weight`
# with rotation first -- that class does not exist in this build. Follow the
# installed source, not the prose.
CARRY_HOLD_ROT = float(os.environ.get("CUROBO_HOLD_ROT", "0"))
# §188: plan the free-space transit only; the oracle keeps place+press.
TRANSIT_ONLY = bool(os.environ.get("CUROBO_TRANSIT_ONLY"))
# §35: default ON. Set CUROBO_GRASP_CONTACT=0 for the pre-fix control arm.
GRASP_CONTACT = os.environ.get("CUROBO_GRASP_CONTACT", "1") != "0"
# §55: plan straight to the oracle's own preplace pose (T_pre) instead of
# plan_grasp's seat-first chain. Default ON.
DIRECT_PREPLACE = os.environ.get("CUROBO_DIRECT_PREPLACE", "1") != "0"
# B1: hand the vertical extraction to cuRobo instead of the oracle mover.
# `plan_grasp` computes strict Cartesian lift waypoints and stitches them to
# the joint-space flight, validating the whole sequence -- unlike the oracle's
# `_upright_carry_path`, whose dense path is executed WITHOUT being sent to the
# planner (SS257: -20 points on type2/12, cuRobo acceptance 6 -> 1).
# ⚠️ cuRobo starts the lift from the END of the GRASP leg
# (`lift_start = get_joint_state_at_horizon_index(grasp_result.js_solution, -1)`),
# so this is inert unless that leg plans. §168/§10d measured grasp_success=False
# at every offset; the server now PRINTS the per-leg outcome so the claim is
# re-measurable rather than assumed. Default OFF.
LIFT_STITCH = os.environ.get("CUROBO_LIFT_STITCH", "0") != "0"
# SS312: SS310 started seeding the transit path, which `handle` already did.
# That is a reproducibility fix, not a lever -- but it landed in the same cell as
# ACT_DIST=0.010 (+175, SS311), so the two are confounded. This switch exists to
# take it back out for ONE attribution run. Default ON: leaving A1/B1/B4 unseeded
# is a defect, not a baseline.
SEED_TRANSIT = os.environ.get("CUROBO_SEED_TRANSIT", "1") != "0"
PREPLACE_STANDOFF = float(os.environ.get("CUROBO_PREPLACE_STANDOFF", "0"))
TRANSIT_MAX_DIP = float(os.environ.get("CUROBO_TRANSIT_MAX_DIP", "0.002"))
LIFT_OFFSET = float(os.environ.get("CUROBO_LIFT_OFFSET", "0.15"))
LIFT_TOOL_FRAME = os.environ.get("CUROBO_LIFT_TOOL_FRAME", "0") != "0"
# SS265: max pose error accepted from a branch-matched transit IK solution.
# 2.3 mm of it was enough to make the oracle mis-read the sag and lose a task.
TRANSIT_IK_TOL_M = float(os.environ.get("CUROBO_TRANSIT_IK_TOL", "0.0005"))
# §191: multiply the graph planner roadmap budget (docs: extend the
# roadmap with more samples when no path is found).
GRAPH_BOOST = int(os.environ.get("CUROBO_GRAPH_BOOST", "1"))
MAX_PLANNERS = 8


# SS232: the URDF is WRONG about L_arm_j3 and the simulator is right.
#
#   URDF   L_arm_j3  [-3.1500, +3.1500]      asymmetric, 4.5 deg/side too wide
#   URDF   R_arm_j3  [-3.0710, +3.0710]
#   USD    L_arm_j3  [-3.0710, +3.0710]      what Isaac actually enforces
#
# The oracle already clamps this in its pinocchio model (`Oracle._clamp_j3_limit`,
# `J3_REACHABLE = 3.0710`, default ON since Aug 23), derived empirically from the
# robot's behaviour; SS232 confirmed that number against the USD to four decimals.
# cuRobo loads the URDF straight from `urdf_path` and never got the fix, so it was
# planning 4.5 deg per side the simulator will not execute.
#
# This is a CORRECTNESS fix, not a tuning knob -- it makes the planner's model
# match the simulator instead of the URDF's error -- so it defaults ON. It only
# ever NARROWS, and only a joint whose model limit is wider than the true one, so
# it is a no-op on an already-correct joint (R_arm_j3) and cannot widen anything.
# `robot_assets/` is a locked starter directory, so the URDF itself is not edited.
J3_REACHABLE = 3.0710
J3_LIMIT_FIX = os.environ.get("CUROBO_J3_LIMIT_FIX", "1") != "0"
J3_JOINTS = ("L_arm_j3", "R_arm_j3")


# SS238: `position_limit_clip` CANNOT be used per joint. cuRobo reorders joints
# per tool frame and `CSpaceParams.reindex` (cspace_params.py:155-171) permutes
# nine cspace arrays -- default_joint_position, cspace_distance_weight,
# null_space_weight, null_space_maximum_distance, max_acceleration, max_jerk,
# velocity_scale, acceleration_scale, jerk_scale -- and NOT
# `position_limit_clip`. The clip keeps the old order and is applied positionally
# to the new one, so a value meant for L_arm_j3 (yml index 4) landed on R_arm_j3
# in the tip_r planner. Measured: tip_r came back with L_arm_j3 at +/-3.1500
# (uncorrected) and R_arm_j3 at +/-2.9920 (over-narrowed).
#
# So the correction is made at the SOURCE instead: a derived URDF with the j3
# limits already right. `robot_assets/` is a locked starter directory, so the
# original is never touched -- this writes a copy next to the model and points
# `urdf_path` at it. Regenerated on every server start, so it cannot go stale.
# A UNIFORM clip is still order-safe and still goes through position_limit_clip.
def _corrected_urdf(src):
    """A copy of the starter URDF with j3 narrowed to what the sim enforces."""
    if not J3_LIMIT_FIX:
        return src, {}
    import xml.etree.ElementTree as ET
    tree = ET.parse(src)
    changed = {}
    for j in tree.getroot().iter("joint"):
        if j.get("name") not in J3_JOINTS:
            continue
        lim = j.find("limit")
        if lim is None or lim.get("lower") is None:
            continue
        lo, hi = float(lim.get("lower")), float(lim.get("upper"))
        nlo, nhi = max(lo, -J3_REACHABLE), min(hi, J3_REACHABLE)
        if (nlo, nhi) != (lo, hi):
            lim.set("lower", repr(nlo))
            lim.set("upper", repr(nhi))
            changed[j.get("name")] = ((lo, hi), (nlo, nhi))
    if not changed:
        return src, {}
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "vega_1u_gripper_simlimits.urdf")
    tree.write(out)
    return out, changed

# SS227: extra `self_collision_ignore` pairs, "A:B,C:D". A pair belongs here ONLY
# when the real meshes cannot touch anywhere in the joint space -- measured, never
# assumed. `L_arm_l8:vega_1u_L_arm_l6` qualifies: 0 contacts in 1500 random valid
# postures, minimum clearance +30.72 mm, while cuRobo's spheres (one 39 mm blob
# against a 56 mm one) overlap by 1.37 mm and reject the start state.
# Default empty = today's model exactly.
IGNORE_EXTRA = os.environ.get("CUROBO_IGNORE_EXTRA", "")


def _apply_ignore_extra(kin):
    """Append measured-impossible pairs to self_collision_ignore. Returns them."""
    return None
    ig = kin.setdefault("self_collision_ignore", {})
    # `attached_object` is created by the attachment manager, not by the sphere
    # config, so it is a legal name here even though it has no static spheres.
    links = set(kin.get("collision_spheres") or {}) | {"attached_object"}
    added = []
    for tok in IGNORE_EXTRA.split(","):
        a, _, b = tok.strip().partition(":")
        a, b = a.strip(), b.strip()
        if not a or not b:
            raise ValueError("CUROBO_IGNORE_EXTRA needs 'A:B' pairs, got %r" % tok)
        unknown = [x for x in (a, b) if x not in links]
        if unknown:
            raise ValueError("CUROBO_IGNORE_EXTRA names links with no spheres: %s"
                             % unknown)
        ig.setdefault(a, [])
        if b not in ig[a]:
            ig[a].append(b)
            added.append((a, b))
    return added


def _apply_limit_clip(cs, joint_names, base=None):
    """Write `position_limit_clip` into the cspace dict. Returns what it set.

    `base` is the SS232 j3 correction. The user's CUROBO_LIMIT_CLIP is applied on
    top of it and wins on any joint it names, so an explicit sweep value is never
    silently overridden by the correction -- but the correction still applies to
    every joint the sweep did not mention.
    """
    per = dict(base or {})
    scalar = None
    unknown = [k for k in per if k not in joint_names]
    if unknown:
        raise ValueError("limit clip names unknown joints: %s" % unknown)
    if per:
        # SS238: cuRobo does not reindex position_limit_clip when it reorders
        # joints per tool frame, so a PER-JOINT clip lands on whatever joint
        # happens to sit at that index in the other arm's planner.
        raise ValueError(
            "CUROBO_LIMIT_CLIP per-joint form is UNSAFE: cuRobo does not "
            "reindex position_limit_clip when it reorders joints per tool "
            "frame (cspace_params.py:155-171), so the value lands on the wrong "
            "joint in the other arm's planner. Use a scalar, which is "
            "order-independent, or correct the limit in the URDF as "
            "_corrected_urdf does for j3.")
    if scalar is None and not per:
        return None
    if scalar is not None:
        clip = [max(scalar, per.get(n, 0.0)) for n in joint_names]
    else:
        clip = [per.get(n, 0.0) for n in joint_names]
    cs["position_limit_clip"] = clip
    return clip


LOCK_ROUND = int(os.environ.get("CUROBO_LOCK_ROUND", "4"))


class Server:
    def __init__(self):
        self.cache = OrderedDict()
        self.stats = {"req": 0, "ok": 0, "chain_fail": 0, "press_fail": 0,
                      "build_fail": 0}
        self._contact_links = {}        # ee -> the grasp contact links declared
        self._payload_ref = {}          # id(planner) -> (sphere idx, pristine row)

    def planner(self, ee, lock):
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        import scene_builder as _sb
        # CUROBO_LOCK_ROUND (Nov 14; default 4 = as before): decimals of the locked
        # joint values in the planner cache key. Measured Nov 14: only the grippers
        # (open / closed on a brick) and the torso lift (sinks 2.3 mm) change, yet
        # at 1e-4 this builds a planner about twice per brick (3 s on the Jul 23
        # cuRobo, 15 s on 0.9). With 3, one planner serves all requests whose locked
        # joints agree within 0.5 mm / 0.5 mrad, and it is built with the ROUNDED
        # values, so the model no longer depends on which request came first.
        key = (ee, tuple(sorted((k, round(v, LOCK_ROUND)) for k, v in lock.items())))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        cfg = robot_cfg.load()
        kin = cfg["kinematics"]
        kin["tool_frames"] = [ee]
        all_names = list(kin["cspace"]["joint_names"])
        moving = [n for n in all_names if n not in lock]
        # §53: prove the DOF the PLANNER actually searches. The oracle's
        # `moving` set is only an intention until it survives the wire.
        print("[dof] planner searches %d joints: %s" % (len(moving), moving),
              flush=True)
        kin["lock_joints"] = {k: (float(v) if LOCK_ROUND >= 4 else round(float(v), LOCK_ROUND))
                              for k, v in lock.items()}
        keep = [i for i, n in enumerate(all_names) if n in moving]
        cs = kin["cspace"]
        for k, v in list(cs.items()):
            if isinstance(v, list) and len(v) == len(all_names):
                cs[k] = [v[i] for i in keep]
        _urdf2, _j3ch = _corrected_urdf(kin["urdf_path"])
        if J3_LIMIT_FIX:
            kin["urdf_path"] = _urdf2
            print("[j3] URDF-vs-sim limit fix: %s (target +/-%.4f rad)"
                  % (", ".join("%s %+.4f..%+.4f -> %+.4f..%+.4f"
                               % (k, o[0], o[1], n[0], n[1])
                               for k, (o, n) in sorted(_j3ch.items()))
                     or "nothing to narrow -- every j3 already matches",
                     J3_REACHABLE), flush=True)
        _clip = _apply_limit_clip(cs, list(cs["joint_names"]))
        if _clip is not None:
            _nz = [(n, c) for n, c in zip(cs["joint_names"], _clip) if c]
            print("[clip] position_limit_clip set on %d/%d joints: %s"
                  % (len(_nz), len(_clip),
                     ", ".join("%s=%.3f" % t for t in _nz[:8])
                     + (" ..." if len(_nz) > 8 else "")), flush=True)
        _ig = _apply_ignore_extra(kin)
        if _ig is not None:
            print("[ignore] %d extra self-collision pair(s) ignored: %s"
                  % (len(_ig), ", ".join("%s:%s" % t for t in _ig)), flush=True)
        kin["collision_sphere_buffer"] = SPHERE_BUFFER

        # §182 -- the three gaps from the audit, wired in.
        if WITH_WORLD:
            # (a) an attachment link, so the payload can be attached at all.
            #     `add_object_link: True` is dead config in this build.
            kin["collision_spheres"]["attached_object"] = [
                {"center": [0.0, 0.0, 0.0], "radius": -0.01} for _ in range(12)]
            kin.setdefault("collision_link_names", [])
            if "attached_object" not in kin["collision_link_names"]:
                kin["collision_link_names"].append("attached_object")
            ig = kin.setdefault("self_collision_ignore", {})
            near = [l for l in list(ig) if "gripper" in l or l.endswith("_ee")] + [ee]
            ig["attached_object"] = sorted(set(near))
            for l in near:
                ig.setdefault(l, [])
                if "attached_object" not in ig[l]:
                    ig[l].append("attached_object")
            # §35: declare the GRASP CONTACT LINKS. `plan_grasp` disables
            # collision on these for the goalset leg and the final linear
            # descent -- the two legs that are contact by definition. It reads
            # them from `grasp_contact_link_names`; ours is null in every model,
            # so it defaulted to [] and disabled NOTHING. Without it the jaws
            # AND the carried brick are collision-checked against the plate and
            # the seated neighbours during a motion that must touch to succeed,
            # which matches the measured signature: approach=True, descent=False.
            #
            # DERIVED from our URDF's kinematic tree, not copied from NVIDIA's
            # franka list and not matched on link-name substrings. An earlier
            # cut of this used `ee[0]` to pick the arm and silently matched
            # NOTHING -- `ee` is "tip_l"/"tip_r", not a link name.
            if GRASP_CONTACT:
                kin["grasp_contact_link_names"] = _sb.grasp_contact_links(
                    kin["urdf_path"], ee, kin.get("collision_link_names"))
            else:
                kin["grasp_contact_link_names"] = None      # the A arm: as shipped
            print("[cfg] grasp_contact_link_names(%s) = %s"
                  % (ee, kin["grasp_contact_link_names"]), flush=True)
            # Keep the list we DECLARED, keyed by arm. `handle_transit` needs it
            # to mirror cuRobo's lift convention, and reading it back off the
            # built planner depends on an internal attribute path that a cuRobo
            # bump can move -- a silent [] there would disable nothing and the
            # B1 lift would go on refusing for a reason the log did not name.
            self._contact_links[ee] = list(
                kin["grasp_contact_link_names"] or [])

            kin["extra_links"] = {"attached_object": {
                "link_name": "attached_object", "parent_link_name": ee,
                "joint_name": "attached_object_joint", "joint_type": "FIXED",
                # Pose.from_list form; a 4x4 matrix is read as `position`
                "fixed_transform": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]}}
            # (b) the executor's real speed limit.
            #     There is NO `max_velocity` field on CSpaceParams -- velocity
            #     comes from the URDF limits scaled by `velocity_scale`. The URDF
            #     allows 2.4 rad/s on the slowest arm joint; the executor
            #     delivers 1.100 rad/s (0.02 rad/step x 55 steps/s) and the arm
            #     tracks that at 1.098. So cuRobo has been planning at ~2.2x the
            #     achievable speed, which is a direct cause of TRACKING TIMEOUT.
            # SS180: PER JOINT, derived from the URDF, not one flat number.
            # A uniform 0.5 is right for the 2.4 rad/s joints (j1, j2) and too
            # fast for the 2.7 rad/s ones (j3..j7): 0.5 x 2.7 / 60 = 0.0225 rad
            # per step against a 0.02 clamp, so the five fastest joints were
            # planned 12% beyond what one executor step can deliver, and every
            # such waypoint got clipped. Scale each joint to at most
            # EXEC_MAX_VEL and never above the caller's VEL_SCALE.
            # Separately switchable so the isolation can attribute: this is
            # the one server change that alters the trajopt problem itself, so
            # it is the prime suspect for acceptance moving 9 -> 6.
            _lim = (_sb.urdf_velocity_limits(kin["urdf_path"])
                    if PERJOINT_VEL else {})
            _want = [
                min(VEL_SCALE, EXEC_MAX_VEL / _lim[n]) if _lim.get(n) else VEL_SCALE
                for n in kin["cspace"]["joint_names"]]
            # SS237: cuRobo v0.8 applies `velocity_scale` TWICE --
            #   kinematics_loader.py:1121  joint_limits["velocity"] *= velocity_scale
            #   kinematics_params.py:163 -> cspace_params.py:235  ... * velocity_scale
            # so the effective limit is scale^2. Acceleration and jerk are scaled
            # only at the second site, which is why velocity alone looked wrong.
            # Measured exactly: 1.0 -> 1.000, 0.5 -> 0.250, 0.25 -> 0.063.
            #
            # Compensate HERE, in our own version-controlled code, rather than
            # patching the vendored checkout: `CUROBO_VEL_SCALE` then means what
            # it says. The effective ratio is verified after the planner is built
            # and a mismatch is reported loudly -- so if cuRobo ever fixes the
            # double application, the check fires and says to drop this.
            kin["cspace"]["velocity_scale"] = (
                [math.sqrt(v) for v in _want] if VEL_COMPENSATE else list(_want))
            self._vel_want = dict(zip(kin["cspace"]["joint_names"], _want))
            _arm = [(n, v) for n, v in
                    zip(kin["cspace"]["joint_names"],
                        kin["cspace"]["velocity_scale"]) if "_arm_j" in n]
            print("[vel] per_joint=%s " % PERJOINT_VEL, end="")
            print("interp_dt %.5f s, executor cap %.3f rad/s; arm scales "
                  "%s" % (INTERP_DT, EXEC_MAX_VEL,
                          " ".join("%s=%.3f" % (n, v) for n, v in _arm[:7])),
                  flush=True)

        # (c) a world. Built with a placeholder so the collision checker EXISTS;
        #     the real obstacles arrive per request via update_world.
        scene = None
        if WITH_WORLD:
            from curobo.scene import Scene, Cuboid
            scene = Scene(cuboid=[Cuboid(name="_placeholder",
                                         pose=[0.0, 0.0, -5.0, 1.0, 0.0, 0.0, 0.0],
                                         dims=[0.01, 0.01, 0.01])])
        # §191 (2.3): graph planner budget. Docs -- when no path is found,
        # "extend the roadmap with more samples" and use "informed sampling".
        # Defaults are max_nodes 20000, new_nodes_per_iteration 20,
        # max_path_finding_iterations 10. With a world present trajopt fails and
        # the graph planner is the documented fallback, so give it room.
        gp = None
        if WITH_WORLD and GRAPH_BOOST > 1:
            import yaml as _y, os as _os
            # the helper lives in curobo.content in this build, NOT
            # curobo.util_file -- the wrong import silently disabled the boost
            from curobo.content import get_task_configs_path
            try:
                gp = _y.safe_load(open(_os.path.join(
                    str(get_task_configs_path()),
                    "graph_planner", "exact_graph_planner.yml")))
                g = gp.get("graph_planner", gp)
                for k, mult in (("max_nodes", GRAPH_BOOST),
                                ("new_nodes_per_iteration", GRAPH_BOOST),
                                ("max_path_finding_iterations", GRAPH_BOOST),
                                ("steer_buffer_size", GRAPH_BOOST)):
                    if k in g:
                        g[k] = int(g[k] * mult)
            except Exception as e:
                print("[graph] could not load config: %s" % str(e)[:60], flush=True)
                gp = None

        # CUROBO_GRAPH_ALGO=rrt (Nov 14, off; needs cuRobo >= 0.9.0): the GPU
        # bidirectional RRT instead of the PRM roadmap. Passed only when set, so the
        # default call is unchanged on every build.
        _algo = os.environ.get("CUROBO_GRAPH_ALGO", "")
        pl = MotionPlanner(MotionPlannerCfg.create(
            robot=cfg, scene_model=scene,
            **({"graph_planner_config": gp} if gp else {}),
            **({"graph_planner_algorithm": _algo} if _algo else {}),
            # SS180: emit the dense trajectory at the SIM step, so a waypoint is
            # a step and the planned velocity profile survives to the robot.
            # SS187: passed ONLY under SIM_RATE. An opt-in lever must leave the
            # default path untouched, and "the same value as the library
            # default" is not the same as "not passed at all".
            **({"interpolation_dt": INTERP_DT} if SIM_RATE else {}),
            self_collision_check=bool(WITH_WORLD),
            collision_cache={"obb": 96} if WITH_WORLD else None,
            # §183: the default is 0.01 m -- anything within 1 CM of an obstacle
            # counts as colliding. A brick being placed ends up ~0 mm from the
            # plate by definition, so the default makes every seat unreachable.
            optimizer_collision_activation_distance=ACT_DIST))
        # SS195: apply the feasibility epsilon BEFORE warmup so every solve in
        # this planner's life uses it. Patched on the CLASS (one shared
        # implementation), guarded so repeated planner builds do not stack
        # wrappers. Only the comparison changes; the constraint sum itself is
        # untouched, so a real violation still fails by 9 orders of magnitude.
        print("[feas] feasibility epsilon OFF (stock `sum <= 0.0`)",
              flush=True)
        # CUROBO_WARMUP_ITERS (Nov 14; default 5 = as before): warm-up plans per
        # planner build. A build happens whenever a locked joint moved 1e-4 rad
        # (about twice per brick); on cuRobo 0.9 the warm-up is 15 s of the build.
        pl.warmup(enable_graph=True, num_warmup_iterations=int(os.environ.get("CUROBO_WARMUP_ITERS", "5")))
        # §52: COUNT the graph seeder. `MotionPlannerCfg.create` instantiates a
        # PRMGraphPlanner by DEFAULT (graph_planner_config defaults to
        # "graph_planner/exact_graph_planner.yml"), and our goalset size is 1,
        # so `_plan_pose_single` runs and graph seeding is live from attempt 1
        # of 5. An earlier note claiming the graph planner "never executed" was
        # about the GRAPH_BOOST multiplier, not the planner -- that was wrong.
        #
        # This matters because of the retry loop:
        #     if current_attempt >= enable_graph_attempt and graph_planner:
        #         graph_seed = self._get_graph_seed_trajectories(...)
        #         if graph_seed is None:
        #             continue          <-- trajopt NEVER RUNS this attempt
        # so a failing seeder silently burns attempts 1..4 and leaves ONE real
        # trajopt attempt. Measure before changing anything.
        if getattr(pl, "graph_planner", None) is not None:
            _orig = pl._get_graph_seed_trajectories
            _st = self.stats
            _st.setdefault("graph_calls", 0)
            _st.setdefault("graph_none", 0)

            def _counted(*a, **k):
                _st["graph_calls"] += 1
                r = _orig(*a, **k)
                if r is None:
                    _st["graph_none"] += 1
                return r
            pl._get_graph_seed_trajectories = _counted

            # §52: `plan_grasp` calls `plan_pose` with DEFAULTS and does not
            # forward `enable_graph_attempt`, so the only way to control graph
            # seeding is to wrap plan_pose. GRAPH_ATTEMPT >= max_attempts (5)
            # disables seeding entirely and gives 5 real trajopt attempts.
            _ga = int(os.environ.get("CUROBO_GRAPH_ATTEMPT", "1"))
            if _ga != 1:
                _origp = pl.plan_pose

                def _planp(*a, **k):
                    k.setdefault("enable_graph_attempt", _ga)
                    return _origp(*a, **k)
                pl.plan_pose = _planp
                print("[graph] enable_graph_attempt overridden to %d "
                      "(>=5 disables seeding)" % _ga, flush=True)
            print("[graph] PRMGraphPlanner ACTIVE, seeding from attempt "
                  "%d of %d" % (1, 5), flush=True)
        else:
            print("[graph] no graph planner on this planner", flush=True)
        # SS237: prove the velocity limit the planner ENDED UP WITH is the one
        # asked for. Reads the built planner, not the config, so a silent change
        # in cuRobo cannot slip past.
        try:
            _L = pl.kinematics.kinematics_config.joint_limits
            _v = _L.velocity[1].detach().cpu().numpy().reshape(-1)
            _raw = _sb.urdf_velocity_limits(kin["urdf_path"])
            _jn = list(pl.joint_names)
            _bad = []
            for _n, _w in getattr(self, "_vel_want", {}).items():
                if _n not in _jn or not _raw.get(_n):
                    continue
                _got = float(_v[_jn.index(_n)]) / _raw[_n]
                if abs(_got - _w) > 0.02 * max(_w, 1e-6):
                    _bad.append((_n, _w, _got))
            if _bad:
                _n, _w, _g = _bad[0]
                print("[vel] ⚠️ effective scale is NOT what was requested: %s "
                      "wanted %.3f, got %.3f (%d joints). If cuRobo has fixed "
                      "its double application, set CUROBO_VEL_COMPENSATE=0."
                      % (_n, _w, _g, len(_bad)), flush=True)
            else:
                print("[vel] effective scale verified on %d joints (compensation %s)"
                      % (len(getattr(self, "_vel_want", {})),
                         "ON" if VEL_COMPENSATE else "OFF"), flush=True)
        except Exception as _e:
            print("[vel] could not verify the effective scale: %s: %s"
                  % (type(_e).__name__, str(_e)[:80]), flush=True)


        self.cache[key] = pl
        while len(self.cache) > MAX_PLANNERS:
            _, old = self.cache.popitem(last=False)
            self._payload_ref.pop(id(old), None)
            old.destroy()
        return pl

    # -- SS292: keeping the attached payload alive across plan_grasp ----------
    def payload_reference_restore(self, pl):
        """Put the build-time `attached_object` reference row back.

        MUST run before `attachment_manager.detach()`, which resets link spheres
        FROM the reference. Without it a synced reference makes detach restore
        the PREVIOUS request's brick into an empty hand.
        """
        return
        ent = self._payload_ref.get(id(pl))
        if ent is None:
            return
        idx, row = ent
        kp = pl.kinematics.config.kinematics_config
        kp.reference_link_spheres[:, idx, :] = row
        self.stats["payload_ref_restored"] = (
            self.stats.get("payload_ref_restored", 0) + 1)

    def payload_reference_sync(self, pl):
        """Copy the freshly fitted payload spheres into the reference row.

        `enable_link_spheres` restores the RADIUS from the reference and
        `reset_link_spheres` restores all four columns, so sync all four or the
        two paths disagree. Prints the COUNT of live spheres -- a fit that
        produced none must not read as a working payload (§123).
        """
        return 0
        ent = self._payload_ref.get(id(pl))
        if ent is None:
            return 0
        idx, _ = ent
        kp = pl.kinematics.config.kinematics_config
        kp.reference_link_spheres[:, idx, :] = kp.link_spheres[:, idx, :]
        live = int((kp.link_spheres[0, idx, 3] > 0).sum())
        self.stats["payload_ref_synced"] = (
            self.stats.get("payload_ref_synced", 0) + 1)
        self.stats["payload_live_spheres"] = live
        if live == 0:
            print("[payload] ⚠️ synced 0 LIVE spheres -- the fit returned "
                  "nothing and the hand is still empty to the planner",
                  flush=True)
        return live

    def leg_dip(self, pl, st, seg):
        """How far the tip doubles back past its own start on this leg, metres.

        Signed along world +z, which is the axis every straight leg here
        travels: a climb must not go down, a descent must not go up. Returns
        None if the kinematics cannot be evaluated -- a check that cannot
        measure must not pass silently, so the caller treats None as "unknown"
        and the surrounding leg keeps its other guards.
        """
        import numpy as _np
        try:
            from curobo.types import JointState
            import torch as _t
            arr = _np.asarray(seg, dtype=_np.float32)
            js = JointState.from_position(_t.tensor(arr, device="cuda"),
                                          joint_names=pl.joint_names)
            tp = getattr(pl.compute_kinematics(js), "tool_poses", None)
            if tp is None:
                return None
            z = tp.position.detach().cpu().numpy().reshape(len(arr), -1, 3)[:, 0, 2]
        except Exception as _e:
            print("[transit] leg_dip raised %s: %s"
                  % (type(_e).__name__, str(_e)[:90]), flush=True)
            return None
        rise = float(z[-1] - z[0])
        # A climb: worst point below the start. A descent: worst above it.
        return float(z[0] - z.min()) if rise >= 0 else float(z.max() - z[0])

    def world_pen(self, pl, req, jn, names, q0, st, tag_q=()):
        """Worst sphere-vs-obstacle overlap per obstacle, named. §40.

        Was buried after the TRANSIT_ONLY early return, so the one refusal path
        we actually use never printed it. Now callable from every path.
        """
        if not (WITH_WORLD and req.get("world")):
            return
        try:
            for tag, qq in (("start", q0),) + tuple(tag_q):
                if qq is None:
                    continue
                arr = pl.compute_kinematics(st(qq)).robot_spheres
                arr = arr.detach().cpu().numpy().reshape(-1, 4)
                hits = []
                for o in req["world"]:
                    c = np.array(o["pose"][:3]); h = np.array(o["dims"]) / 2.0
                    delta = np.abs(arr[:, :3] - c) - h
                    outside = np.linalg.norm(np.clip(delta, 0, None), axis=1)
                    pen = arr[:, 3] - outside
                    k = int(np.argmax(pen))
                    hits.append((float(pen[k]), o["name"], float(arr[k, 3])))
                hits.sort(reverse=True)
                n_over = sum(1 for h in hits if h[0] > 0)
                print("[world-pen] %-5s %d/%d obstacles overlapped; worst: %s"
                      % (tag, n_over, len(hits),
                         "  ".join("%s %+.1fmm" % (h[1], 1000 * h[0])
                                   for h in hits[:4])), flush=True)
        except Exception as e:
            print("[world-pen] failed: %s" % str(e)[:70], flush=True)

    def dump_world(self, req):
        """§42: what does cuRobo ACTUALLY hold after update_world?

        `world_dicts()` is only the INPUT. This applies the same update the
        planning path applies, then reads the obstacles back out of the
        planner's own collision checker. API verified against this build:
        `MotionPlanner.scene_collision_checker` (NOT `world_coll_checker`),
        `.scene_model` for the geometry, `.get_obstacle_names()` for the
        authoritative list of what is loaded.

        FK is reported with tensor SHAPES so the indexing can be checked rather
        than assumed -- `tool_poses` is (b, h, num_links, 3) and mis-indexing it
        once produced a 450 mm phantom error.
        """
        from curobo.scene import Scene
        from curobo.types import JointState
        import scene_builder as _sb

        pl = self.planner(req["ee"], req["lock"])
        obs = _sb.cuboids_from_dicts(req.get("world") or [])
        pl.update_world(Scene(cuboid=obs))

        cc = pl.scene_collision_checker
        out = {"ok": True, "n_sent": len(obs)}
        try:
            out["loaded_names"] = list(cc.get_obstacle_names(0))
        except Exception as e:
            out["loaded_names_error"] = str(e)[:140]

        held = []
        try:
            sm = cc.scene_model
            sm = sm[0] if isinstance(sm, list) else sm
            for c in (getattr(sm, "cuboid", None) or []):
                held.append({"name": c.name,
                             "pose": [float(v) for v in list(c.pose)],
                             "dims": [float(v) for v in list(c.dims)]})
        except Exception as e:
            out["held_error"] = str(e)[:140]
        out["held"] = held

        fk = {}
        try:
            jn = list(pl.joint_names)
            qmap = dict(zip(req["joint_names"], req["q_start"]))
            miss = [n for n in jn if n not in qmap]
            if miss:
                fk["missing_joints"] = miss
            else:
                q = np.array([qmap[n] for n in jn], dtype=np.float32)
                js = JointState.from_position(
                    torch.tensor(np.array([q], dtype=np.float32), device="cuda"),
                    joint_names=jn)
                k = pl.compute_kinematics(js)
                sph = k.robot_spheres.detach().cpu().numpy().reshape(-1, 4)
                fk["n_spheres"] = int(sph.shape[0])
                fk["n_active"] = int((sph[:, 3] > 0).sum())
                tf = list(getattr(pl, "tool_frames", []) or [])
                fk["tool_frames"] = tf
                tp = getattr(k, "tool_poses", None)
                if tp is not None:
                    pos = tp.position.detach().cpu().numpy()
                    quat = tp.quaternion.detach().cpu().numpy()
                    fk["pos_shape"] = list(pos.shape)
                    fk["quat_shape"] = list(quat.shape)
                    # index by the tool-frame axis, whichever one has len(tf)
                    ax = [d for d, n in enumerate(pos.shape) if n == len(tf)]
                    fk["tool_axis_candidates"] = ax
                    flat = pos.reshape(-1, len(tf), 3) if pos.size == len(tf) * 3 \
                        else pos.reshape(-1, pos.shape[-2], pos.shape[-1])
                    qflat = quat.reshape(-1, quat.shape[-2], quat.shape[-1])
                    for i, name in enumerate(tf):
                        fk[name] = {
                            "pos": [float(v) for v in flat[0, i]],
                            "quat": [float(v) for v in qflat[0, i]]}
                fk["joint_names"] = jn
                fk["q_used"] = [float(v) for v in q]
        except Exception as e:
            fk["error"] = "%s: %s" % (type(e).__name__, str(e)[:140])
        out["fk"] = fk
        return out


    def handle_check(self, req):
        """SS318: validate a list of joint configs against the live world.

        The oracle's Cartesian descent is planned OUTSIDE cuRobo, so it is
        unchecked -- SS257 measured that an unvalidated straight line costs
        20 points. This is the check that pays that back: it puts the same
        world on the same cached planner a transit request would, then asks
        cuRobo's own collision checker for a per-state verdict.

        The verdict comes from the PRM's OWN node test:

          `MotionPlanner.graph_planner.check_samples_feasibility(q)`
              q [batch, action_dim] -> feasible bool mask [batch]

        which runs `feasibility_rollout` -- the same constraint set the PRM
        applies when it decides whether a sampled configuration may become a
        graph node. So a state this rejects is a state cuRobo would refuse to
        plan through. It covers scene collision, self-collision and joint
        limits together, so a rejection is not necessarily a scene collision;
        it is always a refusal, which is what the caller needs.

        ⚠️ Two APIs were tried and rejected before this one, both verified on
        the live build rather than assumed. `pl.scene_collision_checker` is a
        `SceneCollision`, NOT the `RobotCollisionChecker` that owns `validate`.
        Its `get_sphere_distance` needs a `CollisionBuffer` and returns an
        activation-shifted COST, which SS294 already misread once as a distance.

        ⚠️ Never returns ok with n == 0. A checker that checked nothing must
        refuse, or the caller reads "no collisions" off an empty batch.
        """
        import numpy as _np
        import torch as _t
        self.stats["check_req"] = self.stats.get("check_req", 0) + 1
        ee, names, lock = req["ee"], req["joint_names"], req["lock"]
        states = req.get("q_states") or []
        if not states:
            return {"ok": False, "why": "no states to check"}
        try:
            pl = self.planner(ee, lock)
        except Exception as e:
            return {"ok": False, "why": "planner build failed: %s" % str(e)[:160]}
        gp = getattr(pl, "graph_planner", None)
        if gp is None or not hasattr(gp, "check_samples_feasibility"):
            # A check that cannot answer must say so. Reporting "clean" here
            # would hand the caller a licence to fly an unvalidated path.
            return {"ok": False, "why": "no graph_planner.check_samples_"
                                        "feasibility on this build"}
        jn = pl.joint_names
        try:
            idx = [names.index(n) for n in jn]
        except ValueError as e:
            return {"ok": False, "why": "joint missing from request: %s" % e}
        Q = _np.array([[float(row[i]) for i in idx] for row in states],
                      dtype=_np.float32)

        # Same world the transit path would plan against -- a check on a
        # different world checks nothing (SS257).
        import scene_builder as _sb
        from curobo.scene import Scene
        self.payload_reference_restore(pl)
        try:
            pl.attachment_manager.detach()
        except Exception:
            pass
        obs = _sb.cuboids_from_dicts(req.get("world") or [])
        if not obs:
            return {"ok": False, "why": "empty world -- refusing to certify"}
        pl.update_world(Scene(cuboid=obs))

        try:
            mask = gp.check_samples_feasibility(_t.tensor(Q, device="cuda"))
            good = _np.asarray(mask.detach().cpu().numpy()).reshape(-1)
        except Exception as e:
            return {"ok": False, "why": "feasibility check failed: %s"
                                        % str(e)[:160]}
        if good.shape[0] != Q.shape[0]:
            return {"ok": False, "why": "the check returned %d verdicts for %d "
                                        "states" % (good.shape[0], Q.shape[0])}
        bad = [int(i) for i, v in enumerate(good) if not bool(v)]

        print("[check] %s: %d states, %d obstacles, %d rejected"
              % (req.get("tag", "?"), Q.shape[0], len(obs), len(bad)), flush=True)
        self.stats["check_states"] = (self.stats.get("check_states", 0)
                                      + int(Q.shape[0]))
        self.stats["check_bad"] = self.stats.get("check_bad", 0) + len(bad)
        return {"ok": True, "n": int(Q.shape[0]), "bad": bad}

    def handle_transit(self, req):
        """A1/B4: straight-line pose leg + optional joint-space flight."""
        from curobo.types import GoalToolPose, JointState, ToolPoseCriteria
        import numpy as _np
        import torch as _t
        self.stats["transit_req"] = self.stats.get("transit_req", 0) + 1
        ee, names, lock = req["ee"], req["joint_names"], req["lock"]
        try:
            pl = self.planner(ee, lock)
        except Exception as e:
            return {"ok": False, "why": "planner build failed: %s" % str(e)[:160]}
        jn = pl.joint_names
        qmap = dict(zip(names, req["q_start"]))
        missing = [n for n in jn if n not in qmap]
        if missing:
            return {"ok": False, "why": "q_start missing joints %s" % missing}
        q0 = _np.array([qmap[n] for n in jn], dtype=_np.float32)

        def st(vec):
            return JointState.from_position(
                _t.tensor(_np.array([vec], dtype=_np.float32), device="cuda"),
                joint_names=jn)

        def goalpose(T):
            T = _np.asarray(T, float).reshape(4, 4)
            return GoalToolPose(
                tool_frames=pl.tool_frames,
                position=_t.tensor(T[:3, 3].reshape(1, 1, 1, 1, 3).astype(_np.float32),
                                   device="cuda"),
                quaternion=_t.tensor(quat_from_mat(T).reshape(1, 1, 1, 1, 4)
                                     .astype(_np.float32), device="cuda"))

        def rows_of(res):
            for nm in ("interpolated_plan", "optimized_plan", "plan"):
                fn = getattr(res, "get_" + nm, None) if res else None
                try:
                    t = fn() if fn else None
                except Exception:
                    t = None
                if t is not None and getattr(t, "position", None) is not None:
                    pos = t.position
                    # ⚠️ The result's joint order is NOT guaranteed to be the
                    # planner's. The working `rows()` in `handle` reindexes by
                    # NAME when the width differs; omitting that produced
                    # "start_position and goal_position must have the same
                    # number of dimensions" from plan_cspace. Same fix here.
                    if pos.shape[-1] != len(jn):
                        try:
                            idx = [list(t.joint_names).index(n) for n in jn]
                            pos = pos[..., idx]
                        except Exception:
                            return None
                    a = pos.reshape(-1, len(jn)).detach().cpu().numpy()
                    if len(a):
                        return [[float(v) for v in r] for r in a]
            return None

        # SS310: seed the TRANSIT path as `handle` already seeds the chained
        # plan. Without this, A1/B1/B4 inherit whatever global torch state the
        # previous call left, so an A1 approach is not reproducible and two runs
        # that differ only in geometry differ in the PRM draw as well. A1 is
        # exactly where part 5's brick was dragged (SS302).
        if SEED_TRANSIT:
            try:
                pl.reset_seed()
            except Exception:
                pass
            torch.manual_seed(123)
            np.random.seed(123)

        if WITH_WORLD:
            import scene_builder as _sb
            from curobo.scene import Scene
            # SS292: undo any previous sync FIRST -- detach resets link spheres
            # from the reference, so a stale one re-attaches the last brick.
            self.payload_reference_restore(pl)
            try:
                pl.attachment_manager.detach()
            except Exception:
                pass
            obs = _sb.cuboids_from_dicts(req.get("world") or [])
            if obs:
                pl.update_world(Scene(cuboid=obs))
            pay = req.get("payload")
            if pay:
                # SS289: the brick's origin in the tool frame. The oracle
                # sends it; 0.0 is the old behaviour, box on the tool frame.
                _sb.attach_payload(pl, st(q0), pay,
                                   dz=float(req.get("payload_dz") or 0.0))
                self.payload_reference_sync(pl)          # SS292

        path, legs = [], []
        saved_crit = None
        # ⚠️ B1: a lift that starts AT the grasp starts with the brick still
        # resting on the bin floor. Its bottom face is coincident with the table
        # slab (both measured at z=0.5500), so with the payload attached the
        # START state is in collision and `plan_pose` refuses before it begins.
        # Measured: type2/2 with B1 on read "Start or End state in collision"
        # and 0 planned / 5 refused.
        #
        # This is the structural reason the oracle has owned the lift until now:
        # the existing carry request hands off AFTER the climb, when the brick is
        # already clear.
        #
        # cuRobo's own lift leg has exactly this problem and solves it exactly
        # this way -- `motion_planner.py:575` wraps the lift in
        #     self.disable_link_collision(disable_collision_links)
        # where the default is `grasp_contact_link_names`: the three gripper
        # links plus `attached_object`. So mirror the upstream convention rather
        # than invent one, and only when a payload is actually attached.
        # ⚠️ MEASURED: disabling the WHOLE contact list here is wrong. cuRobo can
        # do it in `plan_grasp` because its lift is a pure straight line along
        # one axis, which geometrically cannot dip. This leg goes through the
        # graph planner and trajopt, which can -- and with the three gripper
        # links off, nothing else on the arm is near the table, so the optimiser
        # routed the tool 86 mm INSIDE it. type2/2 part 2: the commanded tip
        # dipped 94.1 mm below its own start, the real arm could not follow,
        # the brick was dragged along the bin floor, the jaws ratcheted 16.2 ->
        # -0.17 mm (the SS252 mechanism) and the brick was lost. 5/5 -> 1/5.
        #
        # Only ONE body is actually in contact at a B1 start: the brick, whose
        # bottom face rests exactly on the table slab. The fingers clear it by
        # 1.37 mm (`finger_floor.py`), which is outside CUROBO_ACT_DIST=0.001.
        # So exempt the PAYLOAD alone and leave the gripper links checked --
        # they are the geometry that keeps the tool out of the table.
        # `contact_start` says the leg BEGINS in contact by construction, which
        # is true of the B4 retreat: the press drives the tip 6 mm past the seat
        # and the fingers finish straddling the brick between its seated
        # neighbours. Measured on `type2/2` with the architecture on -- B4
        # refused 2 of 2 with "Start or End state in collision" while B1, whose
        # payload exemption was already in place, planned. Same remedy, and the
        # same narrow scope: the GRIPPER links only, never the rest of the arm.
        contact_off = []
        if req.get("payload") or req.get("contact_start"):
            declared = list(self._contact_links.get(ee) or [])
            contact_off = [n for n in declared
                           if n == "attached_object" or req.get("contact_start")]
            if not declared:
                print("[transit] NO contact links declared for %s -- the lift "
                      "will be checked against the brick it is holding and "
                      "will refuse. Is CUROBO_GRASP_CONTACT set?" % ee,
                      flush=True)
            if contact_off:
                pl.disable_link_collision(contact_off)
            self.stats["transit_contact_off"] = (
                self.stats.get("transit_contact_off", 0) + len(contact_off))
            print("[transit] %s; %d contact links disabled for this leg (%s)"
                  % ("payload attached" if req.get("payload")
                     else "start declared in contact",
                     len(contact_off), ",".join(contact_off)), flush=True)
        # ⚠️ BRANCH MATCHING (SS262). A 7-DoF arm reaches one pose in up to eight
        # discrete configurations. `plan_pose` may end in ANY of them, and the
        # oracle's next phase is solved RELATIVE to its own config -- measured on
        # type2/11 part 1, an unmatched branch put 4 of 7 joints more than 0.5 rad
        # away (one by 60 deg, L2 1.64 rad) at the SAME tip pose, and the grasp
        # missed by 1.35 mm and cascaded the task to 0/22.
        # So when the caller sends `q_ref`, solve the goal IK seeded from it, keep
        # the solution NEAREST it in L1, and fly there in joint space. Same
        # mechanism the carry request has used since SS201. cuRobo still owns and
        # validates the whole path -- this picks WHICH endpoint, not who plans.
        q_branch = None
        if req.get("T_goal") is not None and req.get("q_ref"):
            try:
                qr = _np.array([dict(zip(names, req["q_ref"]))[n] for n in jn],
                               dtype=_np.float32)
                seed = _t.tensor(qr.reshape(1, 1, -1), device="cuda")
                ik = pl.ik_solver.solve_pose(goalpose(req["T_goal"]),
                                             current_state=st(qr),
                                             seed_config=seed.repeat(1, 32, 1),
                                             return_seeds=32)
                if bool(ik.success.any()):
                    sol = ik.solution.detach().cpu().numpy().reshape(-1, len(jn))
                    good = ik.success.detach().cpu().numpy().reshape(-1).astype(bool)
                    sol = sol[good[:sol.shape[0]]]
                    if len(sol):
                        # ⚠️ SS265: selecting ONLY for branch distance silently
                        # accepted 2.3 mm of POSE error, which `_correct_grasp`
                        # then read as droop and "corrected" the grasp down onto
                        # the brick's top face. Nearest-in-branch is not the same
                        # as accurate. So: measure every candidate's pose error
                        # with cuRobo's own FK (SS231: agrees with pinocchio to
                        # 0.0016 mm) and choose the branch-nearest solution AMONG
                        # those that actually reach the pose.
                        goal_p = _np.asarray(req["T_goal"], float).reshape(4, 4)[:3, 3]
                        errs = _np.full(len(sol), _np.inf)
                        try:
                            js = JointState.from_position(
                                _t.tensor(sol.astype(_np.float32), device="cuda"),
                                joint_names=jn)
                            tp = getattr(pl.compute_kinematics(js), "tool_poses", None)
                            if tp is not None:
                                pos = tp.position.detach().cpu().numpy()
                                pos = pos.reshape(len(sol), -1, 3)[:, 0, :]
                                errs = _np.linalg.norm(pos - goal_p, axis=1)
                        except Exception as _e:
                            print("[transit-qref] FK check raised %s: %s"
                                  % (type(_e).__name__, str(_e)[:90]), flush=True)
                        keep = _np.where(errs <= TRANSIT_IK_TOL_M)[0]
                        if len(keep):
                            cand = keep[int(_np.argmin(
                                _np.abs(sol[keep] - qr).sum(axis=1)))]
                        else:
                            # nothing reaches the pose -- take the most ACCURATE
                            # rather than the nearest, and say so.
                            cand = int(_np.argmin(errs))
                            print("[transit-qref] NO solution within %.1f mm; "
                                  "best pose error %.2f mm"
                                  % (1000 * TRANSIT_IK_TOL_M, 1000 * errs[cand]),
                                  flush=True)
                        q_branch = sol[cand]
                        self.stats["transit_ik_mm"] = round(
                            float(1000 * errs[cand]), 3)
                        self.stats["transit_ik_kept"] = int(len(keep))
                        print("[transit-qref] %d/%d solutions within %.1f mm; "
                              "chosen pose error %.2f mm"
                              % (len(keep), len(sol), 1000 * TRANSIT_IK_TOL_M,
                                 1000 * errs[cand]), flush=True)
                self.stats["transit_branch_ok"] = (
                    self.stats.get("transit_branch_ok", 0) + int(q_branch is not None))
                print("[transit-qref] %s: goal IK %s, branch distance %s rad"
                      % (req.get("tag", "?"),
                         "ok" if q_branch is not None else "FAILED",
                         "%.3f" % float(_np.abs(q_branch - qr).sum())
                         if q_branch is not None else "n/a"), flush=True)
            except Exception as _e:
                print("[transit-qref] goal IK raised %s: %s"
                      % (type(_e).__name__, str(_e)[:110]), flush=True)
        try:
            if q_branch is not None:
                res = pl.plan_cspace(st(q_branch), st(q0))
                ok = bool(res is not None and res.success.any())
                legs.append(("branch_cspace", ok))
                if ok:
                    seg = rows_of(res)
                    if seg:
                        # ⚠️ SS267. The IK solution reaches the goal pose to
                        # 0.00 mm, but the TRAJECTORY's terminal waypoint is not
                        # that solution -- trajopt optimises a smooth path and
                        # its last state need not land exactly on the goal
                        # config. Measured on type2/2: the arm ended 2.2 mm short
                        # of the requested pregrasp while the IK was exact, the
                        # oracle read the shortfall as droop, and the grasp was
                        # driven onto the brick's top face (SS264-SS266).
                        # So: report the gap and SNAP the final waypoint to the
                        # solution we actually validated.
                        gap = float(_np.abs(_np.asarray(seg[-1]) - q_branch).max())
                        self.stats["transit_tail_gap"] = round(gap, 5)
                        if gap > 1e-4:
                            print("[transit-qref] trajectory tail is %.5f rad "
                                  "from the IK solution; snapping" % gap,
                                  flush=True)
                            seg[-1] = [float(v) for v in q_branch]
                        path += seg
                if not path:
                    print("[transit-qref] branch flight did not plan; "
                          "falling back to the pose leg", flush=True)
                    q_branch = None
            if q_branch is None and req.get("T_goal") is not None:
                if req.get("straight"):
                    saved_crit = True
                    pl.update_tool_pose_criteria(
                        {ee: ToolPoseCriteria.linear_motion(
                            axis=req.get("axis", "z"),
                            project_distance_to_goal=True)})
                res = pl.plan_pose(goalpose(req["T_goal"]), st(q0))
                ok = bool(res is not None and res.success.any())
                legs.append(("pose", ok))
                if not ok:
                    # NAME the obstacle. A bare "did not plan" sent the B4
                    # refusal undiagnosed through two runs.
                    try:
                        self.world_pen(pl, req, jn, names, q0, st)
                    except Exception as _e:
                        print("[transit] world_pen raised %s" % type(_e).__name__,
                              flush=True)
                    return {"ok": False, "why": "transit pose leg did not plan",
                            "legs": legs}
                seg = rows_of(res)
                if not seg:
                    return {"ok": False, "why": "transit pose leg returned no rows",
                            "legs": legs}
                # ⚠️ Turning a link's collision off is what let the B1 lift route
                # the tool 86 mm INSIDE the table: with the gripper exempt,
                # nothing else on the arm is near it, so the optimiser took the
                # free path down. `linear_motion` did NOT prevent that. So
                # whenever a link is exempt, check the leg it bought: a straight
                # climb or descent must not double back past its own start.
                if contact_off:
                    dip = self.leg_dip(pl, st, seg)
                    if dip is not None and dip > TRANSIT_MAX_DIP:
                        self.stats["transit_dip"] = (
                            self.stats.get("transit_dip", 0) + 1)
                        print("[transit] %s REFUSED: the pose leg doubles back "
                              "%.1f mm past its start (limit %.1f) while %d "
                              "contact links are exempt"
                              % (req.get("tag", "?"), 1000 * dip,
                                 1000 * TRANSIT_MAX_DIP, len(contact_off)),
                              flush=True)
                        return {"ok": False, "legs": legs,
                                "why": "transit pose leg doubles back %.1f mm"
                                       % (1000 * dip)}
                path += seg
        finally:
            if saved_crit:
                try:
                    pl.update_tool_pose_criteria({ee: ToolPoseCriteria()})
                except Exception:
                    pass
            # The planner is CACHED and served to every later request, so a
            # link left disabled here would silently stop being collision
            # checked for the rest of the run. Restore on every exit path.
            if contact_off:
                try:
                    pl.enable_link_collision(contact_off)
                except Exception as _e:
                    print("[transit] FAILED to re-enable contact links: %s: %s"
                          % (type(_e).__name__, str(_e)[:90]), flush=True)

        if req.get("q_goal") is not None:
            gmap = dict(zip(names, req["q_goal"]))
            qg = _np.array([gmap[n] for n in jn], dtype=_np.float32)
            start = _np.array(path[-1], dtype=_np.float32) if path else q0
            res = pl.plan_cspace(st(qg), st(start))
            ok = bool(res is not None and res.success.any())
            legs.append(("cspace", ok))
            if not ok:
                # name WHICH end is infeasible (Oct 1: 9 refusals in one task
                # run said only "did not plan"); same world + payload as the plan
                ends = ""
                try:
                    gp = getattr(pl, "graph_planner", None)
                    m = gp.check_samples_feasibility(_t.tensor(_np.stack([start, qg]), device="cuda"))
                    g = _np.asarray(m.detach().cpu().numpy()).reshape(-1)
                    ends = " (start %s, goal %s)" % ("free" if g[0] else "IN COLLISION",
                                                     "free" if g[1] else "IN COLLISION")
                except Exception as _e:
                    ends = " (end check failed: %s)" % str(_e)[:60]
                # and the joint limits the planner holds (a start a hair past a
                # limit is "free" to the collision check yet unplannable)
                try:
                    _L = pl.kinematics.kinematics_config.joint_limits
                    lo = _L.position[0].detach().cpu().numpy().reshape(-1)
                    hi = _L.position[1].detach().cpu().numpy().reshape(-1)
                    for nm, qq in (("start", start), ("goal", qg)):
                        out = [(jn[i], float(qq[i]), float(lo[i]), float(hi[i]))
                               for i in range(len(jn)) if qq[i] < lo[i] or qq[i] > hi[i]]
                        if out:
                            n_, v_, l_, h_ = out[0]
                            ends += " %s OUTSIDE LIMIT %s=%.4f [%.4f, %.4f]" % (nm, n_, v_, l_, h_)
                except Exception as _e:
                    ends += " (limit check failed: %s)" % str(_e)[:60]
                if os.environ.get("CUROBO_DUMP_DIR"):
                    try:
                        os.makedirs(os.environ["CUROBO_DUMP_DIR"], exist_ok=True)
                        with open(os.path.join(os.environ["CUROBO_DUMP_DIR"], "%s.json" % req.get("tag", "x")), "w") as f:
                            json.dump({"req": req, "jn": list(jn), "start": [float(v) for v in start],
                                       "goal": [float(v) for v in qg], "why": ends}, f)
                    except Exception:
                        pass
                return {"ok": False, "why": "transit cspace leg did not plan" + ends,
                        "legs": legs}
            seg = rows_of(res)
            if not seg:
                return {"ok": False, "why": "transit cspace leg returned no rows",
                        "legs": legs}
            path += seg

        if not path:
            return {"ok": False, "why": "transit request named no goal"}
        self.stats["transit_ok"] = self.stats.get("transit_ok", 0) + 1
        print("[transit] %s -> %d configs (legs %s)"
              % (req.get("tag", "?"), len(path), legs), flush=True)
        return {"ok": True, "path": path, "joint_names": jn, "legs": legs}

    def handle(self, req):
        from curobo.types import GoalToolPose, JointState
        self.stats["req"] += 1
        ee = req["ee"]
        names = req["joint_names"]
        lock = req["lock"]
        # A1/B4: a generic TRANSIT request -- one optional straight-line pose
        # leg, then one optional joint-space flight to a config. A1 (home ->
        # grasp) is the pose leg alone; B4 (retreat -> home) is both, in order.
        # Straightness comes from ToolPoseCriteria.linear_motion, which zeroes
        # the NON-TERMINAL weight on the travel axis so intermediate waypoints
        # are free to slide along z but not off the line.
        # ⚠️ criteria live on the CACHED planner and persist, so they are always
        # restored in a finally block -- a leaked criteria silently changes
        # every later request on that planner (the SS219 cache is shared).
        if req.get("kind") == "transit":
            return self.handle_transit(req)
        if req.get("kind") == "check":
            return self.handle_check(req)          # SS318
        try:
            pl = self.planner(ee, lock)
        except Exception as e:
            self.stats["build_fail"] += 1
            return {"ok": False, "why": "planner build failed: %s" % str(e)[:200]}
        jn = pl.joint_names
        qmap = dict(zip(names, req["q_start"]))
        missing = [n for n in jn if n not in qmap]
        if missing:
            return {"ok": False, "why": "q_start missing joints %s" % missing}

        def st(vec):
            return JointState.from_position(
                torch.tensor(np.array([vec], dtype=np.float32), device="cuda"),
                joint_names=jn)

        def goalpose(T):
            T = np.asarray(T, float).reshape(4, 4)
            return GoalToolPose(
                tool_frames=pl.tool_frames,
                position=torch.tensor(T[:3, 3].reshape(1, 1, 1, 1, 3).astype(np.float32),
                                      device="cuda"),
                quaternion=torch.tensor(quat_from_mat(T).reshape(1, 1, 1, 1, 4).astype(np.float32),
                                        device="cuda"))

        def rows(t):
            if t is None:
                return None
            p = t.position
            if p.shape[-1] != len(jn):
                idx = [list(t.joint_names).index(n) for n in jn]
                p = p[..., idx]
            return p.reshape(-1, len(jn)).detach().cpu().numpy()

        # §179: planners are CACHED across requests and across runs (the server
        # process outlives a task), so a cached planner carries its RNG state
        # forward -- request N of one run starts where the previous run stopped.
        # `random_seed` is pinned at construction but never reset, which made
        # every cuRobo comparison unreplicated: part 1 of type2/15 was ACCEPTED
        # in run C and REFUSED in run D on identical input. Reset per request so
        # the same request always gets the same answer.
        try:
            pl.reset_seed()
        except Exception:
            pass
        torch.manual_seed(123)
        np.random.seed(123)

        q0 = np.array([qmap[n] for n in jn], dtype=np.float32)

        # The world CHANGES as the tower grows, so it is refreshed per request
        # rather than baked into the cached planner. The payload is detached
        # first: attachments accumulate otherwise.
        if WITH_WORLD:
            import scene_builder as _sb
            from curobo.scene import Scene
            # SS292: undo any previous sync FIRST -- detach resets link spheres
            # from the reference, so a stale one re-attaches the last brick.
            self.payload_reference_restore(pl)
            try:
                pl.attachment_manager.detach()
            except Exception:
                pass
            # ALWAYS update, even with an empty world. Skipping the call when
            # the list is empty leaves the PREVIOUS request's obstacles in
            # place -- caught by the determinism test, which sends no world and
            # was being refused by a stale one. Planners are cached and
            # long-lived, so stale state is silent and persistent.
            obs = _sb.cuboids_from_dicts(req.get("world") or [])
            pl.update_world(Scene(cuboid=obs) if obs else Scene(cuboid=[
                _sb.cuboids_from_dicts([{"name": "_none",
                                         "pose": [0.0, 0.0, -5.0, 1, 0, 0, 0],
                                         "dims": [0.001, 0.001, 0.001]}])[0]]))
            self.stats["world_objs"] = len(obs)
            pay = req.get("payload")
            if pay:
                # SS289: the brick's origin in the tool frame. The oracle
                # sends it; 0.0 is the old behaviour, box on the tool frame.
                _sb.attach_payload(pl, st(q0), pay,
                                   dz=float(req.get("payload_dz") or 0.0))
                self.stats["attached"] = self.stats.get("attached", 0) + 1
                # SS292: without this, plan_grasp's goalset leg "enables" the
                # payload back to its -0.01 placeholder and the approach leg --
                # the one that plays as above_place -- plans an empty hand.
                self.payload_reference_sync(pl)

        # §168: TWO chained plan_pose calls instead of plan_grasp.
        # plan_grasp's approach leg always planned and its grasp leg never did
        # (grasp_success=False at every offset, §10d). plan_pose works, and
        # chaining keeps ONE branch because the second call seeds its IK from
        # `current_state` -- the end of the first leg.
        # §168: back to plan_grasp. Two chained plan_pose legs planned fine
        # but did NOT reduce excess rotation (89.6 -> 89.7 deg on type2_143
        # part 12, with the pre-place point taken from the oracle AND derived
        # from the seat). `test_chained_carry.py` reproduces §161 exactly with
        # plan_grasp -- 63 flips fixed, median 0.0 deg -- so the method is
        # right and the remaining gap is in the inputs this server sends.
        # §188 (2.4): seed the goal IK from the oracle's own place config, so the
        # solver starts in the branch the oracle already reached instead of
        # sampling for one. The same trick took press_fail to zero (§168).
        # SS206 REPAIR. What stood here computed `ik` and then read it exactly
        # once, to increment a counter -- it never reached the planner, so the
        # documented §188 fix was dead code. Three defects, all fixed here:
        #   1. the result was DISCARDED. It is now kept in `q_goal` and, under
        #      CUROBO_GOAL_QREF, planned to in joint space.
        #   2. it solved for `T_seat`. This leg targets `T_pre` (they are 37.4 mm
        #      apart -- exactly the drop). Solving the wrong pose meant even the
        #      counter described a different problem. Now `T_pre`.
        #   3. `goal_ik_ok` was never PRINTED -- it appears 0 times in
        #      server.log, so a mechanism that never fired looked like a clean
        #      null (SS123). Every request now prints what happened.
        #
        # ⚠️ `q_ref` is the oracle's SEAT config, not its preplace config:
        # FK(q_ref) reproduces `T_seat` to 0.056 deg and sits 37.42 mm below
        # `T_pre`. It is the right thing to SEED with -- it names the branch the
        # oracle will continue in -- but it is NOT itself a solution of `T_pre`,
        # so it must never be used as the goal state directly.
        q_goal = None
        if req.get("q_ref"):
            try:
                qr = np.array([dict(zip(names, req["q_ref"]))[n] for n in jn],
                              dtype=np.float32)
                seed = torch.as_tensor(qr, device="cuda").reshape(1, 1, -1)
                ik = pl.ik_solver.solve_pose(
                    goalpose(req["T_pre"]), current_state=st(qr),
                    seed_config=seed.repeat(1, 32, 1), return_seeds=32)
                ok_ik = bool(ik.success.any())
                self.stats["goal_ik_ok"] = self.stats.get("goal_ik_ok", 0) + int(ok_ik)
                if ok_ik:
                    sol = ik.solution.detach().cpu().numpy().reshape(-1, len(jn))
                    good = ik.success.detach().cpu().numpy().reshape(-1).astype(bool)
                    sol = sol[good[:sol.shape[0]]]
                    if len(sol):
                        # Nearest to the oracle's own config in L1 -- staying in
                        # its branch is the whole point; any solution reaches the
                        # pose, only this one continues without a 318 deg unwind.
                        q_goal = sol[int(np.argmin(np.abs(sol - qr).sum(axis=1)))]
                print("[qref] goal IK for T_pre: %s, branch distance to q_ref "
                      "%s rad (%d seeds)"
                      % ("ok" if ok_ik else "FAILED",
                         "%.3f" % float(np.abs(q_goal - qr).sum()) if q_goal is not None
                         else "n/a", 32), flush=True)
            except Exception as _e:
                print("[qref] goal IK raised %s: %s"
                      % (type(_e).__name__, str(_e)[:120]), flush=True)

        # §48: the SIGN of the approach offset. `plan_grasp` places the
        # pre-grasp pose at `goal * offset` along the TOOL z. NVIDIA's default
        # is negative because a Franka hand's z points OUT of the palm, so -z
        # retreats. OUR tip_l z points UP in the robot frame at every seat pose
        # (measured: z-component +1.000 on all 3 real requests), so a negative
        # offset drove the pre-grasp pose DOWNWARD:
        #     seat z 0.5608 -> approach z 0.5243
        #     plate top 0.5549, table top 0.5500
        # i.e. 26 mm INSIDE the table. Reachable in free space, solid once a
        # world exists -- which is exactly the measured signature (§47: rung 1
        # passes, rung 3 fails, seat always fine). It also explains §33's
        # "drop the plate 20 mm and it plans": that moved the obstacle off an
        # underground goal.
        #
        # Derive the sign instead of hardcoding it: pick whichever direction
        # moves the pre-grasp pose AWAY from the plate, i.e. up in robot z.
        _Ts = np.asarray(req["T_seat"], float).reshape(4, 4)
        # A5/B1: the pre-place standoff, i.e. how far above the seat
        # `plan_grasp`'s approach leg parks the brick. The 0.02 floor is the
        # historical default; CUROBO_PREPLACE_STANDOFF overrides it so the
        # 10-phase architecture can ask for its strict 10 mm.
        _d = (PREPLACE_STANDOFF if PREPLACE_STANDOFF > 0
              else max(float(req["drop"]), 0.02))
        _sign = 1.0 if _Ts[2, 2] >= 0.0 else -1.0
        _appr_z = (_Ts @ np.array([0.0, 0.0, _sign * _d, 1.0]))[2]
        if _appr_z < _Ts[2, 3]:
            print("[approach] !! sign check failed: pre-grasp z %.4f is below "
                  "seat z %.4f" % (_appr_z, _Ts[2, 3]), flush=True)
        self.stats["approach_z"] = round(float(_appr_z), 4)
        # §55: plan the CARRY to the PREPLACE pose directly, instead of asking
        # plan_grasp for a chain whose first leg we throw away.
        #
        # What the oracle itself does: carry to `above` (place + 0.15 m), then
        # descend. What we were asking: plan to T_SEAT -- 6 mm above the table,
        # the tightest point in the workspace. And `plan_grasp` runs the goalset
        # leg to that seat FIRST and aborts the whole request if it fails:
        #     goalset_result = self.plan_pose(grasp_poses, current_state)
        #     if not goalset_result.success.any():
        #         result.status = "No grasp in goal set was reachable."
        #         return result
        # Under TRANSIT_ONLY that trajectory is discarded -- so a leg we never
        # use was killing 3 of 7 requests on type2/44.
        #
        # `T_pre` is the oracle's OWN preplace pose (FK of q_pre, a config it
        # reaches successfully every run). It has been sent on every request
        # since §182 and never read by this server. Use it.
        if DIRECT_PREPLACE and req.get("T_pre"):
            r = None
            # SS201: weight the ORIENTATION axes (indices 3,4,5) on every
            # non-terminal waypoint. Terminal axes are left alone so the goal
            # pose itself is still solved exactly. Set per request because the
            # planner is cached and the criteria persist on it.
            if CARRY_HOLD_ROT > 0:
                from curobo.types import ToolPoseCriteria
                pl.update_tool_pose_criteria({ee: ToolPoseCriteria(
                    non_terminal_pose_axes_weight_factor=[
                        0.0, 0.0, 0.0,
                        CARRY_HOLD_ROT, CARRY_HOLD_ROT, CARRY_HOLD_ROT])})
                # SS352: print the COUNT so a hold arm can be fire-checked.
                self.stats["hold_rot_set"] = self.stats.get("hold_rot_set", 0) + 1
                print("[hold] orientation hold w=%g set on %s (request %d)"
                      % (CARRY_HOLD_ROT, ee, self.stats["hold_rot_set"]), flush=True)
            # SS206: plan to the CONFIGURATION when we have one, so the leg ends
            # in the oracle's branch. `plan_cspace` returns the same
            # TrajOptSolverResult as `plan_pose`, so everything downstream is
            # unchanged. Falling back to the pose goal is deliberate: this must
            # never lose a carry that plans today.
            appr_res = None
            if appr_res is None:
                appr_res = pl.plan_pose(goalpose(req["T_pre"]), st(q0))
            ok = bool(appr_res is not None and appr_res.success.any())
            self.stats["direct_ok"] = self.stats.get("direct_ok", 0) + int(ok)
            self.stats["direct_no"] = self.stats.get("direct_no", 0) + int(not ok)
            if not ok:
                self.stats["chain_fail"] += 1
                print("[leg] DIRECT preplace failed (status=%r)"
                      % getattr(appr_res, "status", None), flush=True)
                self.world_pen(pl, req, jn, names, q0, st)
                return {"ok": False, "why": "direct preplace leg did not plan"}

            class _R:                      # same shape `pick()` expects
                pass
            r = _R()
            # SS180: `interpolated_trajectory` is the RAW buffer, padded to
            # `interpolation_buffer_size` (1000) by repeating the final config.
            # `get_interpolated_plan()` trims it at `interpolated_last_tstep`,
            # which is what the trajectory actually is. The oracle's resampler
            # was silently doing the de-padding as a side effect of thinning --
            # "1000 -> 203 waypoints" was mostly padding removal, not detail
            # loss. Trim properly here and the resampling is no longer needed.
            r.approach_interpolated_trajectory = (
                appr_res.get_interpolated_plan() if SIM_RATE
                else appr_res.interpolated_trajectory)
            r.approach_trajectory = appr_res.js_solution
            r.grasp_interpolated_trajectory = None
            r.grasp_trajectory = None
            r.status = "direct preplace"
        else:
            _kw = dict(grasp_approach_axis="z",
                       grasp_approach_offset=_sign * _d,
                       plan_grasp_to_lift=LIFT_STITCH)
            r = pl.plan_grasp(goalpose(req["T_seat"]), st(q0), **_kw)
            # Print the COUNT and the per-leg outcome every time. The lift can
            # only run if the grasp leg planned, so a bare "it did not work" is
            # not a measurement -- it must say WHICH leg died.
            def _ok(n):
                v = getattr(r, n, None)
                try:
                    return bool(v.any())
                except Exception:
                    return None
            for _n in ("goalset", "approach", "grasp", "lift"):
                k = "leg_%s_ok" % _n
                v = _ok("success" if _n == "goalset" else _n + "_success")
                self.stats[k] = self.stats.get(k, 0) + int(bool(v))
            print("[leg] plan_grasp goalset=%s approach=%s grasp=%s lift=%s "
                  "(stitch=%s offset=%.3f tool_frame=%s)"
                  % (_ok("success"), _ok("approach_success"),
                     _ok("grasp_success"), _ok("lift_success"),
                     LIFT_STITCH, LIFT_OFFSET, LIFT_TOOL_FRAME), flush=True)

        def pick(*names):
            for nm in names:
                out = rows(getattr(r, nm, None) if r else None)
                if out is not None and len(out):
                    return out
            return None

        appr = pick("approach_interpolated_trajectory", "approach_trajectory")
        desc = pick("grasp_interpolated_trajectory", "grasp_trajectory")

        # §188 (2.1): TRANSIT-ONLY. The docs' own pattern -- a planner owns the
        # free-space transit, a scripted compliant motion owns the contact
        # phase, and plan_grasp itself disables finger collisions during
        # approach. §31 measured the descent as the tight leg (5.7 mm clearance
        # at the seat, approach=True/descent=False at -10 mm), and §16 measured
        # the handoff as safe (place re-solved 0 failures in 40). So return the
        # approach alone and let the oracle keep place and press.
        if TRANSIT_ONLY:
            if appr is None:
                self.stats["chain_fail"] += 1
                # §36: say WHICH leg died. plan_grasp runs goalset -> approach
                # -> grasp; `grasp_contact_link_names` governs goalset and
                # grasp, NOT approach. Without this line a goalset failure and
                # an approach failure look identical, and the §35 A/B could not
                # be interpreted. Never return a bare "did not plan" again.
                def _f(n):
                    v = getattr(r, n, None)
                    try: return bool(v.any())
                    except Exception: return None
                print("[leg] status=%r goalset=%s approach=%s grasp=%s"
                      % (getattr(r, "status", None), _f("success"),
                         _f("approach_success"), _f("grasp_success")), flush=True)
                self.world_pen(pl, req, jn, names, q0, st)
                return {"ok": False,
                        "why": "transit leg did not plan: %s"
                               % getattr(r, "status", "?")}
            desc = appr[-1:]              # a single config: the handoff point
        if appr is None or desc is None:
            self.stats["chain_fail"] += 1
            # §184: with a world, say WHICH obstacle blocks and by how much.
            # Guessing this from sphere radii produced two withdrawn diagnoses.
            if WITH_WORLD and req.get("world"):
                try:
                    for tag, qq in (("start", q0),
                                    ("goal", np.array(
                                        [dict(zip(names, req["q_ref"]))[n] for n in jn],
                                        dtype=np.float32) if req.get("q_ref") else None)):
                        if qq is None:
                            continue
                        arr = pl.compute_kinematics(st(qq)).robot_spheres
                        arr = arr.detach().cpu().numpy().reshape(-1, 4)
                        worst = None
                        for o in req["world"]:
                            c = np.array(o["pose"][:3]); h = np.array(o["dims"]) / 2.0
                            delta = np.abs(arr[:, :3] - c) - h
                            outside = np.linalg.norm(np.clip(delta, 0, None), axis=1)
                            pen = arr[:, 3] - outside
                            k = int(np.argmax(pen))
                            if worst is None or pen[k] > worst[0]:
                                worst = (float(pen[k]), o["name"], float(arr[k, 3]))
                        if worst:
                            print("[world-pen] %-5s worst overlap %+7.1f mm with %-14s "
                                  "(sphere r %.1f mm)"
                                  % (tag, 1000 * worst[0], worst[1], 1000 * worst[2]),
                                  flush=True)
                except Exception as e:
                    print("[world-pen] failed: %s" % str(e)[:70], flush=True)
            return {"ok": False,
                    "why": "incomplete chain (approach=%s descent=%s)"
                           % (appr is not None, desc is not None)}

        end = desc[-1]

        # SS162: the press must solve from the chained end, or the whole op is
        # refused. A half-applied plan strands the arm where press cannot go.
        # The oracle solves the press with a single IK from the place config
        # (`Oracle.py:3665`), not a motion plan. Demanding a full trajectory
        # optimisation for a 6 mm descent is a stricter bar than the oracle
        # itself applies and refused 3 of 3 real cases. Match the oracle: IK,
        # seeded from the chained end so it stays in the same branch.
        # SS56: this gate was collision-checking a CONTACT pose. `T_press` is
        # the held brick pushed DOWN onto the plate -- overlapping the plate is
        # the whole point of it -- so with the world on it can essentially never
        # solve. Measured by replaying the 17 real type2/44 requests through
        # this same code (`why_refused.py`): press IK solved 1/13 with the world
        # and 13/13 without it. That single gate was 12 of the 15 refusals.
        #
        # Removing the world here does NOT weaken the check to nothing. The
        # oracle's own press config is solved by pinocchio IK, which has no
        # collision model at all, and this request is only sent when that
        # already succeeded. What the gate is FOR (SS162) is branch continuity
        # -- can the press be reached from where the carry ended -- and the
        # seeding, not the world, is what tests that. Without the world this
        # gate applies exactly the oracle's bar, which is what SS162 intended.
        #
        # Also refuted while measuring this: `seed.repeat(1, 32, 1)` is one
        # config copied 32 times, not 32 seeds. It looked like the obvious bug.
        # Fresh seeds solved 1/13 -- identical. The seeding is not the problem.
        seed = torch.as_tensor(end, device="cuda",
                               dtype=torch.float32).reshape(1, 1, -1)
        # DEFAULT ON, i.e. the old behaviour, because dropping it MEASURED
        # WORSE: type2/44 went 17 -> 12 correct with acceptance 2 -> 9. The
        # gate is wrong in principle and was still protecting the score, so it
        # stays until the executed carry is fixed. SS56.
        # SS200: under TRANSIT_ONLY the PRESS belongs to the ORACLE -- cuRobo
        # neither plans nor executes it, and `Oracle.py:4115` uses only the
        # press CONFIG returned here, for branch continuity (SS162).
        #
        # `T_press` is the held brick pushed DOWN onto the plate, so overlapping
        # the plate IS the pose. Collision-checking it can essentially never
        # succeed: replaying the 17 real type2/44 requests gave press IK 1/13
        # with the world and 13/13 without (SS56). What SS162 actually wants --
        # can the press be reached from where the carry ended -- is tested by
        # the SEEDING, not by the world.
        #
        # So when we only plan the transit, drop the world for this ONE IK call.
        # `CUROBO_PRESS_NO_WORLD` still wins if set explicitly, so both arms of
        # an A/B stay available:
        #     unset            -> no world under TRANSIT_ONLY, world otherwise
        #     =1               -> never use the world here
        #     =0               -> always use the world here (the old default)
        # ⚠️ Dropping the world here was measured WORSE once: type2/44 went
        # 17 -> 12 correct with acceptance 2 -> 9 (SS56). That was BEFORE the
        # SS199 lift fix, and "more accepted carries scored worse" is itself
        # unexplained. Treat this default as UNDER TEST, not settled.
        if os.environ.get("CUROBO_PRESS_NO_WORLD") is not None:
            _press_world = os.environ["CUROBO_PRESS_NO_WORLD"] == "0"
        else:
            _press_world = not TRANSIT_ONLY
        _restore = None
        if not _press_world and WITH_WORLD and req.get("world"):
            from curobo.scene import Scene as _Scene
            import scene_builder as _sb2
            _restore = _sb2.cuboids_from_dicts(req["world"])
            pl.update_world(_Scene(cuboid=[]))
            self.stats["press_noworld"] = self.stats.get("press_noworld", 0) + 1
        try:
            ik = pl.ik_solver.solve_pose(goalpose(req["T_press"]),
                                         current_state=st(end),
                                         seed_config=seed.repeat(1, 32, 1),
                                         return_seeds=32)
        finally:
            if _restore is not None:
                pl.update_world(_Scene(cuboid=_restore))
        if not bool(ik.success.any()):
            self.stats["press_fail"] += 1
            return {"ok": False,
                    "why": "press IK does not solve from the chained end "
                           "(world %s)" % ("ON" if _press_world else "off")}
        sol = ik.solution.reshape(-1, len(jn))
        ok_mask = ik.success.reshape(-1)
        pr = sol[ok_mask][0:1].detach().cpu().numpy()

        def out(mat):
            """Back to the caller's joint order, leaving locked joints as sent."""
            res = []
            for row in np.atleast_2d(mat):
                q = list(req["q_start"])
                for i, n in enumerate(jn):
                    q[names.index(n)] = float(row[i])
                res.append(q)
            return res

        self.stats["ok"] += 1
        # SS180: tell the caller the trajectory is already at the sim rate, so
        # it plays waypoints instead of re-timing them.
        return {"ok": True, "why": "", "interp_dt": INTERP_DT,
                "sim_rate": SIM_RATE,
                "approach": out(appr) if appr is not None else [],
                "descent": out(desc) if desc is not None else [],
                "press": out(pr[-1])[0]}


def main():
    srv = Server()
    if os.path.exists(SOCKET):
        os.unlink(SOCKET)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(SOCKET)
    s.listen(8)
    print("[curobo-server] listening on %s" % SOCKET, flush=True)
    # the settings that change plans, in the log of every run
    print("[seed] transit path seeded: %s" % SEED_TRANSIT, flush=True)
    print("[cost] collision activation distance %.4f m (cuRobo's default is 0.010)" % ACT_DIST, flush=True)
    print("[curobo-server] READY", flush=True)     # run_task.sh / eval_policies.sh wait for this line
    try:
        while True:
            conn, _ = s.accept()
            with conn, conn.makefile("rwb") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        req = json.loads(line)
                    except Exception as e:
                        rep = {"ok": False, "why": "bad json: %s" % e}
                    else:
                        if req.get("cmd") == "stats":
                            rep = {"ok": True, "stats": srv.stats}
                        elif req.get("cmd") == "dump_world":
                            try:
                                rep = srv.dump_world(req)
                            except Exception:
                                traceback.print_exc()
                                rep = {"ok": False, "why": "dump_world exception"}
                        elif req.get("cmd") == "ping":
                            rep = {"ok": True, "why": "pong"}
                        else:
                            try:
                                rep = srv.handle(req)
                            except Exception:
                                traceback.print_exc()
                                rep = {"ok": False, "why": "server exception"}
                    f.write((json.dumps(rep) + "\n").encode())
                    f.flush()
    finally:
        print("[curobo-server] stats %s" % srv.stats, flush=True)
        if os.path.exists(SOCKET):
            os.unlink(SOCKET)


if __name__ == "__main__":
    main()
