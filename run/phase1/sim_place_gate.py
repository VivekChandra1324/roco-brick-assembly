#!/usr/bin/env python3
"""Gates 3 + 4 of the controller plan (docs/how_it_works.md) in the SIMULATOR: the full 10-phase
cycle for one brick, on every LAYER-0 brick of a task (they rest on the plate
alone, so each can be placed in a fresh scene, independent of the others).

  1  home
  2a MoveJ   home -> transit anchor above the brick           (cuRobo, empty hand)
  2b+3 MoveL anchor -> grasp                                   (servo)
  4  grip    fingers shut (force closure, Max_Force 0.1)
  5  MoveL   grasp -> +150 mm                                  (servo, brick in hand)
  6  MoveJ   -> the seat's PRE-PLACE anchor (+38.4 mm)         (cuRobo, payload attached)
     HANDSHAKE: same IK branch (j2, j4, j6) and max |dq| <= 0.1 rad, or no line
  7  MoveL   pre-place -> seat, then PRESS: down at most PRESS_MAX, stopping the
             moment BrickSim reports the brick connected to the plate
  8  open
  9  MoveL   seat -> +150 mm
  10 MoveJ   -> home

The seat: the plate centre measured in the sim (centre of the plate prim's
extent) + the brick's offset from the task file (plate_x_lift.brick_rel, checked
against real placements on Sep 21). The tool pose at the seat keeps the brick's
measured pose in the hand: T_tip_seat = T_seat @ inv(T_tip^-1 T_brick).

Usage (planner server up):
  TASK_PATH=Multiple_Tasks/tasks/type2/44 xvfb-run -a uv run bricksim ./run/phase1/sim_place_gate.py
Env: TASK_PATH, ONLY (parts), LIMIT, OUT, PRESS_MAX (0.006), TASK_MODE (1: the whole task in build order, one scene)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "curobo"))
# PRESET=v1 (Nov 25, off): fill default switches before anything reads them; KEY=VAL wins
import presets as _presets       # noqa: E402
_PRESET_APPLIED = _presets.apply_preset(os.environ)
if _PRESET_APPLIED:
    print(f"[place] PRESET {os.environ['PRESET']}: {_PRESET_APPLIED}", flush=True)
import sim_pick_gate as spg      # noqa: E402  movej / movel / hold / read_q / go_home / helpers

JOINT_NAMES, ARM, GRIP, STUD = spg.JOINT_NAMES, spg.ARM, spg.GRIP, spg.STUD
PRESS_MAX = float(os.environ.get("PRESS_MAX", "0.006"))
PRE = float(os.environ.get("CARRY_END", "0.150"))   # (legacy single value; see CARRY_HEIGHTS)
# GRASP_OVER_SUPPORT=1: hold an upper-layer brick over the studs that rest on
# the layer below, so the press pushes through the support (press_support.py)
OVER_SUPPORT = os.environ.get("GRASP_OVER_SUPPORT", "1") == "1"   # default on since Oct 31, with the gap rule
GRIP_DESCEND = float(os.environ.get("GRIP_DESCEND", "0.0"))  # m, hand descent during the close
# PRESS_MODE=guarded: touch down, re-align on the measured lateral error, then
# an admittance press holding ~1.5 N (press_control.py); "steps" = the old
# 0.5 mm position steps
PRESS_MODE = os.environ.get("PRESS_MODE", "guarded")   # default since Oct 1 (18/28 on type2/44)
PRESS_STEP = float(os.environ.get("PRESS_STEP", "0.0005"))      # m per press step
# a test-only seat shift along the seat's x axis (mm): 4 mm = half a stud, so
# the brick lands ON the studs, as the failing presses do (slip-force probe)
SEAT_OFFSET_MM = float(os.environ.get("SEAT_OFFSET_MM", "0"))
TILT_PICK_MAX = float(os.environ.get("TILT_PICK_MAX", "5.0"))   # deg; a brick tilted more is not a top-down pick
CARRY_HEIGHTS = [float(v) for v in os.environ.get("CARRY_HEIGHTS", "0.150,0.075,0.0384").split(",")]
# (Oct 1: ending it at the pre-place +38.4 mm made cuRobo refuse the goal once the
# tower stood two layers high -- the gripper's collision spheres reach the tower
# top. Ending 150 mm up and descending with MoveL mirrors the pick side.)




def same_branch(a, b):
    return all((a[k] >= 0) == (b[k] >= 0) for k in (1, 3, 5))


async def main():
    sys.stdout.reconfigure(line_buffering=True)
    run_dir = os.path.dirname(HERE)
    repo_root = os.path.dirname(run_dir)
    task_path = os.environ.get("TASK_PATH", "Multiple_Tasks/tasks/type2/44")
    tag = task_path.strip("./").replace("/", "_")
    out_dir = os.path.abspath(os.environ.get("OUT", os.path.join(
        HERE, "results", "sim_place_gate", datetime.now().strftime("%Y%m%d_%H%M%S"))))
    os.makedirs(out_dir, exist_ok=True)
    cfg_path, cfg = spg.make_cfg(repo_root, out_dir, task_path, tag)

    import bin_reach as br
    import cart_servo as cs
    import plate_opt as po
    import plate_x_lift as xl
    from env_keepout import make_env
    from rocobrick.oracle import curobo_client as cli
    import scene_builder as sb
    import press_support as ps
    import plate_frame as pf
    import press_control as pcl
    import teacher_noise as tn
    from bricksim.core import are_parts_connected, get_assembly_debug_infos
    import bricksim.core as bcore

    if not cli.available():
        print("[place] REFUSING: no planner server", flush=True)
        os._exit(2)
    env = make_env(run_dir, cfg_path, cfg)
    await env.reset()

    # COMPONENT DECOUPLING (Oct 30). DUMP_SPAWN=<file>: write every bin brick's
    # world pose right after the packer placed it, then exit. SPAWN_MAP=<file>:
    # put the bin bricks back where the FULL task's packer put them (a
    # checkpoint task has fewer bricks to pack, so the packer would move them).
    SPAWN_N = [0]

    def apply_spawn_map():
        return 0
        from isaacsim.core.prims import SingleXFormPrim
        sm = json.load(open(os.environ["SPAWN_MAP"]))
        n = 0
        for oid, path in env.to_place_placed.items():
            e = sm.get(str(oid))
            if e is None:
                continue
            SPAWN_N[0] += 1
            SingleXFormPrim(prim_path=path, name=f"spawn_{oid}_{SPAWN_N[0]}").set_world_pose(
                position=np.array(e["pos"]), orientation=np.array(e["quat_wxyz"]))
            n += 1
        print(f"[place] spawn map applied to {n} of {len(env.to_place_placed)} bin bricks", flush=True)
        return n

    apply_spawn_map()
    # RESTORE_FROM=<snapshot json> (Oct 30): restart at brick k from the exact
    # scene saved at its start: every part's pose, BrickSim's live connections
    # (export_lego -> create_connection), then the robot's joints and targets.
    SNAP = json.load(open(os.environ["RESTORE_FROM"])) if os.environ.get("RESTORE_FROM") else None
    if SNAP:
        from isaacsim.core.prims import SingleXFormPrim
        allp0 = dict(env.pre_placed_parts); allp0.update(env.to_place_placed)
        nmiss = 0
        for sid, e in SNAP["parts"].items():
            pth = allp0.get(int(sid))
            if pth != e["path"]:
                nmiss += 1
                continue
            SingleXFormPrim(prim_path=pth, name=f"restore_{sid}").set_world_pose(
                position=np.array(e["pos"]), orientation=np.array(e["quat_wxyz"]))
        nconn = 0
        for c in SNAP["export_lego"]["connections"]:
            bcore.create_connection(allp0[c["stud_id"]], int(c["stud_iface"]), allp0[c["hole_id"]],
                                    int(c["hole_iface"]), tuple(int(v) for v in c["offset"]), int(c["yaw"]))
            nconn += 1
        print(f"[place] RESTORE {os.environ['RESTORE_FROM']}: {len(SNAP['parts']) - nmiss} part poses, "
              f"{nconn} connections, {nmiss} path mismatches", flush=True)
    # BIN_RESCUE=1 (Nov 15, off): before the simulation plays, move every bin
    # brick that has NO pick anchor to the nearest free spot that has one
    # (bin_rescue.py). rec2/rec3: one bin spot (x 0.456, y 0.41-0.43) refused 36
    # of 36 picks and stopped four tasks; the packer does not know the reach.
    RESCUE = {"moved": {}, "stuck": []}
    if os.environ.get("BIN_RESCUE", "0") == "1":
        import bin_rescue as brs
        from isaacsim.core.prims import SingleXFormPrim as _SXP
        po._init_worker()
        tsz = {p_["id"]: (p_["payload"]["L"], p_["payload"]["W"]) for p_ in env.topology["parts"]}
        done = set(SNAP["placed"]) if SNAP else set()
        binb = {}
        for oid, pth in env.to_place_placed.items():
            if oid in done or oid not in tsz:
                continue
            Tr = env.get_prim_robot_T(pth)
            yw = spg.yaw_of(Tr) % 360.0
            if abs(yw - round(yw / 90.0) * 90.0) > 3.0 or spg.tilt_deg(Tr) > 5.0:
                continue                          # a disturbed brick: not a layout case
            if not brs.allowed(float(Tr[0, 3]), float(Tr[1, 3]), 0.0):
                continue                          # not in the bin area (a failed brick near the plate)
            binb[oid] = (float(Tr[0, 3]), float(Tr[1, 3]), round(yw / 90.0) * 90.0 % 360.0, tsz[oid][0], tsz[oid][1])

        def _has_anchor(x_, y_, yaw_):
            e_ = "tip_l" if y_ >= 0 else "tip_r"
            for free_ in ((False, True) if os.environ.get("FLIP_FALLBACK", "1") == "1" else (False,)):
                br.P["FLIP_FREE"] = free_
                try:
                    if any(br.chain(e_, 0.20, x_, y_, w_, 32)["ok"] for w_ in (float(yaw_), float((yaw_ + 180) % 360))):
                        return True
                finally:
                    br.P["FLIP_FREE"] = False
            return False

        mv, RESCUE["stuck"] = brs.plan(binb, _has_anchor)
        # BIN_RESCUE_PARTS=<ids> (Nov 17, off): also move these bricks, which HAVE a
        # pick anchor but no carry path from it (type2/17 part 8 at y 0.426: every
        # carry end needs L_arm_j3 to turn ~4.9 rad; cuRobo refuses). The new spot
        # must be 40 mm nearer y = 0; no other brick is moved by this pass.
        for k_f in sorted(int(v) for v in os.environ.get("BIN_RESCUE_PARTS", "").split(",") if v):
            if k_f not in binb or k_f in mv:
                continue
            sub = {j: ((mv[j][0], mv[j][1]) + binb[j][2:] if j in mv else binb[j]) for j in binb}
            x0_, y0_ = sub[k_f][0], sub[k_f][1]
            others_pos = {(round(v[0], 4), round(v[1], 4)) for j, v in sub.items() if j != k_f}

            def _ha_forced(x_, y_, yaw_, x0_=x0_, y0_=y0_, others_pos=others_pos):
                if (round(x_, 4), round(y_, 4)) in others_pos:
                    return True                   # another brick's own spot: leave it
                if abs(x_ - x0_) < 1e-6 and abs(y_ - y0_) < 1e-6:
                    return False                  # the named brick's own spot: move it
                return abs(y_) <= abs(y0_) - 0.04 and _has_anchor(x_, y_, yaw_)

            m_f, s_f = brs.plan(sub, _ha_forced)
            if k_f in m_f:
                mv[k_f] = m_f[k_f]
            else:
                RESCUE["stuck"].append(k_f)
        # BIN_CLEAR="x0,x1,y0,y1" (Nov 22, off): move the loose bricks out of this box (robot
        # frame, m) before the group layout. 68: both arms reach only the bin centre (x
        # 0.54-0.60, y -0.06..0.06); a two-arm group (DUAL_CARRY) must lie there, but loose
        # bricks and other groups filled it (g68q, g68r: no free spot)
        bc_ = [float(v) for v in os.environ.get("BIN_CLEAR", "").split(",") if v.strip()]
        if len(bc_) == 4:
            sub_c = {j: ((mv[j][0], mv[j][1]) + binb[j][2:] if j in mv else binb[j]) for j in binb}
            own_c = {(round(v[0], 4), round(v[1], 4)) for v in sub_c.values()}

            def _in_box(x_, y_):
                return bc_[0] <= x_ <= bc_[1] and bc_[2] <= y_ <= bc_[3]

            def _ha_clear(x_, y_, yaw_):
                if _in_box(x_, y_):
                    return False                  # inside the box: move it
                if (round(x_, 4), round(y_, 4)) in own_c:
                    return True                   # another brick's own spot: leave it
                return _has_anchor(x_, y_, yaw_)
            m_c, s_c = brs.plan(sub_c, _ha_clear, reach=float(os.environ.get("BIN_CLEAR_REACH", "0.16")))
            mv.update(m_c)
            RESCUE["clear"] = {"box": bc_, "moved": sorted(m_c), "stuck": s_c}
            print(f"[place] BIN_CLEAR: box {bc_}, moved {sorted(m_c)}, no spot for {s_c}", flush=True)
        for oid, (xn, yn) in mv.items():
            pth = env.to_place_placed[oid]
            Tr, Tw = env.get_prim_robot_T(pth), env.get_prim_world_T(pth)
            pw = (Tw @ np.linalg.inv(Tr)) @ np.array([xn, yn, Tr[2, 3], 1.0])
            _SXP(prim_path=pth, name=f"rescue_{oid}").set_world_pose(
                position=pw[:3], orientation=np.array(sb._quat(Tw)))
            RESCUE["moved"][oid] = {"from": [round(binb[oid][0], 3), round(binb[oid][1], 3)], "to": [xn, yn]}
        print(f"[place] BIN_RESCUE: {len(binb)} bin bricks checked, moved {RESCUE['moved']}, no spot for {RESCUE['stuck']}", flush=True)
    # TEACHER_SEED=<int> (Nov 26, off): turns on the teacher's perturbations (teacher_noise.py); each draw is
    # keyed by (seed, task, brick, RETRY_IDX, kind), so a retry of one brick does not change the others.
    TNS = {"seed": os.environ.get("TEACHER_SEED", "").strip(), "retry": int(os.environ.get("RETRY_IDX", "0") or 0)}

    def tn_rng(pid_, kind_):
        return tn.rng_for(int(TNS["seed"]), task_path, pid_, TNS["retry"], kind_)
    # BIN_NOISE_MM / BIN_NOISE_DEG (Nov 26, off; need TEACHER_SEED): move every loose bin brick by a small
    # random offset and turn before play, so the picks are not the same every run. A brick moves only if its
    # footprint then keeps BIN_NOISE_MARGIN_MM from every other bin brick and stays in the bin area.
    bn_mm, bn_deg = float(os.environ.get("BIN_NOISE_MM", "0") or 0), float(os.environ.get("BIN_NOISE_DEG", "0") or 0)
    if TNS["seed"] and (bn_mm > 0 or bn_deg > 0) and not SNAP:
        import bin_rescue as brs_n
        from isaacsim.core.prims import SingleXFormPrim as _SXPn
        tsz_n = {p_["id"]: (p_["payload"]["L"], p_["payload"]["W"]) for p_ in env.topology["parts"]}
        foot = {}
        for oid, pth in env.to_place_placed.items():
            if oid in tsz_n:
                Tr = env.get_prim_robot_T(pth)
                foot[oid] = [1000 * float(Tr[0, 3]), 1000 * float(Tr[1, 3]), spg.yaw_of(Tr) % 360.0]
        marg_n = float(os.environ.get("BIN_NOISE_MARGIN_MM", "2.0"))
        bn_log = {"moved": {}, "kept": []}
        for oid in sorted(foot):
            L_, W_ = (STUD * 1000 * v for v in tsz_n[oid])
            dx_, dy_, dw_ = tn.bin_noise(tn_rng(oid, "bin"), bn_mm, bn_deg)
            x_, y_, w_ = foot[oid][0] + dx_, foot[oid][1] + dy_, foot[oid][2] + dw_
            rect_ = tn.rect_corners(x_, y_, w_, L_, W_)
            others_ = [tn.rect_corners(*foot[j], *(STUD * 1000 * v for v in tsz_n[j])) for j in foot if j != oid]
            if not (brs_n.allowed(x_ / 1000.0, y_ / 1000.0, 0.0) and tn.clear_of_others(rect_, others_, marg_n)):
                bn_log["kept"].append(oid)
                continue
            pth = env.to_place_placed[oid]
            Tr, Tw = env.get_prim_robot_T(pth), env.get_prim_world_T(pth)
            pw = (Tw @ np.linalg.inv(Tr)) @ np.array([x_ / 1000.0, y_ / 1000.0, Tr[2, 3], 1.0])
            a_ = math.radians(dw_)
            Rz_ = np.array([[math.cos(a_), -math.sin(a_), 0.0], [math.sin(a_), math.cos(a_), 0.0], [0.0, 0.0, 1.0]])
            Tw_n = Tw.copy(); Tw_n[:3, :3] = Rz_ @ Tw[:3, :3]
            _SXPn(prim_path=pth, name=f"binnoise_{oid}").set_world_pose(position=pw[:3], orientation=np.array(sb._quat(Tw_n)))
            foot[oid] = [x_, y_, w_]
            bn_log["moved"][oid] = [round(dx_, 2), round(dy_, 2), round(dw_, 2)]
        print(f"[place] BIN_NOISE seed {TNS['seed']}: moved {len(bn_log['moved'])} (dx, dy mm, dyaw deg) {bn_log['moved']}; "
              f"kept (no clear spot) {bn_log['kept']}", flush=True)



    # PLATE_FIXED (Oct 31; DEFAULT ON since Oct 31; =0 turns it
    # off): the
    # baseplate becomes a kinematic body at its locked pose, as in BrickSim's own
    # assemble_brick env (kinematic_enabled=True). Before: a dynamic plate,
    # moved 78 mm when type2/17 broke at part 17. Set before play, after the
    # task (and any snapshot) has placed it.
    if os.environ.get("PLATE_FIXED", "1") == "1":
        from pxr import UsdPhysics
        from isaacsim.core.utils.stage import get_current_stage
        plate_prim = get_current_stage().GetPrimAtPath(env.pre_placed_parts[min(env.pre_placed_parts)])
        UsdPhysics.RigidBodyAPI(plate_prim).CreateKinematicEnabledAttr().Set(True)
        print(f"[place] PLATE_FIXED: {plate_prim.GetPath()} kinematic "
              f"{plate_prim.GetAttribute('physics:kinematicEnabled').Get()}", flush=True)
    WS = {"info": None}
    if os.environ.get("WORKSPACE_CAM") == "1":
        import workspace_camera as wcam
        WS["info"] = wcam.add(env)
    await env.play()
    await env.get_robot_ready()
    if WS["info"] is not None:
        dp, da, fx = wcam.check(env, WS["info"])
        WS["info"].update(check_pos_mm=round(1000 * dp, 2), check_deg=round(da, 3), fx_sensor=round(fx, 1))
        print(f"[place] WORKSPACE_CAM {WS['info']['prim']}: pose error {1000 * dp:.2f} mm {da:.3f} deg, "
              f"fx designed {WS['info']['f_px']:.1f} sensor {fx:.1f}", flush=True)
    if SNAP:
        dn = list(env.robot.dof_names)
        q_s = np.zeros(len(dn))
        for i, n in enumerate(SNAP["robot"]["dof_names"]):
            if n in dn:
                q_s[dn.index(n)] = SNAP["robot"]["q"][i]
        env.robot.set_joint_positions(q_s)
        env.robot.set_joint_velocities(np.zeros_like(q_s))
    # VIDEO=1: a third-person MP4 of this run (demo_record's recorder camera).
    # Every physics step goes through env.step(), so it is wrapped: every
    # VIDEO_EVERY_N steps one frame is captured SYNCHRONOUSLY -- no extra await,
    # which was the only thing that changed a run (Aug 16, type1/Y).
    VID = {"w": None, "n": 0, "frames": 0, "path": None}
    if os.environ.get("VIDEO") == "1":
        sys.path.insert(0, run_dir)
        from demo_record import PerspectiveRecorder, rgb_to_bgr, open_video_writer
        rec_cam = PerspectiveRecorder(); rec_cam.setup()
        if os.environ.get("VIDEO_VIEW", "front") == "front":
            # a centred view straight in front of the robot, looking at the plate
            # (Oct 30: the default spectator view sits at world x -0.4, off to one
            # side, so the two mirrored home poses looked different). Robot frame:
            # plate centre (0.42, 0, 0.55) = world (0, -0.18, 0.0).
            from isaacsim.core.utils.viewports import set_camera_view
            from demo_record import RECORDING_CAMERA
            set_camera_view(eye=np.array([0.0, 1.05, 0.95]), target=np.array([0.0, -0.30, 0.30]),
                            camera_prim_path=RECORDING_CAMERA)
        elif os.environ.get("VIDEO_VIEW") == "close" and SNAP:
            # a close-up of a restored scene (Oct 31): aim at the middle of the
            # placed parts VIDEO_CLOSE_PARTS (world frame, from the snapshot),
            # from VIDEO_CLOSE_OFF metres away
            from isaacsim.core.utils.viewports import set_camera_view
            from demo_record import RECORDING_CAMERA
            tgt = np.mean([SNAP["parts"][v]["pos"] for v in os.environ["VIDEO_CLOSE_PARTS"].split(",")], axis=0)
            off = np.array([float(v) for v in os.environ.get("VIDEO_CLOSE_OFF", "0.10,-0.22,0.10").split(",")])
            set_camera_view(eye=tgt + off, target=tgt, camera_prim_path=RECORDING_CAMERA)
        for _ in range(3):
            try:
                rec_cam.capture_rgb()
            except Exception:
                break
        VID["path"] = os.path.join(out_dir, "video.mp4")
        every_v = int(os.environ.get("VIDEO_EVERY_N", "6"))
        _step = env.step

        async def _step_rec():
            await _step()
            VID["n"] += 1
            if VID["n"] % every_v == 0:
                try:
                    bgr = rgb_to_bgr(rec_cam.capture_rgb())
                except Exception:
                    return
                if VID["w"] is None:
                    h, w = bgr.shape[:2]
                    VID["w"] = open_video_writer(VID["path"], w, h)
                    print(f"[place] video {w}x{h} -> {VID['path']}", flush=True)
                VID["w"].write(bgr)
                VID["frames"] += 1
        env.step = _step_rec
    # RECORD_DEMO=1 (Nov 1, off): one episode per brick for imitation learning
    # (demo_recorder.py). Every RECORD_EVERY_N physics steps (2 = 30 Hz at
    # 60 Hz physics) it stores the robot cameras (RECORD_CAMS, default all),
    # the measured and the commanded joints, the press force and the brick
    # pose (robot frame). Captured synchronously, like the video: no extra await.
    # RECORD_MASKS=1 (Nov 7, off; needs RECORD_DEMO): per recorded step, two
    # masks per camera in RECORD_MASK_CAMS (default: the workspace camera), drawn
    # from known poses with a depth test (mask_projection.py): `target` = the
    # brick being placed, `seat` = its seat footprint + the support bricks. Stored
    # as <camera>_mask_target / _mask_seat videos and their pixel counts
    # (x_<camera>_target_px, x_<camera>_seat_px in low_dim.npz).
    DEMO = {"rec": None, "q_cmd": None, "F": None, "path": None, "n": 0,
            "LW": None, "seat_T": None, "supports": [], "mask_err": 0}
    if os.environ.get("RECORD_DEMO") == "1":
        import demo_recorder as drec
        demo_cams = [c for c in os.environ.get("RECORD_CAMS", ",".join(env.cameras)).split(",") if c]
        mask_cams = []
        if os.environ.get("RECORD_MASKS") == "1":
            import mask_projection as mproj
            dflt = WS["info"]["name"] if WS["info"] is not None else ""
            mask_cams = [c for c in os.environ.get("RECORD_MASK_CAMS", dflt).split(",") if c in env.cameras]
            print(f"[place] RECORD_MASKS on cameras {mask_cams}", flush=True)
        rec_keys = demo_cams + [f"{c}_mask_{k}" for c in mask_cams for k in ("target", "seat")]
        # RECORD_CODEC=h264 (Nov 14, default mp4v as in rec1): H.264 at constant
        # quality RECORD_CRF (18) instead of MPEG-4 part 2.
        # RECORD_FULL=1 (Nov 14, off): per recorded step also the joint velocities
        # `qd` and measured joint efforts `effort` (JOINT_NAMES order), and the
        # assembly force on the brick on EVERY step (`x_force_all`; `force` stays
        # press-only). Per episode: resolution and intrinsics of every camera.
        # Read-only: no command and no physics call is added.
        rec_full = os.environ.get("RECORD_FULL") == "1"
        DEMO["rec"] = drec.DemoRecorder(os.path.join(out_dir, "demos"), rec_keys, joint_names=JOINT_NAMES,
                                        codec=os.environ.get("RECORD_CODEC", "mp4v"),
                                        crf=int(os.environ.get("RECORD_CRF", "18")))
        DEMO["full_err"] = 0

        def by_name(raw):
            raw = np.asarray(raw, float).ravel()
            v = np.zeros(len(JOINT_NAMES))
            for i, n in enumerate(JOINT_NAMES):
                if n in env.robot.dof_names:
                    v[i] = raw[env.robot.dof_names.index(n)]
            return v

        def demo_camera_info():
            out = {}
            for c in demo_cams:
                try:
                    cam = env.cameras[c]
                    out[c] = {"resolution": [int(v) for v in cam.get_resolution()],
                              "K": np.asarray(cam.get_intrinsics_matrix(), float).tolist(),
                              "prim": str(cam.prim_path)}
                except Exception as ex:
                    out[c] = {"error": f"{type(ex).__name__}: {str(ex)[:80]}"}
            return out
        DEMO["camera_info"] = demo_camera_info if rec_full else None

        def demo_masks(Tb, imgs, extra):
            for c in mask_cams:
                try:
                    cam = env.cameras[c]
                    w_c, h_c = (int(v) for v in cam.get_resolution())
                    f_c = float(np.asarray(cam.get_intrinsics_matrix())[0, 0])
                    T_c = env.get_prim_robot_T(cam.prim_path)
                    T_c[:3, :3] = T_c[:3, :3] @ np.diag([1.0, -1.0, -1.0])     # USD -> OpenCV
                    depth = cam.get_depth()
                    depth = None if depth is None or np.size(depth) != w_c * h_c else depth
                    t, s = mproj.masks(T_c, f_c, w_c, h_c, Tb if DEMO["path"] else None, DEMO["LW"],
                                       T_seat=DEMO["seat_T"], support_list=DEMO["supports"], depth=depth)
                    imgs[f"{c}_mask_target"] = np.repeat(t[..., None], 3, axis=2)
                    imgs[f"{c}_mask_seat"] = np.repeat(s[..., None], 3, axis=2)
                    extra[f"{c}_target_px"] = int((t > 0).sum())
                    extra[f"{c}_seat_px"] = int((s > 0).sum())
                except Exception as ex:
                    DEMO["mask_err"] += 1
                    if DEMO["mask_err"] <= 3:
                        print(f"[place] RECORD_MASKS {c}: {type(ex).__name__}: {str(ex)[:120]}", flush=True)
        every_d = int(os.environ.get("RECORD_EVERY_N", "2"))
        _apply0 = spg.apply

        def _apply_demo(env_, q_cmd):
            DEMO["q_cmd"] = np.array(q_cmd, float).copy()
            _apply0(env_, q_cmd)
        spg.apply = _apply_demo
        _step_d = env.step

        async def _step_demo():
            await _step_d()
            DEMO["n"] += 1
            if DEMO["rec"].ep is None or DEMO["n"] % every_d:
                return
            imgs = {}
            for c in demo_cams:
                try:
                    imgs[c] = env.cameras[c].get_rgb()
                except Exception:
                    imgs[c] = None
            Tb = env.get_prim_robot_T(DEMO["path"]) if DEMO["path"] else np.full((4, 4), np.nan)
            extra = {}
            if mask_cams:
                demo_masks(Tb, imgs, extra)
            arrays = None
            if rec_full:
                try:
                    arrays = {"qd": by_name(env.robot.get_joint_velocities()),
                              "effort": by_name(env.robot.get_measured_joint_efforts())}
                    extra["force_all"] = DEMO["F"] if DEMO["F"] is not None else max(
                        (abs(float(d.projected_force)) for d in get_assembly_debug_infos()
                         if d.hole_path == DEMO["path"]), default=0.0)
                except Exception as ex:
                    DEMO["full_err"] += 1
                    if DEMO["full_err"] <= 3:
                        print(f"[place] RECORD_FULL: {type(ex).__name__}: {str(ex)[:120]}", flush=True)
            DEMO["rec"].step(DEMO["n"], spg.read_q(env), DEMO["q_cmd"], DEMO["F"], Tb, imgs, extra, arrays)
            DEMO["F"] = None
        env.step = _step_demo
        print(f"[place] RECORD_DEMO: cameras {demo_cams}, every {every_d} steps", flush=True)

    # POLICY_CKPT=<checkpoint dir> (Nov 29, off): a trained policy (run/hpc/train_policy.py, ACT or Diffusion)
    # drives Segment B: from the hand-over pose to first contact, the part it was trained on. The controller does
    # the pick, the carry, the hand-over pose and the press, as for the data. Needs the recording flags of the
    # data (RECORD_DEMO=1 RECORD_MASKS=1 with the workspace camera: the masks dim the workspace image) and the
    # hand-over (TEACHER_SEED, HANDOVER_NOISE_MM). Observation built as to_lerobot.py (policy_runner.py).
    # One action per recorded row (RECORD_EVERY_N physics steps), until the tip reaches the commanded seat pose
    # (POLICY_TOL_MM, 1.0), BrickSim reports contact force (POLICY_CONTACT_N, 0.05), the tip stalls, the
    # structure guard fires, or POLICY_MAX_ROWS (300). Per brick: rec["policy"].
    POL = {"on": False}
    if os.environ.get("POLICY_CKPT"):
        if DEMO["rec"] is None or not WS["info"] or WS["info"]["name"] not in mask_cams:
            print("[place] REFUSING POLICY_CKPT: needs RECORD_DEMO=1 RECORD_MASKS=1 on the workspace camera", flush=True)
            os._exit(3)
        import policy_runner as prun
        POL.update(on=True, ckpt=os.environ["POLICY_CKPT"], policy=prun.Policy(os.environ["POLICY_CKPT"]),
                   kin=prun.Kinematics(), every=every_d, ws=WS["info"]["name"],
                   max_rows=int(os.environ.get("POLICY_MAX_ROWS", "300")),
                   tol=float(os.environ.get("POLICY_TOL_MM", "1.0")) / 1000.0,
                   f_contact=float(os.environ.get("POLICY_CONTACT_N", "0.05")))
        print(f"[place] POLICY_CKPT {POL['ckpt']}: {prun.describe(POL['ckpt'])}", flush=True)

        async def policy_segment_b(ee_p, path_p, T_goal, T_pick_p, guard_p, seed_p=None):
            """The policy from the current (hand-over) pose to first contact. -> (ok, why, info)"""
            pol, kin = POL["policy"], POL["kin"]
            pol.reset(seed_p)
            arm_s = 1.0 if ee_p == "tip_r" else -1.0
            info = {"rows": 0, "end": "max_rows", "seed": seed_p}
            t_p, tips, last = time.time(), [], None
            n_inf0, t_inf0 = pol.n_calls, pol.t_infer
            for i_p in range(POL["max_rows"]):
                q_p = spg.read_q(env)
                T_tip_p = kin.tip(JOINT_NAMES, q_p, ee_p)
                raw = {c: env.cameras[c].get_rgb() for c in prun.CAMS.values()}
                imgs_m, extra_m = {}, {}
                demo_masks(env.get_prim_robot_T(path_p), imgs_m, extra_m)
                images = prun.frame_images(raw, imgs_m.get(f"{POL['ws']}_mask_target"),
                                           imgs_m.get(f"{POL['ws']}_mask_seat"))
                a_p = pol.act(prun.observation(q_p, 0.0, T_tip_p, T_goal, T_pick_p, arm_s, images))
                spg.apply(env, a_p)
                for _ in range(POL["every"]):
                    await env.step()
                info["rows"] = i_p + 1
                T_now = kin.tip(JOINT_NAMES, spg.read_q(env), ee_p)
                last = prun.target_vector(T_now, T_goal)
                tips.append(T_now[:3, 3].copy())
                F_p = max((abs(float(x.projected_force)) for x in get_assembly_debug_infos() if x.hole_path == path_p),
                          default=0.0)
                if guard_p is not None:
                    gw = guard_p()
                    if gw:
                        info.update(end="guard", why=gw)
                        break
                if max(abs(last[0]), abs(last[1]), abs(last[2])) <= POL["tol"]:
                    info["end"] = "reached"
                    break
                if F_p >= POL["f_contact"]:
                    info.update(end="contact", force_N=round(F_p, 4))
                    break
                if i_p >= 30 and 1000.0 * float(np.linalg.norm(tips[-1] - tips[-16])) < 0.1:
                    info["end"] = "stall"
                    break
            info.update(seconds=round(time.time() - t_p, 2),
                        infer_ms=round(1000.0 * (pol.t_infer - t_inf0) / max(1, pol.n_calls - n_inf0), 1),
                        end_tip_to_seat_mm=None if last is None else [round(1000.0 * float(x), 2) for x in last[:3]],
                        end_yaw_deg=None if last is None else round(math.degrees(math.atan2(last[3], last[4])), 2))
            print(f"[policy] segment B: {info}", flush=True)
            if info["end"] == "guard":
                return False, info["why"], info
            return True, "", info

    def demo_phase(name):
        if DEMO["rec"] is not None:
            DEMO["rec"].phase(name)

    # PRESS_LOG=1 (Nov 7, log only): from the start of the descent to the release,
    # every PRESS_LOG_EVERY steps one row: press force, brick height over the
    # seat, the brick's motion IN THE HAND since the grasp (slide mm and turn deg,
    # tip frame), the jaw (command, driven and passive angle, both efforts) and
    # the grip drive's force limit. Question: why do bricks slide up in the jaws
    # before 1 N (drive below its cap? friction? roll on the pads? passive jaw?).
    # Reads only; written to press_log_part<k>.json + rec["press_log"].
    PLOG = {"on": False, "rows": [], "n": 0, "fn": None, "err": None}
    PLOG_COLS = ["step", "F_N", "seat_dz_mm", "slide_x_mm", "slide_y_mm", "slide_z_mm",
                 "turn_x_deg", "turn_y_deg", "turn_z_deg", "jaw_cmd", "jaw_q", "jaw_q_passive",
                 "effort", "effort_passive", "max_force"]

    def plog_finish(pid_, rec_):
        """Stop the press log, write it, and put a summary in the place record."""
        if not PLOG["on"] and not PLOG["rows"]:
            return
        PLOG["on"] = False
        rows_ = PLOG["rows"]
        with open(os.path.join(out_dir, f"press_log_part{pid_}.json"), "w") as f_:
            json.dump({"cols": PLOG_COLS, "rows": rows_, "err": PLOG["err"]}, f_)
        if rows_:
            a = np.array(rows_, float)
            c = {n: a[:, i] for i, n in enumerate(PLOG_COLS)}
            touch = c["F_N"] > 0.05
            sel = touch if touch.any() else np.ones(len(a), bool)
            i1 = int(np.argmax(np.abs(c["slide_z_mm"]) > 1.0)) if (np.abs(c["slide_z_mm"]) > 1.0).any() else None
            rec_["press_log"] = {
                "rows": len(a), "F_max": round(float(c["F_N"].max()), 3),
                "slide_max_mm": [round(float(np.abs(c[k]).max()), 2) for k in ("slide_x_mm", "slide_y_mm", "slide_z_mm")],
                "turn_max_deg": [round(float(np.abs(c[k]).max()), 2) for k in ("turn_x_deg", "turn_y_deg", "turn_z_deg")],
                "slide_z_over_1mm_at": None if i1 is None else {"step": int(c["step"][i1]), "F_N": round(float(c["F_N"][i1]), 3),
                                                                  "seat_dz_mm": round(float(c["seat_dz_mm"][i1]), 2)},
                "in_contact": {"effort_median": round(float(np.median(c["effort"][sel])), 4),
                               "effort_max": round(float(np.abs(c["effort"][sel]).max()), 4),
                               "max_force_max": round(float(np.nanmax(c["max_force"][sel])), 3),
                               "jaw_err_median": round(float(np.nanmedian((c["jaw_q"] - c["jaw_cmd"])[sel])), 4),
                               "passive_minus_driven_max": round(float(np.abs(c["jaw_q_passive"] - c["jaw_q"])[sel].max()), 4)},
                "err": PLOG["err"]}
        PLOG.update(rows=[], n=0, fn=None, err=None)

    def vt():
        # the time in the video (s) at this moment: one frame per VIDEO_EVERY_N
        # physics steps, played at 30 fps
        return round(VID["frames"] / 30.0, 1)
    po._init_worker()
    r = env.robot_pin
    home = np.array(cfg["Robot_Config"]["Joint_Home_Position"], float)
    # joints that are not moving hold their COMMANDED value (spg.TARGET);
    # HOLD_TARGETS=0 restores the old measured-value commands
    spg.TARGET["on"] = os.environ.get("HOLD_TARGETS", "1") == "1"
    spg.TARGET["q"] = home.copy()
    if SNAP and SNAP.get("target_q") is not None:
        spg.TARGET["q"] = np.array(SNAP["target_q"])
        await spg.hold(env, spg.TARGET["q"].copy(), 30)
        allp1 = dict(env.pre_placed_parts); allp1.update(env.to_place_placed)
        dmax, dmax_id = 0.0, None
        for sid, e in SNAP["parts"].items():
            d = 1000 * float(np.linalg.norm(env.get_prim_world_T(allp1[int(sid)])[:3, 3] - np.array(e["pos"])))
            if d > dmax:
                dmax, dmax_id = d, sid
        dn = list(env.robot.dof_names); qn = env.robot.get_joint_positions()
        jmax = max(abs(float(qn[dn.index(n)]) - SNAP["robot"]["q"][i]) for i, n in enumerate(SNAP["robot"]["dof_names"]) if n in dn)
        print(f"[place] RESTORE check after 30 steps: parts max {dmax:.3f} mm (part {dmax_id}), joints max {jmax:.4f} rad", flush=True)
    # The lift stays LIVE inside a brick: the pick was tuned on a sinking lift
    # (it closes while the hand sinks ~2.4 mm), and three attempts to pick with
    # the lift held failed (Oct 1). LIFT_REANCHOR raises it back to home at the
    # start of every brick, so the drift cannot add up over a task.
    # Default since Oct 1 (later): the lift is HELD (HOLD_EXCLUDE empty). With
    # the old position press a held lift lost (4-6/28) because the sinking
    # lift was the press force; with the guarded press + grip servo it is the
    # best measured cell (type2/44 18/28). HOLD_EXCLUDE=Lift restores the
    # live lift.
    os.environ.setdefault("HOLD_EXCLUDE", "")
    reanchor = os.environ.get("LIFT_REANCHOR", "1") == "1"
    size = {p["id"]: (p["payload"]["L"], p["payload"]["W"]) for p in env.topology["parts"]}

    def _via(ee, q_arm):
        q = r.home_q.copy()
        q[[JOINT_NAMES.index(n) for n in ARM[ee]]] = q_arm
        T = r.FK(q, [ee])[ee].copy()
        T[2, 3] += 0.10
        sol, _ = xl._solve(ee, 0.20, T, 8, f"VIA,{ee}", warm=np.asarray(q_arm, float))
        return None if sol is None else sol[0]
    spg.VIA = _via

    # TASK_MODE=1: the whole task in build order (layer by layer), one scene, no
    # reset -- each brick snaps onto the plate OR onto bricks placed before it
    task_mode = os.environ.get("TASK_MODE", "0") == "1"
    ck_path = os.path.join(task_path, "checkpoint.json")
    CK = json.load(open(ck_path)) if os.path.exists(ck_path) else None
    if CK:
        # structure_goal is the full structure, so the seats are the full task's
        allb = {q["part"]: q for q in xl.load_bricks("Multiple_Tasks/tasks/" + CK["task"])}
        print(f"[place] CHECKPOINT {CK['task']} part {CK['part']}, pre-built {CK['start_parts']}", flush=True)
    else:
        allb = {q["part"]: q for q in xl.load_bricks(task_path)}
    seats = allb if task_mode else {k: q for k, q in allb.items() if q["layer"] == 0}
    if CK:
        seats = {k: q for k, q in seats.items() if k not in CK["start_parts"]}
    parts = sorted(seats, key=lambda k: (seats[k]["layer"], k))
    if os.environ.get("ORDER", "gripper") == "gripper":      # default since Oct 1
        # within a layer, place a brick while its finger zones are still empty
        import build_order as bo
        tsize = {p["id"]: (p["payload"]["L"], p["payload"]["W"]) for p in env.topology["parts"]}
        parts = bo.gripper_order({k: seats[k] for k in parts}, tsize)
        # ORDER_FREE=1 (Nov 15, off): also avoid placing a brick between two end
        # neighbours (bricks have no clearance; build_order.free_space_order)
        if os.environ.get("ORDER_FREE", "0") == "1":
            base_o = parts
            parts = bo.free_space_order({k: seats[k] for k in parts}, tsize)
            print(f"[place] ORDER_FREE: boxed {bo.boxed(base_o, seats, tsize)} -> {bo.boxed(parts, seats, tsize)}, "
                  f"clashes {bo.clashes(base_o, seats, tsize)} -> {bo.clashes(parts, seats, tsize)}", flush=True)
        print(f"[place] gripper order {parts}; clashes {bo.clashes(sorted(seats, key=lambda k: (seats[k]['layer'], k)), seats, tsize)} -> {bo.clashes(parts, seats, tsize)}", flush=True)
    if os.environ.get("ONLY"):
        parts = [int(v) for v in os.environ["ONLY"].split(",")]
    if SNAP:
        parts = list(SNAP["parts_order"])[SNAP["index"]:]
        if os.environ.get("ONLY"):                            # a different order from here
            parts = [int(v) for v in os.environ["ONLY"].split(",")]
        print(f"[place] RESTORE: continuing at part {parts[0]}, then {parts[1:]}", flush=True)
    bel_g = {}
    for c_ in env.topology["connections"]:
        bel_g.setdefault(c_["hole_id"], set()).add(c_["stud_id"])
    trials = int(os.environ.get("TRIALS", "1"))
    if trials > 1:
        parts = parts * trials                    # each trial starts from a fresh scene
    print(f"[place] {task_path}: {len(parts)} layer-0 bricks", flush=True)

    # The plate box is measured ONCE, on the clean plate, then moved only by
    # the plate prim's own displacement (knocks). Oct 1, type2/143: after a
    # brick joined the plate's assembly, the measured extent became a
    # 0.10 x 0.26 x 0.25 m box inside the robot, and every plan after it was
    # "start IN COLLISION" (25 refusals, 27 hard resets).
    plate_path0 = env.pre_placed_parts[min(env.pre_placed_parts)]
    PB = {"mn": None, "mx": None, "T0": None}

    # Oct 1 (later): the box and every seat now follow the plate's FULL motion
    # (position and rotation, plate_frame.py), not its translation only.
    def plate_now():
        T = env.get_prim_robot_T(plate_path0)
        if PB["mn"] is None:
            PB["mn"], PB["mx"] = sb.measured_extent(env, plate_path0)
            PB["T0"] = T.copy()
        return T

    def world_now(exclude):
        Tp = plate_now()
        c, Rb, dims = pf.box_now(Tp, PB["T0"], PB["mn"], PB["mx"])
        Tb = np.eye(4); Tb[:3, :3] = Rb
        w = [{"name": "base_plate", "pose": [float(c[0]), float(c[1]), float(c[2])] + [float(v) for v in sb._quat(Tb)],
              "dims": [float(v) for v in dims]}]
        allp = dict(env.to_place_placed)
        allp.update({k: v for k, v in env.pre_placed_parts.items() if k != min(env.pre_placed_parts)})
        for oid, path in allp.items():
            if oid == exclude:
                continue
            T = env.get_prim_robot_T(path)
            L, W = size[oid]
            w.append({"name": f"brick_{oid}", "pose": [float(T[0, 3]), float(T[1, 3]),
                                                        float(T[2, 3] + sb.BRICK_H / 2)] + [float(v) for v in sb._quat(T)],
                      "dims": [max(L * STUD - sb.OBSTACLE_PAD, 1e-3), max(W * STUD - sb.OBSTACLE_PAD, 1e-3), sb.BRICK_H]})
        return w

    GRIP_PATHS = {"tip_l": "/World/Robot/L_ee_link/joints/L_gripper_joint",
                  "tip_r": "/World/Robot/R_ee_link/joints/R_gripper_joint"}

    def set_grip_max(e, v):
        from isaacsim.core.utils.stage import get_current_stage
        get_current_stage().GetPrimAtPath(GRIP_PATHS[e]).GetAttribute(
            "drive:angular:physics:maxForce").Set(float(v))

    def grip_sample(e, q_cmd_g):
        # the active gripper: measured angle, command, and the drive's measured
        # effort (the squeeze torque), from the articulation
        dn = env.robot.dof_names.index(GRIP[e])
        q = float(spg.read_q(env)[JOINT_NAMES.index(GRIP[e])])
        eff = float(np.asarray(env.robot.get_measured_joint_efforts())[dn])
        return q, float(q_cmd_g), eff

    FI = JOINT_NAMES.index("torso_flip")

    async def ramp_flip(target, rate=0.08):
        # the torso pitch, slowly (URDF speed limit 0.1 rad/s); every other
        # joint keeps its commanded target
        q = (spg.TARGET["q"] if spg.TARGET["q"] is not None else spg.read_q(env)).copy()
        cur = float(q[FI])
        n = int(abs(target - cur) / (rate * spg.DT)) + 1
        for i in range(1, n + 1):
            q[FI] = cur + (target - cur) * i / n
            spg.apply(env, q); await env.step()
        await spg.hold(env, q, 30)

    rows = []
    CYCLE = {"direct": bool(SNAP.get("cycle_direct")) if SNAP else False}   # the arm starts this brick from its last retreat
    SCENE = {"broken": False}
    placed = []                                   # part ids snapped so far (task mode)
    prebuilt = [k for k in env.pre_placed_parts if k != min(env.pre_placed_parts)]
    placed.extend(prebuilt)                       # a checkpoint task's pre-built bricks
    if SNAP:
        placed[:] = list(SNAP["placed"])
        if SNAP.get("plate_box"):
            # the ORIGINAL run's plate reference, so seats follow the plate's
            # motion since that run's start (a knock before brick k included)
            PB["mn"], PB["mx"] = np.array(SNAP["plate_box"]["mn"]), np.array(SNAP["plate_box"]["mx"])
            PB["T0"] = np.array(SNAP["plate_box"]["T0"])

    def part_path(k):
        return env.to_place_placed[k] if k in env.to_place_placed else env.pre_placed_parts[k]

    def connected_any(pth):
        plate_p = env.pre_placed_parts[min(env.pre_placed_parts)]
        others = [plate_p] + [part_path(k) for k in placed]
        return any(are_parts_connected(pth, o) for o in others)

    # SNAPSHOT=1 (Oct 30): the full state at the START of every brick, so brick
    # k can be restarted from the exact scene after brick k-1 (robomimic /
    # Isaac Lab practice: save the sim state, reset_to it). Stored as
    # <out>/snapshots/before_part<k>.json.
    def take_snapshot(bi_, pid_, order=None, name=None):
        if os.environ.get("SNAPSHOT") != "1":
            return
        os.makedirs(os.path.join(out_dir, "snapshots"), exist_ok=True)
        snap = {"task_path": task_path, "settings": {k: v for k, v in os.environ.items() if k.isupper()
                    and k not in ("PATH", "HOME", "PWD", "OLDPWD", "SHELL", "USER", "LOGNAME", "TERM")
                    and not k.startswith(("LS_", "XDG_", "SSH_", "LC_", "DBUS", "DISPLAY"))},
                "index": bi_, "part": pid_, "parts_order": parts if order is None else order, "placed": list(placed),
                "cycle_direct": bool(CYCLE.get("direct")),
                "robot": {"dof_names": list(env.robot.dof_names),
                          "q": [float(v) for v in env.robot.get_joint_positions()],
                          "qd": [float(v) for v in env.robot.get_joint_velocities()]},
                "target_q": None if spg.TARGET["q"] is None else [float(v) for v in spg.TARGET["q"]],
                "parts": {}, "plate_box": None if PB["mn"] is None else
                {"mn": [float(v) for v in PB["mn"]], "mx": [float(v) for v in PB["mx"]], "T0": np.asarray(PB["T0"]).tolist()}}
        for oid, pth in list(env.pre_placed_parts.items()) + list(env.to_place_placed.items()):
            Tw = env.get_prim_world_T(pth)
            snap["parts"][str(oid)] = {"path": pth, "pos": [float(v) for v in Tw[:3, 3]],
                                       "quat_wxyz": [float(v) for v in sb._quat(Tw)]}
        try:
            snap["export_lego"] = bcore.export_lego(-1)
        except Exception as ex:
            snap["export_lego_error"] = str(ex)[:200]
        try:
            snap["assembled"] = [{"stud_path": c.stud_path, "hole_path": c.hole_path, "stud_if": c.stud_ifid,
                                  "hole_if": c.hole_ifid, "offset": list(c.offset), "yaw": c.yaw,
                                  "conn_path": c.conn_path} for c in bcore.get_assembled_connections(False)]
            snap["disassembled"] = [{"stud_path": c.stud_path, "hole_path": c.hole_path, "conn_path": c.conn_path}
                                    for c in bcore.get_disassembled_connections(False)]
        except Exception as ex:
            snap["connections_error"] = str(ex)[:200]
        with open(os.path.join(out_dir, "snapshots", name or f"before_part{pid_}.json"), "w") as f:
            json.dump(snap, f, default=str)




    for bi, pid in enumerate(parts):
        if bi > 0 and (not task_mode or trials > 1):
            await env.reset(); apply_spawn_map(); await env.play(); await env.get_robot_ready()
            spg.TARGET["q"] = home.copy()
            placed[:] = list(prebuilt)
            PB["mn"] = None                       # re-measure the plate in the fresh scene
        take_snapshot(bi, pid)
        path = env.to_place_placed[pid]
        T_b = env.get_prim_robot_T(path)
        x, y, z = (float(v) for v in T_b[:3, 3])
        # the brick's MEASURED yaw (Oct 1: in one shared scene, earlier bricks
        # knock their neighbours; rounding to 90 deg aimed the jaws at a turned
        # brick). PICK_YAW=round90 keeps the old rule.
        if os.environ.get("PICK_YAW", "measured") == "round90":
            yaw = int(round(spg.yaw_of(T_b) / 90.0)) * 90 % 360
        else:
            # an undisturbed brick (within 3 deg of the grid) keeps the exact
            # grid yaw: the anchor IK is seeded from the yaw, and 359.99 vs 0
            # gave a different solution that failed its lift (Oct 1, type2/18)
            yaw = spg.yaw_of(T_b) % 360.0
            y90 = round(yaw / 90.0) * 90.0
            if abs(yaw - y90) <= 3.0:
                yaw = y90 % 360.0
        tilt_pick = spg.tilt_deg(T_b)
        ee = "tip_l" if y >= 0 else "tip_r"
        q_now = spg.read_q(env)
        rec_lift = round(float(q_now[0]), 4)
        if spg.TARGET["q"] is not None and abs(float(spg.TARGET["q"][FI]) - home[FI]) > 0.005:
            await ramp_flip(float(home[FI]))      # a failed flip-fallback brick left the torso tilted
        if reanchor and spg.TARGET["on"]:
            qc = spg.TARGET["q"].copy() if spg.TARGET["q"] is not None else q_now.copy()
            qc[0] = home[0]
            await spg.hold(env, qc, 60)
            q_now = spg.read_q(env)
        rec = {"video_s": {"start": vt()}, "lift_at_start": rec_lift, "lift_after_reanchor": round(float(q_now[0]), 4), "part": pid, "brick_xy": [round(x, 3), round(y, 3)], "arm": ee, "LW": list(size[pid]),
               "pick_yaw": round(yaw, 1), "pick_tilt_deg": round(tilt_pick, 1)}
        if pid in RESCUE["moved"]:
            rec["bin_rescue"] = RESCUE["moved"][pid]
        hang = None                               # HANG_PUSHUP plan of this brick (below)
        # SUPPORT_CHECK=1 (Nov 14, off): do not attempt a brick that nothing holds
        # from below. "hanging": no brick of the task lies under it (it hangs under
        # a later brick; a press from above cannot place it). "support not placed":
        # the bricks that should hold it failed. Before: the press went 6 mm into
        # empty space and left a loose brick in the structure (rec1: type2/C part
        # 8, and 8 of the 12 cascade failures). The brick stays in the bin.
        if os.environ.get("SUPPORT_CHECK", "0") == "1" and task_mode and seats[pid]["layer"] >= 1:
            lay = seats[pid]["layer"] - 1
            goal_below = [allb[k] for k in allb if allb[k]["layer"] == lay]
            n_goal = ps.supported_studs(seats[pid], *size[pid], goal_below, size)
            n_now = ps.supported_studs(seats[pid], *size[pid], [b for b in goal_below if b["part"] in placed], size)
            rec["support_studs"] = [n_now, n_goal, size[pid][0] * size[pid][1]]
            if n_now == 0 and hang is None:
                miss = sorted(b["part"] for b in goal_below if b["part"] not in placed
                              and ps.supported_studs(seats[pid], *size[pid], [b], size) > 0)
                rec.update(ok=False, stage="0_unsupported", layer=seats[pid]["layer"], secs=0.0,
                           reason="hanging: no brick of the task under it" if n_goal == 0
                           else f"support not placed: parts {miss}")
                rec["video_s"]["end"] = vt()
                rows.append(rec)
                print("[place]", rec, flush=True)
                continue
        if DEMO["rec"] is not None:
            DEMO.update(path=path, LW=tuple(size[pid]), seat_T=None, supports=[])
            if POL["on"]:
                POL["T_b0"] = env.get_prim_robot_T(path)     # the brick's start pose (T_pick, as brick_T[0])
            DEMO["rec"].start({"task": task_path, "part": pid, "brick_index": bi, "LW": list(size[pid]),
                               "layer": seats[pid]["layer"], "brick_xy": rec["brick_xy"],
                               "pick_yaw": rec["pick_yaw"], "placed_before": list(placed),
                               "run_dir": out_dir, "video_s_start": rec["video_s"]["start"],
                               "workspace_camera": None if WS["info"] is None else
                               {k: v for k, v in WS["info"].items() if k != "name"},
                               **({"camera_info": DEMO["camera_info"]()} if DEMO.get("camera_info") else {})})
        t0 = time.time()
        try:
            arm = cs.ArmModel(r, ee, ARM[ee])
            idx = [JOINT_NAMES.index(n) for n in ARM[ee]]
            if tilt_pick > TILT_PICK_MAX:
                rec.update(ok=False, stage="pick_check", reason=f"brick tilted {tilt_pick:.1f} deg (disturbed)"); raise StopIteration
            if not (0.24 <= x <= 0.66 and -0.45 <= y <= 0.45):
                rec.update(ok=False, stage="pick_check", reason="brick outside the bin (disturbed)"); raise StopIteration
            # ---- the seat (plate centre measured + the task's offset)
            Tp = plate_now()
            Dp = pf.plate_motion(Tp, PB["T0"])
            rec["plate_shift_mm"] = round(1000 * float(np.linalg.norm(Dp[:3, 3])), 2)
            rec["plate_turn_deg"] = round(math.degrees(np.linalg.norm(cs.rot_log(Dp[:3, :3]))), 3)
            if np.linalg.norm(Dp[:3, 3]) > 0.05 or rec["plate_turn_deg"] > 5.0:
                # not a knock: the physics blew up (Oct 1, type2/143 part 12: a
                # 6 mm position press into a finger jam threw the plate away and
                # every later brick failed on a plate 500 m to 171 km off)
                rec.update(ok=False, stage="scene_broken", reason=f"plate moved {rec['plate_shift_mm']:.0f} mm")
                SCENE["broken"] = True
                raise StopIteration
            ext_now = sb.measured_extent(env, plate_path0)
            rec["plate_extent_grew_mm"] = round(1000 * float(np.abs((ext_now[1] - ext_now[0]) - (PB["mx"] - PB["mn"])).max()), 1)
            st = seats[pid]
            pc0 = (PB["mn"] + PB["mx"]) / 2
            T_seat_w = pf.seat_now(Tp, PB["T0"], pc0, st)
            T_seat_true = T_seat_w.copy()          # the real seat (the offset is a test aim error)
            if DEMO["rec"] is not None and DEMO["rec"].ep is not None:
                DEMO["seat_T"] = T_seat_true.copy()
                if mask_cams:
                    # the bricks under the seat (BrickCraft's "reference" bricks)
                    pl = {k: (env.get_prim_robot_T(part_path(k)), *size[k]) for k in placed if k in size}
                    sids = mproj.supports(T_seat_true, *size[pid], pl)
                    DEMO["supports"] = [pl[k] for k in sids]
                    DEMO["rec"].ep["meta"]["support_parts"] = sids
            seat_xyz = T_seat_w[:3, 3].copy()
            seat_yaw = pf.yaw_deg(T_seat_w)
            # GRASP_DZ_UPPER (Oct 30): pinch an upper-layer brick higher, so the
            # finger pads (which reach ~1 mm above the brick's bottom) stay above
            # the 1.8 mm studs of a WIDER support brick below (type2/17 part 12:
            # a 1-wide brick on 2-wide supports stopped 1.7 mm high, pads on studs)
            gdz = spg.GRASP_DZ + (float(os.environ.get("GRASP_DZ_UPPER", "0")) if st["layer"] >= 1 else 0.0)
            # FINGER_LOWER_DZ (Oct 31; DEFAULT 0.003 since Oct 31, with the fixed
            # plate: type2/18 part 3 needs it; =0 turns it off): pinch higher by this much ONLY when a
            # placed brick one layer below has a stud in a finger zone (E0: the
            # pad pushed type2/17 part 1 with 3.5 N; 3 mm higher, no contact
            # for the first 2.8 mm of the press). Logged even when off.
            if st["layer"] >= 1:
                import build_order as bo
                rec["finger_zone_lower"] = bo.lower_zone(
                    st, size[pid], [allb[j] for j in placed if j in allb], size)
                # FINGER_LOWER_MIN_L (studs, Nov 1; 0 = every brick): only bricks
                # this long get the higher pinch (2-stud bricks slipped with it)
                if bo.raise_pinch(size[pid], rec["finger_zone_lower"],
                                  int(os.environ.get("FINGER_LOWER_MIN_L", "3"))):
                    gdz += float(os.environ.get("FINGER_LOWER_DZ", "0.003"))
            rec["grasp_dz_mm"] = round(1000 * gdz, 2)
            # ---- ARM CHOICE by feasibility (ARM_CHOICE=feasible; Oct 30). Outside
            # the shared zone only one arm reaches (left y >= -0.20, right
            # y <= +0.20). Inside it, the y sign was the only rule; now both arms
            # are checked offline: a pick anchor (either jaw yaw) AND a place
            # posture at the seat (either 180-deg variant). Keep the arm whose
            # worse of the two joint margins is larger.
            if os.environ.get('ARM_CHOICE', 'sign') == 'feasible' and abs(y) <= 0.2:
                br.P["FLIP_FREE"] = False
                scores = {}
                for e in ("tip_l", "tip_r"):
                    pm = [c_["margin"] for yw_ in (float(yaw), float((yaw + 180) % 360))
                          for c_ in [br.chain(e, 0.20, x, y, yw_, 32)] if c_["ok"] and c_.get("margin") is not None]
                    zt = seat_xyz[2] + br.GRASP_H + gdz
                    sm = []
                    for extra in (0.0, 180.0):
                        sol_, _ = xl._solve(e, 0.20, xl._target(seat_xyz[0], seat_xyz[1], zt, seat_yaw + extra),
                                            32, f"ARMSEAT,{e},{pid},{extra}")
                        if sol_ is not None:
                            sm.append(sol_[1])
                    scores[e] = (min(max(pm), max(sm)) if pm and sm else None,
                                 round(max(pm), 3) if pm else None, round(max(sm), 3) if sm else None)
                feas = {e: v for e, v in scores.items() if v[0] is not None}
                rec["arm_choice"] = {e: list(v) for e, v in scores.items()}
                if feas:
                    best = max(feas, key=lambda e: feas[e][0])
                    if best != ee:
                        ee = best
                        arm = cs.ArmModel(r, ee, ARM[ee])
                        idx = [JOINT_NAMES.index(n) for n in ARM[ee]]
                        rec["arm"] = ee
                        rec["arm_switched"] = True
            # ---- where to hold the brick: its centre, or over its support
            extra_fixed, u_g = None, 0.0
            if OVER_SUPPORT:
                below = [allb[k] for k in allb if allb[k]["layer"] == st["layer"] - 1]
                # GRASP_OVER_SUPPORT_GAP (m, Oct 31): shift only a brick whose centre
                # is more than this outside its supported studs (0 = every brick)
                d_s = ps.support_offset(st, *size[pid], below, size,
                                        min_gap=float(os.environ.get("GRASP_OVER_SUPPORT_GAP", "0.008")))
                if d_s != 0.0:
                    extra_fixed = ps.seat_variant(seat_yaw, yaw)
                    u_g = d_s if extra_fixed == 0.0 else -d_s
                    a_b = math.radians(yaw)
                    x, y = x + math.cos(a_b) * u_g, y + math.sin(a_b) * u_g
                rec["grasp_offset_mm"] = round(1000 * u_g, 1)
            if hang is not None:
                # HANG_PUSHUP: hold the brick by its open end (the pads stay off
                # the holder above); the shift is along the seat's local x
                extra_fixed = ps.seat_variant(seat_yaw, yaw)
                d_h = hang["sign"] * hang["grasp_m"]
                u_g = d_h if extra_fixed == 0.0 else -d_h
                a_b = math.radians(yaw)
                x, y = x + math.cos(a_b) * u_g, y + math.sin(a_b) * u_g
                rec["grasp_offset_mm"] = round(1000 * u_g, 1)
            # GRASP_NOISE_MM / GRASP_NOISE_DEG (Nov 26, off; need TEACHER_SEED): pinch a single brick off its
            # planned point along the gripped face (its length; the jaws close across the width) and turn the jaw
            # yaw, so the brick sits differently in the hand each time. The teacher still aims with the MEASURED
            # brick in the hand; the policy's target vector uses the commanded grasp without this noise
            # (meta tip_seat_T_cmd), so only the cameras show the difference. Capped by the face length
            # (teacher_noise.grasp_cap_mm): 0 on an 8 mm face, 1 mm on 16 mm, the full amplitude from 32 mm.
            GN = {"x_nom": x, "y_nom": y, "du_mm": 0.0, "dyaw_deg": 0.0}
            gn_mm = float(os.environ.get("GRASP_NOISE_MM", "0") or 0)
            gn_deg = float(os.environ.get("GRASP_NOISE_DEG", "0") or 0)
            if TNS["seed"] and (gn_mm > 0 or gn_deg > 0) and hang is None:
                du_, dyaw_ = tn.grasp_noise(tn_rng(pid, "grasp"), STUD * 1000 * size[pid][0], gn_mm, gn_deg,
                                            u_now_mm=1000 * u_g)
                a_n = math.radians(yaw)
                x, y = x + math.cos(a_n) * du_ / 1000.0, y + math.sin(a_n) * du_ / 1000.0
                GN.update(du_mm=round(du_, 3), dyaw_deg=round(dyaw_, 3))
                rec["teacher_noise"] = {"grasp_du_mm": GN["du_mm"], "grasp_dyaw_deg": GN["dyaw_deg"],
                                        "face_mm": STUD * 1000 * size[pid][0], "u_planned_mm": round(1000 * u_g, 2)}
            # ---- pick anchor (tool yaw by j7 margin; torso still)
            br.P["FLIP_FREE"] = False
            cands = []
            # TURN_GRIP=1: a short brick (<= 5 studs, jaws open 43 mm) whose
            # finger zones hold a placed neighbour, while the zones beyond its
            # short ends are empty, is gripped across its LENGTH (yaw + 90).
            # Offline (Oct 1): 9 of 591 type2 bricks qualify.
            yaws = (float(yaw), float((yaw + 180) % 360))
            for yw in yaws:
                c = br.chain(ee, 0.20, x, y, yw, 32)
                if c["ok"]:
                    qa = np.array(c["q_transit"])
                    cands.append((min(qa[6] - arm.lo[6], arm.hi[6] - qa[6]) / (arm.hi[6] - arm.lo[6]), yw, c))
            flip_used = None
            if not cands and os.environ.get("FLIP_FALLBACK", "1") == "1":
                # TORSO-FLIP FALLBACK (Oct 2): solve the pick with the torso pitch
                # free, take the solution whose pitch is nearest home, tilt there,
                # pick, and tilt back before the carry (the place anchors assume home)
                br.P["FLIP_FREE"] = True
                try:
                    for yw in yaws:
                        c = br.chain(ee, 0.20, x, y, yw, 32)
                        if c["ok"]:
                            cands.append((-abs(c["flip"] - home[FI]), yw, c))
                finally:
                    br.P["FLIP_FREE"] = False
                if cands:
                    flip_used = max(cands, key=lambda t: t[0])[2]["flip"]
                    rec["flip_used"] = round(flip_used, 4)
                    await ramp_flip(flip_used)
            if not cands:
                rec.update(ok=False, stage="pick_anchor", reason="no anchor (torso still or tilted)"); raise StopIteration
            _, yw, c = max(cands, key=lambda t: t[0])
            rec["jaw_yaw_used"] = round(float(yw), 1)
            # PICK_YAW_ALT=<parts> (test switch, Oct 30): for these parts take the
            # OTHER jaw yaw (the one with the smaller wrist margin), when it exists
            if str(pid) in os.environ.get("PICK_YAW_ALT", "").split(",") and len(cands) > 1:
                _, yw, c = min(cands, key=lambda t: t[0])
                rec["pick_yaw_alt"] = yw
            if GN["dyaw_deg"] != 0.0:
                # GRASP_NOISE_DEG: the chosen jaw yaw turned by the noise; kept only if the pick still solves
                # with the torso still (else the noise-free yaw, and the record says so)
                c_n = br.chain(ee, 0.20, x, y, (yw + GN["dyaw_deg"]) % 360.0, 32) if flip_used is None else {"ok": False}
                if c_n["ok"]:
                    yw, c = (yw + GN["dyaw_deg"]) % 360.0, c_n
                else:
                    rec["teacher_noise"]["grasp_dyaw_deg"] = GN["dyaw_deg"] = 0.0
                    rec["teacher_noise"]["yaw_skipped"] = True
            # ---- phases 2a .. 5 (as the pick gate)
            q0p = spg.read_q(env)
            oth = "tip_r" if ee == "tip_l" else "tip_l"
            oi = [JOINT_NAMES.index(n) for n in ARM[oth]]
            rec["other_arm_at_pick_rad"] = round(float(np.abs(q0p[oi] - home[oi]).max()), 3)
            rec["plate_box_at_pick"] = [round(v, 4) for v in world_now(pid)[0]["pose"][:3] + world_now(pid)[0]["dims"]]
            rec["video_s"]["pick"] = vt()
            ok, why = await spg.movej(env, cli, ee, c["q_transit"], world_now(pid), f"pick_{pid}")
            if not ok and CYCLE.get("direct"):
                # the direct move from the last retreat was refused: home, then again
                rec["direct_fallback_home"] = True
                await spg.go_home(env, cli, cs, cs.ArmModel(r, ee, ARM[ee]), ee, home, world_now(-1), f"dhome_{pid}", rec)
                ok, why = await spg.movej(env, cli, ee, c["q_transit"], world_now(pid), f"pick_{pid}_b")
            CYCLE["direct"] = False
            if not ok:
                rec.update(ok=False, stage="2a_movej", reason=why); raise StopIteration
            R_pick = arm.fk_jac(spg.read_q(env))[0][:3, :3].copy()
            zg = z + br.GRASP_H + gdz
            # the commanded grasp WITHOUT the teacher's noise: the brick in the tip frame as planned
            # (no physics; for the policy's target vector, meta tip_seat_T_cmd)
            a_c = math.radians(-GN["dyaw_deg"])
            Rz_c = np.array([[math.cos(a_c), -math.sin(a_c), 0.0], [math.sin(a_c), math.cos(a_c), 0.0], [0.0, 0.0, 1.0]])
            T_tip_cmd = np.eye(4); T_tip_cmd[:3, :3] = Rz_c @ R_pick; T_tip_cmd[:3, 3] = [GN["x_nom"], GN["y_nom"], zg]
            GN["off_cmd"] = np.linalg.inv(T_tip_cmd) @ T_b
            ok, why, _ = await spg.movel(env, arm, cs, np.array([x, y, zg]), R_pick)
            if not ok:
                rec.update(ok=False, stage="3_descend", reason=why); raise StopIteration
            q_cmd = spg.base_cmd(env, ee); q_cmd[JOINT_NAMES.index(GRIP[ee])] = 0.0
            qg0 = spg.read_q(env)
            if os.environ.get("GRIP_LIFT_STEP", "1") == "1":
                # ONE lift step during the close: command the lift at its
                # measured value, so it settles one gravity offset (~2.3 mm)
                # lower while the jaws close -- exactly what the tuned pick did
                q_cmd[0] = qg0[0]
            await spg.hold(env, q_cmd, 45)
            qg1 = spg.read_q(env)
            T_b1 = env.get_prim_robot_T(path)
            rec["grasp"] = {"lift_before": round(float(qg0[0]), 4), "lift_after": round(float(qg1[0]), 4),
                            "tip_minus_brick_mm": round(1000 * float(r.FK(qg1, [ee])[ee][2, 3] - T_b1[2, 3]), 2),
                            "tip_z_drop_in_hold_mm": round(1000 * float(r.FK(qg0, [ee])[ee][2, 3] - r.FK(qg1, [ee])[ee][2, 3]), 2),
                            "grip_q": round(float(qg1[JOINT_NAMES.index(GRIP[ee])]), 4),
                            "brick_dz_in_hold_mm": round(1000 * float(T_b1[2, 3] - T_b[2, 3]), 2)}
            gi_c = JOINT_NAMES.index(GRIP[ee])
            carry_grip = os.environ.get("CARRY_GRIP", "squeeze_fast")   # default since Oct 24 (g10: 42 vs 36 bricks)
            if carry_grip in ("squeeze", "squeeze_descent", "squeeze_fast", "firm"):
                # hold the jaws a little INSIDE the grasp angle: the drive then
                # saturates at its force limit (stiffness 100 x 0.003 rad = 0.3 >
                # 0.1), so the brick is squeezed, but if it shifts the jaws close
                # only 0.003 rad more (not the old fully-shut ratchet, fact 10)
                # CARRY_SQUEEZE_RAD (Nov 20, default 0.003 = unchanged): 41 of 47 bricks
                # lost in the carry had no squeeze: the jaw closed by the 0.003 rad margin
                # and reached its command (failure_geometry.md sec. 2). 0.02 keeps the
                # drive at its cap (K 100 x 0.02 = 2 >> cap) through 0.019 rad of closing.
                q_g = float(spg.read_q(env)[gi_c])
                sq_m = float(os.environ.get("CARRY_SQUEEZE_RAD", "0.003"))
                if carry_grip == 'firm':
                    # a raised cap (0.3 / 0.6) was never reached with the 0.003 margin
                    # (effort ~0.05); with 0.02 it is, and M sq20b's group top (2x2,
                    # cap 0.6) was squeezed out of the jaws: keep the old margin here
                    # FINAL_SQUEEZE_RAD (Nov 21, default 0.003): 11 top11, the 5-brick top
                    # group: the jaw closed the 0.003 margin, effort fell to 0.0003 and the
                    # group dropped in the carry; 0.01 keeps the drive at the cap (K 100 x
                    # 0.01 = 1.0 > 0.6) through 0.009 rad of closing
                    sq_m = float(os.environ.get("FINAL_SQUEEZE_RAD", "0.003"))
                qc = spg.base_cmd(env, ee); qc[gi_c] = max(q_g - sq_m, 0.0)
                # GRIP_MEMBER_SQUEEZE_MM=<mm> (Nov 23, off): a member grip clamps the member's measured LENGTH
                # (PAD_LOG gm6f/gm6h); the jaws stop early at the grasp, so "grasp angle - margin" ends
                # +-0.1 mm around that length by chance (68 G21: 31.98 mm held, 32.07 mm dropped; 0.03 rad
                # twisted G15). Squeeze to the absolute gap length - mm instead, never wider than the grasp
                gms_ = os.environ.get("GRIP_MEMBER_SQUEEZE_MM")
                if gms_ and ":" in gms_:
                    # per group "T:mm[,T:mm]" (Nov 23): 68 gm6n - G21's jaws reached the 1.0 mm target
                    # during the descent and its squeeze vanished; G15 keeps its squeeze at 1.0 mm
                    gms_ = {int(a_): b_ for a_, b_ in (x_.split(":") for x_ in gms_.split(",") if ":" in x_)}.get(pid)
                if carry_grip == "firm":
                    set_grip_max(ee, float(os.environ.get("CARRY_GRIP_MAX", "0.3")))
                # ONTO_GRIP_MAX_MAP="p:cap[,p:cap]" (Nov 23, off): a raised jaw force limit for the bin press
                # of p (reset to the stock 0.1 at the next step, as grip_hi). 68 gm6j: 16 (end grip, one stud
                # on 10) reached 0.96 N with the jaw effort at 0.05 (stock limit 0.1) and slid 14.9 mm
                # (gm6k: raised from the grasp on, 16 was squeezed OUT of the jaws during the carry - jaws
                # opened 0.072 -> 0.082 rad. Now raised only at the start of the descent, see below)
                await spg.hold(env, qc, 5)
                rec["carry_grip_cmd"] = round(qc[gi_c], 4)
            rec["plate_shift_before_lift_mm"] = round(1000 * float(np.linalg.norm(
                pf.plate_motion(plate_now(), PB["T0"])[:3, 3])), 2) if PB["T0"] is not None else None
            ok, why, _ = await spg.movel(env, arm, cs, np.array([x, y, zg + 0.150]), R_pick,
                                         keep_grip=carry_grip in ("squeeze", "squeeze_descent", "squeeze_fast", "firm"))
            rec["grip_at_lift_top"] = [round(v, 4) for v in grip_sample(ee, spg.TARGET["q"][gi_c] if spg.TARGET["q"] is not None else 0.0)]
            T_tip = r.FK(spg.read_q(env), [ee])[ee]
            T_bh = env.get_prim_robot_T(path)
            rec["grasp"]["brick_rise_mm"] = round(1000 * float(T_bh[2, 3] - T_b[2, 3]), 1)
            rec["grasp"]["lift_at_top"] = round(float(spg.read_q(env)[0]), 4)
            off = np.linalg.inv(T_tip) @ T_bh                 # the brick in the hand, measured
            # LIFT_ACCEPT_MM (Oct 30): a lift that stops on the joint-margin
            # RULE (not a limit) after the brick has risen this far is a finished
            # lift; cuRobo plans the carry from there (collision-checked). type2/18
            # part 4 rose 147.8 of 150 mm, then failed. 0 = off (the 140 mm rule).
            rise = float(T_bh[2, 3] - T_b[2, 3])
            lift_accept = float(os.environ.get("LIFT_ACCEPT_MM", "0")) / 1000.0
            if not ok and why == "margin" and lift_accept > 0 and rise >= lift_accept:
                ok = True
                rec["lift_accepted_short_mm"] = round(1000 * rise, 1)
            if not ok or rise < min(0.14, lift_accept if lift_accept > 0 else 0.14):
                rec.update(ok=False, stage="5_lift", reason=why or "not held"); raise StopIteration
            demo_phase("carry")
            if flip_used is not None:
                await ramp_flip(float(home[FI]))
                T_tip = r.FK(spg.read_q(env), [ee])[ee]
                T_bh = env.get_prim_robot_T(path)
                off = np.linalg.inv(T_tip) @ T_bh         # re-measured after the tilt back
                rec["flip_back_brick_in_hand_mm"] = round(1000 * float(np.linalg.norm(off[:3, 3])), 2)
            # ---- the tool pose at the seat, keeping the brick's pose in the hand
            T_seat = T_seat_w.copy()
            # SEAT_CLEAR_END_MM / SEAT_CLEAR_SIDE_MM (Nov 14, off): aim the brick this
            # far AWAY from a placed same-layer brick that touches one end / one side.
            # Bricks have no clearance; rec2: with an end neighbour 27 of 57 bricks
            # landed on it and turned in the jaws, without a neighbour 5 of 76. The
            # snap gate accepts 2 mm, and the snap pulls the brick onto its cells.
            import build_order as _bo
            _ends, _sides = _bo.touching(st, size[pid], [allb[j] for j in placed if j in allb], size)
            _du, _dv = _bo.clear_shift(_ends, _sides, float(os.environ.get("SEAT_CLEAR_END_MM", "0")) / 1000.0,
                                       float(os.environ.get("SEAT_CLEAR_SIDE_MM", "0")) / 1000.0)
            rec["touching"] = {"ends": _ends, "sides": _sides, "shift_mm": [round(1000 * _du, 2), round(1000 * _dv, 2)]}
            if _du or _dv:
                T_seat[:3, 3] += T_seat[:3, 0] * _du + T_seat[:3, 1] * _dv
            variants = []
            for extra in ((0.0, math.pi) if extra_fixed is None else (extra_fixed,)):
                Rz = np.array([[math.cos(extra), -math.sin(extra), 0], [math.sin(extra), math.cos(extra), 0], [0, 0, 1]])
                Ts = T_seat.copy(); Ts[:3, :3] = T_seat[:3, :3] @ Rz
                Tt = Ts @ np.linalg.inv(off)
                ang = math.degrees(np.linalg.norm(cs.rot_log(Tt[:3, :3] @ T_tip[:3, :3].T)))
                variants.append((ang, Tt))
            variants.sort(key=lambda t: t[0])
            # CARRY_FLIP_RETRY=1 (Oct 30): if every carry to the best variant is
            # refused, try the brick's other 180-deg seat orientation (a symmetric
            # brick covers the same cells; type2/17 part 8 was refused at y 0.426)
            if os.environ.get("CARRY_FLIP_RETRY", "0") != "1":
                variants = variants[:1]
            for vi, (_, T_tip_seat) in enumerate(variants):
                if hang is not None:
                    # HANG_PUSHUP: the carry and the descent aim at the ENTRY point,
                    # slide_m out along the open end and HANG_DZ_MM below the seat,
                    # where the brick is clear of its holder; T_hang_tip is the seat
                    T_hang_tip = T_tip_seat.copy()
                    T_tip_seat = T_tip_seat.copy()
                    T_tip_seat[:3, 3] += (hang["sign"] * hang["slide_m"]) * T_seat_true[:3, 0] - np.array(
                        [0.0, 0.0, float(os.environ.get("HANG_DZ_MM", "3.0")) / 1000.0])
                # the carry-end height: the HIGHEST candidate whose straight descent
                # to the seat passes every servo rule, checked kinematically first
                # (Oct 1: a fixed 150 mm end failed 5 descents on "jump"/"margin")
                # every candidate whose straight descent to the seat passes every
                # servo rule offline, highest first (Oct 1: a fixed 150 mm end failed
                # 5 descents on "jump"/"margin"); the carry then takes the first one
                # cuRobo can plan (Oct 1: 2 carries to a free 150 mm end were refused)
                good, tried = [], []
                for h in CARRY_HEIGHTS:
                    T_pre = T_tip_seat.copy(); T_pre[2, 3] += h
                    sol, _ = xl._solve(ee, 0.20, T_pre, 64, f"PRE,{ee},{pid},{h}", warm=spg.read_q(env)[idx])
                    if sol is None:
                        tried.append((h, "no IK")); continue
                    qf = r.home_q.copy(); qf[0] = 0.20; qf[1] = 0.5; qf[idx] = sol[0]
                    kin = cs.run_line(arm, qf, T_tip_seat[:3, 3], T_tip_seat[:3, :3])
                    tried.append((h, "ok" if kin["ok"] else kin["reason"]))
                    if kin["ok"]:
                        good.append((h, sol[0]))
                rec["carry_end_tried"] = tried
                if not good:
                    if vi + 1 < len(variants):
                        continue
                    rec.update(ok=False, stage="6_preplace", reason=f"no carry end with a clean descent {tried}"); raise StopIteration
                rec["video_s"]["carry_plan"] = vt()
                # ---- phase 6: carry, payload attached
                q = spg.read_q(env)
                lock = {n: float(q[i]) for i, n in enumerate(JOINT_NAMES) if n not in set(ARM[ee])}
                L_, W_ = size[pid]
                PAY, PAY_DZ = [L_ * STUD, W_ * STUD, 0.0096], -(br.GRASP_H + gdz)
                other = "tip_r" if ee == "tip_l" else "tip_l"
                oidx = [JOINT_NAMES.index(n) for n in ARM[other]]
                rec["other_arm_from_home_rad"] = round(float(np.abs(q[oidx] - home[oidx]).max()), 3)
                path6, q_pre, used_h, refused = None, None, None, []
                for h, qp in good:
                    q_goal = q.copy(); q_goal[idx] = qp
                    path6 = cli.plan_transit(JOINT_NAMES, ee, q, lock, q_goal=q_goal, straight=False,
                                             world=world_now(pid), payload=PAY,
                                             tag=f"carry_{pid}_{int(1000 * h)}", payload_dz=PAY_DZ)
                    if path6:
                        q_pre, used_h = qp, h
                        break
                    refused.append(h)
                if path6:
                    rec["seat_variant_used"] = vi
                    break
            rec["carry_refused_at"] = refused
            if not path6 and good and os.environ.get("OTHER_HOME_ON_REFUSAL", "0") == "1"                     and rec.get("other_arm_from_home_rad", 0.0) > 0.05:
                # OTHER_HOME_ON_REFUSAL=1 (Nov 17, off): every carry refused while the
                # other arm is parked away from home (DIRECT_NEXT): send it home, plan
                # again (type2/12 part 5: goal IN COLLISION with the arm 0.86 rad out)
                ok_o, why_o = await spg.movej(env, cli, other, home[oidx], world_now(pid), f"ohome_{pid}")
                rec["other_home_on_refusal"] = {"ok": bool(ok_o), "why": why_o}
                if ok_o:
                    q = spg.read_q(env)
                    lock = {n: float(q[i]) for i, n in enumerate(JOINT_NAMES) if n not in set(ARM[ee])}
                    for h, qp in good:
                        q_goal = q.copy(); q_goal[idx] = qp
                        path6 = cli.plan_transit(JOINT_NAMES, ee, q, lock, q_goal=q_goal, straight=False,
                                                 world=world_now(pid), payload=PAY,
                                                 tag=f"carry_{pid}_{int(1000 * h)}_oh", payload_dz=PAY_DZ)
                        if path6:
                            q_pre, used_h = qp, h
                            break
                    rec["other_home_on_refusal"]["carry"] = bool(path6)
            if not path6 and os.environ.get("STAGED_MOVEJ", "1") == "1":
                # the staged joint move (wrist first, else shoulder/elbow first)
                # to the highest verified end -- see spg.movej
                h, qp = good[0]
                q_goal = q.copy(); q_goal[idx] = qp
                kwc = dict(straight=False, world=world_now(pid), payload=PAY,
                           payload_dz=PAY_DZ)
                for first in (ARM[ee][4:], ARM[ee][:4]):
                    v = q.copy()
                    for n in first:
                        v[JOINT_NAMES.index(n)] = q_goal[JOINT_NAMES.index(n)]
                    p1 = cli.plan_transit(JOINT_NAMES, ee, q, lock, q_goal=v, tag=f"carry_{pid}_stg1", **kwc)
                    p2 = cli.plan_transit(JOINT_NAMES, ee, v, lock, q_goal=q_goal, tag=f"carry_{pid}_stg2", **kwc) if p1 else None
                    if p2:
                        path6, q_pre, used_h = list(p1) + list(p2), qp, h
                        rec["carry_staged"] = True
                        break
            if not path6:
                rec.update(ok=False, stage="6_carry", reason="carry refused")
                raise StopIteration
            rec["carry_end_mm"] = round(1000 * used_h, 1)
            q_cmd = spg.base_cmd(env, ee, keep_grip=carry_grip in ("squeeze", "squeeze_descent", "squeeze_fast", "firm"))
            gs = []
            prev_ = None
            for ri, row in enumerate(path6):
                row = np.asarray(row, float)
                row = row if len(row) == 7 else row[idx]
                # (prev_ + (row - prev_) is not always bit-identical to row in floating point: kept as it ran)
                q_cmd[idx] = row if prev_ is None else prev_ + (row - prev_)
                spg.apply(env, q_cmd); await env.step()
                prev_ = row.copy()
                if ri % 10 == 0:
                    gs.append(grip_sample(ee, q_cmd[gi_c]))
            await spg.hold(env, q_cmd, 30)
            if gs:
                effs = [abs(g[2]) for g in gs]
                rec["carry_grip"] = {"mode": carry_grip, "q_first": round(gs[0][0], 4), "q_last": round(gs[-1][0], 4),
                                     "cmd": round(gs[0][1], 4), "effort_mean": round(float(np.mean(effs)), 4),
                                     "effort_min": round(float(np.min(effs)), 4), "n": len(gs)}
            if carry_grip == "firm":
                set_grip_max(ee, 0.1)            # stock limit again before the descent
            # ---- handshake
            qa = spg.read_q(env)[idx]
            dq = float(np.abs(qa - q_pre).max())
            rec.update(handshake_dq=round(dq, 4), handshake_branch=same_branch(qa, q_pre))
            if dq > 0.10 or not same_branch(qa, q_pre):
                rec.update(ok=False, stage="6_handshake", reason=f"dq {dq:.3f} rad"); raise StopIteration
            held = env.get_prim_robot_T(path)
            rec["brick_slip_in_carry_mm"] = round(1000 * float(np.linalg.norm(
                (np.linalg.inv(r.FK(spg.read_q(env), [ee])[ee]) @ held)[:3, 3] - off[:3, 3])), 2)
            if rec["brick_slip_in_carry_mm"] > 5.0:
                # the brick left the hand in the carry: do not descend and press
                # an empty hand (Oct 1, type2/143 part 3: that pushed the plate
                # 26.7 mm). 0-5 bricks per task run are lost this way.
                rec.update(ok=False, stage="6_lost_in_carry", reason=f"brick {rec['brick_slip_in_carry_mm']:.0f} mm from the hand")
                raise StopIteration
            rec["video_s"]["descent"] = vt()
            # ---- phase 7: descend to the seat, then press until connected
            # the plate may have been knocked since the seat was computed (pick,
            # carry): carry the target by that motion too
            Dd = pf.plate_motion(plate_now(), Tp)
            rec["plate_moved_since_seat_mm"] = round(1000 * float(np.linalg.norm(Dd[:3, 3])), 2)
            if np.linalg.norm(Dd[:3, 3]) > 1e-4 or np.linalg.norm(cs.rot_log(Dd[:3, :3])) > math.radians(0.05):
                T_tip_seat = Dd @ T_tip_seat
                if hang is not None:
                    T_hang_tip = Dd @ T_hang_tip
                T_seat = Dd @ T_seat
                T_seat_true = Dd @ T_seat_true
                seat_xyz = T_seat[:3, 3].copy()
            R_place = T_tip_seat[:3, :3]
            if DEMO["rec"] is not None and DEMO["rec"].ep is not None:
                # the target: the true seat (brick frame) and the tool pose there
                DEMO["rec"].ep["meta"].update(arm=ee, seat_T=T_seat_true,
                                              tip_seat_T=T_hang_tip if hang is not None else T_tip_seat)
                if hang is None and GN.get("off_cmd") is not None:
                    # the tool pose at the seat if the brick sat in the hand as COMMANDED (no grasp noise, no
                    # slip): T_seat @ inv(off_cmd) = T_tip_seat @ off @ inv(off_cmd). A deployed system knows
                    # this one; tip_seat_T uses the measured brick in the hand (simulator-only)
                    DEMO["rec"].ep["meta"].update(tip_seat_T_cmd=T_tip_seat @ off @ np.linalg.inv(GN["off_cmd"]),
                                                  grasp_off_cmd=GN["off_cmd"], teacher_noise=rec.get("teacher_noise", {}))
                DEMO["seat_T"] = T_seat_true.copy()          # after the plate-motion correction
            demo_phase("place")
            T_below0 = {k: env.get_prim_robot_T(part_path(k)) for k in placed}
            T_plate_d0 = env.get_prim_robot_T(plate_path0)

            def moved_now():
                # the most any placed brick -- or the plate -- has moved since
                # just before the descent (mm)
                mv = [1000 * float(np.linalg.norm(env.get_prim_robot_T(part_path(k))[:3, 3] - T0[:3, 3]))
                      for k, T0 in T_below0.items()]
                mv.append(1000 * float(np.linalg.norm(env.get_prim_robot_T(plate_path0)[:3, 3] - T_plate_d0[:3, 3])))
                return round(max(mv), 2)

            def moved_which():
                # the placed brick that moved most: (part, dx, dy, dz mm in the seat
                # frame, tilt deg) -- for the PRESS_TILT_DEG trace
                Ri = np.linalg.inv(T_seat_true)[:3, :3]
                if not T_below0:
                    return None            # nothing placed yet (the first brick on the plate)
                k, T0 = max(T_below0.items(), key=lambda kv: float(np.linalg.norm(
                    env.get_prim_robot_T(part_path(kv[0]))[:3, 3] - kv[1][:3, 3])))
                T1 = env.get_prim_robot_T(part_path(k))
                d = 1000 * (Ri @ (T1[:3, 3] - T0[:3, 3]))
                c = float(np.clip(T1[:3, 2] @ T0[:3, 2], -1.0, 1.0))
                return (k, *[round(float(v), 2) for v in d], round(math.degrees(math.acos(c)), 2))
            # squeeze_descent: keep the carry squeeze through the descent (the
            # grip servo takes over at the press); "squeeze" relaxes it here,
            # and the brick then shifted in the jaws (type2/17: layer-0 bricks
            # touched down 5-7 mm high)
            # DESCENT GUARD (Oct 2): stop the line when the plate or a placed
            # brick moves more than DESCENT_GUARD_MM. Every scene blow-up of Oct 1
            # followed a descent that had already pushed the structure 2-28 mm.
            d_guard = float(os.environ.get("DESCENT_GUARD_MM", "5.0"))   # 1.5 fired on normal finger nudges (1.6-4.2 mm)
            # DESCENT_GUARD_NB_MM (Oct 30): a larger limit ONLY for a brick whose
            # finger zone holds a placed same-layer neighbour -- there the finger
            # must nudge it (type2/2 part 4 snapped after a 6.5 mm nudge; blocked
            # at 5). Other bricks keep the 5 mm limit (blow-ups began at 6.9 mm+).
            import build_order as bo
            nb_zone = [q["part"] for q in (allb[j] for j in placed if j in allb and allb[j]["layer"] == st["layer"])
                       if bo.in_finger_zone(st, size[pid], q, size[q["part"]])]
            if nb_zone and os.environ.get("DESCENT_GUARD_NB_MM"):
                d_guard = float(os.environ["DESCENT_GUARD_NB_MM"])
            rec["finger_zone_neighbours"] = nb_zone
            rec["descent_guard_mm"] = d_guard
            m_desc0 = moved_now()
            guard = (lambda: "structure moved %.1f mm" % (moved_now() - m_desc0)
                     if moved_now() - m_desc0 > d_guard else "") if d_guard > 0 else None
            # RELEASE HIGH + TAMP (Oct 24): when a placed brick of the same layer
            # sits in a finger zone, the pad (it reaches ~1.4 mm above the brick
            # bottom) cannot get beside the brick at the seat: every descent
            # contact on type2/143 and type2/44 was exactly this. Stop with the
            # brick TAMP_H above its seat, release it, close the jaws and press
            # it down from the top.
            import build_order as bo
            nb_same = [allb[j] for j in placed if allb[j]["layer"] == st["layer"]]
            # OFF by default (Oct 24, runs g11: 1 of 13 tamps snapped; type2/44
            # 16 -> 9): the opened finger stays jammed and holds the brick high,
            # or it drops tilted and the top press tips it further
            tamp = (os.environ.get("TAMP", "0") == "1"
                    and any(bo.in_finger_zone(st, size[pid], q, size[q["part"]]) for q in nb_same))
            h_end = float(os.environ.get("TAMP_H", "0.009")) if tamp else 0.0
            rec["tamp"] = bool(tamp)
            # two-speed descent (Oct 20): fast to SLOW_ZONE above the seat, then
            # slow, so the every-step guard sees a contact at a few mm, not 12
            slow_zone = float(os.environ.get("SLOW_ZONE_M", "0.015"))
            def bvs(tag):
                # PRESS_TRACE_PAIRS: the brick against its seat (mm, deg) at this
                # point of the descent: along the seat x (brick length), y, z, tilt
                pass
            bvs("descent_start")
            ok, why, st7 = True, "", {"dev_mm": 0.0}
            # HANDOVER_NOISE_MM (Nov 26, off; needs TEACHER_SEED): the descent stops at a handover pose
            # HANDOVER_H_MM (40) above the end of the descent, offset sideways by a random +-N mm (x and y,
            # robot frame); Segment B starts there (meta seg_b_rows[0]). The teacher then corrects XY AT THAT
            # HEIGHT and only then descends vertically, so the fingers never move sideways near the neighbours.
            pol_done = False
            ho_mm = float(os.environ.get("HANDOVER_NOISE_MM", "0") or 0)
            ho_h = float(os.environ.get("HANDOVER_H_MM", "40")) / 1000.0
            if (ok and TNS["seed"] and ho_mm > 0 and hang is None and not tamp
                    and used_h > ho_h + h_end and ho_h > slow_zone):
                dx_h, dy_h = tn.handover_noise(tn_rng(pid, "handover"), ho_mm)
                p_ho = T_tip_seat[:3, 3] + np.array([dx_h / 1000.0, dy_h / 1000.0, ho_h + h_end])
                kg_ = carry_grip in ("squeeze_descent", "squeeze_fast")
                ok, why, st7 = await spg.movel(env, arm, cs, p_ho, R_place, keep_grip=kg_, guard=guard)
                rec["handover"] = {"dx_mm": round(dx_h, 3), "dy_mm": round(dy_h, 3), "h_mm": round(1000 * ho_h, 1)}
                if DEMO["rec"] is not None and DEMO["rec"].ep is not None:
                    DEMO["rec"].ep["meta"]["seg_b_rows"] = [len(DEMO["rec"].ep["rows"]), None]
                    DEMO["rec"].ep["meta"]["handover"] = rec["handover"]
                bvs("handover")
                if ok and POL["on"]:
                    # POLICY_CKPT: the policy does Segment B (instead of the XY correction and the descent)
                    oc_ = GN.get("off_cmd") if GN.get("off_cmd") is not None else off
                    T_goal_p = T_tip_seat @ off @ np.linalg.inv(oc_)           # = meta tip_seat_T_cmd
                    T_pick_p = POL["T_b0"] @ np.linalg.inv(oc_)               # = to_lerobot T_pick (--target cmd)
                    # the policy's own seed (Diffusion's noise): fixed by TEACHER_SEED and the part, so a run repeats
                    seed_p = 1000 * int(os.environ.get("TEACHER_SEED", "0") or 0) + int(pid)
                    ok, why, rec["policy"] = await policy_segment_b(ee, path, T_goal_p, T_pick_p, guard, seed_p)
                    rec["policy"]["grasp_off"] = "cmd" if GN.get("off_cmd") is not None else "measured"
                    pol_done = True
                    bvs("policy_end")
                elif ok:
                    # the XY correction at the handover height (no descent while moving sideways)
                    ok, why, st7x = await spg.movel(env, arm, cs, T_tip_seat[:3, 3] + np.array([0, 0, ho_h + h_end]), R_place,
                                                    v=float(os.environ.get("SLOW_V", "0.01")), keep_grip=kg_, guard=guard)
                    st7 = {"dev_mm": max(st7["dev_mm"], st7x["dev_mm"])}
                    bvs("handover_xy_done")
            if POL["on"] and not pol_done and "policy" not in rec:
                rec["policy"] = {"used": False, "why": "no hand-over pose for this brick (controller did Segment B)"}
            if ok and not pol_done and used_h > slow_zone + h_end:
                ok, why, st7d = await spg.movel(env, arm, cs, T_tip_seat[:3, 3] + np.array([0, 0, slow_zone + h_end]), R_place,
                                                keep_grip=carry_grip in ("squeeze_descent", "squeeze_fast"), guard=guard)
                st7 = {"dev_mm": max(st7["dev_mm"], st7d["dev_mm"])}
            # RELAX_ZONE_M (Oct 30): with squeeze_fast, keep the squeeze down to
            # this height above the end of the descent, then relax. 0.015 (= the
            # slow zone) was the rule; type2/18 part 3 (the overhang) slid 8.2 mm
            # and tilted 51 deg in the relaxed last 15 mm.
            bvs("slow_zone_top")
            relax = float(os.environ.get("RELAX_ZONE_M", str(slow_zone)))
            v_slow = float(os.environ.get("SLOW_V", "0.01"))
            if ok and not pol_done and carry_grip == "squeeze_fast" and relax < slow_zone:
                ok, why, st7c = await spg.movel(env, arm, cs, T_tip_seat[:3, 3] + np.array([0, 0, h_end + relax]), R_place,
                                                v=v_slow, keep_grip=True, guard=guard)
                st7 = {"dev_mm": max(st7["dev_mm"], st7c["dev_mm"])}
                bvs("relax_start")
            if ok and not pol_done:
                ok, why, st7b = await spg.movel(env, arm, cs, T_tip_seat[:3, 3] + np.array([0, 0, h_end]), R_place,
                                                v=v_slow,
                                                keep_grip=carry_grip == "squeeze_descent", guard=guard)
                st7 = {"dev_mm": max(st7["dev_mm"], st7b["dev_mm"])}
            bvs("descent_end")
            rec["placed_moved_after_descent_mm"] = moved_now()
            rec.update(descend_dev_mm=round(st7["dev_mm"], 3))
            if ok and hang is not None:
                # HANG_PUSHUP: firm grip (the jaws hold by friction and the snap
                # gate needs ~1 N), slide in under the holder at the entry height,
                # then rise past the seat; stop as soon as BrickSim connects it
                gi_h = JOINT_NAMES.index(GRIP[ee])
                set_grip_max(ee, float(os.environ.get("HANG_GRIP_MAX", "1.0")))
                # HANG_SQUEEZE (rad): the jaw command this far inside the grasp; the
                # squeeze is the drive's position error (attempt 2: maxForce alone did nothing)
                q_h = spg.base_cmd(env, ee)
                q_h[gi_h] = max(float(spg.read_q(env)[gi_h]) - float(os.environ.get("HANG_SQUEEZE", "0.01")), 0.0)
                await spg.hold(env, q_h, 10)
                p_hs = T_hang_tip[:3, 3]
                dz_h = float(os.environ.get("HANG_DZ_MM", "3.0")) / 1000.0
                ok, why, _ = await spg.movel(env, arm, cs, p_hs - np.array([0.0, 0.0, dz_h]), R_place,
                                             v=v_slow, keep_grip=True, guard=guard)
                hinfo = {"slide_ok": bool(ok), "slide_why": why, "moved_after_slide_mm": moved_now(),
                         "brick_after_slide_mm": [round(1000 * float(v), 2) for v in
                                                  (np.linalg.inv(T_seat_true) @ env.get_prim_robot_T(path))[:3, 3]]}
                if ok and os.environ.get("HANG_REAIM", "1") == "1":
                    # re-aim at the low height: move the hand by the brick's measured
                    # error against its TRUE seat (attempts 1-2: 1.2 mm off after the
                    # slide, the studs then rode out to 2.2 mm on the holder's tubes)
                    e_s = (np.linalg.inv(T_seat_true) @ env.get_prim_robot_T(path))[:3, 3]
                    corr = T_seat_true[:3, :3] @ np.array([float(e_s[0]), float(e_s[1]), 0.0])
                    p_hs = p_hs - corr
                    ok, why, _ = await spg.movel(env, arm, cs, p_hs - np.array([0.0, 0.0, dz_h]), R_place,
                                                 v=v_slow, keep_grip=True, guard=guard)
                    hinfo.update(reaim_mm=[round(1000 * float(v), 2) for v in corr[:2]],
                                 brick_after_reaim_mm=[round(1000 * float(v), 2) for v in
                                                       (np.linalg.inv(T_seat_true) @ env.get_prim_robot_T(path))[:3, 3]])
                if ok:
                    over = float(os.environ.get("HANG_OVER_MM", "1.0")) / 1000.0
                    h_paths = {part_path(h) for h in hang["holders"]}
                    f_rise = {"max": 0.0, "min_signed": 0.0, "max_signed": 0.0, "pairs": []}
                    th_h = bcore.get_assembly_thresholds()
                    def g_rise():
                        # BrickSim's own pair numbers for this brick's studs in the
                        # holder's holes: the gate is projected_force <= -required_force
                        # (compression is negative), gap, tilt, yaw, side error
                        ds_h = [d for d in get_assembly_debug_infos() if d.hole_path in h_paths]
                        for d in ds_h:
                            fs = float(d.projected_force)
                            f_rise["max"] = max(f_rise["max"], abs(fs))
                            f_rise["min_signed"] = min(f_rise["min_signed"], fs)
                            f_rise["max_signed"] = max(f_rise["max_signed"], fs)
                        if ds_h:
                            f_rise["pairs"] = [[d.stud_path.rsplit("/", 1)[-1], d.stud_interface, d.hole_interface, bool(d.accepted), round(float(d.projected_force), 3),
                                                round(1000 * float(d.relative_distance), 2), round(math.degrees(float(d.tilt)), 2),
                                                round(math.degrees(float(d.yaw_error)), 2), round(1000 * float(d.position_error), 2),
                                                "".join(c for c, bad in (
                                                    ("F", d.projected_force > -th_h.required_force),
                                                    ("d", not (-th_h.max_penetration <= d.relative_distance <= th_h.distance_tolerance)),
                                                    ("t", d.tilt > th_h.z_angle_tolerance),
                                                    ("y", abs(d.yaw_error) > th_h.yaw_tolerance),
                                                    ("p", d.position_error > th_h.position_tolerance)) if bad)]
                                               for d in ds_h]
                        if connected_any(path):
                            return "connected"
                        return guard() if guard is not None else ""
                    ok_r, why_r, _ = await spg.movel(env, arm, cs, p_hs + np.array([0.0, 0.0, over]), R_place,
                                                     v=0.005, max_steps=400, keep_grip=True, guard=g_rise)
                    ok = ok_r or why_r in ("connected", "timeout")
                    why = "" if ok else why_r
                    hinfo.update(rise_why=why_r, connected=bool(connected_any(path)), moved_after_rise_mm=moved_now(),
                                 F_max=round(f_rise["max"], 3), F_min_signed=round(f_rise["min_signed"], 3),
                                 F_max_signed=round(f_rise["max_signed"], 3),
                                 pairs_last=f_rise["pairs"],   # [stud, stud if, hole if, accepted, F, gap mm, tilt, yaw, pos mm, fails]
                                 slip_in_hand_mm=round(1000 * float(np.linalg.norm(
                                     (np.linalg.inv(r.FK(spg.read_q(env), [ee])[ee]) @ env.get_prim_robot_T(path))[:3, 3] - off[:3, 3])), 2),
                                 brick_after_rise_mm=[round(1000 * float(v), 2) for v in
                                                      (np.linalg.inv(T_seat_true) @ env.get_prim_robot_T(path))[:3, 3]])
                set_grip_max(ee, 0.1)                       # stock limit again before the release
                rec["hang_push"] = hinfo
                print(f"[place] HANG_PUSHUP part {pid}: {hinfo}", flush=True)
                T_tip_seat = T_hang_tip                     # the release and retreat start at the seat
            # BLOCK_RETRY=N (Nov 7, off): a BLOCKED LANDING. PRESS_LOG showed most
            # type2/17 failures stop 4.6-10 mm above the seat (on a neighbour's
            # edge or on top of a brick) with ~0 N on their studs; the hand goes
            # on down and the brick slides up in the slack jaws. At the end of the
            # descent, if the brick is > BLOCK_DZ_MM above its seat, < 0.05 N and
            # not connected: (a) re-grasp at the planned height (open a little,
            # move the hand by the measured slide, squeeze), (b) lift
            # BLOCK_LIFT_M, re-measure the brick in the hand and re-aim, (c)
            # descend again as before (guarded). At most N times.
            n_block = int(os.environ.get("BLOCK_RETRY", "0"))
            if ok and not pol_done and n_block > 0 and hang is None:
                blk_dz = float(os.environ.get("BLOCK_DZ_MM", "2.5"))
                blk_lift = float(os.environ.get("BLOCK_LIFT_M", "0.015"))
                gi_k = JOINT_NAMES.index(GRIP[ee])
                q_sq = float(rec.get("carry_grip_cmd", rec["grasp"]["grip_q"]))
                rec_blk = []
                for _try in range(n_block):
                    T_bk = env.get_prim_robot_T(path)
                    dz_b = 1000.0 * float((np.linalg.inv(T_seat_true) @ T_bk)[2, 3])
                    F_b = max((abs(float(x.projected_force)) for x in get_assembly_debug_infos()
                               if x.hole_path == path), default=0.0)
                    if dz_b <= blk_dz or F_b >= 0.05 or connected_any(path):
                        break
                    T_t = r.FK(spg.read_q(env), [ee])[ee]
                    rel = np.linalg.inv(T_t) @ T_bk
                    d_w = T_t[:3, :3] @ (rel[:3, 3] - off[:3, 3])          # the slide in the hand, robot frame
                    ent = {"dz_mm": round(dz_b, 2), "F_N": round(F_b, 3), "slide_mm": round(1000 * float(np.linalg.norm(d_w)), 2),
                           "tilt_deg": round(spg.tilt_deg(np.linalg.inv(T_seat_true) @ T_bk), 2), "moved_mm": moved_now()}
                    # (a) re-grasp at the planned height
                    q_o = spg.base_cmd(env, ee); q_o[gi_k] = float(rec["grasp"]["grip_q"]) + 0.002
                    await spg.hold(env, q_o, 15)
                    await spg.movel(env, arm, cs, T_t[:3, 3] + d_w, R_place, v=v_slow, keep_grip=True)
                    q_s = spg.base_cmd(env, ee); q_s[gi_k] = q_sq
                    await spg.hold(env, q_s, 20)
                    # (b) lift, re-measure, re-aim (nearest of the two symmetric seat yaws)
                    T_t = r.FK(spg.read_q(env), [ee])[ee]
                    await spg.movel(env, arm, cs, T_t[:3, 3] + np.array([0.0, 0.0, blk_lift]), R_place, v=v_slow, keep_grip=True)
                    off_now = np.linalg.inv(r.FK(spg.read_q(env), [ee])[ee]) @ env.get_prim_robot_T(path)
                    Rz = np.diag([-1.0, -1.0, 1.0, 1.0])
                    T_new = min((T_seat @ V @ np.linalg.inv(off_now) for V in (np.eye(4), Rz)),
                                key=lambda T: np.linalg.norm(cs.rot_log(T[:3, :3] @ T_tip_seat[:3, :3].T)))
                    ent.update(reaim_deg=round(math.degrees(np.linalg.norm(cs.rot_log(T_new[:3, :3] @ T_tip_seat[:3, :3].T))), 2),
                               reaim_mm=round(1000 * float(np.linalg.norm(T_new[:3, 3] - T_tip_seat[:3, 3])), 2),
                               off_change_mm=round(1000 * float(np.linalg.norm(off_now[:3, 3] - off[:3, 3])), 2))
                    off, T_tip_seat, R_place = off_now, T_new, T_new[:3, :3]
                    # (c) descend again, as the normal descent
                    ok, why, _ = await spg.movel(env, arm, cs, T_tip_seat[:3, 3] + np.array([0, 0, h_end + relax]), R_place,
                                                 v=v_slow, keep_grip=True, guard=guard)
                    if ok:
                        ok, why, _ = await spg.movel(env, arm, cs, T_tip_seat[:3, 3] + np.array([0, 0, h_end]), R_place,
                                                     v=v_slow, keep_grip=carry_grip == "squeeze_descent", guard=guard)
                    T_bk = env.get_prim_robot_T(path)
                    ent.update(after_dz_mm=round(1000.0 * float((np.linalg.inv(T_seat_true) @ T_bk)[2, 3]), 2),
                               after_ok=bool(ok), after_why=why, after_moved_mm=moved_now())
                    rec_blk.append(ent)
                    if not ok:
                        break
                if rec_blk:
                    rec["block_retry"] = rec_blk
                    print(f"[place] BLOCK_RETRY part {pid}: {rec_blk}", flush=True)
            if not ok and why.startswith("structure moved"):
                # back up the clear line to the carry end, then carry the brick
                # back to its pick anchor and put it down where it came from
                rec.update(ok=False, stage="7_descend_contact", reason=why)
                # which body tripped the guard (Nov 21, log only; 68 fm15: 11.7 mm with every placed
                # brick still correct afterwards - a brick, or the plate itself?)
                rec["guard_moved_which"] = moved_which()
                rec["guard_plate_moved_mm"] = round(1000 * float(np.linalg.norm(
                    env.get_prim_robot_T(plate_path0)[:3, 3] - T_plate_d0[:3, 3])), 2)
                if os.environ.get("DESCENT_RECOVERY", "release") == "release":
                    # RELEASE IN PLACE (Oct 20): backing up with the brick still
                    # gripped dragged a wedged brick and the structure (type2/44
                    # 101 mm, type2/143 6 mm), and both scenes broke soon after.
                    # Open just past the brick, rise empty (watched), open fully.
                    gi_r = JOINT_NAMES.index(GRIP[ee])
                    qo = spg.base_cmd(env, ee); qo[gi_r] = float(rec["grasp"]["grip_q"]) + 0.002
                    await spg.hold(env, qo, 20)
                    m_r0 = moved_now()
                    T_r = r.FK(spg.read_q(env), [ee])[ee]
                    await spg.movel(env, arm, cs, T_r[:3, 3] + np.array([0, 0, 0.010]), R_place)
                    qo = spg.base_cmd(env, ee); qo[gi_r] = spg.GRIPPER_OPEN
                    await spg.hold(env, qo, 30)
                    await spg.movel(env, arm, cs, T_tip_seat[:3, 3] + np.array([0, 0, used_h]), R_place)
                    rec["released_in_place"] = True
                    rec["release_rise_moved_mm"] = round(moved_now() - m_r0, 2)
                    raise StopIteration
                # back up, watched: if backing up drags the structure (the brick
                # is caught on a neighbour), let the brick go and back up empty
                # (Oct 2, type2/143 part 16: the recovery moved the plate 54 mm)
                m_b0 = moved_now()
                okb, whyb, _ = await spg.movel(env, arm, cs, T_tip_seat[:3, 3] + np.array([0, 0, used_h]), R_place,
                                               keep_grip=True,
                                               guard=lambda: "drag" if moved_now() - m_b0 > 2.0 else "")
                rec["backup_moved_mm"] = round(moved_now() - m_b0, 2)
                if whyb == "drag":
                    gi_b = JOINT_NAMES.index(GRIP[ee])
                    qo = spg.base_cmd(env, ee); qo[gi_b] = spg.GRIPPER_OPEN
                    await spg.hold(env, qo, 30)
                    await spg.movel(env, arm, cs, T_tip_seat[:3, 3] + np.array([0, 0, used_h]), R_place)
                    rec["released_on_drag"] = True
                    raise StopIteration
                qb = spg.read_q(env)
                lock_b = {n: float(qb[i]) for i, n in enumerate(JOINT_NAMES) if n not in set(ARM[ee])}
                qg_b = qb.copy(); qg_b[idx] = np.asarray(c["q_transit"])
                pb = cli.plan_transit(JOINT_NAMES, ee, qb, lock_b, q_goal=qg_b, straight=False,
                                      world=world_now(pid), payload=PAY,
                                      tag=f"back_{pid}", payload_dz=PAY_DZ)
                rec["carried_back"] = bool(pb)
                if pb:
                    q_cmd = spg.base_cmd(env, ee, keep_grip=True)
                    for row in pb:
                        row = np.asarray(row, float)
                        q_cmd[idx] = row if len(row) == 7 else row[idx]
                        spg.apply(env, q_cmd); await env.step()
                    await spg.hold(env, q_cmd, 20)
                    rec["put_back_needed"] = True       # the fail path puts it down at its pick spot
                    rec["carry_back_moved_mm"] = round(moved_now() - m_b0, 2)
                else:
                    rec["hold_to_home"] = True          # do not open over the structure
                raise StopIteration
            if not ok:
                rec.update(ok=False, stage="7_descend", reason=why); raise StopIteration
            snapped = connected_any(path)
            pressed_mm = 0.0
            # the hole parts of the joints this press makes: the brick, and for an onto
            # press that carries riders (top-first stage 1) the riders too (ch13, 137:
            # 12 carried 17 and 18 onto 24 and 25; F was read on 12 only, stayed 0, and
            # the press went its full 6 mm and tilted the stack 21 deg)
            HOLES = {path}
            def press_state():
                # BrickSim's own per-pair numbers for THIS brick as the hole part:
                # the force the snap gate checks, and why a pair is not accepted
                ds = [d for d in get_assembly_debug_infos() if d.hole_path in HOLES]
                T_b = env.get_prim_robot_T(path)
                T_t = r.FK(spg.read_q(env), [ee])[ee]
                slip = 1000 * float(np.linalg.norm((np.linalg.inv(T_t) @ T_b)[:3, 3] - off[:3, 3]))
                out = {"F": round(max((abs(float(d.projected_force)) for d in ds), default=0.0), 3),
                       "pairs": len(ds), "acc": sum(1 for d in ds if d.accepted), "slip_mm": round(slip, 2),
                       "dz_mm": round(1000 * float((np.linalg.inv(T_seat) @ T_b)[2, 3]), 2)}
                if ds:
                    d = min(ds, key=lambda d: d.relative_distance)
                    out.update(rel_mm=round(1000 * float(d.relative_distance), 2),
                               pos_mm=round(1000 * float(d.position_error), 2),
                               tilt=round(float(d.tilt), 3), yaw=round(float(d.yaw_error), 3))
                return out
            rec["press_trace"] = [dict(depth_mm=0.0, **press_state())]
            if DEMO["rec"] is not None and DEMO["rec"].ep is not None:
                # first contact = the end of the descent, the start of the press: Segment B ends here (Nov 26)
                DEMO["rec"].ep["meta"]["contact_row"] = len(DEMO["rec"].ep["rows"])
                if DEMO["rec"].ep["meta"].get("seg_b_rows"):
                    DEMO["rec"].ep["meta"]["seg_b_rows"][1] = len(DEMO["rec"].ep["rows"])

            def press_force():
                return max((abs(float(d.projected_force)) for d in get_assembly_debug_infos()
                            if d.hole_path in HOLES), default=0.0)

            GRIP_PATH = {"tip_l": "/World/Robot/L_ee_link/joints/L_gripper_joint",
                         "tip_r": "/World/Robot/R_ee_link/joints/R_gripper_joint"}[ee]
            grip_set = {"now": None}

            def set_grip_force(v):
                # the gripper drive's maxForce at runtime (the old oracle's
                # _set_grip_force); only the press stroke is firmed
                if grip_set["now"] is not None and abs(grip_set["now"] - v) < 1e-6:
                    return
                from isaacsim.core.utils.stage import get_current_stage
                get_current_stage().GetPrimAtPath(GRIP_PATH).GetAttribute(
                    "drive:angular:physics:maxForce").Set(float(v))
                grip_set["now"] = v




            async def guarded_press():
                # state machine: press (admittance on F) -> on steady contact
                # without a snap, check the lateral error; if > ALIGN_TOL: lift,
                # shift the hand by -error, press again (ALIGN_TRIES at most)
                p0 = T_tip_seat[:3, 3].copy()
                q_meas = spg.read_q(env)
                q_cmd = spg.base_cmd(env, ee)
                z_off, xy, xy_goal = 0.0, np.zeros(3), np.zeros(3)
                state, steady, tries, fmax, zmax = "press", 0, 0, 0.0, 0.0
                jam = False
                m0 = moved_now()                 # what the descent already pushed
                blind_mm = float(os.environ.get("BLIND_GUARD_MM", "8"))
                gservo = os.environ.get("GRIP_SERVO", "1") == "1"
                gi = JOINT_NAMES.index(GRIP[ee])
                gmax = 0.1
                corr = []
                R_cmd, R_fix, tilt_fixes, ttrace = R_place.copy(), None, [], []
                seat_stop, z_hold = float(os.environ.get("PRESS_SEAT_STOP_MM", "0")), None
                # PRESS_F_TARGET_MAP="p:N[,p:N]" (Nov 23, off): a lower force target for brick p's
                # friction press, which ends once the force has held it for 20 steps; the brick is
                # left level and unsnapped for TOP_PRESS (closed jaws on its top). 68 part 16 in the
                # bin (one stud on 10, half over air): the full press slid and tipped it at 0.46-0.96 N
                # (gm6j, gm6m), past TOP_PRESS's 15 deg gate
                ft_ = pcl.F_TARGET
                for k in range(int(os.environ.get("PRESS_STEPS_MAX", "900"))):
                    F = press_force(); DEMO["F"] = F
                    fmax = max(fmax, F)
                    if state == "press" and PRESS_MODE == "guarded_steps":
                        # quick 0.5 mm steps at 10 mm/s with a dwell, as the old
                        # press (Oct 1: a slow 2 mm/s push let the tower under
                        # type2/143 part 9 give way at 0.91 N; one quick step
                        # snapped it) -- but no deeper step above F_CAP, and stop
                        # when the placed bricks are pushed (jam guard)
                        if F < pcl.F_CAP and moved_now() - m0 < pcl.JAM_MM:
                            phase_k = k % pcl.STEP_PERIOD
                            if phase_k < pcl.STEP_RAMP:
                                z_off = min(z_off + pcl.STEP_M / pcl.STEP_RAMP, PRESS_MAX)
                        else:
                            jam = jam or moved_now() - m0 >= pcl.JAM_MM
                        steady = steady + 1 if F >= 0.5 else 0
                        if steady >= 20 and tries < pcl.ALIGN_TRIES:
                            e, n = pcl.lateral_error(T_seat_true, env.get_prim_robot_T(path))
                            if n > pcl.ALIGN_TOL:
                                xy_goal = xy - e
                                corr.append(round(1000 * n, 2))
                                tries += 1
                                state = "lift"
                            steady = -10 ** 6 if n <= pcl.ALIGN_TOL else 0
                    elif state == "press":
                        # PRESS_DEPTH_MAP="p:mm[,p:mm]" (Nov 24, off): this brick's press goes at most this deep
                        # (default PRESS_MAX, 6 mm). 68 p16n: G19's landing reads F ~0 (max 0.015 N), so the press
                        # ran its full 6 mm blind and took 12's shove from 3.5 mm (descent) to 9.9 mm
                        pdm_ = {int(a_): float(b_) for a_, b_ in (x_.split(":") for x_ in os.environ.get("PRESS_DEPTH_MAP", "").split(",") if ":" in x_)}
                        z_new = pcl.admittance_step(z_off, F, spg.DT, f_target=ft_,
                                                    z_max=min(PRESS_MAX, pdm_[pid] / 1000.0) if pid in pdm_ else PRESS_MAX)
                        if seat_stop > 0 and z_hold is None and float(
                                (np.linalg.inv(T_seat_true) @ env.get_prim_robot_T(path))[2, 3]) < -seat_stop / 1000.0:
                            # PRESS_SEAT_STOP_MM (Nov 20, off): no deeper once the brick is this
                            # far BELOW its seat; hold the force there. 137 group 12, 2nd bin
                            # press: abs2 snapped at -0.18 mm (1.05 N); since abs4d the hand
                            # went on to -3.4 mm, the stack under it tilted 8 deg, no snap
                            z_hold = z_off
                        if z_hold is not None:
                            z_new = min(z_new, z_hold)
                        z_off = min(z_new, z_off) if jam else z_new
                        steady = steady + 1 if F >= 0.5 else 0
                        if steady >= 20 and tries < pcl.ALIGN_TRIES:
                            e, n = pcl.lateral_error(T_seat_true, env.get_prim_robot_T(path))
                            if n > pcl.ALIGN_TOL:
                                xy_goal = xy - e
                                corr.append(round(1000 * n, 2))
                                tries += 1
                                state = "lift"
                            steady = -10 ** 6 if n <= pcl.ALIGN_TOL else 0   # aligned: just press
                    elif state == "lift":
                        z_off = max(z_off - 0.005 * spg.DT, -pcl.ALIGN_LIFT)
                        if z_off <= -pcl.ALIGN_LIFT + 1e-6:
                            if R_fix is not None:
                                R_cmd, R_fix = R_fix @ R_cmd, None    # re-level, then press again
                            state = "shift"
                    elif state == "shift":
                        d = xy_goal - xy
                        step = 0.005 * spg.DT
                        xy = xy_goal.copy() if np.linalg.norm(d) <= step else xy + d / np.linalg.norm(d) * step
                        if np.allclose(xy, xy_goal):
                            state, steady = "press", 0
                    if gservo and state == 'press' and (F > 0.05):
                        # in contact: jaws commanded shut, force limit raised
                        # while the press force is under target (cap 0.5, the
                        # old baseline's PRESS_SERVO_MAX)
                        q_cmd[gi] = 0.0
                        if F < ft_:
                            cap_g = float(os.environ.get("PRESS_GRIP_MAX", pcl.GRIP_MAX))
                            gmax = min(cap_g, gmax + pcl.GRIP_STEP)
                        set_grip_force(gmax)
                    zmax = max(zmax, z_off)
                    tgt = p0 + xy - np.array([0.0, 0.0, z_off])
                    qdot, _, _, _ = cs.servo_step(arm, q_meas, tgt, R_cmd)
                    q_cmd[arm.iq] = np.clip(q_cmd[arm.iq] + qdot * spg.DT,
                                            q_meas[arm.iq] - spg.WINDUP, q_meas[arm.iq] + spg.WINDUP)
                    spg.apply(env, q_cmd)
                    await env.step()
                    q_meas = spg.read_q(env)
                    if k % 6 == 5 and connected_any(path):
                        return True, dict(steps=k + 1, align_mm=corr, fmax=round(fmax, 2),
                                          depth_max_mm=round(1000 * zmax, 2), state=state, jam=jam,
                                          tilt_fixes=tilt_fixes, tilt_trace=ttrace[:80] + ttrace[-10:],
                                          seat_hold_mm=None if z_hold is None else round(1000 * z_hold, 2))
                    # BLIND-PRESS GUARD (Oct 2): the force reading sees only this
                    # brick's stud-hole pairs. When the hand or brick pushes
                    # something else, F stays low while the structure is shoved
                    # (Oct 1: 30-120 mm at 0.7-0.9 N, then the scene blew up).
                    if k % 6 == 5 and blind_mm > 0 and F < 0.5 and moved_now() - m0 > blind_mm:
                        return False, dict(steps=k + 1, align_mm=corr, fmax=round(fmax, 2),
                                           depth_max_mm=round(1000 * zmax, 2), state="blind_stop", jam=jam,
                                           tilt_fixes=tilt_fixes, tilt_trace=ttrace[:80] + ttrace[-10:],
                                          seat_hold_mm=None if z_hold is None else round(1000 * z_hold, 2))
                return False, dict(steps=k + 1, align_mm=corr, fmax=round(fmax, 2),
                                   depth_max_mm=round(1000 * zmax, 2), state=state, jam=jam,
                                          tilt_fixes=tilt_fixes, tilt_trace=ttrace[:80] + ttrace[-10:],
                                          seat_hold_mm=None if z_hold is None else round(1000 * z_hold, 2))



            tamped = hang is not None          # HANG_PUSHUP: never press a hanging brick from above
            if not snapped and not tamped and PRESS_MODE in ("guarded", "guarded_steps"):
                try:
                    snapped, rec["guarded"] = await guarded_press()
                finally:
                    rec["grip_force_max"] = grip_set["now"]
                    set_grip_force(0.1)          # back to the stock limit before release
                pressed_mm = rec["guarded"]["depth_max_mm"]
                rec["press_trace"].append(dict(depth_mm=pressed_mm, **press_state()))
            if not snapped and not tamped and PRESS_MODE not in ("guarded", "guarded_steps"):
                # the press: PRESS_STEP steps down along -z, stop on the snap
                for k in range(int(round(PRESS_MAX / PRESS_STEP))):
                    tgt = T_tip_seat[:3, 3] - np.array([0, 0, PRESS_STEP * (k + 1)])
                    await spg.movel(env, arm, cs, tgt, R_place, v=0.01, max_steps=120)
                    await spg.hold(env, spg.base_cmd(env, ee), 3)
                    pressed_mm = round(1000 * PRESS_STEP * (k + 1), 2)
                    rec["press_trace"].append(dict(depth_mm=pressed_mm, **press_state()))
                    rec.setdefault("placed_moved_by_press_mm", []).append(moved_now())
                    if connected_any(path):
                        snapped = True
                        break
            T_b_end = env.get_prim_robot_T(path)
            # did the press move the bricks already placed (the support)?
            mv = {k: (1000 * float(np.linalg.norm(env.get_prim_robot_T(part_path(k))[:3, 3] - T0[:3, 3])),
                      spg.tilt_deg(env.get_prim_robot_T(part_path(k))))
                  for k, T0 in T_below0.items()}
            if mv:
                kmax = max(mv, key=lambda k: mv[k][0])
                rec["placed_moved_mm"] = {"part": kmax, "mm": round(mv[kmax][0], 2), "tilt_deg": round(mv[kmax][1], 2)}
            rel_end = np.linalg.inv(T_seat) @ T_b_end
            rec["end_rel_seat"] = {"dx_mm": round(1000 * float(rel_end[0, 3]), 2), "dy_mm": round(1000 * float(rel_end[1, 3]), 2),
                                   "dz_mm": round(1000 * float(rel_end[2, 3]), 2),
                                   "yaw_deg": round(math.degrees(math.atan2(rel_end[1, 0], rel_end[0, 0])), 1),
                                   "tilt_deg": round(spg.tilt_deg(T_b_end), 2)}
            T_tip_end = r.FK(spg.read_q(env), [ee])[ee]
            rec["brick_in_hand_end_mm"] = round(1000 * float(np.linalg.norm((np.linalg.inv(T_tip_end) @ T_b_end)[:3, 3] - off[:3, 3])), 2)
            rec.update(snapped=bool(snapped), pressed_mm=pressed_mm,
                       seat_err_mm=round(1000 * float(np.linalg.norm(T_b_end[:3, 3] - seat_xyz)), 2))
            rec["video_s"]["release"] = vt()
            plog_finish(pid, rec)
            demo_phase("release")
            # ---- 8, 9, 10
            # open, and WAIT until the fingers are measured open before rising
            # (Oct 1: part 7 of type2/44 rose with the hand after a fixed 30 steps)
            gi = JOINT_NAMES.index(GRIP[ee])
            if os.environ.get("RELEASE", "micro") == "micro":     # default since Oct 1 evening
                # MICRO-RELEASE and peel: the jaws are hinged, so a full open
                # swings the pads outward into the neighbours and wedges them
                # (Oct 1: next to placed bricks the jaws stayed at 0.03-0.13 of
                # 0.2). Open just past the brick, rise with a snag watch, open
                # fully only when clear of the structure.
                q_rel = float(rec["grasp"]["grip_q"]) + 0.002
                q_cmd = spg.base_cmd(env, ee); q_cmd[gi] = q_rel
                await spg.hold(env, q_cmd, 20)
                rec["release"] = {"q_rel": round(q_rel, 4), "q_at_rise": round(float(spg.read_q(env)[gi]), 4)}
                mv0 = moved_now()
                T_now = r.FK(spg.read_q(env), [ee])[ee]
                await spg.movel(env, arm, cs, T_now[:3, 3] + np.array([0, 0, 0.010]), R_place)
                snag = moved_now() - mv0
                rec["release"]["snag_first_10mm"] = round(snag, 2)
                if snag > 2.0:
                    # something is dragged: let go completely before rising more
                    q_cmd = spg.base_cmd(env, ee); q_cmd[gi] = spg.GRIPPER_OPEN
                    await spg.hold(env, q_cmd, 30)
                await spg.movel(env, arm, cs, T_now[:3, 3] + np.array([0, 0, 0.050]), R_place)
                q_cmd = spg.base_cmd(env, ee); q_cmd[gi] = spg.GRIPPER_OPEN
                await spg.hold(env, q_cmd, 30)
                rec["grip_q_at_rise"] = round(float(spg.read_q(env)[gi]), 4)
                rec["release"]["moved_by_retreat_mm"] = round(moved_now() - mv0, 2)
            else:
                q_cmd = spg.base_cmd(env, ee)
                q_cmd[gi] = spg.GRIPPER_OPEN
                await spg.hold(env, q_cmd, 30)
                n_open = 30
                while abs(spg.read_q(env)[gi] - spg.GRIPPER_OPEN) > 0.1 * abs(spg.GRIPPER_OPEN) and n_open < 120:
                    await spg.hold(env, q_cmd, 5); n_open += 5
                rec["open_steps"] = n_open
                rec["grip_q_at_rise"] = round(float(spg.read_q(env)[gi]), 4)
                mv0 = moved_now()
            await spg.movel(env, arm, cs, T_tip_seat[:3, 3] + np.array([0, 0, 0.150]), R_place)
            rec["moved_by_release_and_retreat_mm"] = round(moved_now() - mv0, 2)
            still = connected_any(path)
            rec.update(connected_after_release=bool(still), ok=bool(snapped and still),
                       stage="done", reason="" if (snapped and still) else ("not snapped" if not snapped else "lost after release"))
            # PLACE_TILT_MAX_DEG=N (Nov 26, off): a single brick that snapped but ends its press tilted more
            # than N deg from vertical is a failure (145 b1: brick 22 accepted at 7.9 deg, brick 23 on it failed;
            # b1 audit: 5 of 201 accepted bricks over 5 deg, 3 of them just before the failing brick)
            tmax_ = float(os.environ.get("PLACE_TILT_MAX_DEG", "0"))
            if tmax_ > 0:
                t_end_ = rec["end_rel_seat"]["tilt_deg"]
                rej_ = bool(rec["ok"]) and pcl.place_tilt_rejected(t_end_, tmax_)
                rec["place_tilt_gate"] = {"max_deg": tmax_, "tilt_deg": t_end_, "rejected": rej_}
                if rej_:
                    rec.update(ok=False, reason=f"placed tilted {t_end_:.1f} deg (> {tmax_:g})")
                    print(f"[place] PLACE_TILT_MAX_DEG part {pid}: rejected, tilt {t_end_:.1f} deg", flush=True)
            # DIRECT_NEXT=1 (Oct 30): if the NEXT brick uses the same arm, skip the
            # home trip; the next pick plans straight from this retreat pose (the
            # industrial cycle: stop only at pick and place). If the other arm is
            # next, this arm parks at home to clear the shared space over the plate.
            next_ee = None
            if bi + 1 < len(parts) and parts[bi + 1] in env.to_place_placed:
                ny = float(env.get_prim_robot_T(env.to_place_placed[parts[bi + 1]])[1, 3])
                next_ee = "tip_l" if ny >= 0 else "tip_r"
            if os.environ.get("DIRECT_NEXT", "0") == "1" and next_ee == ee and trials == 1:
                rec["home_skipped"] = True
                CYCLE["direct"] = True
            else:
                await spg.go_home(env, cli, cs, arm, ee, home, world_now(-1), f"home_{pid}", rec)
            # where the plate is after the return home (Oct 24: two scenes
            # broke between bricks, unattributed)
            rec["plate_shift_after_home_mm"] = round(1000 * float(np.linalg.norm(
                pf.plate_motion(plate_now(), PB["T0"])[:3, 3])), 2)
            if rec.get('ok'):
                placed.append(pid)
        except StopIteration:
            pass
        except Exception as ex:
            rec.update(ok=False, stage="exception", reason=f"{type(ex).__name__}: {str(ex)[:140]}")
        if task_mode and not rec.get("ok") and rec.get("stage") != "done":
            demo_phase("recover")
            try:
                set_grip_max(ee, 0.1)            # a failed brick never keeps a firmed grip
                if rec.get("hold_to_home"):
                    # still holding the brick above the plate: go home first,
                    # open there (outside the work volume), never over the plate
                    await spg.go_home(env, cli, cs, cs.ArmModel(r, ee, ARM[ee]), ee, home, world_now(-1), f"hold_home_{pid}", rec)
                if rec.get("stage") in ("6_carry", "6_preplace") or rec.get("put_back_needed"):
                    # the arm still holds the brick above its pick spot: put it
                    # back down before opening, not drop it 150 mm onto the bin
                    # (Oct 1: drops disturbed the bricks around them)
                    armp = cs.ArmModel(r, ee, ARM[ee])
                    okd, _, _ = await spg.movel(env, armp, cs, np.array([x, y, zg + 0.002]), R_pick, keep_grip=True)
                    rec["put_back"] = bool(okd)
                q_cmd = spg.base_cmd(env, ee); q_cmd[JOINT_NAMES.index(GRIP[ee])] = spg.GRIPPER_OPEN
                await spg.hold(env, q_cmd, 30)
                if rec.get("put_back"):
                    await spg.hold(env, q_cmd, 30)
                    await spg.movel(env, armp, cs, np.array([x, y, zg + 0.150]), R_pick)
                await spg.go_home(env, cli, cs, cs.ArmModel(r, ee, ARM[ee]), ee, home, world_now(-1), f"fail_home_{pid}", rec)
            except Exception as ex:
                rec["recover_error"] = str(ex)[:80]
        rec["video_s"]["end"] = vt()
        rec["layer"] = seats[pid]["layer"]
        rec["secs"] = round(time.time() - t0, 1)
        plog_finish(pid, rec)                      # a failed brick: stop the log here
        rows.append(rec)
        if DEMO["rec"] is not None:
            DEMO["rec"].end(dict(rec))
            DEMO["path"] = None
        print("[place]", rec, flush=True)
        if SCENE["broken"]:
            print("[place] scene broken: stopping the task run", flush=True)
            break
        # STOP_ON_FAIL=1 (Nov 20, off): stop at the first failed brick; the bricks
        # after it would only build on a wrong scene. retry_task.sh restores
        # snapshots/before_part<k>.json and works on brick k alone.
        if os.environ.get("STOP_ON_FAIL", "0") == "1" and not rec.get("ok"):
            print(f"[place] STOP_ON_FAIL: part {pid} failed, stopping the task run", flush=True)
            break

    # SNAPSHOT_AFTER=1 (Nov 8, off; for retry_task.sh): a restore run of the next
    # bricks of a snapshot's order (e.g. ONLY=k) saves the scene after them as
    # snapshots/after.json, in the snapshot format, pointing at the brick that
    # follows in the ORIGINAL order, so the task can be continued from there.
    if os.environ.get("SNAPSHOT_AFTER") == "1" and SNAP and not SCENE["broken"]:
        order = list(SNAP["parts_order"])
        i0 = int(SNAP["index"])
        if list(parts) == order[i0:i0 + len(parts)]:
            nxt = i0 + len(parts)
            take_snapshot(nxt, order[nxt] if nxt < len(order) else None, order=order, name="after.json")
            print(f"[place] SNAPSHOT_AFTER: next index {nxt} of {len(order)}", flush=True)
        else:
            print(f"[place] SNAPSHOT_AFTER skipped: parts {parts} are not the snapshot order "
                  f"{order[i0:i0 + len(parts)]}", flush=True)

    # THE COMPETITION CHECK (Oct 30). A brick's own `ok` only says it connected
    # to something. The competition counts a brick only if it covers exactly
    # the goal's cells (type, colour) and is joined to the plate's structure:
    # eval/achieved.py rebuilds the structure from the final poses in the plate
    # frame, eval/scorer.py scores it, and BrickSim's export_lego (the
    # organizers' extractor, from the snap topology) is a second opinion.
    COMP = {}
    if task_mode and not SCENE["broken"]:
        try:
            sys.path.insert(0, repo_root)
            from bricksim.topology.legolization import load_default_lego_library
            from eval.achieved import build_achieved, cross_check_export
            from eval.scorer import correct_bricks, n_bricks
            gname = "structure_goal.json" if CK else "structure.json"
            gpath = os.path.join(task_path, gname) if not CK else os.path.join(
                repo_root, "Multiple_Tasks", "tasks", CK["task"], "structure.json")
            goal = {k: v for k, v in json.load(open(gpath)).items() if str(k).isdigit()}
            Tp = plate_now()
            pc0 = (PB["mn"] + PB["mx"]) / 2
            ideal_T = {k: pf.seat_now(Tp, PB["T0"], pc0, allb[k]) for k in allb}
            actual_T = {k: env.get_prim_robot_T(part_path(k)) for k in allb
                        if k in env.to_place_placed or k in env.pre_placed_parts}
            joined = set(bcore.compute_connected_component(plate_path0)[0])
            assembled = {k for k in allb if part_path(k) in joined}
            lib = load_default_lego_library()
            achieved, info = build_achieved(goal, Tp, ideal_T, actual_T, lib, assembled)
            right = correct_bricks(goal, achieved)
            COMP = {"correct_bricks": right, "goal_bricks": n_bricks(goal),
                    "joined_to_plate": len(assembled), "fit_residual_mm": round(info["fit_residual_mm"], 4)}
            # which bricks the scorer accepts, one by one
            from eval.scorer import brick_signature
            good = []
            for k, b in goal.items():
                if k in achieved and brick_signature(achieved[k], lib) == brick_signature(b, lib):
                    good.append(int(k))
            COMP["correct_parts"] = sorted(good)
            COMP["ok_but_not_correct"] = sorted(r["part"] for r in rows if r.get("ok") and r["part"] not in good)
            try:
                xc = cross_check_export(bcore.export_lego(-1), goal, lib)
                # a symmetric brick placed turned by 180 deg (the controller picks
                # the smaller wrist turn) covers the same cells; BrickSim records
                # the connection in the brick's flipped frame (yaw differs by 2)
                flips = [m for m in xc.get("mismatches", [])
                         if m["hole"] in good and (int(m["export"][1]) - int(m["goal"][1])) % 4 == 2]
                xc["flip180"] = len(flips)
                xc["real_mismatches"] = [m for m in xc.get("mismatches", []) if m not in flips]
                xc["agree"] = not xc["real_mismatches"]
                COMP["export_lego_check"] = xc
            except Exception as ex:
                COMP["export_lego_check"] = {"error": repr(ex)[:160]}
        except Exception as ex:
            COMP = {"error": repr(ex)[:200]}
        print(f"[place] COMPETITION {json.dumps(COMP, default=str)}", flush=True)
    if VID["w"] is not None:
        VID["w"].release()
        print(f"[place] video saved: {VID['path']} ({VID['frames']} frames)", flush=True)
    summ = {"task": task_path, "task_mode": task_mode, "bricks": len(rows), "competition": COMP,
            "ok": sum(1 for q in rows if q.get("ok")), "by_stage": {},
            "movej_retries_used": dict(spg.VIA_COUNT),
            "carry_staged": sum(1 for q in rows if q.get("carry_staged")),
            "home_recovered": {k: sum(1 for q in rows if q.get("home_recovered") == k) for k in ("ceiling", "hard_reset")}}
    if task_mode:
        # the end state, re-checked: every placed brick still connected?
        summ["connected_at_end"] = sum(1 for k in placed if connected_any(part_path(k)))
    for q in rows:
        if not q.get("ok"):
            k = f"{q.get('stage')}: {q.get('reason')}"
            summ["by_stage"][k] = summ["by_stage"].get(k, 0) + 1
    json.dump({"summary": summ, "rows": rows}, open(os.path.join(out_dir, f"place_{tag}.json"), "w"), indent=1)
    print("[place] SUMMARY", json.dumps(summ), flush=True)
    print("[place] DONE", flush=True)
    os._exit(0)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
