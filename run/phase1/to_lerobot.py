"""Convert RECORD_DEMO episodes (demo_recorder.py) into a LeRobot v3 dataset.

    python run/phase1/to_lerobot.py <demos root> <out dir> [--size 320x240]
        [--include-failed] [--head] [--limit N] [--repo-id roco/brick_place]

<demos root> is searched for demos/index.jsonl (one per task run), e.g. the
folder where rec1_demos.tar was unpacked. One brick episode = one LeRobot
episode. Frames are at 30 fps (the recorder keeps every 2nd sim step).

Features (learning_plan.md section 2):
  observation.images.workspace   fixed workspace camera, BrickCraft dimming:
                                 25 % outside the target + seat masks, 10 px edge
  observation.images.wrist_left  raw wrist cameras
  observation.images.wrist_right
  observation.images.head        only with --head (it does not see the plate)
  observation.state              23 measured joints + press force (N, 0 outside the press)
  observation.environment_state  11 numbers, the target vector:
                                 seat in the active tip frame (dx dy dz m, sin/cos yaw),
                                 pick pose in the active tip frame (same 5),
                                 arm (+1 right, -1 left)
  action                         23 commanded joints (absolute positions): the command sent
                                 AFTER this frame's observation (--action-shift 1, Nov 14).
                                 The recorder stores, in row i, the command sent BEFORE
                                 observation i, so action[i] = q_cmd[i + 1] and the last
                                 row of an episode is dropped. --action-shift 0 gives the
                                 old labels (one row early; rec1 was converted like that).
                                 --image-delay N pairs observation i with image i + N
                                 (the image shows the scene N rows late; measured 1, Nov 14).
  phase, brick_pose, success     for evaluation only, never a policy input
  task_success, method_index,    chain mode (--chain LABEL, Nov 17): the task's chain is
  chain_index, chain_step        complete (1/0; -1 outside chain mode); the method that
                                 placed the brick (meta/roco_methods.json, 0 = recipe);
                                 the task (chain) and the brick's place in it. Not policy inputs.

Frames: the robot frame (base), metres, radians. The tip frames are the URDF
frames tip_l / tip_r (pinocchio FK agrees with the recorded tip_seat_T to
0.7 mm / 0.05 deg at release, Nov 8). The pick pose is the tip pose that
grasps the brick at its start pose (the spawn pose, known to the sequencer)
with the grasp the controller used (taken when the brick first rises 5 mm).
The brick pose during the episode is simulator-only.

Only successful episodes by default (behaviour cloning); --include-failed keeps
the others with success = 0. Successful = the controller's ok (snapped, and
still joined after release) AND the seat check: in the last frame the brick is
within --seat-tol-mm (2) and --seat-tol-deg (2, up to a 180 deg turn, 90 for a
square brick) of its seat. rec1 (Nov 8): the 64 ok bricks end 0.0003 mm / 0.0005
deg from the seat; the failed ones 4-196 mm, or sunk 6+ mm. A list of source folders per episode is written to
<out dir>/meta/roco_sources.jsonl.

Chain mode (Nov 17): --chain rec6 builds one
chain per task from the first pass and its retry runs (episode_chain.py) and
converts only the episodes on the chain, in chain order: each brick once, in
the scene it really had. Failed method runs and the bricks a first pass placed
after a failed brick are left out. --only-complete keeps the complete tasks.
An episode that cannot be read is skipped and listed (meta/roco_skipped.jsonl).
--val-tasks puts the named tasks at the end and writes splits train/val
(held-out tasks, not held-out frames). --task-text brick gives every episode
its own sentence (brick size and layer).
"""
import argparse
import glob
import json
import math
import os
import re
import sys

# Windows PC: numpy's MKL and torch bring two OpenMP runtimes that cannot share
# a process; sequential MKL loads none. Must be set before numpy is imported.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CAMS = {"workspace": "Workspace_Camera", "wrist_left": "Wrist_Left_Camera",
        "wrist_right": "Wrist_Right_Camera", "head": "Head_Camera"}
TASK_TEXT = "pick the target brick and press it onto its seat"
# --target / --segment (Nov 26): set by main(); module level so every converter path uses them
TARGET = "seat"      # "seat": tip_seat_T (teacher's aim, measured brick in the hand); "cmd": tip_seat_T_cmd
SEGMENT = "all"      # "all": the whole brick episode; "b": Segment B only (handover pose -> first contact)
ENV_NAMES = ["seat_dx", "seat_dy", "seat_dz", "seat_sin_yaw", "seat_cos_yaw",
             "pick_dx", "pick_dy", "pick_dz", "pick_sin_yaw", "pick_cos_yaw", "arm"]


def target_vector(T_tip, T_goal):
    """Goal pose in the tip frame: (dx, dy, dz, sin yaw, cos yaw). Yaw is the
    rotation about the tip z axis from the tip to the goal."""
    T_tip, T_goal = np.asarray(T_tip, float), np.asarray(T_goal, float)
    R = T_tip[:3, :3]
    d = R.T @ (T_goal[:3, 3] - T_tip[:3, 3])
    Rr = R.T @ T_goal[:3, :3]
    yaw = math.atan2(Rr[1, 0], Rr[0, 0])
    return np.array([d[0], d[1], d[2], math.sin(yaw), math.cos(yaw)])


def pick_tip_goal(T_brick0, T_tip_seat, T_seat):
    """Tip pose that holds the brick at its start pose with the same grasp as at
    the seat: T_brick0 @ inv(T_seat) @ T_tip_seat."""
    return np.asarray(T_brick0) @ np.linalg.inv(np.asarray(T_seat)) @ np.asarray(T_tip_seat)


def grasp_offset(T_tips, T_bricks, rise=0.005):
    """Brick pose in the tip frame at the first frame where the brick is `rise`
    above its start height (it is held). None if it never rises."""
    z0 = T_bricks[0][2, 3]
    for Tt, Tb in zip(T_tips, T_bricks):
        if Tb[2, 3] > z0 + rise:
            return np.linalg.inv(Tt) @ Tb
    return None


def seat_error(T_seat, T_brick, square=False):
    """Final brick pose against its seat: (position error mm, rotation error deg).
    A brick turned 180 deg about z covers the same cells (90 deg for a square
    brick), so the rotation error is the smallest over those turns."""
    T_seat, T_brick = np.asarray(T_seat, float), np.asarray(T_brick, float)
    pos = 1000.0 * float(np.linalg.norm(T_brick[:3, 3] - T_seat[:3, 3]))
    Rr = T_seat[:3, :3].T @ T_brick[:3, :3]
    best = 180.0
    for k in range(4 if square else 2):
        a = (math.pi / 2 if square else math.pi) * k
        Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        c = (np.trace(Rz.T @ Rr) - 1.0) / 2.0
        best = min(best, math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    return pos, best


def pose7(T):
    """xyz + quaternion wxyz of a 4x4 pose."""
    T = np.asarray(T, float)
    R = T[:3, :3]
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([T[0, 3], T[1, 3], T[2, 3], w, x, y, z])


def read_video(path):
    """All frames of an mp4 as uint8 RGB (N, H, W, 3)."""
    import av
    with av.open(path) as f:
        return np.stack([fr.to_ndarray(format="rgb24") for fr in f.decode(video=0)])


def find_runs(root):
    return sorted(glob.glob(os.path.join(root, "**", "demos", "index.jsonl"), recursive=True))


def features(size, head, joint_names=None):
    w, h = size
    img = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    f = {f"observation.images.{k}": dict(img) for k in CAMS if head or k != "head"}
    jn = list(joint_names) if joint_names and len(joint_names) == 23 else None
    f["observation.state"] = {"dtype": "float32", "shape": (24,), "names": jn and jn + ["press_force"]}
    f["observation.environment_state"] = {"dtype": "float32", "shape": (len(ENV_NAMES),), "names": ENV_NAMES}
    f["action"] = {"dtype": "float32", "shape": (23,), "names": jn}
    f["phase"] = {"dtype": "int64", "shape": (1,), "names": None}
    f["brick_pose"] = {"dtype": "float32", "shape": (7,), "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]}
    f["success"] = {"dtype": "int64", "shape": (1,), "names": None}
    for k in ("task_success", "method_index", "chain_index", "chain_step"):
        f[k] = {"dtype": "int64", "shape": (1,), "names": None}
    return f


NO_CHAIN = {"task_success": -1, "method_index": 0, "chain_index": -1, "chain_step": -1}


def brick_text(meta):
    """One sentence per brick (finding F of section 10)."""
    L, W = (meta.get("LW") or [0, 0])[:2]
    return f"pick the {L}x{W} brick and press it onto its seat on layer {meta.get('layer', 0)}"


class Kinematics:
    def __init__(self):
        import camera_views as cv
        self.cv = cv
        self.m, self.d, _ = cv.load_robot()

    def tip(self, names, q, ee):
        self.cv.fk(self.m, self.d, self.cv.q_from(self.m, names, q))
        return self.cv.frame_T(self.m, self.d, ee)


def episode_frames(ep_dir, size, head, kin, ok, action_shift=1, image_delay=1, task=TASK_TEXT, extra=None):
    """Yield one LeRobot frame dict per recorded step (the last
    max(action_shift, image_delay) rows have no action or image and are dropped)."""
    import cv2
    import mask_projection as mproj
    meta = json.load(open(os.path.join(ep_dir, "meta.json")))
    z = np.load(os.path.join(ep_dir, "low_dim.npz"))
    n = len(z["step"])
    q, q_cmd = z["q"], z["q_cmd"].copy()
    force = np.nan_to_num(z["force"], nan=0.0)
    # forward-fill commands that were not captured on a step (none seen so far)
    for i in range(n):
        if not np.all(np.isfinite(q_cmd[i])):
            q_cmd[i] = q_cmd[i - 1] if i else q[i]
    ee = meta["arm"]
    T_seat, T_tip_seat = np.array(meta["seat_T"]), np.array(meta["tip_seat_T"])
    # rows of the episode to write: all, or Segment B only (--segment b, Nov 26): from the handover pose
    # to first contact (meta seg_b_rows, written when HANDOVER_NOISE_MM was on)
    i0, i1 = 0, n
    if SEGMENT == "b":
        sb_ = meta.get("seg_b_rows") or [None, None]
        if sb_[0] is None or sb_[1] is None or not 0 <= sb_[0] < sb_[1] <= n:
            raise ValueError(f"no Segment B rows in meta ({sb_})")
        i0, i1 = int(sb_[0]), int(sb_[1])
    tips = [kin.tip(meta["joint_names"], q[i], ee) for i in range(n)]
    if TARGET == "cmd":
        # --target cmd (Nov 26): the goal from the COMMANDED grasp (no teacher noise, no slip); the brick's
        # real place in the hand is left to the cameras
        if "tip_seat_T_cmd" not in meta or "grasp_off_cmd" not in meta:
            raise ValueError("no tip_seat_T_cmd / grasp_off_cmd in meta (recorded before Nov 26?)")
        T_tip_seat = np.array(meta["tip_seat_T_cmd"])
        T_pick = z["brick_T"][0] @ np.linalg.inv(np.array(meta["grasp_off_cmd"]))
    else:
        # the grasp the controller really used (a symmetric brick is often placed
        # turned 180 deg, so the nominal seat gives the wrong grasp yaw)
        off = grasp_offset(tips, z["brick_T"])
        T_pick = (z["brick_T"][0] @ np.linalg.inv(off) if off is not None
                  else pick_tip_goal(z["brick_T"][0], T_tip_seat, T_seat))
    arm = 1.0 if ee == "tip_r" else -1.0
    vids = {}
    for k, cam in CAMS.items():
        if k == "head" and not head:
            continue
        vids[k] = read_video(os.path.join(ep_dir, f"{cam}.mp4"))
    m_t = read_video(os.path.join(ep_dir, "Workspace_Camera_mask_target.mp4"))
    m_s = read_video(os.path.join(ep_dir, "Workspace_Camera_mask_seat.mp4"))
    for k, v in list(vids.items()) + [("mask_target", m_t), ("mask_seat", m_s)]:
        if len(v) != n:
            raise ValueError(f"{ep_dir}: {k} has {len(v)} frames, low_dim has {n}")
    for i in range(i0, min(i1, n - max(action_shift, image_delay))):
        T_tip = tips[i]
        env =np.concatenate([target_vector(T_tip, T_tip_seat), target_vector(T_tip, T_pick), [arm]])
        fr = {"task": task,
              "observation.state": np.concatenate([q[i], [force[i]]]).astype(np.float32),
              "observation.environment_state": env.astype(np.float32),
              "action": q_cmd[i + action_shift].astype(np.float32),
              "phase": np.array([z["phase"][i]], dtype=np.int64),
              "brick_pose": pose7(z["brick_T"][i]).astype(np.float32),
              "success": np.array([int(ok)], dtype=np.int64)}
        for k, v in (extra or NO_CHAIN).items():
            fr[k] = np.array([int(v)], dtype=np.int64)
        for k, v in vids.items():
            img = v[i + image_delay]
            if k == "workspace":
                mask = np.maximum(m_t[i + image_delay, :, :, 0], m_s[i + image_delay, :, :, 0])
                mask = np.where(mask > 127, 255, 0).astype(np.uint8)
                img = mproj.dim(img, mask)
            fr[f"observation.images.{k}"] = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        yield fr


def episode_seat_error(ep_dir):
    """seat_error of the brick in the last recorded frame; None without a seat pose
    (the episode failed before the place)."""
    meta = json.load(open(os.path.join(ep_dir, "meta.json")))
    if "seat_T" not in meta:
        return None
    T_last = np.load(os.path.join(ep_dir, "low_dim.npz"))["brick_T"][-1]
    LW = meta.get("LW") or [0, 1]
    return seat_error(meta["seat_T"], T_last, square=LW[0] == LW[1])


def _stat_array(v):
    """A stat read from Parquet: nested object arrays -> one numeric array."""
    if isinstance(v, np.ndarray) and v.dtype == object:
        return np.stack([_stat_array(x) for x in v])
    return np.asarray(v)


def fix_stats(out):
    """Rebuild meta/stats.json from the per-episode stats, with int64 counts.
    LeRobot adds each episode into a running total with the numpy default int.
    On Windows with numpy 1.x that is int32: past 2**31 sampled image pixels
    (about 110,000 frames at 320x240) the count wraps, and the image mean and std
    become negative and NaN. The per-episode stats are correct."""
    import pandas as pd
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.utils import write_stats
    from pathlib import Path
    files = sorted(glob.glob(os.path.join(out, "meta", "episodes", "*", "*.parquet")))
    df = pd.concat([pd.read_parquet(p) for p in files])
    eps = []
    for _, row in df.iterrows():
        st = {}
        for col in df.columns:
            if col.startswith("stats/"):
                _, feat, key = col.split("/", 2)
                v = _stat_array(row[col])
                st.setdefault(feat, {})[key] = v.astype(np.int64) if key == "count" else v.astype(np.float64)
        eps.append(st)
    stats = aggregate_stats(eps)
    write_stats(stats, Path(out))
    bad = [f for f, s in stats.items() if not all(np.isfinite(np.asarray(v, float)).all() for v in s.values())]
    print(f"stats rebuilt from {len(eps)} episodes (int64 counts); non-finite: {bad or 'none'}", flush=True)
    return stats


def convert(root, out, size=(320, 240), include_failed=False, head=False, limit=None,
            repo_id="roco/brick_place", vcodec="libsvtav1", seat_tol_mm=2.0, seat_tol_deg=2.0,
            action_shift=1, image_delay=1):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    runs = find_runs(root)
    if not runs:
        raise SystemExit(f"no demos/index.jsonl under {root}")
    first = sorted(glob.glob(os.path.join(os.path.dirname(runs[0]), "ep_*", "meta.json")))
    names = json.load(open(first[0])).get("joint_names") if first else None
    ds = LeRobotDataset.create(repo_id=repo_id, fps=30, features=features(size, head, names), root=out,
                               robot_type="dexmate_vega_1u", use_videos=True, vcodec=vcodec)
    kin = Kinematics()
    sources, skipped, off_seat = [], 0, []
    try:
        for idx in runs:
            run_dir = os.path.dirname(idx)
            for line in open(idx):
                e = json.loads(line)
                if not e.get("ok") and not include_failed:
                    skipped += 1
                    continue
                if limit is not None and len(sources) >= limit:
                    break
                ep_dir = os.path.join(run_dir, e["dir"])
                # seat check: an episode the controller calls ok must also END
                # with the brick on its seat (ok only says "joined to something")
                err = episode_seat_error(ep_dir)
                on_seat = (err is not None and seat_tol_mm > 0
                           and err[0] <= seat_tol_mm and err[1] <= seat_tol_deg) or seat_tol_mm <= 0
                good = bool(e.get("ok")) and on_seat
                if e.get("ok") and not on_seat:
                    off_seat.append((os.path.relpath(ep_dir, root), err))
                    print(f"OFF SEAT (ok but not on its seat): {off_seat[-1]}", flush=True)
                if not good and not include_failed:
                    skipped += 1
                    continue
                n_fr = 0
                try:
                    for fr in episode_frames(ep_dir, size, head, kin, good, action_shift, image_delay):
                        ds.add_frame(fr)
                        n_fr += 1
                except ValueError as ex:
                    if n_fr:
                        raise
                    skipped += 1        # --target cmd / --segment b on an episode without the needed meta
                    print(f"SKIPPED {os.path.relpath(ep_dir, root)}: {ex}", flush=True)
                    continue
                ds.save_episode()
                meta = json.load(open(os.path.join(ep_dir, "meta.json")))
                sources.append({"episode_index": len(sources), "source": os.path.relpath(ep_dir, root),
                                "task": meta["task"], "part": meta["part"], "LW": meta["LW"],
                                "layer": meta["layer"], "arm": meta["arm"], "ok": bool(e.get("ok")),
                                "success": good, "frames": n_fr,
                                "seat_err_mm": None if err is None else round(err[0], 3),
                                "seat_err_deg": None if err is None else round(err[1], 3)})
                print(f"episode {len(sources) - 1}: {sources[-1]['source']} ({e['steps']} frames)", flush=True)
    finally:
        ds.finalize()  # without it the Parquet files are corrupt
    if sources:
        fix_stats(out)
    with open(os.path.join(out, "meta", "roco_sources.jsonl"), "w") as f:
        for s in sources:
            f.write(json.dumps(s) + "\n")
    print(f"done: {len(sources)} episodes, {skipped} failed episodes skipped "
          f"({len(off_seat)} of them ok but off their seat) -> {out}")
    return sources


def task_dirs(roots):
    """{task name: [folders run/tasks/<task> under each root]}."""
    out = {}
    for r in roots:
        for d in sorted(glob.glob(os.path.join(r, "**", "type2_*"), recursive=True)):
            if os.path.isdir(d) and os.path.basename(os.path.dirname(d)) == "tasks":
                out.setdefault(os.path.basename(d), []).append(d)
    return out


GEN_TASKS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "Multiple_Tasks", "tasks", "type2_gen")


def test_task(task_dir, gen_root=GEN_TASKS):
    """True for a generated test task (run folder type2_gen_<id> whose source.json "use" starts with "test":
    the 10 held-out procedural structures and the BrickGPT OOD set). Nov 26: these must never reach
    a training dataset."""
    if not task_dir.startswith("type2_gen_"):
        return False
    p = os.path.join(gen_root, task_dir[len("type2_gen_"):], "source.json")
    return os.path.exists(p) and str(json.load(open(p)).get("use", "")).startswith("test")


def plan_chains(roots, label, retry_labels=None, meta_root=None, only_complete=False, val_tasks=(),
                allow_test=False, gen_root=GEN_TASKS):
    """The chains to convert: train tasks first, then the val tasks. Refuses generated test tasks unless
    allow_test (an eval dataset)."""
    import episode_chain as ec
    chains = []
    for t, dirs in sorted(task_dirs(roots).items()):
        c = ec.task_chain(dirs, label, retry_labels, os.path.join(meta_root, t) if meta_root else None)
        if c is None or (only_complete and not c["complete"]):
            continue
        c["task_dir"] = t
        chains.append(c)
    test = [c["task_dir"] for c in chains if test_task(c["task_dir"], gen_root)]
    if test and not allow_test:
        raise SystemExit(f"REFUSING: test tasks (held out / out of distribution) in the chains: {test}; "
                         f"--allow-test is only for an eval dataset")
    val = [c for c in chains if c["task_dir"] in val_tasks]
    missing = set(val_tasks) - {c["task_dir"] for c in val}
    if missing:
        raise SystemExit(f"--val-tasks not found among the chains: {sorted(missing)}")
    return [c for c in chains if c["task_dir"] not in val_tasks] + val, len(val)


def run_kind(chain, run):
    if run == chain["runs"][0]:
        return "first_pass"
    return "method" if re.search(r"_r\d+m\d+$", run) else "continuation"


def convert_chains(roots, out, label, retry_labels=None, meta_root=None, only_complete=False,
                   val_tasks=(), size=(320, 240), include_failed=False, head=False, limit=None,
                   repo_id="roco/brick_place", vcodec="libsvtav1", seat_tol_mm=2.0, seat_tol_deg=2.0,
                   action_shift=1, image_delay=1, task_text="brick", streaming=True, allow_test=False):
    """Chain mode: one chain per task (episode_chain.py), its episodes in chain order."""
    import episode_chain as ec
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    chains, n_val = plan_chains(roots, label, retry_labels, meta_root, only_complete, val_tasks, allow_test)
    if not chains:
        raise SystemExit(f"REFUSING: no chain with first pass label {label} under {roots}")
    for c in chains:
        if c["problems"]:
            print(f"CHAIN PROBLEM {c['task_dir']}: {c['problems']}", flush=True)
    methods = ["recipe"]
    for c in chains:
        for r, _ in c["steps"]:
            if c["method"][r] not in methods:
                methods.append(c["method"][r])
    names = None
    for c in chains:
        for r, e in c["steps"]:
            m = os.path.join(c["run_info"][r]["dir"], "demos", e["dir"], "meta.json")
            if os.path.exists(m):
                names = json.load(open(m)).get("joint_names")
                break
        if names:
            break
    # streaming_encoding: frames go straight into the encoder (no PNG per frame;
    # Nov 17: the PNG path took about 3 min per episode on the PC)
    ds = LeRobotDataset.create(repo_id=repo_id, fps=30, features=features(size, head, names), root=out,
                               robot_type="dexmate_vega_1u", use_videos=True, vcodec=vcodec,
                               streaming_encoding=streaming)
    kin = Kinematics()
    sources, skipped, off_seat = [], [], []
    first_val = None
    try:
        for ci, c in enumerate(chains):
            if ci == len(chains) - n_val:
                first_val = len(sources)
            rows = {}
            for r in c["runs"]:
                for row in c["run_info"][r]["rows"]:
                    rows[(r, row.get("part"))] = row
            for k, (r, e) in enumerate(c["steps"]):
                if limit is not None and len(sources) >= limit:
                    break
                ep_dir = os.path.join(c["run_info"][r]["dir"], "demos", e["dir"])
                why, n_fr, good = None, 0, False
                try:
                    err = episode_seat_error(ep_dir)
                    meta = json.load(open(os.path.join(ep_dir, "meta.json")))
                except Exception as ex:
                    err, meta, why = None, None, f"{type(ex).__name__}: {str(ex)[:100]}"
                if why is None:
                    on_seat = seat_tol_mm <= 0 or (err is not None and err[0] <= seat_tol_mm and err[1] <= seat_tol_deg)
                    good = bool(e.get("ok")) and on_seat
                    if e.get("ok") and not on_seat:
                        off_seat.append((ep_dir, err))
                        print(f"OFF SEAT (ok but not on its seat): {off_seat[-1]}", flush=True)
                    if not good and not include_failed:
                        skipped.append({"source": ep_dir, "why": "failed" if not e.get("ok") else "off seat"})
                        continue
                    extra = {"task_success": int(bool(c["complete"])), "method_index": methods.index(c["method"][r]),
                             "chain_index": ci, "chain_step": k}
                    text = brick_text(meta) if task_text == "brick" else TASK_TEXT
                    try:
                        for fr in episode_frames(ep_dir, size, head, kin, good, action_shift, image_delay, text, extra):
                            ds.add_frame(fr)
                            n_fr += 1
                        ds.save_episode()
                    except Exception as ex:
                        ds.clear_episode_buffer()
                        why = f"{type(ex).__name__}: {str(ex)[:100]}"
                if why is not None:
                    skipped.append({"source": ep_dir, "why": why})
                    print(f"SKIPPED (unreadable) {ep_dir}: {why}", flush=True)
                    continue
                row = rows.get((r, e["part"]), {})
                sources.append({"episode_index": len(sources), "source": ep_dir, "task": meta["task"],
                                "task_dir": c["task_dir"], "part": meta["part"], "LW": meta["LW"],
                                "layer": meta["layer"], "arm": meta["arm"], "ok": bool(e.get("ok")),
                                "success": good, "task_success": bool(c["complete"]), "frames": n_fr,
                                "run": r, "kind": run_kind(c, r), "chain_index": ci, "chain_step": k,
                                "method": c["method"][r], "method_index": extra["method_index"],
                                "flags": ec.flags(row), "text": text,
                                "split": "val" if ci >= len(chains) - n_val else "train",
                                "seat_err_mm": None if err is None else round(err[0], 3),
                                "seat_err_deg": None if err is None else round(err[1], 3)})
                print(f"episode {len(sources) - 1}: {c['task_dir']} step {k} part {e['part']} "
                      f"{c['method'][r]} ({n_fr} frames)", flush=True)
    finally:
        ds.finalize()  # without it the Parquet files are corrupt
    if sources:
        fix_stats(out)
    n = len(sources)
    info_p = os.path.join(out, "meta", "info.json")
    info = json.load(open(info_p))
    info["splits"] = ({"train": f"0:{first_val}", "val": f"{first_val}:{n}"} if n_val and first_val is not None
                      else {"train": f"0:{n}"})
    json.dump(info, open(info_p, "w"), indent=4)
    with open(os.path.join(out, "meta", "roco_sources.jsonl"), "w") as f:
        for s_ in sources:
            f.write(json.dumps(s_) + "\n")
    with open(os.path.join(out, "meta", "roco_skipped.jsonl"), "w") as f:
        for s_ in skipped:
            f.write(json.dumps(s_) + "\n")
    json.dump(methods, open(os.path.join(out, "meta", "roco_methods.json"), "w"), indent=1)
    json.dump([{"chain_index": i, "task_dir": c["task_dir"], "complete": c["complete"], "goal": c["goal"],
                "runs": c["runs"], "methods": c["method"], "checked_cuts": c["checked_cuts"],
                "problems": c["problems"], "first_passes": c["first_passes"],
                "steps": [[r, e["part"], bool(e.get("ok"))] for r, e in c["steps"]]} for i, c in enumerate(chains)],
              open(os.path.join(out, "meta", "roco_chains.json"), "w"), indent=1)
    n_unread = sum(1 for s_ in skipped if s_["why"] not in ("failed", "off seat"))
    print(f"done: {n} episodes from {len(chains)} chains ({sum(bool(c['complete']) for c in chains)} complete), "
          f"{len(skipped)} skipped ({n_unread} unreadable), {len(off_seat)} ok but off their seat, "
          f"splits {info['splits']} -> {out}")
    return sources


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--fix-stats", action="store_true",
                    help="root is a finished dataset: only rebuild meta/stats.json (int64 counts)")
    ap.add_argument("--size", default="320x240")
    ap.add_argument("--include-failed", action="store_true")
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--repo-id", default="roco/brick_place")
    ap.add_argument("--vcodec", default="libsvtav1")
    ap.add_argument("--seat-tol-mm", type=float, default=2.0, help="0 turns the seat check off")
    ap.add_argument("--seat-tol-deg", type=float, default=2.0)
    ap.add_argument("--action-shift", type=int, default=1, help="action[i] = q_cmd[i + N]; 0 = the old labels")
    ap.add_argument("--image-delay", type=int, default=1, help="rows the image is behind the joints")
    ap.add_argument("--chain", metavar="LABEL", help="chain mode: the first pass label (e.g. rec6); root may be a comma list")
    ap.add_argument("--retry-labels", help="comma list, default LABEL + 'rt'")
    ap.add_argument("--meta-root", help="run/tasks folder with settings.txt, snapshots, place_*.json (default: the demos root)")
    ap.add_argument("--only-complete", action="store_true")
    ap.add_argument("--val-tasks", default="", help="comma list of task folders (type2_Y,...) held out as split val")
    ap.add_argument("--task-text", choices=["brick", "fixed"], default="brick")
    ap.add_argument("--allow-test", action="store_true",
                    help="chain mode: allow generated test tasks (held out / OOD); only for an eval dataset")
    ap.add_argument("--no-streaming", action="store_true", help="chain mode: write PNG frames first (slow)")
    ap.add_argument("--target", choices=["seat", "cmd"], default="seat",
                    help="goal in the target vector: seat = the teacher's aim (measured brick in the hand); "
                         "cmd = the commanded grasp, no noise (Nov 26; needs recordings with tip_seat_T_cmd)")
    ap.add_argument("--segment", choices=["all", "b"], default="all",
                    help="b = only Segment B rows (handover pose -> first contact; needs meta seg_b_rows)")
    a = ap.parse_args()
    global TARGET, SEGMENT
    TARGET, SEGMENT = a.target, a.segment
    if a.fix_stats:
        fix_stats(a.root)
        return
    if not a.out:
        ap.error("out is required")
    w, h = (int(v) for v in a.size.split("x"))
    if a.chain:
        convert_chains(a.root.split(","), a.out, a.chain, a.retry_labels and a.retry_labels.split(","), a.meta_root,
                       a.only_complete, tuple(v for v in a.val_tasks.split(",") if v), (w, h), a.include_failed,
                       a.head, a.limit, a.repo_id, a.vcodec, a.seat_tol_mm, a.seat_tol_deg, a.action_shift,
                       a.image_delay, a.task_text, not a.no_streaming, a.allow_test)
        return
    convert(a.root, a.out, (w, h), a.include_failed, a.head, a.limit, a.repo_id, a.vcodec,
            a.seat_tol_mm, a.seat_tol_deg, a.action_shift, a.image_delay)


if __name__ == "__main__":
    main()
