"""to_lerobot.py: target vector maths, and a round trip of one synthetic episode."""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "phase1"))
import to_lerobot as tl  # noqa: E402


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def T(R=np.eye(3), p=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, p
    return M


def test_target_vector_identity():
    v = tl.target_vector(T(), T())
    assert np.allclose(v, [0, 0, 0, 0, 1])


def test_target_vector_in_tip_frame():
    # tip turned 90 deg about z: a goal 1 m along robot x is 1 m along tip -y
    tip = T(rz(math.pi / 2), (1, 2, 3))
    goal = T(rz(math.pi / 2 + 0.3), (2, 2, 3.5))
    v = tl.target_vector(tip, goal)
    assert np.allclose(v[:3], [0, -1, 0.5])
    assert np.isclose(math.atan2(v[3], v[4]), 0.3)


def test_pick_tip_goal_keeps_the_grasp():
    T_seat = T(rz(0.4), (0.4, 0.0, 0.55))
    off = T(rz(0.1), (0.0, 0.002, -0.006))           # brick in the tip frame
    T_tip_seat = T_seat @ np.linalg.inv(off)
    T_brick0 = T(rz(-1.2), (0.3, -0.2, 0.56))
    T_pick = tl.pick_tip_goal(T_brick0, T_tip_seat, T_seat)
    assert np.allclose(np.linalg.inv(T_pick) @ T_brick0, off)


def test_grasp_offset_first_held_frame():
    off = T(rz(math.pi), (0, 0, -0.006))                # brick turned 180 deg in the hand
    tips = [T(p=(0.3, 0, 0.60)), T(p=(0.3, 0, 0.58)), T(p=(0.3, 0, 0.59)), T(p=(0.3, 0, 0.62))]
    bricks = [T(p=(0.3, 0, 0.574)), T(p=(0.3, 0, 0.574)), tips[2] @ off, tips[3] @ off]
    assert np.allclose(tl.grasp_offset(tips, bricks), off)   # frame 2: risen 10 mm
    assert tl.grasp_offset(tips[:2], bricks[:2]) is None     # never lifted


def test_pose7_quaternion():
    p = tl.pose7(T(rz(math.pi / 2), (1, 2, 3)))
    assert np.allclose(p[:3], [1, 2, 3])
    assert np.allclose(np.abs(p[3:]), [math.sqrt(0.5), 0, 0, math.sqrt(0.5)])


def test_seat_error_turns_and_offsets():
    seat = T(rz(0.3), (0.42, 0.0, 0.5532))
    assert np.allclose(tl.seat_error(seat, seat), (0, 0), atol=1e-6)
    pos, deg = tl.seat_error(seat, seat @ T(rz(math.pi)))       # 180 deg: same cells
    assert pos < 1e-9 and deg < 1e-6
    _, deg = tl.seat_error(seat, seat @ T(rz(math.pi / 2)))      # 90 deg, 2x1 brick: wrong
    assert np.isclose(deg, 90)
    _, deg = tl.seat_error(seat, seat @ T(rz(math.pi / 2)), square=True)  # 2x2: same cells
    assert deg < 1e-6
    pos, deg = tl.seat_error(seat, T(rz(0.3), (0.42, 0.003, 0.5472)))  # sunk 6 mm, 3 mm aside
    assert np.isclose(pos, math.hypot(3, 6)) and deg < 1e-6
    tilt = np.array([[1, 0, 0], [0, math.cos(0.1), -math.sin(0.1)], [0, math.sin(0.1), math.cos(0.1)]])
    _, deg = tl.seat_error(seat, seat @ T(tilt))
    assert np.isclose(deg, math.degrees(0.1))


def _write_mp4(path, frames):
    import av
    with av.open(path, "w") as f:
        s = f.add_stream("mpeg4", rate=30)
        s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        for fr in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                f.mux(p)
        for p in s.encode():
            f.mux(p)


def names_23():
    return ["Lift", "torso_flip"] + [f"L_arm_j{i}" for i in range(1, 8)] + ["L_gripper_joint", "L_gripper_joint_01"] \
        + [f"R_arm_j{i}" for i in range(1, 8)] + ["R_gripper_joint", "R_gripper_joint_01", "head_j1", "head_j2", "head_j3"]


def _fake_episode(d, n=6, w=64, h=48, end_off_m=0.0):
    names = names_23()
    os.makedirs(d)
    rng = np.random.default_rng(0)
    q = rng.normal(0, 0.1, (n, 23))
    q_cmd = q + 0.01
    q_cmd[2] = np.nan                                   # a missing command row
    brick = np.tile(np.eye(4), (n, 1, 1))
    brick[:, 0, 3] = np.linspace(0.3, 0.42 + end_off_m, n)   # ends on the seat (+ end_off_m)
    brick[:, 2, 3] = 0.5532
    np.savez(os.path.join(d, "low_dim.npz"), step=np.arange(n), q=q, q_cmd=q_cmd,
             force=np.where(np.arange(n) > 3, 0.5, np.nan), brick_T=brick, phase=np.array([0, 0, 1, 2, 2, 3], np.int8))
    meta = {"task": "Multiple_Tasks/tasks/type2/x", "part": 1, "LW": [2, 1], "layer": 0, "arm": "tip_r",
            "seat_T": T(p=(0.42, 0, 0.5532)).tolist(), "tip_seat_T": T(p=(0.42, 0, 0.56)).tolist(),
            "joint_names": names}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    img = np.full((n, h, w, 3), 200, np.uint8)
    for cam in ("Workspace_Camera", "Wrist_Left_Camera", "Wrist_Right_Camera", "Head_Camera"):
        _write_mp4(os.path.join(d, f"{cam}.mp4"), img)
    m = np.zeros((n, h, w, 3), np.uint8)
    m[:, 10:30, 10:30] = 255                            # the target in the top left
    _write_mp4(os.path.join(d, "Workspace_Camera_mask_target.mp4"), m)
    _write_mp4(os.path.join(d, "Workspace_Camera_mask_seat.mp4"), np.zeros_like(m))
    return q, q_cmd


def test_round_trip_one_episode(tmp_path):
    pytest.importorskip("lerobot")
    pytest.importorskip("pinocchio")
    root = tmp_path / "src" / "demos"
    q, q_cmd = _fake_episode(str(root / "ep_0000_part1"))
    with open(root / "index.jsonl", "w") as f:
        f.write(json.dumps({"dir": "ep_0000_part1", "part": 1, "ok": True, "steps": 6}) + "\n")
        f.write(json.dumps({"dir": "ep_0001_part2", "part": 2, "ok": False, "steps": 6}) + "\n")  # skipped
    out = tmp_path / "ds"
    src = tl.convert(str(tmp_path / "src"), str(out), size=(32, 24))
    assert len(src) == 1 and src[0]["ok"]

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("roco/brick_place", root=str(out), video_backend="pyav")
    assert ds.num_episodes == 1 and len(ds) == 5                # the last row has no next command
    assert ds.features["action"]["names"] == names_23() and ds.features["observation.state"]["names"][-1] == "press_force"
    f2 = ds[2]
    assert np.allclose(f2["observation.state"][:23].numpy(), q[2], atol=1e-6)
    assert f2["observation.state"][23].item() == 0.0           # NaN force -> 0
    assert np.allclose(f2["action"].numpy(), q_cmd[3], atol=1e-6)  # the command sent after observation 2
    assert np.allclose(ds[1]["action"].numpy(), q_cmd[1], atol=1e-6)  # row 2 was missing: forward-filled
    assert np.allclose(ds[4]["observation.state"][23].item(), 0.5)
    assert ds[4]["phase"].item() == 2 and ds[0]["success"].item() == 1
    assert f2["observation.environment_state"].shape[0] == 11
    assert f2["observation.environment_state"][10].item() == 1.0   # right arm
    img = ds[0]["observation.images.workspace"]                     # C, H, W float in 0..1
    assert tuple(img.shape) == (3, 24, 32)
    inside, outside = img[:, 10, 10].mean().item(), img[:, 20, 28].mean().item()
    assert inside > 0.6 and outside < 0.35                          # dimmed outside the mask
    assert "observation.images.head" not in ds.features
    lines = open(out / "meta" / "roco_sources.jsonl").read().splitlines()
    assert json.loads(lines[0])["source"].replace("\\", "/") == "demos/ep_0000_part1"
    assert json.loads(lines[0])["seat_err_mm"] == 0.0


def test_ok_but_off_seat_is_not_a_success(tmp_path):
    pytest.importorskip("lerobot")
    pytest.importorskip("pinocchio")
    root = tmp_path / "src" / "demos"
    _fake_episode(str(root / "ep_0000_part1"), end_off_m=0.005)   # ok, but 5 mm off its seat
    with open(root / "index.jsonl", "w") as f:
        f.write(json.dumps({"dir": "ep_0000_part1", "part": 1, "ok": True, "steps": 6}) + "\n")
    assert tl.convert(str(tmp_path / "src"), str(tmp_path / "ds"), size=(32, 24)) == []
    src = tl.convert(str(tmp_path / "src"), str(tmp_path / "ds2"), size=(32, 24), include_failed=True)
    assert len(src) == 1 and src[0]["ok"] and not src[0]["success"]
    assert np.isclose(src[0]["seat_err_mm"], 5.0)
    src = tl.convert(str(tmp_path / "src"), str(tmp_path / "ds3"), size=(32, 24), seat_tol_mm=0)  # check off
    assert len(src) == 1 and src[0]["success"]


def _fake_run(td, name, eps, restore=None, extra="", correct=None, goal=None, snaps=None, broken=()):
    """A run folder: demos (fake episodes), settings.txt, place_*.json, snapshots."""
    d = os.path.join(td, name)
    os.makedirs(os.path.join(d, "demos"))
    with open(os.path.join(d, "demos", "index.jsonl"), "w") as f:
        for i, (part, ok) in enumerate(eps):
            ed = f"ep_{i:04d}_part{part}"
            _fake_episode(os.path.join(d, "demos", ed))
            m = json.load(open(os.path.join(d, "demos", ed, "meta.json")))
            m["part"] = part
            json.dump(m, open(os.path.join(d, "demos", ed, "meta.json"), "w"))
            if part in broken:
                open(os.path.join(d, "demos", ed, "Workspace_Camera.mp4"), "wb").write(b"cut by a preemption")
            f.write(json.dumps({"dir": ed, "part": part, "ok": ok, "steps": 6}) + "\n")
    st = "RECORD_DEMO=1" + (f" RESTORE_FROM=/vm/run/tasks/{os.path.basename(td)}/{restore}" if restore else "") + extra
    open(os.path.join(d, "settings.txt"), "w").write("settings: " + st + "\n")
    comp = {"correct_bricks": correct, "goal_bricks": goal, "correct_parts": None}
    rows = [{"part": p, "ok": ok, "stage": "done", "bin_rescue": p == 3} for p, ok in eps]
    json.dump({"summary": {"competition": comp}, "rows": rows}, open(os.path.join(d, "place_x.json"), "w"))
    os.makedirs(os.path.join(d, "snapshots"))
    for k, v in (snaps or {}).items():
        json.dump({"placed": v}, open(os.path.join(d, "snapshots", k), "w"))


def test_chain_mode_round_trip(tmp_path):
    pytest.importorskip("lerobot")
    pytest.importorskip("pinocchio")
    tasks = tmp_path / "run" / "tasks"
    a = str(tasks / "type2_A")
    # first pass: 1 ok, 2 fails, 4 ok after it (off the chain); m1 places 2 with one setting;
    # the continuation places 3 and 5, and the episode of 5 cannot be read
    _fake_run(a, "0001_rec6", [(1, True), (2, False), (4, True)], correct=2, goal=4,
              snaps={"before_part2.json": [1]})
    _fake_run(a, "0002_rs2_rec6rt_r1m1", [(2, True)], "0001_rec6/snapshots/before_part2.json",
              " ONLY=2 PRESS_GRIP_MAX=1.0", correct=2, goal=4, snaps={"after.json": [1, 2]})
    _fake_run(a, "0003_rs3_rec6rt_r1c", [(3, True), (5, True)], "0002_rs2_rec6rt_r1m1/snapshots/after.json",
              correct=4, goal=4, broken=(5,))
    _fake_run(str(tasks / "type2_B"), "0001_rec6", [(1, True)], correct=1, goal=1)
    out = tmp_path / "ds"
    src = tl.convert_chains([str(tmp_path)], str(out), "rec6", size=(32, 24), val_tasks=("type2_B",))
    assert [(s["task_dir"], s["part"], s["method"], s["kind"]) for s in src] == [
        ("type2_A", 1, "recipe", "first_pass"), ("type2_A", 2, "PRESS_GRIP_MAX=1.0", "method"),
        ("type2_A", 3, "recipe", "continuation"), ("type2_B", 1, "recipe", "first_pass")]
    assert src[2]["flags"] == ["bin_rescue"] and [s["split"] for s in src] == ["train"] * 3 + ["val"]
    skipped = [json.loads(l) for l in open(out / "meta" / "roco_skipped.jsonl")]
    assert any(s["why"] not in ("failed", "off seat") and s["source"].endswith("part5") for s in skipped)
    info = json.load(open(out / "meta" / "info.json"))
    assert info["splits"] == {"train": "0:3", "val": "3:4"}
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("roco/brick_place", root=str(out), video_backend="pyav")
    assert ds.num_episodes == 4
    methods = json.load(open(out / "meta" / "roco_methods.json"))
    f = ds[5]                                           # episode 1 (the method run), frame 0
    assert f["episode_index"].item() == 1 and methods[f["method_index"].item()] == "PRESS_GRIP_MAX=1.0"
    assert f["chain_index"].item() == 0 and f["chain_step"].item() == 1
    # task A's leaf has 4 of 4 correct (the controller's count), so the chain is complete
    assert f["task_success"].item() == 1
    assert f["task"] == "pick the 2x1 brick and press it onto its seat on layer 0"
    # stats.json was rebuilt from the per-episode stats (int64 counts): totals and finite values
    st = json.load(open(out / "meta" / "stats.json"))
    assert st["observation.state"]["count"] == [ds.num_frames]
    assert all(np.isfinite(np.asarray(v, float)).all() for s in st.values() for v in s.values())
    assert np.allclose(st["observation.state"]["mean"], ds.meta.stats["observation.state"]["mean"])


def _one_episode_root(tmp_path, name, meta_extra):
    root = tmp_path / name / "demos"
    q, q_cmd = _fake_episode(str(root / "ep_0000_part1"))
    mp = root / "ep_0000_part1" / "meta.json"
    meta = json.load(open(mp))
    meta.update(meta_extra)
    json.dump(meta, open(mp, "w"))
    with open(root / "index.jsonl", "w") as f:
        f.write(json.dumps({"dir": "ep_0000_part1", "part": 1, "ok": True, "steps": 6}) + "\n")
    return q


def test_segment_b_and_commanded_target(tmp_path):
    """Nov 26: --segment b keeps only the rows from the handover pose to first contact;
    --target cmd puts the goal from the commanded grasp (tip_seat_T_cmd) in the target vector."""
    pytest.importorskip("lerobot")
    pytest.importorskip("pinocchio")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    extra = {"seg_b_rows": [1, 4], "tip_seat_T_cmd": T(p=(0.43, 0, 0.56)).tolist(), "grasp_off_cmd": np.eye(4).tolist()}
    q = _one_episode_root(tmp_path, "src", extra)
    try:
        tl.TARGET, tl.SEGMENT = "seat", "b"
        tl.convert(str(tmp_path / "src"), str(tmp_path / "ds_seat"), size=(32, 24))
        tl.TARGET = "cmd"
        tl.convert(str(tmp_path / "src"), str(tmp_path / "ds_cmd"), size=(32, 24))
    finally:
        tl.TARGET, tl.SEGMENT = "seat", "all"
    a = LeRobotDataset("roco/brick_place", root=str(tmp_path / "ds_seat"), video_backend="pyav")
    b = LeRobotDataset("roco/brick_place", root=str(tmp_path / "ds_cmd"), video_backend="pyav")
    assert len(a) == 3 and len(b) == 3                                   # rows 1, 2, 3
    assert np.allclose(a[0]["observation.state"][:23].numpy(), q[1], atol=1e-6)
    d = a[0]["observation.environment_state"][:3].numpy() - b[0]["observation.environment_state"][:3].numpy()
    assert abs(np.linalg.norm(d) - 0.01) < 1e-5                          # the 10 mm between the two goals


def test_segment_b_skips_episodes_without_markers(tmp_path):
    pytest.importorskip("lerobot")
    pytest.importorskip("pinocchio")
    _one_episode_root(tmp_path, "src", {})
    try:
        tl.SEGMENT = "b"
        src = tl.convert(str(tmp_path / "src"), str(tmp_path / "ds"), size=(32, 24))
    finally:
        tl.SEGMENT = "all"
    assert src == []


def test_generated_test_tasks_are_refused(tmp_path, monkeypatch):
    """Nov 26: held-out procedural and BrickGPT OOD tasks never reach a training dataset."""
    assert tl.test_task("type2_gen_ood_bookshelf_6726fdc4")
    assert tl.test_task("type2_gen_proc_wall_015")                # held out (the last 2 per archetype)
    for t in ("stepped_tower", "bench", "coffee_table", "piano", "chair", "table", "bookshelf", "locomotive", "sofa",
              "pyramid", "pyramid2", "arch", "castle", "robot"):
        assert tl.test_task(f"type2_gen_show_{t}")
    assert tl.test_task("type2_gen_hand_house_04")                # hand family, held out (Nov 29)
    assert not tl.test_task("type2_gen_hand_arch_00")           # hand family, train candidate
    assert not tl.test_task("type2_gen_proc_wall_000")            # train
    assert not tl.test_task("type2_145")
    import episode_chain as ec
    monkeypatch.setattr(ec, "task_chain", lambda dirs, *a: {"complete": True, "problems": []})
    for t in ("type2_145", "type2_gen_proc_wall_000", "type2_gen_ood_bookshelf_6726fdc4"):
        (tmp_path / "tasks" / t).mkdir(parents=True)
    with pytest.raises(SystemExit, match="REFUSING: test tasks"):
        tl.plan_chains([str(tmp_path)], "d1")
    chains, _ = tl.plan_chains([str(tmp_path)], "d1", allow_test=True)
    assert len(chains) == 3
    (tmp_path / "tasks" / "type2_gen_ood_bookshelf_6726fdc4").rmdir()
    chains, _ = tl.plan_chains([str(tmp_path)], "d1")
    assert [c["task_dir"] for c in chains] == ["type2_145", "type2_gen_proc_wall_000"]
