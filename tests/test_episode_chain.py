"""run/phase1/episode_chain.py: the chain of a retried task (pure, no Kit)."""
import importlib.util
import json
import os

_d = os.path.join(os.path.dirname(__file__), "..", "run", "phase1")
_s = importlib.util.spec_from_file_location("ec", os.path.join(_d, "episode_chain.py"))
ec = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ec)

VM = "/home/u/RoCo/run/tasks/type2_T/"
RECIPE = {"RECORD_DEMO": "1", "BIN_RESCUE": "1", "VIDEO": "1"}


def ep(part, ok=True):
    return {"part": part, "ok": ok}


def run(eps, restore=None, extra=None, correct=None, goal=4):
    st = dict(RECIPE)
    if restore:
        st["RESTORE_FROM"] = VM + restore
    st.update(extra or {})
    comp = {"correct_bricks": correct, "goal_bricks": goal, "correct_parts": None}
    return {"settings": st, "episodes": eps, "summary": {"competition": comp}}


def tree():
    """First pass: 1 ok, 2 fails, 3 ok (placed without 2: off the chain), 4 fails.
    m1 (plain) fails 2, m2 (one setting) places 2, continuation places 3 and 4."""
    return {
        "0001_rec6": run([ep(1), ep(2, False), ep(3), ep(4, False)], correct=2),
        "0002_rs2_rec6rt_r1m1": run([ep(2, False)], "0001_rec6/snapshots/before_part2.json",
                                    {"RETRY_PLAIN": "1", "ONLY": "2"}, correct=1),
        "0003_rs2_rec6rt_r1m2": run([ep(2)], "0001_rec6/snapshots/before_part2.json",
                                    {"PRESS_GRIP_MAX": "1.0", "ONLY": "2"}, correct=2),
        "0004_rs3_rec6rt_r1c": run([ep(3), ep(4)], "0003_rs2_rec6rt_r1m2/snapshots/after.json", correct=4),
    }


def test_parse_settings_and_restore_ref():
    s = ec.parse_settings("task: x\nsettings: VIDEO=1 RESTORE_FROM=/a/run/tasks/type2_I/R1/snapshots/before_part2.json ONLY=2\n")
    assert s["ONLY"] == "2"
    assert ec.restore_ref(s) == ("type2_I", "R1", "before_part2.json")
    assert ec.restore_ref({"VIDEO": "1"}) is None
    assert ec.snap_part("before_part12.json") == 12 and ec.snap_part("after.json") is None


def test_method_ignores_retry_bookkeeping():
    assert ec.method_of(dict(RECIPE, RETRY_PLAIN="1", ONLY="3", RESTORE_FROM="x"), RECIPE) == "recipe"
    assert ec.method_of(dict(RECIPE, PRESS_GRIP_MAX="1.0"), RECIPE) == "PRESS_GRIP_MAX=1.0"
    r = {k: v for k, v in RECIPE.items() if k != "BIN_RESCUE"}
    assert ec.method_of(r, RECIPE) == "BIN_RESCUE=<unset>"


def test_cut_keeps_the_episodes_before_the_restored_brick():
    eps = [ep(1), ep(5), ep(2, False), ep(3)]
    assert [e["part"] for e in ec.cut(eps, "before_part2.json")] == [1, 5]
    assert len(ec.cut(eps, "after.json")) == 4
    assert ec.cut(eps, "before_part9.json") is None


def test_chain_follows_the_successful_branch():
    c = ec.build(tree(), "0001_rec6")
    assert c["runs"] == ["0001_rec6", "0003_rs2_rec6rt_r1m2", "0004_rs3_rec6rt_r1c"]
    assert [(r[:4], e["part"], e["ok"]) for r, e in c["steps"]] == [
        ("0001", 1, True), ("0003", 2, True), ("0004", 3, True), ("0004", 4, True)]
    assert c["complete"] is True and c["problems"] == []


def test_failed_method_runs_and_the_off_branch_are_left_out():
    c = ec.build(tree(), "0001_rec6")
    assert "0002_rs2_rec6rt_r1m1" not in c["runs"]
    # brick 3 of the first pass was placed without brick 2: not in the chain
    assert sum(1 for r, e in c["steps"] if e["part"] == 3) == 1


def test_incomplete_task_may_end_at_the_first_pass():
    t = tree()
    del t["0003_rs2_rec6rt_r1m2"], t["0004_rs3_rec6rt_r1c"]
    c = ec.build(t, "0001_rec6")
    assert c["runs"] == ["0001_rec6"] and c["complete"] is False
    assert {e["part"] for _, e in c["steps"] if e["ok"]} == {1, 3}


def test_check_compares_the_chain_with_the_saved_scenes():
    c = ec.build(tree(), "0001_rec6")
    good = {("0001_rec6", "before_part2.json"): [1], ("0003_rs2_rec6rt_r1m2", "after.json"): [1, 2]}
    assert ec.check(c, good) == []
    bad = dict(good)
    bad[("0003_rs2_rec6rt_r1m2", "after.json")] = [1, 2, 7]
    assert len(ec.check(c, bad)) == 1


def test_task_chain_reads_run_folders(tmp_path):
    td = tmp_path / "type2_T"
    for name, r in tree().items():
        d = td / name
        (d / "demos").mkdir(parents=True)
        (d / "snapshots").mkdir()
        (d / "demos" / "index.jsonl").write_text(
            "".join(json.dumps(dict(e, dir=f"ep_{i:04d}_part{e['part']}")) + "\n" for i, e in enumerate(r["episodes"])))
        (d / "settings.txt").write_text("settings: " + " ".join(f"{k}={v}" for k, v in r["settings"].items()) + "\n")
        (d / "place_T.json").write_text(json.dumps({"summary": r["summary"], "rows": []}))
    (td / "0001_rec6" / "snapshots" / "before_part2.json").write_text(json.dumps({"placed": [1]}))
    (td / "0003_rs2_rec6rt_r1m2" / "snapshots" / "after.json").write_text(json.dumps({"placed": [1, 2]}))
    (td / "0005_sup6").mkdir()                       # another label: ignored
    c = ec.task_chain([str(td)], "rec6")
    assert c["complete"] and c["checked_cuts"] == 2 and c["problems"] == []
    assert c["method"]["0003_rs2_rec6rt_r1m2"] == "PRESS_GRIP_MAX=1.0"
    assert c["method"]["0004_rs3_rec6rt_r1c"] == "recipe"


def test_flags_of_a_brick_row():
    assert ec.flags({"bin_rescue": {"used": True}, "flip_used": True, "top_press": None}) == ["bin_rescue", "carry_flip"]
    assert ec.flags({"support_hold": {"on": False}}) == []


def test_gate_rejected_attempt_is_dropped_and_noisy_retry_counts_as_recipe():
    """Nov 26 (teacher): attempt 0 of brick 2 snapped but was rejected by PLACE_TILT_MAX_DEG (ok False);
    retry 1 (RETRY_PLAIN=1 RETRY_IDX=1, a fresh noise draw) places it. The chain holds brick 2 once, from
    the retry, and the retry's method is the recipe."""
    t = {
        "0001_t": run([ep(1), ep(2, False), ep(3), ep(4)], correct=3),
        "0002_rs2_trt_r1m1": run([ep(2)], "0001_t/snapshots/before_part2.json",
                                 {"RETRY_PLAIN": "1", "RETRY_IDX": "1", "ONLY": "2"}, correct=2),
        "0003_rs3_trt_r1c": run([ep(3), ep(4)], "0002_rs2_trt_r1m1/snapshots/after.json", correct=4),
    }
    c = ec.build(t, "0001_t")
    assert c["runs"] == ["0001_t", "0002_rs2_trt_r1m1", "0003_rs3_trt_r1c"]
    parts = [(r, e["part"], e["ok"]) for r, e in c["steps"]]
    assert parts == [("0001_t", 1, True), ("0002_rs2_trt_r1m1", 2, True),
                     ("0003_rs3_trt_r1c", 3, True), ("0003_rs3_trt_r1c", 4, True)]
    assert ec.method_of(t["0002_rs2_trt_r1m1"]["settings"], RECIPE) == "recipe"
