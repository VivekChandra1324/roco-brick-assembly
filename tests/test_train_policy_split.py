"""The training holdout is by structure (run/hpc/train_policy.py, Nov 29): one per group, the same starter task in
every part, fixed by the seed."""
import os
import sys

import pytest

pytest.importorskip("lerobot")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "hpc"))
import train_policy as tp  # noqa: E402


def test_groups():
    assert tp.group_of("type2_J") == "starter"
    assert tp.group_of("type2_gen_proc_corner_012") == "corner"
    assert tp.group_of("type2_gen_hand_robot_01") == "hand"


def test_pick_one_per_group_fixed_by_seed():
    sets = [{"type2_A", "type2_J"}, {"type2_A", "type2_J"},
            {f"type2_gen_proc_{g}_{i:03d}" for g in ("corner", "pyramid", "wall", "ushape") for i in range(3)},
            {"type2_gen_hand_robot_01", "type2_gen_hand_house_00"}]
    val, n = tp.pick_holdout(sets, 0)
    assert n == 2 + 12 + 2
    assert sorted(tp.group_of(t) for t in val) == sorted(tp.HOLDOUT_GROUPS)
    assert val == tp.pick_holdout(sets, 0)[0]
    with pytest.raises(SystemExit):
        tp.pick_holdout([{"type2_A"}], 0)
