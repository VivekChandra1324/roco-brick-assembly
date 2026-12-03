import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "phase1"))
from presets import PRESETS, apply_preset  # noqa: E402


def test_no_preset_changes_nothing():
    env = {"A": "1"}
    assert apply_preset(env) == {}
    assert env == {"A": "1"}


def test_v1_fills_missing_keys():
    env = {"PRESET": "v1"}
    applied = apply_preset(env)
    assert applied == PRESETS["v1"]
    assert env["SEAT_CLEAR_END_MM"] == "0.4"


def test_explicit_value_wins_also_empty():
    env = {"PRESET": "v1", "ORDER_FREE": "0", "DIRECT_NEXT": ""}
    applied = apply_preset(env)
    assert env["ORDER_FREE"] == "0" and env["DIRECT_NEXT"] == ""
    assert "ORDER_FREE" not in applied and "DIRECT_NEXT" not in applied


def test_v1_keeps_carry_squeeze_per_task():
    assert "CARRY_SQUEEZE_RAD" not in PRESETS["v1"]


def test_unknown_preset_refused():
    with pytest.raises(ValueError):
        apply_preset({"PRESET": "v9"})


