"""Named setting presets (Nov 25, 2026).

PRESET=v1 fills in default switches before the gate reads them. A key that is
already set in the environment (also to an empty value) is kept, so a per-task
KEY=VAL always wins over the preset. Pure logic, no Kit (tests/test_presets.py).
"""
from __future__ import annotations

PRESETS = {
    "v1": {
        # the recipe that completed the 30 starter tasks, without recording and retries
        "RELAX_ZONE_M": "0.005", "LIFT_ACCEPT_MM": "80", "DIRECT_NEXT": "1",
        "DESCENT_GUARD_NB_MM": "10", "CARRY_FLIP_RETRY": "1", "SUPPORT_CHECK": "1",
        "SEAT_CLEAR_END_MM": "0.4", "BIN_RESCUE": "1", "ORDER_FREE": "1",
        # fixes of Nov 17-25 judged safe for every task (review, Nov 25)
        "OTHER_HOME_ON_REFUSAL": "1",
    },
}


def apply_preset(env):
    """Fill env (a dict-like, e.g. os.environ) from PRESET; return the keys set."""
    name = env.get("PRESET", "").strip()
    if not name:
        return {}
    if name not in PRESETS:
        raise ValueError(f"unknown PRESET {name!r}; known: {sorted(PRESETS)}")
    applied = {}
    for k, v in PRESETS[name].items():
        if k not in env:
            env[k] = v
            applied[k] = v
    return applied


