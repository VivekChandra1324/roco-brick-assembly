"""Tests for run/phase1/plate_x_lift.py.

Pure logic, plus two checks against numbers the simulator itself produced, so
the geometry cannot drift silently."""
import importlib.util
import os
import sys

import pytest

_d = os.path.join(os.path.dirname(__file__), "..", "run", "phase1")
sys.path.insert(0, _d)
_s = importlib.util.spec_from_file_location("xl", os.path.join(_d, "plate_x_lift.py"))
xl = importlib.util.module_from_spec(_s)
_s.loader.exec_module(xl)


def test_grid_spec():
    assert xl._rng("0.26:0.30:0.02") == [0.26, 0.28, 0.30]
    assert xl._rng("0.1,0.2") == [0.1, 0.2]


def test_layer_heights_and_tip_heights():
    assert xl.layer_z(0) == pytest.approx(0.5532)
    assert xl.layer_z(19) == pytest.approx(0.5532 + 19 * 0.0096)
    hover, seat, press = xl.tip_heights(0.5532)
    # tip 4.8 mm over the brick origin; hover +38.4; press -6 (the controller's values)
    assert (hover, seat, press) == pytest.approx((0.5964, 0.558, 0.552))


def test_grid_offsets_cover_the_plate():
    o = xl.grid_offsets(0.12, 9)
    assert len(o) == 81 and (0.12, 0.12) in o and (-0.12, -0.12) in o and (0.0, 0.0) in o


def test_brick_rel_matches_real_placements_type2_18():
    # type2/18, hint (0.024, 0.024). Real seats, relative to the reference, were
    # part1 (+3,+2) studs, part2 (+4,+3): relative to the plate centre that is
    # (3-3, 2-3) and (4-3, 3-3) studs.
    b1 = {"x": 2, "y": 0, "z": 0, "ori": 0}
    b2 = {"x": 2, "y": 2, "z": 1, "ori": 1}
    r1 = xl.brick_rel(b1, 4, 2, (0.024, 0.024))
    r2 = xl.brick_rel(b2, 4, 2, (0.024, 0.024))
    assert r1[:2] == pytest.approx((0.0, -0.008))
    assert r1[2] == pytest.approx(0.5532) and r1[3] == 90.0
    assert r2[:2] == pytest.approx((0.008, 0.0))
    assert r2[2] == pytest.approx(0.5628) and r2[3] == 0.0


def test_brick_rel_type2_44_long_brick():
    # type2/44 part 1: grid (16, 0), ori 0, brick 6x2; real seat (+17, +3) studs
    # from the reference; hint (0.072, 0.032)
    r = xl.brick_rel({"x": 16, "y": 0, "z": 0, "ori": 0}, 6, 2, (0.072, 0.032))
    assert r[:2] == pytest.approx((17 * 0.008 - 0.072, 3 * 0.008 - 0.032))
    assert r[3] == 90.0


def test_ceiling():
    assert xl.ceiling({0: True, 4: True, 8: False, 12: True}) == 4
    assert xl.ceiling({0: False, 4: True}) == -1
    assert xl.ceiling({0: True, 4: True}) == 4




def test_score_b_needs_both_directions_and_all_three_heights():
    offs = [(0.0, 0.0)]
    base = dict(lift=0.2, x=0.3, y=0.0, layer=0)
    rows = []
    # direction A served by the left arm at yaw 0, all heights
    for h in ("hover", "seat", "press"):
        rows.append(dict(base, h=h, arm="tip_l", yaw=0.0, ok=True))
    # direction B: the right arm has hover+seat but NOT press -> not served
    for h, ok in (("hover", True), ("seat", True), ("press", False)):
        rows.append(dict(base, h=h, arm="tip_r", yaw=90.0, ok=ok))
    res = xl.score_b(rows, [0.3], offs, [0])
    assert res[(0.3, 0.2)][0] == 0
    # now give direction B through yaw 270 on the left arm
    for h in ("hover", "seat", "press"):
        rows.append(dict(base, h=h, arm="tip_l", yaw=270.0, ok=True))
    res = xl.score_b(rows, [0.3], offs, [0])
    assert res[(0.3, 0.2)][0] == 1


def test_recheck_plan_all_when_few_sample_when_many():
    few = {"c1": [1, 2, 3]}
    assert xl.recheck_plan(few, 12, 20) == {"c1": [1, 2, 3]}
    many = {"c2": list(range(100))}
    plan = xl.recheck_plan(many, 12, 20)["c2"]
    assert len(plan) == 20 and plan[0] == 0 and plan[-1] == 99
    assert plan == sorted(plan) and len(set(plan)) == 20
    assert xl.recheck_plan({"c3": []}, 12, 20) == {}


def test_no_local_name_shadows_a_module_function():
    # Regression test: run_grid bound a local set called `served`, so its later call
    # to the module function served(...) raised "'set' object is not callable"
    # after a 2-hour scan. No driver may rebind a module-level function name.
    funcs = {n for n, v in vars(xl).items() if callable(v) and not n.startswith("__")}
    for f in (xl.run_a, xl.run_b, xl.run_grid, xl.verify, xl.main):
        # a name used inside a comprehension lands in co_cellvars, not co_varnames
        clash = set(f.__code__.co_varnames + f.__code__.co_cellvars) & funcs
        assert not clash, f"{f.__name__} rebinds {clash}"


def _b_rows(xs, lifts, layers, ok=True):
    offs = xl.grid_offsets(xl.P["CLOUD_HALF"], xl.P["CLOUD_N"])
    xcols = sorted({round(x + dx, 4) for x in xs for dx, _ in offs})
    ycols = sorted({round(dy, 4) for _, dy in offs})
    rows = []
    for L in lifts:
        for layer in layers:
            for h in ("hover", "seat", "press"):
                for y in ycols:
                    for ee in ("tip_l", "tip_r"):
                        for yaw in (0.0, 90.0, 180.0, 270.0):
                            for x in xcols:
                                rows.append({"lift": L, "x": x, "y": y, "layer": layer,
                                             "h": h, "arm": ee, "yaw": yaw, "ok": ok,
                                             "margin": 0.1, "why": ""})
    return rows


def _write_gz(path, rows):
    import gzip
    import json
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_reuse_b_scores_a_saved_scan(tmp_path, monkeypatch):
    monkeypatch.setenv("REUSE", "B")
    _write_gz(tmp_path / "test_b.jsonl.gz", _b_rows([0.3], [0.1], [0, 4]))
    cells = {(0.3, 0.1): {"x": 0.3, "lift": 0.1}}
    xl.run_b(str(tmp_path), lambda s: None, [0.3], [0.1], [0, 4], cells, 0.0)
    c = cells[(0.3, 0.1)]
    assert c["B_L0"] == c["B_L4"] == 81 and c["B_ceiling_layer"] == 4


def test_reuse_b_refuses_a_different_grid(tmp_path, monkeypatch):
    monkeypatch.setenv("REUSE", "B")
    _write_gz(tmp_path / "test_b.jsonl.gz", _b_rows([0.3], [0.1], [0]))
    cells = {(0.3, 0.1): {"x": 0.3, "lift": 0.1}}
    with pytest.raises(SystemExit):
        xl.run_b(str(tmp_path), lambda s: None, [0.3], [0.1], [0, 4], cells, 0.0)


def test_workers_are_capped_by_free_memory():
    # Three runs x 46 workers (~149 GiB) filled the machine and the
    # kernel killed the session. A pool must shrink to what is free.
    assert xl.mem_capped_workers(46, 176.0) == 46          # empty machine: all
    assert xl.mem_capped_workers(46, 60.0) == 46           # 60 GiB free: still fits
    assert xl.mem_capped_workers(46, 30.0) == 20           # (30-8)/1.1
    assert xl.mem_capped_workers(46, 2.0) == 1             # never zero
