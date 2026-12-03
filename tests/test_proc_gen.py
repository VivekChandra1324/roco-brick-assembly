"""Procedural structures and task folders: placement rules, the brick_id / ori mapping, the round trip (no Kit)."""
import json
import os
import random
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "run", "brickgpt"))
import make_tasks as mt  # noqa: E402
import proc_gen as pg  # noqa: E402

LIB = json.load(open(os.path.join(REPO, "config", "lego_library.json")))


def test_fits_rejects_side_by_side_but_allows_one_flush_end():
    cells = {(i, j) for i in range(20) for j in range(6)}
    a = [4, 1, 0, 0, 0]                                         # 1x4 along x
    assert not pg.fits([4, 1, 0, 1, 0], [a], None, cells)       # flush on its long side: finger clash
    assert pg.fits([4, 1, 4, 0, 0], [a], None, cells)           # flush at one end: allowed
    b = [4, 1, 8, 0, 0]
    assert not pg.fits([4, 1, 4, 0, 0], [a, b], None, cells)    # flush at both ends: boxed


def test_fits_support_and_press_point():
    cells = {(i, j) for i in range(20) for j in range(6)}
    below = {(i, 0) for i in range(4)}
    assert pg.fits([4, 1, 0, 0, 1], [], below, cells)
    assert pg.fits([4, 1, 1, 0, 1], [], below, cells)           # studs x 1..3 supported, centre 2.5 inside
    assert not pg.fits([4, 1, 2, 0, 1], [], below, cells)       # studs x 2..3 supported, centre 3.5 outside
    assert not pg.fits([4, 1, 4, 0, 1], [], below, cells)       # nothing under it


def test_brick_ids_and_round_trip(tmp_path):
    ids = mt.brick_ids(LIB)
    assert ids[(2, 4)] == (2, 0) and ids[(4, 2)] == (2, 1) and ids[(1, 8)] == (4, 0) and ids[(8, 1)] == (4, 1)
    bricks = [[2, 4, 3, 5, 0], [4, 2, 3, 5, 1], [1, 2, 5, 9, 0]]
    g = mt.to_structure(bricks, LIB, random.Random(0))
    p = tmp_path / "structure.json"
    p.write_text(json.dumps(g))
    back = sorted(map(tuple, mt.sf.task_bricks(str(p), LIB)))
    assert back == sorted([(2, 4, 0, 0, 0), (4, 2, 0, 0, 1), (1, 2, 2, 4, 0)])
    assert [g[k]["z"] for k in sorted(g, key=int)] == sorted(b[4] for b in bricks)   # parts in layer order


def test_generator_small_run_passes_its_own_checks():
    rng, uses = random.Random(3), Counter()
    b = pg.build("wall", rng, uses)
    assert b and all(q[4] == 0 or q[4] >= 1 for q in b)
    assert pg.sx.hanging(b) == 0
