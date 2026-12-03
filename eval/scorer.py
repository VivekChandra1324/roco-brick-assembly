"""Local scorer for the competition metric — OFFLINE ONLY.

`Final Score = S1 + S2_1^2 + S2_2^2 + ... + S2_N^2` (tasks/README.md):

- Type-1 (step assembly) is pass/fail: 1 point if the goal structure was
  achieved, 0 otherwise. S1 is the total over all Type-1 tasks.
- Type-2 (sequence assembly) scores the NUMBER of correctly assembled
  bricks, and each task's score is squared before being added.

Because the Type-2 term is squared, one extra brick on a task that
already has many is worth far more than a first brick on another task.

What counts as "correct": we compare the built structure against the goal
structure brick by brick. A brick matches when it covers exactly the same
grid cells, is the same brick type, and (by default) has the same color.
Comparing CELLS rather than the raw `ori` field matters — a 2x2 brick at
ori 0 and ori 1 covers the same cells and is the same placement, while a
2x4 rotated 90 degrees is not.

Offline tooling: the run scripts use it to score a finished run against the
goal. A competition policy must not import it.
"""
from __future__ import annotations

from collections import Counter

from bricksim.topology.legolization import load_default_lego_library

_LIBRARY = None


def _library(library=None):
    """The brick library, loaded once."""
    global _LIBRARY
    if library is not None:
        return library
    if _LIBRARY is None:
        _LIBRARY = load_default_lego_library()
    return _LIBRARY


def brick_signature(brick: dict, library=None, compare_color: bool = True):
    """Identity of one placed brick: the cells it covers, type and color.

    A brick spans `height` studs along x and `width` studs along y; ori == 1
    swaps them (bricksim legolization._extract_bricks_from_lego_json).
    """
    library = _library(library)
    brick_id = str(brick["brick_id"])
    brick_type = library[brick_id]
    h, w = int(brick_type["height"]), int(brick_type["width"])
    if int(brick["ori"]) == 1:
        h, w = w, h
    x, y, z = int(brick["x"]), int(brick["y"]), int(brick["z"])
    cells = frozenset((x + i, y + j, z) for i in range(h) for j in range(w))
    color = brick.get("color") if compare_color else None
    return cells, brick_id, color


def _signatures(structure: dict, library=None, compare_color: bool = True):
    """Multiset of brick signatures. Only digit keys count, as in
    LegoStructure.from_json."""
    return Counter(
        brick_signature(brick, library, compare_color)
        for key, brick in structure.items() if str(key).isdigit()
    )


def correct_bricks(goal: dict, achieved: dict, library=None,
                   compare_color: bool = True) -> int:
    """How many goal bricks were actually built.

    Duplicates are matched one for one, and extra bricks in `achieved`
    that the goal never asked for do not score.
    """
    want = _signatures(goal, library, compare_color)
    got = _signatures(achieved, library, compare_color)
    return sum((want & got).values())


def n_bricks(structure: dict) -> int:
    return sum(1 for key in structure if str(key).isdigit())


def type1_score(goal: dict, achieved: dict, library=None,
                compare_color: bool = True) -> int:
    """Pass/fail: 1 only if every brick of the goal structure is there."""
    return int(correct_bricks(goal, achieved, library, compare_color)
               == n_bricks(goal))


def type2_score(goal: dict, achieved: dict, library=None,
                compare_color: bool = True) -> int:
    """Number of correctly assembled bricks (squared later, not here)."""
    return correct_bricks(goal, achieved, library, compare_color)


def final_score(type1_scores, type2_scores) -> int:
    """S1 + sum of each Type-2 task's score SQUARED."""
    return sum(type1_scores) + sum(s * s for s in type2_scores)
