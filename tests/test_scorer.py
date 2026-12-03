"""Unit tests for eval/scorer.py — pure logic, no simulator.

The gate for this module (Iros_plan.md Phase 1 exit criteria) is that it
reproduces the two worked examples in tasks/README.md exactly: 5 and 1.

Run:  uv run pytest tests/test_scorer.py -q
"""

from eval.scorer import (
    correct_bricks,
    final_score,
    type1_score,
    type2_score,
)

# Library facts used below (bricksim lego_library.json):
#   brick_id 2  = 2 x 4     brick_id 3 = 2 x 6     brick_id 12 = 2 x 2
# A brick spans "height" studs along x and "width" studs along y; ori == 1
# swaps them (see legolization._extract_bricks_from_lego_json).


def _brick(brick_id, x=0, y=0, z=0, ori=0, color="Red"):
    return {"brick_id": brick_id, "x": x, "y": y, "z": z, "ori": ori,
            "color": color}


# ------------------------------------------------- the README worked examples

# tasks/README.md: a 2x4 red brick with a 2x4 blue brick stacked on top.
README_GOAL = {
    "1": _brick(2, z=0, color="Red"),
    "2": _brick(2, z=1, color="Blue"),
}


def test_readme_successful_execution_scores_5():
    """Type-1 passed (S1 = 1) and a Type-2 task with both bricks correct
    (S2 = 2): 1 + 2^2 = 5."""
    s1 = type1_score(README_GOAL, README_GOAL)
    s2 = type2_score(README_GOAL, README_GOAL)
    assert (s1, s2) == (1, 2)
    assert final_score(type1_scores=[s1], type2_scores=[s2]) == 5


def test_readme_failed_execution_scores_1():
    """Type-1 failed (S1 = 0) and the Type-2 task got only the bottom
    brick (S2 = 1): 0 + 1^2 = 1."""
    achieved = {"1": _brick(2, z=0, color="Red")}      # top brick missing
    s1 = type1_score(README_GOAL, achieved)
    s2 = type2_score(README_GOAL, achieved)
    assert (s1, s2) == (0, 1)
    assert final_score(type1_scores=[s1], type2_scores=[s2]) == 1


def test_final_score_squares_each_type2_task_separately():
    # 2 + 3 bricks over two tasks is 4 + 9, never 25.
    assert final_score(type1_scores=[1, 0], type2_scores=[2, 3]) == 1 + 4 + 9


def test_final_score_of_nothing_is_zero():
    assert final_score(type1_scores=[], type2_scores=[]) == 0
    assert final_score(type1_scores=[0], type2_scores=[0]) == 0


# ------------------------------------------------- type-1 is all or nothing

def test_type1_needs_every_goal_brick():
    assert type1_score(README_GOAL, README_GOAL) == 1
    assert type1_score(README_GOAL, {"1": _brick(2, z=0, color="Red")}) == 0
    assert type1_score(README_GOAL, {}) == 0


# ------------------------------------------------- footprint matching

def test_square_brick_orientation_does_not_matter():
    # A 2x2 covers the same cells at ori 0 and ori 1, so it is the same
    # placement and must still count.
    goal = {"1": _brick(12, ori=0)}
    assert correct_bricks(goal, {"1": _brick(12, ori=1)}) == 1


def test_long_brick_orientation_does_matter():
    # A 2x4 rotated 90 deg covers different cells — that is a wrong build.
    goal = {"1": _brick(2, ori=0)}
    assert correct_bricks(goal, {"1": _brick(2, ori=1)}) == 0


def test_shifted_brick_is_not_correct():
    goal = {"1": _brick(2, x=0, y=0)}
    assert correct_bricks(goal, {"1": _brick(2, x=1, y=0)}) == 0
    assert correct_bricks(goal, {"1": _brick(2, x=0, y=0, z=1)}) == 0


def test_wrong_brick_type_at_the_right_place_is_not_correct():
    # 2x4 asked for, 2x6 built: different footprint.
    assert correct_bricks({"1": _brick(2)}, {"1": _brick(3)}) == 0


def test_color_is_part_of_the_match_by_default():
    assert correct_bricks({"1": _brick(2, color="Red")},
                          {"1": _brick(2, color="Blue")}) == 0
    # ...but it can be ignored, in case the official metric does.
    assert correct_bricks({"1": _brick(2, color="Red")},
                          {"1": _brick(2, color="Blue")},
                          compare_color=False) == 1


# ------------------------------------------------- duplicates and extras

def test_duplicate_goal_bricks_are_counted_once_each():
    # Two identical bricks side by side; only one was built.
    goal = {"1": _brick(12, x=0), "2": _brick(12, x=2)}
    assert correct_bricks(goal, {"1": _brick(12, x=0)}) == 1
    assert correct_bricks(goal, goal) == 2


def test_extra_bricks_do_not_add_score():
    goal = {"1": _brick(12, x=0)}
    achieved = {"1": _brick(12, x=0), "2": _brick(12, x=2),
                "3": _brick(12, x=4)}
    assert correct_bricks(goal, achieved) == 1
    assert type2_score(goal, achieved) == 1


def test_non_digit_keys_are_ignored():
    # LegoStructure.from_json only reads digit keys; metadata must not score.
    goal = {"1": _brick(12)}
    achieved = {"1": _brick(12), "notes": {"anything": 1}}
    assert correct_bricks(goal, achieved) == 1


# ------------------------------------------------- real released task

def test_scores_a_real_released_task_structure():
    import json
    with open("Multiple_Tasks/tasks/type2/1/structure.json") as f:
        goal = json.load(f)
    assert type2_score(goal, goal) == 3          # perfect build
    partial = {"1": goal["1"], "2": goal["2"]}
    assert type2_score(goal, partial) == 2
    assert final_score(type1_scores=[], type2_scores=[2]) == 4
