"""StableText2Brick extractor: parsing, the hanging-brick count, duplicate removal (no data needed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run", "brickgpt"))
import st2b_extract as sx  # noqa: E402


def test_parse_and_turned_brick_is_same_size():
    b = sx.parse("2x6 (13,12,0)\n6x2 (0,0,1)\n")
    assert b == [[2, 6, 13, 12, 0], [6, 2, 0, 0, 1]]
    assert sx.size_key(6, 2) == sx.size_key(2, 6) == (2, 6)


def test_hanging_counts_only_bricks_with_nothing_below():
    # a 2x4 on the plate, a 2x2 on top of it (supported), a 1x2 beside it on layer 1 (nothing under it)
    b = [[2, 4, 0, 0, 0], [2, 2, 0, 0, 1], [1, 2, 5, 5, 1]]
    assert sx.hanging(b) == 1
    assert sx.hanging(b[:2]) == 0


def test_partial_overlap_counts_as_supported():
    assert sx.hanging([[1, 2, 0, 0, 0], [1, 2, 0, 1, 1]]) == 0   # one stud over one stud


def test_dedup_ignores_line_order():
    a = {"bricks": [[1, 2, 0, 0, 0], [2, 2, 0, 0, 1]]}
    b = {"bricks": [[2, 2, 0, 0, 1], [1, 2, 0, 0, 0]]}
    c = {"bricks": [[1, 4, 0, 0, 0]]}
    kept, dropped = sx.dedup([a, b, c])
    assert kept == [a, c] and dropped == 1
