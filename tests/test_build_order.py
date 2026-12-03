"""run/phase1/build_order.py: finger-clear build order within a layer."""
import importlib.util
import os

_p = os.path.join(os.path.dirname(__file__), "..", "run", "phase1", "build_order.py")
_s = importlib.util.spec_from_file_location("bo", _p)
bo = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bo)

# two 6x2 bricks side by side (yaw 90, x = 0 and 0.016) and one 6x2 across
# their ends (yaw 0) -- the type2/44 pattern of parts 1, 2, 3
SEATS = {
    1: {"part": 1, "layer": 0, "rx": 0.0, "ry": 0.0, "yaw": 90.0},
    2: {"part": 2, "layer": 0, "rx": 0.016, "ry": 0.0, "yaw": 90.0},
    3: {"part": 3, "layer": 0, "rx": 0.008, "ry": 0.032, "yaw": 0.0},
    4: {"part": 4, "layer": 1, "rx": 0.008, "ry": 0.0, "yaw": 0.0},
}
SIZES = {k: (6, 2) for k in SEATS}


def test_zone_sees_the_side_neighbour_not_the_one_beyond_the_end():
    assert bo.in_finger_zone(SEATS[1], SIZES[1], SEATS[2], SIZES[2])
    far = {"part": 9, "layer": 0, "rx": 0.0, "ry": 0.060, "yaw": 90.0}
    assert not bo.in_finger_zone(SEATS[1], SIZES[1], far, (6, 2))


def test_gripper_order_keeps_layers_and_does_not_add_clashes():
    order = bo.gripper_order(SEATS, SIZES)
    assert order[-1] == 4                                   # layers stay in order
    assert sorted(order) == [1, 2, 3, 4]
    assert bo.clashes(order, SEATS, SIZES) <= bo.clashes([1, 2, 3, 4], SEATS, SIZES)


# type2/17 (cells x 8 mm): part 12 (2x1, layer 1) on cells (1,17)(2,17) bridges
# part 4 (2x1, cells (0,17)(1,17)) and part 1 (1x2, cells (2,16)(2,17)).
# Part 1's free stud (2,16) is under the y- finger; part 4's free stud (0,17)
# lies beyond part 12's end (Oct 31, E0: the finger pushed part 1 with 3.5 N).
S = 0.008
T17 = {
    12: {"part": 12, "layer": 1, "rx": 1.5 * S, "ry": 17 * S, "yaw": 0.0},
    1: {"part": 1, "layer": 0, "rx": 2 * S, "ry": 16.5 * S, "yaw": 90.0},
    4: {"part": 4, "layer": 0, "rx": 0.5 * S, "ry": 17 * S, "yaw": 0.0},
}
T17_SIZES = {12: (2, 1), 1: (2, 1), 4: (2, 1)}


def test_lower_zone_finds_the_support_stud_under_a_finger():
    assert bo.lower_zone(T17[12], T17_SIZES[12], [T17[1], T17[4]], T17_SIZES) == [1]


def test_lower_zone_ignores_same_layer_and_layer_zero_bricks():
    assert bo.lower_zone(T17[1], T17_SIZES[1], [T17[4]], T17_SIZES) == []
    same = dict(T17[1], layer=1)
    assert bo.lower_zone(T17[12], T17_SIZES[12], [same], T17_SIZES) == []


def test_raise_pinch_only_for_long_bricks():
    # Nov 1, all fixed-plate runs: 2-stud bricks slipped 6-8 mm in the jaws
    # with the higher pinch (type2/17 parts 12, 22) and snapped without it;
    # 4+ stud bricks needed it (type2/18 part 3) or did not mind it
    assert bo.raise_pinch((2, 1), [1, 5], 3) is False          # type2/17 part 12
    assert bo.raise_pinch((2, 2), [10], 3) is False            # type2/17 part 22
    assert bo.raise_pinch((4, 2), [2], 3) is True              # type2/18 part 3
    assert bo.raise_pinch((8, 1), [13], 3) is True             # type2/17 part 19
    assert bo.raise_pinch((4, 2), [], 3) is False              # nothing under a finger
    assert bo.raise_pinch((2, 1), [1], 0) is True              # 0 = every brick (old rule)


def test_touching_finds_end_and_side_neighbours_of_the_same_layer():
    # type2/44 layer 0 (cells x, y; 8 mm pitch): part 7 = x 6..11, y 6..7 (long in x)
    def seat(part, cx, cy, yaw, layer=0):
        return {"part": part, "rx": cx * 0.008, "ry": cy * 0.008, "yaw": yaw, "layer": layer}
    sizes = {7: (6, 2), 11: (6, 2), 3: (6, 2), 8: (6, 2), 99: (6, 2)}
    s7 = seat(7, 8.5, 6.5, 0)
    s11 = seat(11, 2.5, 6.5, 0)      # x 0..5: touches the -x end
    s3 = seat(3, 14.5, 6.5, 0)       # x 12..17: touches the +x end
    s8 = seat(8, 6.5, 2.5, 90)       # x 6..7, y 0..5: touches the -y side
    up = seat(99, 2.5, 6.5, 0, layer=1)
    assert bo.touching(s7, (6, 2), [s11], sizes) == ([-1], [])
    assert bo.touching(s7, (6, 2), [s11, s3, s8, up], sizes) == ([-1, 1], [-1])
    assert bo.touching(s7, (6, 2), [up], sizes) == ([], [])
    far = seat(11, 1.5, 6.5, 0)      # one stud of gap: not touching
    assert bo.touching(s7, (6, 2), [far], sizes) == ([], [])


def test_clear_shift_moves_away_from_one_neighbour_only():
    assert bo.clear_shift([-1], [], 0.0004, 0.0003) == (0.0004, 0.0)
    assert bo.clear_shift([1], [-1], 0.0004, 0.0003) == (-0.0004, 0.0003)
    assert bo.clear_shift([-1, 1], [], 0.0004, 0.0003) == (0.0, 0.0)
    assert bo.clear_shift([], [], 0.0004, 0.0003) == (0.0, 0.0)


def _row(n, layer=0):
    # n 6x2 bricks end to end along x (type2/44 layer 0, parts 11, 7, 3)
    return {i + 1: {"part": i + 1, "layer": layer, "rx": 0.048 * i, "ry": 0.0, "yaw": 0.0} for i in range(n)}


def test_boxed_counts_a_brick_placed_between_two_end_neighbours():
    seats, sizes = _row(3), {1: (6, 2), 2: (6, 2), 3: (6, 2)}
    assert bo.boxed([1, 3, 2], seats, sizes) == 1          # the middle one last
    assert bo.boxed([1, 2, 3], seats, sizes) == 0
    assert bo.boxed([2, 1, 3], seats, sizes) == 0


def test_free_space_order_never_boxes_a_row_and_keeps_layers():
    seats, sizes = _row(5), {k: (6, 2) for k in range(1, 6)}
    order = bo.free_space_order(seats, sizes)
    assert sorted(order) == [1, 2, 3, 4, 5] and bo.boxed(order, seats, sizes) == 0
    up = _row(2, layer=1)
    seats2 = dict(seats); seats2.update({k + 5: dict(v, part=k + 5) for k, v in up.items()})
    sizes2 = {k: (6, 2) for k in seats2}
    o2 = bo.free_space_order(seats2, sizes2)
    assert [seats2[k]["layer"] for k in o2] == sorted(seats2[k]["layer"] for k in o2)


def test_free_space_order_adds_no_finger_clash_on_the_44_pattern():
    assert bo.clashes(bo.free_space_order(SEATS, SIZES), SEATS, SIZES) <= bo.clashes(bo.gripper_order(SEATS, SIZES), SEATS, SIZES)
