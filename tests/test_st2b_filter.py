"""Step-2 structure checks: centring, the reach envelope, the cantilever rule (pure, no data needed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run", "brickgpt"))
import st2b_filter as sf  # noqa: E402


def test_seats_centred_and_long_axis_yaw():
    seats, sizes = sf.seats_of([[2, 4, 0, 0, 0], [4, 2, 0, 4, 0]])   # 2x4 along y, then 4x2 along x
    assert sizes[1] == (4, 2) and seats[1]["yaw"] == 90.0
    assert sizes[2] == (4, 2) and seats[2]["yaw"] == 0.0
    # bounding box x 0..4, y 0..6 -> centre (2, 3) studs
    assert abs(seats[1]["rx"] - (1 - 2) * sf.STUD) < 1e-12 and abs(seats[1]["ry"] - (2 - 3) * sf.STUD) < 1e-12


def test_envelope_dominance():
    front = sf.envelope([(5, 2.0, 1.0), (1, 4.0, 4.0), (0, 1.0, 1.0)])
    assert len(front) == 2                                # (0, 1.4) is dominated by (1, 5.7)
    assert sf.reachable((4, 1.5, 0.5), front)
    assert sf.reachable((1, 3.0, 3.0), front)            # 4.2 studs out on layer 1: inside 5.7
    assert not sf.reachable((6, 0.5, 0.5), front)        # higher than any proven brick
    assert not sf.reachable((2, 3.0, 3.0), front)        # layer 2+ proven only to 2.2 studs


def test_cantilever():
    base = [2, 4, 0, 0, 0]
    assert sf.cantilevers([base, [2, 4, 0, 1, 1]]) == 0  # centre over the supported studs
    assert sf.cantilevers([base, [2, 4, 0, 3, 1]]) == 1  # one stud row supported, centre 1.5 studs out


def test_jaw_never_limits_our_library():
    assert sf.JAW_OPEN_MM > 2 * sf.STUD * 1000
