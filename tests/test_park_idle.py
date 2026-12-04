"""`_park_idle` must be truthful and surgical. Pure logic, no Kit.

NOTE: this tests a verbatim copy (below) of the idle-arm parking rule of the
earlier controller; the rule itself is not used by run/phase1/sim_place_gate.py.

The failure this guards against is specific: locking the idle arm at home in the
cuRobo request while the SIMULATOR leaves it somewhere else. cuRobo would then
plan a path straight through an arm that is not where it thinks it is. So the
two returns are tested together -- the parked posture and the segment that makes
it true must always agree.
"""
import numpy as np

# joint order from config/user_config.json
L_IDX = np.arange(2, 9)
R_IDX = np.arange(11, 18)
ARM_IDX = {"tip_l": L_IDX, "tip_r": R_IDX}
HOME = np.array([0.2, 0.5, 0, 1.2, 1.4, -1.57, -1.57, 1, -0.35, 0.2, 0,
                 0, -1.2, -1.4, -1.57, 1.57, -1, 0.35, 0.2, 0, 0, 0, 0], float)
TOL = 0.01


class _Seg:
    def __init__(self, name, goal_q, max_step, track_idx=None, track_tol=0.02):
        self.name, self.goal_q = name, goal_q
        self.track_idx, self.track_tol = track_idx, track_tol


class _Fake:
    """The three attributes `_park_idle` touches, and nothing else."""
    def __init__(self, cur_q):
        self.cur_q = np.asarray(cur_q, float)
        self.pin = type("P", (), {"home_q": HOME})()

    # verbatim logic of the earlier controller's _park_idle
    def park(self, ee, posture, part_id=0):
        idle = "tip_r" if ee == "tip_l" else "tip_l"
        idx = ARM_IDX[idle]
        home = self.pin.home_q[idx]
        dev = float(np.max(np.abs(posture[idx] - home)))
        if dev <= TOL:
            return posture, None
        parked = posture.copy()
        parked[idx] = home
        goal = self.cur_q.copy()
        goal[idx] = home
        return parked, _Seg("park_idle", goal, 0.02, track_idx=idx)


def _posture(**off):
    q = HOME.copy()
    for k, v in off.items():
        q[int(k[1:])] = v
    return q


def test_no_op_when_idle_arm_already_home():
    """16 of 17 real requests. Must cost nothing: same array, no segment."""
    f = _Fake(HOME)
    posture = HOME.copy()
    parked, seg = f.park("tip_l", posture)
    assert seg is None, "a no-op must not add a segment"
    assert np.array_equal(parked, posture)


def test_parks_only_the_idle_arm():
    """The active arm, torso, head and BOTH grippers must be untouched."""
    posture = HOME.copy()
    posture[R_IDX] += 1.5           # idle arm stranded, as after a failed op
    posture[L_IDX] += 0.7           # active arm mid-carry
    posture[0] = 0.33               # Lift
    posture[9] = 0.0                # active gripper, shut on the brick
    f = _Fake(posture)
    parked, seg = f.park("tip_l", posture)
    assert seg is not None
    assert np.allclose(parked[R_IDX], HOME[R_IDX]), "idle arm must reach home"
    assert np.allclose(parked[L_IDX], posture[L_IDX]), "active arm must not move"
    assert parked[0] == 0.33, "torso must not move"
    assert parked[9] == 0.0, "the held gripper must not open"
    for i in range(len(HOME)):
        if i not in set(R_IDX.tolist()):
            assert parked[i] == posture[i], f"joint {i} changed and should not"


def test_segment_goal_matches_the_locked_posture():
    """THE safety property: what we tell cuRobo == where the arm will be.

    The segment goal must carry the same idle-arm values that the parked
    posture (and therefore the lock) carries. If these ever disagree, cuRobo
    plans around a phantom arm.
    """
    posture = HOME.copy()
    posture[R_IDX] += 1.5
    cur = HOME.copy()
    cur[R_IDX] += 1.5
    cur[L_IDX] += 0.2               # command differs from the solved posture
    f = _Fake(cur)
    parked, seg = f.park("tip_l", posture)
    assert np.allclose(seg.goal_q[R_IDX], parked[R_IDX])


def test_segment_goal_is_built_from_the_command_not_the_posture():
    """Everything except the idle arm must come from cur_q.

    `posture` is a SOLVED configuration; commanding it would move joints the
    executor never agreed to. Only the idle arm is overridden.
    """
    posture = HOME.copy()
    posture[R_IDX] += 1.5
    posture[L_IDX] += 0.9
    cur = HOME.copy()
    cur[R_IDX] += 1.5
    cur[L_IDX] += 0.2
    f = _Fake(cur)
    _, seg = f.park("tip_l", posture)
    assert np.allclose(seg.goal_q[L_IDX], cur[L_IDX]), \
        "the active arm goal must be the current COMMAND, not the solved posture"


def test_mirrored_for_the_right_arm():
    posture = HOME.copy()
    posture[L_IDX] += 1.2
    f = _Fake(posture)
    parked, seg = f.park("tip_r", posture)
    assert seg is not None
    assert np.allclose(parked[L_IDX], HOME[L_IDX])
    assert np.allclose(parked[R_IDX], posture[R_IDX])


def test_tolerance_boundary():
    """Just inside the tolerance is a no-op; just outside fires."""
    inside = HOME.copy();  inside[R_IDX[0]] += TOL * 0.9
    outside = HOME.copy(); outside[R_IDX[0]] += TOL * 1.1
    assert _Fake(inside).park("tip_l", inside)[1] is None
    assert _Fake(outside).park("tip_l", outside)[1] is not None


def test_the_real_stranded_case_from_type2_44():
    """Request 17: the right arm 85 deg off home after part 23 failed."""
    posture = HOME.copy()
    posture[R_IDX] = [-0.1439, -0.4135, -1.7607, -1.4860, 2.7894, 0.4853, -1.0591]
    f = _Fake(posture)
    dev = np.degrees(np.max(np.abs(posture[R_IDX] - HOME[R_IDX])))
    assert 84 < dev < 86, f"expected the measured 85 deg, got {dev:.1f}"
    parked, seg = f.park("tip_l", posture)
    assert seg is not None, "the measured stranded case must fire"
    assert np.allclose(parked[R_IDX], HOME[R_IDX])
