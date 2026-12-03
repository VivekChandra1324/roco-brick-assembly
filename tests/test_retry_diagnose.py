"""run/phase1/retry_diagnose.py: the failure classes (records from real failed bricks) and their attempts."""
import importlib.util
import os

_p = os.path.join(os.path.dirname(__file__), "..", "run", "phase1", "retry_diagnose.py")
_s = importlib.util.spec_from_file_location("rd", _p)
rd = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rd)


def press(t0, t1, **kw):
    r = {"stage": "done", "ok": False, "press_trace": [t0, t1], "guarded": {"fmax": kw.pop("fmax", 1.0)}}
    r.update(kw)
    return r


def test_stage_classes():
    assert rd.classify({"stage": "pick_anchor"}) == "pick_refused"          # type2/15 part 23
    assert rd.classify({"stage": "6_carry"}) == "carry_refused"             # type2/17 part 8
    assert rd.classify({"stage": "6_lost_in_carry"}) == "not_held"          # type2/Z part 3
    assert rd.classify({"stage": "5_lift"}) == "not_held"
    assert rd.classify({"stage": "7_descend_contact"}) == "finger_hit"      # type2/83 part 11
    assert rd.classify({"stage": "scene_broken"}) == "other"


def test_landed_on_a_neighbour():
    # type2/137 part 8: arrives 19.9 deg tilted, 5.0 mm slid, a brick at one end
    r = press({"tilt": 0.347, "slip_mm": 5.0, "dz_mm": 5.2}, {"slip_mm": 8.5}, touching={"ends": [1], "sides": []})
    assert rd.classify(r) == "on_neighbour"


def test_slides_in_the_jaws():
    # type2/12 part 3: arrives level (0.7 deg, 1.2 mm), slides 4.8 mm, 1.59 N
    r = press({"tilt": 0.013, "slip_mm": 0.3, "dz_mm": 1.2}, {"slip_mm": 4.8}, fmax=1.59,
              touching={"ends": [], "sides": []}, finger_zone_neighbours=[])
    assert rd.classify(r) == "slides"


def test_finger_zone_neighbour_and_unknown():
    # type2/68 part 15: arrives 0.5 deg, a placed brick in a finger zone
    r = press({"tilt": 0.009, "slip_mm": 3.7, "dz_mm": 4.6}, {"slip_mm": 3.6},
              touching={"ends": [], "sides": []}, finger_zone_neighbours=[14])
    assert rd.classify(r) == "finger_hit"
    # arrives tilted with no neighbour (type2/X part 13): no class
    r = press({"tilt": 0.28, "slip_mm": 0.4, "dz_mm": 1.3}, {"slip_mm": 5.3},
              touching={"ends": [], "sides": []}, finger_zone_neighbours=[])
    assert rd.classify(r) == "other"


def test_tilt_gate_rejection():
    r = {"stage": "done", "ok": False, "reason": "placed tilted 8.1 deg (> 5)",
         "press_trace": [{"tilt": 0.01}, {"slip_mm": 0.2}], "guarded": {"fmax": 1.5}}
    assert rd.classify(r) == "placed_tilted"
    assert rd.attempts("placed_tilted") == ["RETRY_PLAIN=1 RETRY_IDX=1", "RETRY_PLAIN=1 RETRY_IDX=2"]


def test_borderline_plain_then_first_fix():
    assert rd.attempts("slides") == ["RETRY_PLAIN=1 RETRY_IDX=1", "FINGER_LOWER_DZ=0 RETRY_IDX=2"]


def test_repeating_failures_two_fixes_no_plain():
    assert rd.attempts("carry_refused") == ["CARRY_FLIP_RETRY=1 BLOCK_RETRY=2 RETRY_IDX=1",
                                            "PICK_YAW_ALT={k} RETRY_IDX=2"]
    assert rd.attempts("on_neighbour") == ["SEAT_CLEAR_SIDE_MM=0.4 RETRY_IDX=1", "FINGER_LOWER_DZ=0 RETRY_IDX=2"]
    assert rd.attempts("pick_refused") == ["BIN_RESCUE=1 RETRY_IDX=1"]          # one fix = one attempt


def test_never_more_than_two_attempts():
    repeating = {"pick_refused", "carry_refused", "on_neighbour"}
    for cls in rd.ATTEMPTS:
        m = rd.attempts(cls)
        assert 1 <= len(m) <= 2, cls
        assert [x.split("RETRY_IDX=")[1] for x in m] == [str(i + 1) for i in range(len(m))]
        assert m[0].startswith("RETRY_PLAIN=1") != (cls in repeating), cls


def test_no_record_means_other(tmp_path):
    (tmp_path / "run.log").write_text("[place] {'part': 3, 'ok': True}\n")
    assert rd.record(str(tmp_path), 3) == {"part": 3, "ok": True}
    assert rd.record(str(tmp_path), 4) is None
