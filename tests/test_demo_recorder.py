import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "phase1"))
import demo_recorder as dr  # noqa: E402


def test_episode_files(tmp_path):
    pytest.importorskip("av")          # the recorder writes video with PyAV (full env)
    pytest.importorskip("cv2")
    rec = dr.DemoRecorder(str(tmp_path), ["Wrist_Left_Camera", "Head_Camera"], joint_names=["a", "b"])
    rec.start({"task": "type2/17", "part": 12, "seat_T": np.eye(4)})
    for k in range(6):
        if k == 3:
            rec.phase("place")
        img = np.full((48, 64, 3), k * 10, np.uint8)
        rec.step(k, [k, -k], [k + 0.1, -k], None if k < 3 else 0.5, np.eye(4),
                 {"Wrist_Left_Camera": img, "Head_Camera": None if k == 0 else img})
    d = rec.end({"ok": True, "stage": "done"})
    z = np.load(os.path.join(d, "low_dim.npz"))
    assert z["q"].shape == (6, 2) and z["q_cmd"][0, 0] == 0.1
    assert np.isnan(z["force"][0]) and z["force"][4] == 0.5
    assert list(z["phase"]) == [0, 0, 0, 2, 2, 2]
    meta = json.load(open(os.path.join(d, "meta.json")))
    assert meta["steps"] == 6 and meta["result"]["ok"] and meta["seat_T"][0][0] == 1.0
    # the head camera had no frame at step 0: counted, padded black
    assert meta["camera_misses"] == {"Wrist_Left_Camera": 0, "Head_Camera": 1}
    cv2 = pytest.importorskip("cv2")
    for c in ("Wrist_Left_Camera", "Head_Camera"):
        cap = cv2.VideoCapture(os.path.join(d, f"{c}.mp4"))
        n = 0
        while cap.read()[0]:
            n += 1
        assert n == 6, (c, n)
    idx = [json.loads(l) for l in open(tmp_path / "index.jsonl")]
    assert idx[0]["part"] == 12 and idx[0]["ok"] and idx[0]["steps"] == 6


def test_unclosed_episode_is_closed_on_next_start(tmp_path):
    rec = dr.DemoRecorder(str(tmp_path), [])
    rec.start({"part": 1})
    rec.step(0, [0.0], None, None, np.eye(4), {})
    rec.start({"part": 2})
    rec.end({"ok": True})
    idx = [json.loads(l) for l in open(tmp_path / "index.jsonl")]
    assert [(i["part"], i["ok"]) for i in idx] == [(1, False), (2, True)]


def test_float_image_is_converted():
    a = dr.DemoRecorder._rgb(np.ones((4, 4, 4), np.float32))
    assert a.dtype == np.uint8 and a.shape == (4, 4, 3) and a[0, 0, 0] == 255
    assert dr.DemoRecorder._rgb(np.zeros((0,))) is None


def test_extra_values_are_padded_per_step(tmp_path):
    rec = dr.DemoRecorder(str(tmp_path), [])
    rec.start({"part": 7})
    rec.step(0, [0.0], None, None, np.eye(4), {})                          # no extra yet
    rec.step(1, [0.0], None, None, np.eye(4), {}, extra={"mask_px": 12})
    rec.step(2, [0.0], None, None, np.eye(4), {})                          # missing again
    d = rec.end({"ok": True})
    x = np.load(os.path.join(d, "low_dim.npz"))["x_mask_px"]
    assert x.shape == (3,) and np.isnan(x[0]) and x[1] == 12 and np.isnan(x[2])

def test_h264_keeps_every_frame_and_arrays(tmp_path):
    av = pytest.importorskip("av")
    rec = dr.DemoRecorder(str(tmp_path), ["Cam"], joint_names=["a", "b"], codec="h264")
    rec.start({"part": 3})
    for k in range(40):
        img = np.zeros((48, 64, 3), np.uint8)
        img[:, : k + 1] = 255                                   # a white bar that grows 1 px per frame
        rec.step(k, [k, -k], [k, -k], None, np.eye(4), {"Cam": img},
                 arrays=None if k == 0 else {"qd": [0.5 * k, 1.0]})
    d = rec.end({"ok": True})
    z = np.load(os.path.join(d, "low_dim.npz"))
    assert z["qd"].shape == (40, 2) and np.isnan(z["qd"][0]).all() and z["qd"][7, 0] == 3.5
    with av.open(os.path.join(d, "Cam.mp4")) as f:
        assert f.streams.video[0].codec_context.name == "h264"
        fr = [x.to_ndarray(format="gray") for x in f.decode(video=0)]
    assert len(fr) == 40
    # frames are in order and sharp: the bar edge is at column k + 1
    assert [int((x[24] > 127).sum()) for x in fr] == [k + 1 for k in range(40)]
    assert json.load(open(os.path.join(d, "meta.json")))["video_codec"] == "h264"


def test_unknown_codec_is_refused(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        dr.DemoRecorder(str(tmp_path), [], codec="xyz")
