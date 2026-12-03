"""--rel-actions (Nov 30): fast_loader.rel_action_stats and to_rel on a hand-made part, and the policy runner's
add-back. Plain numbers, no dataset, no Kit."""
import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "hpc"))
import fast_loader as fl  # noqa: E402


def fake_data():
    # two episodes (rows 0-2, 3-4); state = [q0, q1, force], action = 2 joints; chunk of 2 steps
    st = np.array([[0, 0, 9], [1, 10, 9], [2, 20, 9], [5, 50, 9], [6, 60, 9]], np.float32)
    ac = np.array([[1, 10], [2, 20], [3, 30], [6, 60], [7, 70]], np.float32)
    part = types.SimpleNamespace(n=5, cols={"observation.state": st, "action": ac},
                                 ep_start=np.array([0, 0, 0, 3, 3]), ep_end=np.array([3, 3, 3, 5, 5]))
    return types.SimpleNamespace(parts=[part], off=np.array([0, 5]), act_d=np.array([0, 1]))


def test_rel_action_stats_by_hand():
    d = fake_data()
    s = fl.rel_action_stats(d, np.arange(5), np.ones(2, np.float32), chunk_rows=2)
    # chunks (pads dropped): row0 a0-q0, a1-q0 = (1,10),(2,20); row1 (1,10),(2,20); row2 (1,10) [a3 is next ep];
    # row3 (1,10),(2,20); row4 (1,10) -> 8 steps: five (1,10), three (2,20)
    assert int(s["count"][0]) == 8
    np.testing.assert_allclose(s["mean"], [(5 * 1 + 3 * 2) / 8, (5 * 10 + 3 * 20) / 8], rtol=1e-6)
    np.testing.assert_allclose(s["min"], [1, 10])
    np.testing.assert_allclose(s["max"], [2, 20])
    m = (5 * 1 + 3 * 2) / 8
    np.testing.assert_allclose(s["std"][0], np.sqrt((5 * (1 - m) ** 2 + 3 * (2 - m) ** 2) / 8), rtol=1e-5)


def test_to_rel_uses_the_newest_observation():
    b = {"action": torch.tensor([[[3.0, 30.0], [4.0, 40.0]]]), "observation.state": torch.tensor([[1.0, 10.0, 9.0]])}
    one = torch.ones(2)
    r = fl.to_rel(b, one)
    assert torch.equal(r["action"], torch.tensor([[[2.0, 20.0], [3.0, 30.0]]]))
    assert torch.equal(b["action"], torch.tensor([[[3.0, 30.0], [4.0, 40.0]]]))   # input not changed
    b3 = {"action": b["action"], "observation.state": torch.tensor([[[0.0, 0.0, 0.0], [1.0, 10.0, 9.0]]])}
    assert torch.equal(fl.to_rel(b3, one)["action"], r["action"])


def test_mask_keeps_absolute_dims():
    d = fake_data()
    s = fl.rel_action_stats(d, np.arange(5), np.array([1.0, 0.0], np.float32), chunk_rows=3)
    # dim 1 absolute: the actions of every chunk step (pads dropped): rows 0..4 -> 10,20 | 20,30 | 30 | 60,70 | 70
    np.testing.assert_allclose(s["min"], [1, 10])
    np.testing.assert_allclose(s["max"], [2, 70])
    np.testing.assert_allclose(s["mean"][1], (10 + 20 + 20 + 30 + 30 + 60 + 70 + 70) / 8, rtol=1e-6)
    b = {"action": torch.tensor([[[3.0, 30.0]]]), "observation.state": torch.tensor([[1.0, 10.0, 9.0]])}
    assert torch.equal(fl.to_rel(b, torch.tensor([1.0, 0.0]))["action"], torch.tensor([[[2.0, 30.0]]]))


def test_rel_mask_names():
    m = fl.rel_mask(["Lift", "torso_flip", "L_arm_j1", "L_gripper_joint", "R_arm_j7", "head_j1"])
    assert m.tolist() == [0, 0, 1, 0, 1, 0]


def test_upscale_wrist_only_and_matches_runner_call():
    img = torch.rand(2, 3, 4, 6)
    b = {"observation.images.wrist_left": img, "observation.images.workspace": img}
    u = fl.upscale(b, ["observation.images.wrist_left"], 2)
    assert u["observation.images.wrist_left"].shape == (2, 3, 8, 12)
    assert u["observation.images.workspace"] is img                     # other cameras untouched
    s = {"scale": 2, "mode": "bilinear", "align_corners": False}         # image_scale.json, as policy_runner.py
    r = torch.nn.functional.interpolate(img, scale_factor=s["scale"], mode=s["mode"], align_corners=s["align_corners"])
    assert torch.equal(u["observation.images.wrist_left"], r)
    assert torch.allclose(u["observation.images.wrist_left"].mean(), img.mean(), atol=0.05)


def test_random_shift_is_a_pure_shift_within_pad():
    x = torch.arange(2 * 1 * 6 * 8, dtype=torch.float32).reshape(2, 1, 6, 8)
    b = {"observation.images.workspace": x, "observation.state": torch.zeros(2, 3)}
    g = torch.Generator().manual_seed(0)
    y = fl.random_shift(b, ["observation.images.workspace"], 2, gen=g)["observation.images.workspace"]
    assert y.shape == x.shape
    xp = torch.nn.functional.pad(x, (2, 2, 2, 2), mode="replicate")
    for i in range(2):   # each sample is exactly one window of its own padded image
        hits = [(oy, ox) for oy in range(5) for ox in range(5) if torch.equal(xp[i, :, oy:oy + 6, ox:ox + 8], y[i])]
        assert len(hits) == 1
    assert torch.equal(fl.random_shift(b, [], 2)["observation.images.workspace"], x)   # no keys: unchanged
