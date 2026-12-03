"""fast_loader.BatchData gives exactly LeRobotDataset 0.4.4's samples (run/hpc/train_policy.py --loader fast). Needs a converted part and its decoded frames on this machine (ROCO_TEST_PART / ROCO_TEST_FRAMES);
skipped otherwise."""
import os
import random
import sys

import numpy as np
import pytest

pytest.importorskip("lerobot")
R = os.environ.get("ROCO_TEST_PART", "")
F = os.environ.get("ROCO_TEST_FRAMES", "")
if not (R and F and os.path.exists(os.path.join(F, "frames.json"))):
    pytest.skip("no local part + frames", allow_module_level=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "run", "hpc"))
import torch  # noqa: E402
import fast_loader as fl  # noqa: E402
import train_policy as tp  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata  # noqa: E402


@pytest.mark.parametrize("policy", ["act", "diffusion"])
def test_batches_equal_lerobot(policy):
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    cfg = ACTConfig(chunk_size=50, n_action_steps=50) if policy == "act" else DiffusionConfig()
    meta = LeRobotDatasetMetadata("roco/p", root=R)
    ref = tp.FrameDataset("roco/p", R, F, delta_timestamps=resolve_delta_timestamps(cfg, meta), video_backend="pyav")
    part = fl.Part(R, F)
    data = fl.BatchData([part], cfg.observation_delta_indices, cfg.action_delta_indices)
    rows = random.Random(0).sample(range(part.n), 24) + [0, part.n - 1]
    rows += [int(part.ep_end[rows[0]] - 1), int(part.ep_start[rows[1]])]          # episode borders
    batch = fl.to_device(data[np.array(rows)], "cpu", data.cams)
    for j, i in enumerate(rows):
        x = ref[i]
        for k, v in batch.items():
            assert k in x, k
            assert torch.equal(v[j], x[k].to(v.dtype)), (policy, i, k)
    want = {k for k in x if k.startswith(("observation.", "action"))}
    assert want == set(batch), want ^ set(batch)
