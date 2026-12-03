"""Fast batch loader for train_policy.py (`--loader fast`).

Why: with the frames on the node's local NVMe the reads are cheap, but per-sample work on 4 CPUs still starved
the H100 (data wait 55 % ACT, 67 % Diffusion). So, a decoupled input pipeline:
  * a worker builds a WHOLE batch with vectorized numpy indexing (no per-sample __getitem__ + collate);
  * the low-dim columns (state, environment state, action, episode borders) live in RAM as numpy arrays
    (LeRobot's per-sample Hugging Face column queries cost ~5 ms);
  * images leave the worker as uint8 NHWC; the float conversion and NCHW permute run on the GPU (4x fewer bytes
    through the CPU, pinned memory and PCIe);
  * DataLoader in_order=False with a deep prefetch queue; a device prefetcher copies the next batch on a side
    CUDA stream while the current step computes.
Semantics are LeRobotDataset 0.4.4's: for a key with delta indices D, rows clamp(i + d, ep_start, ep_end - 1),
`<key>_is_pad` = i + d outside the episode; images = decoded frame / 255 (tests/test_fast_loader.py compares
the batches with LeRobotDataset's own samples).
"""
import glob
import json
import os

import numpy as np
import pyarrow.parquet as pq
import torch

LOW_DIM = ("observation.state", "observation.environment_state", "action")


class Part:
    """One dataset part: low-dim columns in RAM (row = absolute dataset index), frames as memmaps (lazy)."""

    def __init__(self, root, frames_dir):
        files = sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))
        t = pq.read_table(files[0]) if len(files) == 1 else None
        if t is None:
            import pyarrow as pa
            t = pa.concat_tables([pq.read_table(f) for f in files])
        idx = t.column("index").to_numpy()
        order = np.argsort(idx)
        if not np.array_equal(idx[order], np.arange(len(idx))):
            raise RuntimeError(f"{root}: index column is not 0..N-1")
        self.n = len(idx)
        self.cols = {}
        for c in LOW_DIM:
            col = t.column(c).combine_chunks()
            self.cols[c] = np.asarray(col.flatten().to_numpy(zero_copy_only=False), dtype=np.float32).reshape(
                self.n, -1)[order]
        self.episode = t.column("episode_index").to_numpy()[order]
        self.frame = t.column("frame_index").to_numpy()[order]
        ep = pq.read_table(sorted(glob.glob(os.path.join(root, "meta", "episodes", "*", "*.parquet")))[0])
        lo = dict(zip(ep.column("episode_index").to_pylist(), ep.column("dataset_from_index").to_pylist()))
        hi = dict(zip(ep.column("episode_index").to_pylist(), ep.column("dataset_to_index").to_pylist()))
        self.ep_start = np.array([lo[e] for e in self.episode], dtype=np.int64)
        self.ep_end = np.array([hi[e] for e in self.episode], dtype=np.int64)
        self.frames_dir = frames_dir
        self.cams = {k: v["file"] for k, v in json.load(open(os.path.join(frames_dir, "frames.json")))["cameras"].items()}
        self._mm = None

    def mm(self):
        if self._mm is None:
            self._mm = {k: np.load(os.path.join(self.frames_dir, f), mmap_mode="r") for k, f in self.cams.items()}
        return self._mm


def _query(part, rows, deltas):
    q = rows[:, None] + deltas[None, :]
    s, e = part.ep_start[rows][:, None], part.ep_end[rows][:, None]
    return np.clip(q, s, e - 1), (q < s) | (q >= e)


class BatchData(torch.utils.data.Dataset):
    """Map-style dataset whose item is a whole batch: __getitem__(global ids) -> dict of tensors.
    Global id = part offset + absolute row of that part."""

    def __init__(self, parts, obs_deltas, act_deltas):
        self.parts = parts
        self.off = np.cumsum([0] + [p.n for p in parts])
        self.obs_d = None if obs_deltas is None else np.asarray(obs_deltas, dtype=np.int64)
        self.act_d = np.asarray(act_deltas, dtype=np.int64)
        self.cams = list(parts[0].cams)

    def __len__(self):
        return int(self.off[-1])

    def __getitem__(self, gids):
        gids = np.asarray(gids, dtype=np.int64)
        pi = np.searchsorted(self.off, gids, side="right") - 1
        B = len(gids)
        out, pads = {}, {}
        for p_i in np.unique(pi):
            sel = np.nonzero(pi == p_i)[0]
            part, rows = self.parts[p_i], gids[sel] - self.off[p_i]
            for k in LOW_DIM + tuple(self.cams):
                d = self.act_d if k == "action" else self.obs_d
                if d is None:
                    r, pad = rows, None
                else:
                    r, pad = _query(part, rows, d)
                src = part.mm()[k] if k in self.cams else part.cols[k]
                v = src[np.sort(r.ravel())]                       # sorted read, then back to the asked order
                v = v[np.argsort(np.argsort(r.ravel(), kind="stable"), kind="stable")].reshape(*r.shape, *src.shape[1:])
                if k not in out:
                    out[k] = np.empty((B, *v.shape[1:]), dtype=v.dtype)
                out[k][sel] = v
                if pad is not None:
                    pk = f"{k}_is_pad"
                    if pk not in pads:
                        pads[pk] = np.empty((B, pad.shape[1]), dtype=bool)
                    pads[pk][sel] = pad
        batch = {k: torch.from_numpy(v) for k, v in out.items()}
        batch.update({k: torch.from_numpy(v) for k, v in pads.items()})
        return batch


def rel_mask(action_names):
    """--rel-actions: 1 on the arm joints (relative), 0 elsewhere (lift, torso, grippers, head stay absolute:
    a gripper's mimic joint has a constant command, which is trivial absolute and hard as an offset - π0 keeps
    the gripper absolute too)."""
    return np.array([1.0 if "_arm_j" in n else 0.0 for n in action_names], dtype=np.float32)


def rel_action_stats(data, gids, mask, chunk_rows=4096):
    """Stats of the relative action chunk, action[t+k] - mask * state[t][:A] (--rel-actions): mean, std,
    min, max over the given global ids and every step k of their chunk, padded steps excluded (the loss masks
    them). Same clamping as the batches (_query). Low-dim columns only: no image is read."""
    gids = np.asarray(gids, dtype=np.int64)
    mask = np.asarray(mask, dtype=np.float32)
    s1 = s2 = mn = mx = None
    n = 0
    for p_i, part in enumerate(data.parts):
        rows = gids[(gids >= data.off[p_i]) & (gids < data.off[p_i + 1])] - data.off[p_i]
        A = part.cols["action"].shape[1]
        for i in range(0, len(rows), chunk_rows):
            rc = rows[i:i + chunk_rows]
            r, pad = _query(part, rc, data.act_d)
            d = (part.cols["action"][r] - mask * part.cols["observation.state"][rc][:, None, :A])[~pad].astype(np.float64)
            if s1 is None:
                s1, s2, mn, mx = np.zeros(A), np.zeros(A), np.full(A, np.inf), np.full(A, -np.inf)
            s1 += d.sum(0)
            s2 += (d * d).sum(0)
            mn = np.minimum(mn, d.min(0))
            mx = np.maximum(mx, d.max(0))
            n += len(d)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean * mean, 0.0))
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "min": mn.astype(np.float32),
            "max": mx.astype(np.float32), "count": np.array([n])}


def to_rel(batch, mask):
    """--rel-actions: the action chunk relative to the joints of the observation it is predicted from, on the
    dimensions where mask is 1 (a tensor on the batch's device)."""
    b = dict(batch)
    a = b["action"]
    s = b["observation.state"]
    if s.dim() == 3:          # (B, n_obs, S): the newest observation
        s = s[:, -1]
    b["action"] = a - mask * s[:, None, :a.shape[-1]]
    return b


def random_shift(batch, keys, pad, gen=None):
    """--aug-shift (training only): pad each image by `pad` px (edge replicate) and crop back at a random offset per
    sample (DrQ / robomimic random shift; Diffusion Policy uses a 90 % random crop). Images float N C H W."""
    b = dict(batch)
    for k in keys:
        x = b[k]
        n, _, h, w = x.shape
        xp = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="replicate")
        o = torch.randint(0, 2 * pad + 1, (n, 2), generator=gen, device="cpu").tolist()
        b[k] = torch.stack([xp[i, :, oy:oy + h, ox:ox + w] for i, (oy, ox) in enumerate(o)])
    return b


def upscale(batch, keys, scale):
    """--wrist-scale: bilinear upsampling of the image keys (float N C H W) by an integer factor, so the ResNet sees
    the bricks larger and gives a finer feature grid (240x320 -> 480x640: 8x10 -> 15x20 tokens). policy_runner.py
    applies the same call (image_scale.json)."""
    b = dict(batch)
    for k in keys:
        b[k] = torch.nn.functional.interpolate(b[k], scale_factor=scale, mode="bilinear", align_corners=False)
    return b


def to_device(batch, dev, cams):
    """Copy to the device; images uint8 NHWC (or N T H W C) -> float NCHW / 255 there (as LeRobot gives them)."""
    out = {}
    for k, v in batch.items():
        v = v.to(dev, non_blocking=True)
        if k in cams:
            v = v.movedim(-1, -3).float().div_(255.0)
        out[k] = v
    return out


class InfiniteBatches(torch.utils.data.Sampler):
    """Yields arrays of `batch` global ids, uniform with replacement over the allowed ids."""

    def __init__(self, allowed, batch, seed):
        self.allowed, self.batch, self.seed = np.asarray(allowed), batch, seed

    def __iter__(self):
        g = np.random.default_rng(self.seed)
        while True:
            yield g.choice(self.allowed, size=self.batch)


class DevicePrefetcher:
    """Keeps the next batch already on the GPU: its copy runs on a side stream while the current step computes."""

    def __init__(self, loader, dev, cams):
        self.it, self.dev, self.cams = iter(loader), torch.device(dev), cams
        self.cuda = self.dev.type == "cuda"
        self.stream = torch.cuda.Stream() if self.cuda else None
        self.next = None
        self._preload()

    def _preload(self):
        b = next(self.it)
        if self.cuda:
            with torch.cuda.stream(self.stream):
                self.next = to_device(b, self.dev, self.cams)
        else:
            self.next = to_device(b, self.dev, self.cams)

    def __next__(self):
        if self.cuda:
            torch.cuda.current_stream().wait_stream(self.stream)
            for v in self.next.values():
                v.record_stream(torch.cuda.current_stream())
        b = self.next
        self._preload()
        return b


def allowed_ids(data, part_names, part_eps_train, drop_last):
    """Global ids of the train rows: episode in the train split, frame not among the last drop_last."""
    ids = []
    for i, (p, name) in enumerate(zip(data.parts, part_names)):
        keep = np.isin(p.episode, np.asarray(sorted(part_eps_train[name]), dtype=np.int64))
        keep &= p.frame < (p.ep_end - p.ep_start) - drop_last
        ids.append(np.nonzero(keep)[0] + data.off[i])
    return np.concatenate(ids)


def worker_init(_):
    """One thread per worker process (workers x threads <= the job's cores)."""
    torch.set_num_threads(1)
