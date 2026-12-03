#!/usr/bin/env python3
"""Decode every camera frame of a LeRobot video dataset once, to raw uint8 arrays on disk.

    python run/hpc/decode_frames.py <dataset dir> <out dir> [--workers 60] [--batch 32]

Why: a GPU job with few CPUs (4 on our cluster) cannot decode 3 AV1 cameras per sample fast enough for an H100;
so the frames are decoded once, on a CPU node, before training.

How: frames are read through LeRobotDataset itself (video_backend pyav, as training would), so the arrays hold
exactly the frames training would see. Each image feature `observation.images.<cam>` becomes
<out dir>/<cam>.npy: a uint8 .npy array (total_frames, H, W, 3), memory-mappable, row i = dataset index i
(LeRobot gives float CHW in [0, 1]; the frames are uint8 video frames, so x * 255 rounds back exactly).
<out dir>/frames.json records the shape, the cameras, the source info.json counts and per-camera checksums of
rows 0, the middle and the last. Refuses to finish when a row was not written (a check row counter).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class Frames(Dataset):
    def __init__(self, root, cams):
        self.root, self.cams, self.ds = root, cams, None
        info = json.load(open(os.path.join(root, "meta", "info.json")))
        self.n = info["total_frames"]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.ds is None:   # open per worker
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            self.ds = LeRobotDataset("roco/" + os.path.basename(self.root.rstrip("/")), root=self.root,
                                     video_backend="pyav")
        s = self.ds[i]
        if int(s["index"]) != i:
            raise RuntimeError(f"row {i}: dataset index {int(s['index'])}")
        return i, [(s[c] * 255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous() for c in self.cams]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    info = json.load(open(os.path.join(a.root, "meta", "info.json")))
    cams = sorted(k for k, v in info["features"].items() if v["dtype"] == "video")
    if not cams:
        sys.exit("no video features: nothing to decode")
    shapes = {c: tuple(info["features"][c]["shape"]) for c in cams}
    n = info["total_frames"]
    os.makedirs(a.out, exist_ok=True)
    mm = {c: np.lib.format.open_memmap(os.path.join(a.out, c.split(".")[-1] + ".npy"), mode="w+", dtype=np.uint8,
                                       shape=(n, *shapes[c])) for c in cams}
    seen = np.zeros(n, dtype=bool)
    dl = DataLoader(Frames(a.root, cams), batch_size=a.batch, shuffle=False, num_workers=a.workers,
                    persistent_workers=False, prefetch_factor=2 if a.workers else None)
    t0 = time.time()
    for k, (idx, imgs) in enumerate(dl):
        idx = idx.numpy()
        for c, x in zip(cams, imgs):
            mm[c][idx] = x.numpy()
        seen[idx] = True
        if k % 200 == 0:
            done = int(seen.sum())
            print(f"{done}/{n} frames, {done / max(time.time() - t0, 1e-6):.0f} frames/s", flush=True)
    if not seen.all():
        sys.exit(f"REFUSING: {int((~seen).sum())} rows not written")
    for m in mm.values():
        m.flush()
    rows = [0, n // 2, n - 1]
    meta = {"source": os.path.abspath(a.root), "total_frames": n, "total_episodes": info["total_episodes"],
            "cameras": {c: {"file": c.split(".")[-1] + ".npy", "shape": [n, *shapes[c]], "dtype": "uint8",
                            "layout": "NHWC",
                            "row_sums": {str(r): int(mm[c][r].astype(np.int64).sum()) for r in rows}}
                        for c in cams},
            "seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(a.out, "frames.json"), "w"), indent=2)
    print(f"done: {n} frames x {len(cams)} cameras in {meta['seconds']} s -> {a.out}")


if __name__ == "__main__":
    main()
