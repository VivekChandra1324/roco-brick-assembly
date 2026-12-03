#!/usr/bin/env python3
"""Evaluate a converted LeRobot dataset before training (Nov 17, 2026).

    eval_lerobot.py <dataset dir> [--sample N] [--repo-id roco/brick_place] [--out report.md]

Read-only. The checks follow what the LeRobot loader, ACT/Diffusion training
and the dataset papers (DROID, Open X-Embodiment, robomimic) rely on:

 A format      info.json v3.0, fps, feature names, splits cover every episode once
 B loading     the official LeRobotDataset loader opens it; counts agree with meta
 C indexing    episode_index contiguous, frame_index 0..n-1, timestamp = frame/fps
 D fidelity    state and action equal the raw recording (npz) row by row,
               with the converter's shifts (sampled episodes)
 E video       decoded frames have the declared shape; workspace frame vs the
               raw camera frame (PSNR, sampled frames)
 F statistics  meta/stats.json finite; joints that never move are listed
 G labels      success = 1 everywhere (BC set); task_success, method_index,
               chain_index/step agree with meta/roco_chains.json; each brick
               once per chain; val tasks not in train
 H continuity  the robot state from one chain step to the next (a jump means
               the chain joins two scenes that do not meet)
 I actions     largest action change per frame and action-state gap
               (a spike is a recording or labelling fault)
 J training    a DataLoader batch with action chunks (delta_timestamps, as
               ACT/Diffusion Policy use) and the padding mask at episode ends

Every check prints what it measured. Exit 1 when a hard check fails; refuses
when the dataset has no episode.
"""
import argparse
import json
import math
import os
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FAIL, WARN, OK = "FAIL", "warn", "ok"


class Report:
    def __init__(self):
        self.rows = []

    def add(self, group, check, status, measured):
        self.rows.append((group, check, status, measured))
        print(f"[{status:4}] {group} {check}: {measured}", flush=True)

    def failed(self):
        return [r for r in self.rows if r[2] == FAIL]

    def markdown(self):
        out = ["| group | check | result | measured |", "|---|---|---|---|"]
        out += [f"| {g} | {c} | {s} | {m} |" for g, c, s, m in self.rows]
        return "\n".join(out)


def split_ranges(splits, n):
    """{'train': '0:a', 'val': 'a:n'} -> list of (name, a, b)."""
    out = []
    for k, v in splits.items():
        a, b = (int(x) for x in v.split(":"))
        out.append((k, a, b))
    return sorted(out, key=lambda t: t[1])


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--repo-id", default="roco/brick_place")
    ap.add_argument("--sample", type=int, default=12, help="episodes for the fidelity and video checks")
    ap.add_argument("--action-shift", type=int, default=1)
    ap.add_argument("--image-delay", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=50, help="action chunk length for check J")
    ap.add_argument("--raw-root", default="", help="folder that relative source paths start from")
    ap.add_argument("--all-cams", action="store_true",
                    help="check E also on both wrist cameras (one frame per sampled episode)")
    ap.add_argument("--out")
    a = ap.parse_args()
    R = Report()
    meta_d = os.path.join(a.root, "meta")
    info = json.load(open(os.path.join(meta_d, "info.json")))
    n_ep, n_fr, fps = info["total_episodes"], info["total_frames"], info["fps"]
    if not n_ep:
        print("REFUSING: the dataset has no episode")
        sys.exit(2)

    # ---- A format
    R.add("A", "codebase_version", OK if info["codebase_version"] == "v3.0" else FAIL, info["codebase_version"])
    R.add("A", "fps", OK if fps == 30 else WARN, fps)
    feats = info["features"]
    unnamed = [k for k in ("observation.state", "action") if not feats[k].get("names")]
    R.add("A", "state/action names", FAIL if unnamed else OK, f"unnamed: {unnamed or 'none'}")
    sp = split_ranges(info["splits"], n_ep)
    cover = sorted(i for _, x, y in sp for i in range(x, y))
    R.add("A", "splits cover each episode once", OK if cover == list(range(n_ep)) else FAIL,
          ", ".join(f"{k} {x}:{y}" for k, x, y in sp))

    # ---- B loading
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(a.repo_id, root=a.root, video_backend="pyav")
    R.add("B", "official loader", OK if (ds.num_episodes, ds.num_frames) == (n_ep, n_fr) else FAIL,
          f"{ds.num_episodes} episodes, {ds.num_frames} frames (meta {n_ep}, {n_fr})")
    hf = ds.hf_dataset.with_format("numpy")
    cols = {k: np.asarray(hf[k]) for k in hf.column_names}
    epi = cols["episode_index"].reshape(-1)
    fi = cols["frame_index"].reshape(-1)
    ts = cols["timestamp"].reshape(-1)

    # ---- C indexing
    bounds = {}
    for e in np.unique(epi):
        w = np.nonzero(epi == e)[0]
        bounds[int(e)] = (int(w[0]), int(w[-1]) + 1)
    contiguous = sorted(bounds) == list(range(n_ep)) and all(
        b - a_ == len(np.nonzero(epi == e)[0]) for e, (a_, b) in bounds.items())
    R.add("C", "episodes contiguous", OK if contiguous else FAIL, f"{len(bounds)} episodes")
    bad_fi = sum(1 for e, (x, y) in bounds.items() if not np.array_equal(fi[x:y], np.arange(y - x)))
    R.add("C", "frame_index 0..n-1", OK if not bad_fi else FAIL, f"{bad_fi} episodes wrong")
    dt = np.abs(ts - fi / fps).max()
    R.add("C", "timestamp = frame/fps", OK if dt < 1e-4 else FAIL, f"max error {dt:.2e} s")
    R.add("C", "global index", OK if np.array_equal(cols["index"].reshape(-1), np.arange(n_fr)) else FAIL, f"{n_fr} rows")

    # ---- D fidelity (raw npz against the dataset)
    src_p = os.path.join(meta_d, "roco_sources.jsonl")
    sources = [json.loads(l) for l in open(src_p)] if os.path.exists(src_p) else []
    R.add("D", "source list", OK if len(sources) == n_ep else FAIL, f"{len(sources)} sources for {n_ep} episodes")
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(n_ep, size=min(a.sample, n_ep), replace=False).tolist())
    worst_s = worst_a = 0.0
    n_d, missing, wrong_len, n_seg = 0, 0, [], 0
    psnrs = []
    psnr_cam = {}
    sh = max(a.action_shift, a.image_delay)
    for e in pick:
        s = dict(sources[e])
        s["source"] = os.path.join(a.raw_root, s["source"])
        npz = os.path.join(s["source"], "low_dim.npz")
        if not os.path.exists(npz):
            missing += 1
            continue
        z = np.load(npz)
        x, y = bounds[e]
        n = y - x
        q, qc = z["q"], z["q_cmd"]
        # i0: the first raw row of the episode. 0 for whole episodes; for a Segment B dataset
        # (to_lerobot.py --segment b) the meta's seg_b_rows start, accepted only if the length matches exactly
        i0 = 0
        if len(q) - sh != n:
            try:
                sb = json.load(open(os.path.join(s["source"], "meta.json"))).get("seg_b_rows") or [None, None]
            except (OSError, ValueError):
                sb = [None, None]
            if sb[0] is not None and sb[1] is not None and min(int(sb[1]), len(q) - sh) - int(sb[0]) == n:
                i0 = int(sb[0])
                n_seg += 1
            else:
                wrong_len.append((e, len(q), n))
                continue
        worst_s = max(worst_s, float(np.abs(cols["observation.state"][x:y, :23] - q[i0:i0 + n]).max()))
        worst_a = max(worst_a, float(np.abs(cols["action"][x:y] - qc[i0 + a.action_shift:i0 + a.action_shift + n]).max()))
        n_d += 1
        # E: one workspace frame against the raw camera
        try:
            import cv2
            import av
            i = int(rng.integers(0, n))
            fr = ds[x + i]["observation.images.workspace"].numpy()           # C,H,W float 0..1
            img = (np.transpose(fr, (1, 2, 0)) * 255).round().astype(np.uint8)
            raw = None
            with av.open(os.path.join(s["source"], "Workspace_Camera.mp4")) as c:
                for k, f in enumerate(c.decode(video=0)):
                    if k == i0 + i + a.image_delay:
                        raw = f.to_ndarray(format="rgb24")
                        break
            if raw is not None:
                import mask_projection as mproj
                mk = []
                for m in ("Workspace_Camera_mask_target.mp4", "Workspace_Camera_mask_seat.mp4"):
                    with av.open(os.path.join(s["source"], m)) as c:
                        for k, f in enumerate(c.decode(video=0)):
                            if k == i0 + i + a.image_delay:
                                mk.append(f.to_ndarray(format="rgb24")[:, :, 0])
                                break
                mask = np.where(np.maximum(*mk) > 127, 255, 0).astype(np.uint8)
                ref = cv2.resize(mproj.dim(raw, mask), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
                psnrs.append(psnr(img, ref))
            # --all-cams (Nov 28, off by default): the same frame of both wrist cameras (the converter only
            # resizes them; no masks)
            for k, cam in (("wrist_left", "Wrist_Left_Camera"), ("wrist_right", "Wrist_Right_Camera")):
                if not a.all_cams or f"observation.images.{k}" not in feats:
                    continue
                fr = ds[x + i][f"observation.images.{k}"].numpy()
                img = (np.transpose(fr, (1, 2, 0)) * 255).round().astype(np.uint8)
                with av.open(os.path.join(s["source"], f"{cam}.mp4")) as c:
                    for kk, f in enumerate(c.decode(video=0)):
                        if kk == i0 + i + a.image_delay:
                            ref = cv2.resize(f.to_ndarray(format="rgb24"), (img.shape[1], img.shape[0]),
                                             interpolation=cv2.INTER_AREA)
                            psnr_cam.setdefault(k, []).append((psnr(img, ref), e))
                            break
        except Exception as ex:
            R.add("E", f"frame check episode {e}", WARN, f"{type(ex).__name__}: {str(ex)[:80]}")
    if wrong_len:
        R.add("D", f"rows = raw rows - {sh}", FAIL,
              f"{len(wrong_len)} episodes differ, e.g. episode {wrong_len[0][0]}: raw {wrong_len[0][1]}, dataset {wrong_len[0][2]} "
              "(converted with other --action-shift / --image-delay?)")
    if n_d:
        seg_ = f" ({n_seg} Segment B: from their seg_b_rows start)" if n_seg else ""
        R.add("D", "state = raw q", OK if worst_s < 1e-5 else FAIL, f"max error {worst_s:.2e} over {n_d} episodes{seg_}")
        R.add("D", f"action = raw q_cmd[t+{a.action_shift}]", OK if worst_a < 1e-5 else FAIL, f"max error {worst_a:.2e}")
    elif not wrong_len:
        R.add("D", "raw files", WARN, f"no raw episode found ({missing} missing): fidelity not measured")

    # ---- E video
    vkeys = [k for k, f in feats.items() if f["dtype"] == "video"]
    item = ds[0]
    shapes = {k: tuple(item[k].shape) for k in vkeys}
    want = {k: (3, feats[k]["shape"][0], feats[k]["shape"][1]) for k in vkeys}
    R.add("E", "decoded shape", OK if shapes == want else FAIL, ", ".join(f"{k.split('.')[-1]} {v}" for k, v in shapes.items()))
    last = ds[n_fr - 1]
    R.add("E", "last frame decodes", OK if all(last[k].shape == item[k].shape for k in vkeys) else FAIL, "ok")
    if psnrs:
        mn = min(psnrs)
        R.add("E", "workspace frame vs raw (PSNR)", OK if mn > 30 else (WARN if mn > 25 else FAIL),
              f"min {mn:.1f} dB, median {np.median(psnrs):.1f} dB over {len(psnrs)} frames")
    for k, v in sorted(psnr_cam.items()):
        mn, e_mn = min(v)
        R.add("E", f"{k} frame vs raw (PSNR)", OK if mn > 30 else (WARN if mn > 25 else FAIL),
              f"min {mn:.1f} dB (episode {e_mn}), median {np.median([p for p, _ in v]):.1f} dB over {len(v)} frames")

    # ---- F statistics
    st = json.load(open(os.path.join(meta_d, "stats.json")))
    bad = [k for k, v in st.items() for kk, vv in v.items()
           if not np.all(np.isfinite(np.asarray(vv, dtype=np.float64)))]
    R.add("F", "stats finite", OK if not bad else FAIL, f"non-finite: {bad or 'none'}")
    # a wrapped int32 count (LeRobot on Windows, numpy 1.x) gives a negative count and image
    # means outside [0, 1] that can still be finite; to_lerobot.py --fix-stats repairs it
    wrong = [k for k, v in st.items() if np.any(np.asarray(v.get("count", [1])) <= 0)
             or ("image" in k and any(np.any((np.asarray(v[q], float) < -1e-6) | (np.asarray(v[q], float) > 1 + 1e-6))
                                      for q in v if q != "count"))]
    R.add("F", "stats counts > 0, image stats in [0, 1]", OK if not wrong else FAIL,
          f"wrong: {wrong or 'none'}; image count {st.get(next((k for k in st if 'image' in k), ''), {}).get('count')}")
    names = feats["observation.state"]["names"] or [str(i) for i in range(feats["observation.state"]["shape"][0])]
    std = np.asarray(st["observation.state"]["std"]).reshape(-1)
    still = [names[i] for i in range(len(std)) if std[i] < 1e-6]
    R.add("F", "state dims that never change", OK if len(still) <= 5 else WARN,
          f"{len(still)}: {still} (normalisation must not divide by 0)")

    # ---- G labels
    succ = cols["success"].reshape(-1)
    R.add("G", "episode success", OK if succ.min() == 1 else WARN, f"{int((succ == 1).sum())} of {n_fr} frames success = 1")
    chains_p = os.path.join(meta_d, "roco_chains.json")
    if "chain_index" in cols and os.path.exists(chains_p):
        chains = json.load(open(chains_p))
        methods = json.load(open(os.path.join(meta_d, "roco_methods.json")))
        ci = cols["chain_index"].reshape(-1)
        cs = cols["chain_step"].reshape(-1)
        tsx = cols["task_success"].reshape(-1)
        mi = cols["method_index"].reshape(-1)
        wrong_ts = sum(1 for e, (x, y) in bounds.items()
                       if int(tsx[x]) != int(bool(chains[int(ci[x])]["complete"])))
        R.add("G", "task_success = chain complete", OK if not wrong_ts else FAIL, f"{wrong_ts} episodes disagree")
        const = sum(1 for e, (x, y) in bounds.items()
                    if any(len(np.unique(c[x:y])) != 1 for c in (ci, cs, tsx, mi, succ)))
        R.add("G", "labels constant within an episode", OK if not const else FAIL, f"{const} episodes vary")
        R.add("G", "method_index valid", OK if mi.max() < len(methods) and mi.min() >= 0 else FAIL,
              ", ".join(f"{methods[m]}: {len({int(epi[i]) for i in np.nonzero(mi == m)[0]})} ep" for m in np.unique(mi)))
        order_bad, twice = 0, 0
        for c in range(len(chains)):
            eps = sorted({int(e) for e in epi[ci == c]})
            steps = [int(cs[bounds[e][0]]) for e in eps]
            order_bad += steps != sorted(steps)
            parts = [sources[e]["part"] for e in eps]
            twice += len(parts) != len(set(parts))
        R.add("G", "chain order and each brick once", OK if not (order_bad or twice) else FAIL,
              f"{order_bad} chains out of order, {twice} chains with a brick twice")
        probs = sum(len(c["problems"]) for c in chains)
        cuts = sum(c["checked_cuts"] for c in chains)
        R.add("G", "chains match the saved scenes", OK if not probs else FAIL, f"{cuts} restore points checked, {probs} problems")
        comp = [c for c in chains if c["complete"]]
        n_comp = sum(1 for s in sources if s.get("task_success"))
        R.add("G", "complete chains", OK, f"{len(comp)} of {len(chains)} tasks; {n_comp} of {n_ep} episodes")
        if len(sp) > 1:
            task_of = {}
            for k, x, y in sp:
                for e in range(x, y):
                    task_of.setdefault(sources[e]["task_dir"], set()).add(k)
            leak = [t for t, v in task_of.items() if len(v) > 1]
            R.add("G", "val tasks not in train", OK if not leak else FAIL, f"leaking tasks: {leak or 'none'}")

        # ---- H continuity along each chain
        st_ = cols["observation.state"][:, :23]
        jumps_run, jumps_restore = [], []
        for c in range(len(chains)):
            eps = sorted({int(e) for e in epi[ci == c]}, key=lambda e: int(cs[bounds[e][0]]))
            for e0, e1 in zip(eps, eps[1:]):
                if int(cs[bounds[e1][0]]) != int(cs[bounds[e0][0]]) + 1:
                    continue                                   # a failed episode left out between them
                gap = float(np.abs(st_[bounds[e1][0]] - st_[bounds[e0][1] - 1]).max())
                (jumps_run if sources[e0]["run"] == sources[e1]["run"] else jumps_restore).append(gap)
        for nm, j in (("within a run", jumps_run), ("across a restore", jumps_restore)):
            if j:
                R.add("H", f"state gap between steps, {nm}", OK,
                      f"median {np.median(j):.4f}, max {max(j):.4f} rad/m over {len(j)} joins")
    else:
        R.add("G", "chain labels", WARN, "not a chain-mode dataset")

    # ---- I actions
    act = cols["action"]
    da, gap = [], []
    for e, (x, y) in bounds.items():
        if y - x > 1:
            da.append(np.abs(np.diff(act[x:y], axis=0)).max(axis=0))
        gap.append(np.abs(act[x:y] - cols["observation.state"][x:y, :23]).max(axis=0))
    da, gap = np.max(da, axis=0), np.max(gap, axis=0)
    an = feats["action"]["names"] or [str(i) for i in range(23)]
    k1, k2 = int(np.argmax(da)), int(np.argmax(gap))
    R.add("I", "largest action change per frame", OK if da.max() < 0.5 else WARN, f"{da.max():.3f} ({an[k1]})")
    R.add("I", "largest action - state gap", OK if gap.max() < 0.5 else WARN, f"{gap.max():.3f} ({an[k2]})")
    still = 0
    for e, (x, y) in bounds.items():
        still += int((np.abs(np.diff(act[x:y], axis=0)).max(axis=1) < 1e-7).sum())
    R.add("I", "frames with an unchanged action", OK, f"{still} of {n_fr} ({100 * still / n_fr:.1f} %)")

    # ---- J training batch
    import torch
    dts = {"action": [i / fps for i in range(a.chunk)]}
    dsj = LeRobotDataset(a.repo_id, root=a.root, delta_timestamps=dts, video_backend="pyav")
    dl = torch.utils.data.DataLoader(dsj, batch_size=8, shuffle=True, num_workers=0,
                                     generator=torch.Generator().manual_seed(0))
    b = next(iter(dl))
    ok_shape = tuple(b["action"].shape) == (8, a.chunk, 23)
    R.add("J", "action chunk batch", OK if ok_shape else FAIL, f"action {tuple(b['action'].shape)}")
    e0 = 0
    x, y = bounds[e0]
    it = dsj[y - 1]
    pad = it.get("action_is_pad")
    good_pad = pad is not None and bool(pad[1:].all()) and not bool(pad[0])
    R.add("J", "padding at the episode end", OK if good_pad else FAIL,
          f"last frame: {int(pad.sum()) if pad is not None else 'no mask'} of {a.chunk} padded")
    it = dsj[x]
    no_cross = int(it["episode_index"]) == e0
    R.add("J", "chunk stays in its episode", OK if no_cross else FAIL, "first frame of episode 0")

    print()
    md = R.markdown()
    print(md)
    if a.out:
        open(a.out, "w").write(md + "\n")
    f = R.failed()
    print(f"\n{len(R.rows)} checks, {len(f)} failed")
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
