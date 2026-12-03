#!/usr/bin/env python3
"""Train ACT or Diffusion Policy on the RoCo brick-placing dataset, images from the decoded frames.

    python run/hpc/train_policy.py --policy act|diffusion --out <run dir> [--steps 200000] [--batch 32]
        [--data $LEGO/data/lerobot] [--frames $LEGO/data/frames] [--parts c1s2_cmd_b,c1s3_cmd_b,g1s2_cmd_b,hand2_cmd_b]
        [--workers 3] [--save-every 10000] [--val-every 2000] [--stop-at <epoch s>] [--resume]

Data (docs/dataset.md): the 4 LeRobot parts; the camera images come from <frames>/<part>/<cam>.npy
(run/hpc/decode_frames.py: row i = dataset index i, the exact frames LeRobotDataset would decode), so training
does no video decoding (the GPU jobs have 4 CPUs). Everything else is LeRobot 0.4.4's own code: the dataset
(action chunks, padding: `FrameDataset` only replaces the video query), the policy classes, the pre/post
processors (normalisation with the stats of the 4 parts, aggregated), the optimizer and scheduler presets.

Validation (about 5 % held out): whole structures, never episodes - 5 of the 100 structures (one
starter task with both its recordings, one procedural corner, pyramid and wall, one hand design), picked with a
fixed seed and written to <out>/split.json. The validation loss is for catching overfitting and comparing the
two policies on unseen structures; it does not pick the checkpoint (robomimic: the lowest-validation-loss
checkpoint can be far worse than the best by rollout). Checkpoints are kept every --save-every steps for
rollouts in the simulator.

Inputs: 3 cameras, observation.state (24), observation.environment_state (11); output: action (23).
ACT: chunk 50 (our episodes are ~80 frames; the default 100 would be mostly padding). Diffusion: defaults
(2 observations, horizon 16, 8 actions), random crop 216x288 (90 %) as the Diffusion Policy paper's augmentation.
Logs: <out>/metrics.jsonl (one row per log step), <out>/train.log.

The final model (ACT, relative arm-joint actions, 8 px random shift, fp32, batch 32):
    train_policy.py --policy act --loader fast --rel-actions --aug-shift 8 --lr 4e-5 --steps 975000 --out R
    train_policy.py --policy act --loader fast --rel-actions --aug-shift 8 --lr 2e-5 --steps 1050000 --out R2 \n        --init-from R/checkpoints/0975000          (a learning-rate cool-down; ACT at 4e-5 diverged near 1M)
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Sampler

from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors

PARTS = "c1s2_cmd_b,c1s3_cmd_b,g1s2_cmd_b,hand2_cmd_b"
HOLDOUT_GROUPS = ["starter", "corner", "pyramid", "wall", "hand"]   # one structure each (5 of 100)


class FrameDataset(LeRobotDataset):
    """LeRobotDataset whose video frames come from the decoded uint8 arrays (row = absolute dataset index)."""

    def __init__(self, repo_id, root, frames_dir, **kw):
        super().__init__(repo_id, root=root, **kw)
        self.frames_dir = frames_dir
        self._mm = None

    def _arrays(self):
        if self._mm is None:   # opened lazily, once per worker
            meta = json.load(open(os.path.join(self.frames_dir, "frames.json")))
            if meta["total_frames"] != self.meta.total_frames:
                raise RuntimeError(f"{self.frames_dir}: {meta['total_frames']} frames, dataset {self.meta.total_frames}")
            self._mm = {k: np.load(os.path.join(self.frames_dir, v["file"]), mmap_mode="r")
                        for k, v in meta["cameras"].items()}
        return self._mm

    def __getitem__(self, idx):
        # LeRobotDataset.__getitem__ (0.4.4) with _query_videos replaced by array rows
        self._ensure_hf_dataset_loaded()
        item = self.hf_dataset[idx]
        ep_idx = item["episode_index"].item()
        abs_idx = item["index"].item()
        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(abs_idx, ep_idx)
            item = {**item, **padding, **self._query_hf_dataset(query_indices)}
        mm = self._arrays()
        for key in self.meta.video_keys:
            rows = query_indices[key] if query_indices is not None and key in query_indices else [abs_idx]
            x = torch.from_numpy(np.ascontiguousarray(mm[key][rows])).permute(0, 3, 1, 2).float().div_(255.0)
            item[key] = x.squeeze(0)   # as decode_video_frames(...).squeeze(0)
        if self.image_transforms is not None:
            for cam in self.meta.camera_keys:
                item[cam] = self.image_transforms(item[cam])
        item["task"] = self.meta.tasks.iloc[item["task_index"].item()].name
        return item


def group_of(task_dir):
    if task_dir.startswith("type2_gen_proc_"):
        return task_dir.split("_")[3]
    if task_dir.startswith("type2_gen_hand_"):
        return "hand"
    return "starter"


def episode_tasks(root):
    return {r["episode_index"]: r["task_dir"] for r in map(json.loads, open(os.path.join(root, "meta", "roco_sources.jsonl")))}


def pick_holdout(task_sets, seed):
    """One structure per group, fixed seed; a starter task is held out from every part that has it."""
    allt = sorted(set().union(*task_sets))
    rng = random.Random(seed)
    out = []
    for g in HOLDOUT_GROUPS:
        c = [t for t in allt if group_of(t) == g]
        if not c:
            sys.exit(f"no structure of group {g}: stop")
        out.append(rng.choice(c))
    return out, len(allt)


class InfiniteRandom(Sampler):
    """Uniform random draws (with replacement) over the allowed indices of the concatenated dataset."""

    def __init__(self, allowed, seed):
        self.allowed, self.g = np.asarray(allowed), np.random.default_rng(seed)

    def __iter__(self):
        while True:
            yield from self.g.choice(self.allowed, size=100000).tolist()


def allowed_rows(ds, drop_last):
    """Rows of a (filtered) dataset whose frame is not among the last drop_last of its episode."""
    h = ds.hf_dataset.with_format("numpy")
    ep = np.asarray(h["episode_index"]).reshape(-1)
    fr = np.asarray(h["frame_index"]).reshape(-1)
    length = {int(e["episode_index"]): int(e["length"]) for e in ds.meta.episodes}
    lim = np.array([length[int(e)] for e in ep])
    return np.nonzero(fr < lim - drop_last)[0]


def build(args, cfg, part_eps, val):
    sets, metas = [], []
    for p in args.parts:
        meta = LeRobotDatasetMetadata("roco/" + p, root=os.path.join(args.data, p))
        metas.append(meta)
        eps = [e for e, t in part_eps[p].items() if (t in val) == bool(args._val_pass)]
        if not eps:
            continue
        dt = resolve_delta_timestamps(cfg, meta)
        sets.append(FrameDataset("roco/" + p, os.path.join(args.data, p), os.path.join(args.frames, p),
                                 episodes=sorted(eps), delta_timestamps=dt, video_backend="pyav"))
    return sets, metas


def make_cfg(args):
    if args.policy == "act":
        from lerobot.policies.act.configuration_act import ACTConfig
        kw = {} if args.lr is None else {"optimizer_lr": args.lr, "optimizer_lr_backbone": args.lr}
        return ACTConfig(chunk_size=args.chunk, n_action_steps=args.chunk, device=args.device, **kw)
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    kw = {} if args.lr is None else {"optimizer_lr": args.lr}
    h, a = args.horizon, args.n_action_steps
    return DiffusionConfig(crop_shape=(216, 288), crop_is_random=True, device=args.device, horizon=h, n_action_steps=a,
                           drop_n_last_frames=h - a - 2 + 1, **kw)


class EMA:
    """EMA of the weights as in the Diffusion Policy code (diffusers EMAModel: decay = 1 - (1 + step) ** -power,
    capped at max_value; power 0.75, max 0.9999). LeRobot 0.4.4 trains Diffusion without it."""

    def __init__(self, model, power=0.75, max_value=0.9999):
        import copy
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.power, self.max_value, self.n = power, max_value, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.max_value, max(0.0, 1 - (1 + self.n) ** -self.power))
        ep, mp = list(self.model.parameters()), [p.detach() for p in model.parameters()]
        torch._foreach_mul_(ep, d)                      # fused multi-tensor ops (one launch per group, not per tensor)
        torch._foreach_add_(ep, mp, alpha=1 - d)
        eb, mb = list(self.model.buffers()), list(model.buffers())
        if eb:
            torch._foreach_copy_(eb, mb)


def act_loss(policy, batch):
    """ACTPolicy.forward (LeRobot 0.4.4) without its .item() calls: same L1 (padding masked) + KL * kl_weight."""
    import torch.nn.functional as F
    if policy.config.image_features:
        batch = dict(batch)
        batch["observation.images"] = [batch[k] for k in policy.config.image_features]
    a_hat, (mu, logs2) = policy.model(batch)
    l1 = (F.l1_loss(batch["action"], a_hat, reduction="none") * ~batch["action_is_pad"].unsqueeze(-1)).mean()
    out = {"l1_loss": l1.detach()}
    if policy.config.use_vae:
        kld = (-0.5 * (1 + logs2 - mu.pow(2) - logs2.exp())).sum(-1).mean()
        out["kld_loss"] = kld.detach()
        return l1 + kld * policy.config.kl_weight, out
    return l1, out


def to_device(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


@torch.no_grad()
def val_loss(policy, pre, val_dl, n_batches, tf=None):
    was_training = policy.training
    policy.eval()
    tot, n = {}, 0
    for k, b in enumerate(val_dl):
        if k >= n_batches:
            break
        b = pre(tf(b) if tf is not None else b)
        if getattr(policy, "name", "") == "act":
            # ACT in eval mode: the chunk inference predicts (latent 0, no VAE encoder), L1 on the real steps in
            # normalised units (= the training l1_loss); ACT's own forward needs the encoder for its KL term.
            a_hat = policy.predict_action_chunk(b)
            mask = ~b["action_is_pad"].unsqueeze(-1)
            loss, out = (torch.abs(b["action"] - a_hat) * mask).mean(), {}
        else:
            loss, out = policy.forward(b)   # Diffusion: noise-prediction loss, centre crop in eval
        for key, v in {"loss": loss.item(), **{kk: vv for kk, vv in (out or {}).items() if isinstance(vv, float)}}.items():
            tot[key] = tot.get(key, 0.0) + v
        n += 1
    policy.train(was_training)
    return {f"val_{k}": v / max(n, 1) for k, v in tot.items()}, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["act", "diffusion"], required=True)
    ap.add_argument("--out", required=True)
    lego = os.environ.get("LEGO", ".")
    ap.add_argument("--data", default=os.path.join(lego, "data", "lerobot"))
    ap.add_argument("--frames", default=os.path.join(lego, "data", "frames"))
    ap.add_argument("--parts", default=PARTS)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=50, help="ACT chunk size")
    ap.add_argument("--lr", type=float, default=None, help="learning rate (default: the policy preset)")
    ap.add_argument("--horizon", type=int, default=16, help="Diffusion prediction horizon")
    ap.add_argument("--n-action-steps", type=int, default=8, help="Diffusion executed steps")
    ap.add_argument("--ema", action="store_true", help="keep an EMA of the weights (Diffusion Policy code); "
                    "checkpoints and validation use it")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for the forward pass")
    ap.add_argument("--rel-actions", action="store_true", help="ACT predicts the chunk relative to the joints of "
                    "its observation (action[t+k] - state[t]); normaliser stats of the relative chunks; checkpoints "
                    "carry rel_actions.json and policy_runner.py adds the joints back")
    ap.add_argument("--wrist-scale", type=int, default=1, help="ACT, fast loader: upsample the wrist images by this "
                    "factor (bilinear) before the backbone; checkpoints carry image_scale.json for policy_runner.py")
    ap.add_argument("--init-from", default="", help="checkpoint dir (<run>/checkpoints/<step>): start from its weights "
                    "with a fresh optimizer and continue its step count (e.g. after a divergence, at a lower --lr)")
    ap.add_argument("--aug-shift", type=int, default=0, help="ACT, fast loader: random shift augmentation of every "
                    "camera image by up to this many pixels (pad + random crop), training batches only")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--loader", choices=["lerobot", "fast"], default="lerobot",
                    help="fast: whole-batch workers, uint8 images to the GPU, device prefetch (fast_loader.py)")
    ap.add_argument("--peak-tflops", type=float, default=0,
                    help="GPU dense peak for MFU (default: H100 SXM, 989 with --amp bf16, 495 TF32 otherwise)")
    ap.add_argument("--nosync", action="store_true", help="no CPU-GPU sync per step: metrics stay on the GPU "
                    "until the log step; ACT loss computed here without LeRobot's .item() calls (same formula)")
    ap.add_argument("--compile", action="store_true", help="torch.compile in place (module.compile(), state_dict "
                    "keys unchanged): ACT's model; Diffusion's UNet and image encoder")
    ap.add_argument("--channels-last", action="store_true", help="NHWC conv weights (cuDNN tensor-core kernels)")
    ap.add_argument("--cudnn-bench", action="store_true", help="cuDNN autotuner (fixed input shapes)")
    ap.add_argument("--fused-adam", action="store_true", help="AdamW(fused=True), same lr/betas/eps/wd as the preset")
    ap.add_argument("--profile", type=int, default=0, help="profile this many steps (after 30 warm-up) and stop")
    ap.add_argument("--prefetch", type=int, default=8, help="batches queued per worker (--loader fast)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=2000, help="a multiple of --log-every")
    ap.add_argument("--val-batches", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--stop-at", type=float, default=0, help="epoch seconds: save and stop before this time")
    ap.add_argument("--holdout-seed", type=int, default=0)
    ap.add_argument("--holdout", default="", help="comma list of task dirs instead of the seeded pick (tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--wandb", action="store_true", help="log config, metrics and checkpoints to Weights & Biases "
                    "(mode from WANDB_MODE: offline in env.sh, `wandb sync` later; online with a key)")
    ap.add_argument("--wandb-project", default="roco-lego")
    ap.add_argument("--run-name", default=None, help="W&B run name (default: the --out folder name)")
    args = ap.parse_args()
    args.parts = args.parts.split(",")
    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train.log"), "a")

    def log(msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # split: whole structures
    part_eps = {p: episode_tasks(os.path.join(args.data, p)) for p in args.parts}
    if args.holdout:
        val, n_struct = args.holdout.split(","), len(set().union(*[set(v.values()) for v in part_eps.values()]))
    else:
        val, n_struct = pick_holdout([set(v.values()) for v in part_eps.values()], args.holdout_seed)
    split = {"val_structures": val, "structures": n_struct,
             "val_episodes": {p: sorted(e for e, t in m.items() if t in val) for p, m in part_eps.items()}}
    n_val_eps = sum(len(v) for v in split["val_episodes"].values())
    n_eps = sum(len(m) for m in part_eps.values())
    split["val_fraction_episodes"] = round(n_val_eps / n_eps, 4)
    sp = os.path.join(args.out, "split.json")
    if os.path.exists(sp) and json.load(open(sp))["val_structures"] != val:
        sys.exit(f"{sp} holds another split: stop")
    json.dump(split, open(sp, "w"), indent=1)
    log(f"holdout {val}: {n_val_eps} of {n_eps} episodes ({100 * n_val_eps / n_eps:.1f} %), "
        f"{len(val)} of {n_struct} structures")

    cfg = make_cfg(args)
    args._val_pass = False
    train_sets, metas = build(args, cfg, part_eps, set(val))
    args._val_pass = True
    val_sets, _ = build(args, cfg, part_eps, set(val))
    feats = metas[0].features
    for m, p in zip(metas, args.parts):
        if {k: v["shape"] for k, v in m.features.items()} != {k: v["shape"] for k, v in feats.items()}:
            sys.exit(f"{p}: features differ from {args.parts[0]}: stop")
    stats = aggregate_stats([m.stats for m in metas])
    policy = make_policy(cfg, ds_meta=metas[0])
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    n_par = sum(p.numel() for p in policy.parameters())
    wb = None
    if args.wandb:
        import dataclasses
        import wandb
        key_file = os.path.join(lego, ".wandb_key")   # the W&B key, outside the repo (chmod 600)
        if not os.environ.get("WANDB_API_KEY") and os.path.exists(key_file):
            os.environ["WANDB_API_KEY"] = open(key_file).read().strip()
        def plain(x):
            try:
                json.dumps(x)
                return x
            except TypeError:
                return str(x)
        pol = {k: plain(v) for k, v in dataclasses.asdict(cfg).items()} if dataclasses.is_dataclass(cfg) else {}
        name = args.run_name or os.path.basename(os.path.normpath(args.out))
        idf = os.path.join(args.out, "wandb_id.txt")
        rid = open(idf).read().strip() if os.path.exists(idf) else wandb.util.generate_id()
        open(idf, "w").write(rid)
        wb = wandb.init(project=args.wandb_project, name=name, id=rid, resume="allow", dir=args.out,
                        config={"args": {k: plain(v) for k, v in vars(args).items() if not k.startswith("_")},
                                "policy": pol, "split": split,
                                "data": {p: {"episodes": m.total_episodes, "frames": m.total_frames}
                                         for p, m in zip(args.parts, metas)},
                                "parameters_M": round(sum(x.numel() for x in policy.parameters()) / 1e6, 2),
                                "host": os.uname().nodename if hasattr(os, "uname") else "",
                                "slurm_job": os.environ.get("SLURM_JOB_ID", "")},
                        tags=[args.policy])
        log(f"wandb run {name} id {rid} mode {wb.settings.mode}")
    log(f"{args.policy}: {n_par / 1e6:.1f} M parameters; inputs {sorted(cfg.input_features)}; "
        f"train rows {sum(len(s) for s in train_sets)}, val rows {sum(len(s) for s in val_sets)}")

    drop = getattr(cfg, "drop_n_last_frames", 0) or 0
    rel_tf = None     # every batch (training and validation): relative actions, wrist upscale
    train_tf = None   # training batches: augmentation, then rel_tf
    if args.rel_actions and (args.policy != "act" or args.loader != "fast"):
        sys.exit("--rel-actions needs --policy act --loader fast: stop")
    if args.loader == "fast":
        import fast_loader as fl
        torch.set_num_threads(1)   # 4 cores: main + 3 workers, 1 thread each (workers x threads <= cores)
        parts = [fl.Part(os.path.join(args.data, p), os.path.join(args.frames, p)) for p in args.parts]
        fdata = fl.BatchData(parts, cfg.observation_delta_indices, cfg.action_delta_indices)
        train_eps = {p: {e for e, t in part_eps[p].items() if t not in set(val)} for p in args.parts}
        val_eps = {p: {e for e, t in part_eps[p].items() if t in set(val)} for p in args.parts}
        allowed = fl.allowed_ids(fdata, args.parts, train_eps, drop)
        val_ids = fl.allowed_ids(fdata, args.parts, val_eps, 0)
        log(f"fast loader: sampling {len(allowed)} train rows (drop the last {drop} frames per episode), "
            f"{len(val_ids)} val rows; {args.workers} workers x 1 thread, prefetch {args.prefetch}")
        dl = DataLoader(fdata, batch_size=None, sampler=fl.InfiniteBatches(allowed, args.batch, args.seed),
                        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
                        prefetch_factor=args.prefetch if args.workers else None, in_order=False,
                        worker_init_fn=fl.worker_init)
        vsel = np.sort(np.random.default_rng(1).choice(val_ids, size=min(len(val_ids), args.val_batches * args.batch),
                                                       replace=False))
        val_batches = [vsel[i:i + args.batch] for i in range(0, len(vsel), args.batch)]

        class _Val:
            def __iter__(self):
                for b in val_batches:
                    yield fl.to_device(fdata[b], args.device, fdata.cams)
        val_dl = _Val()
        it = fl.DevicePrefetcher(dl, args.device, fdata.cams)
        if args.rel_actions:
            # the action normaliser (and the saved unnormaliser) gets the stats of the relative chunks
            names = list(feats["action"]["names"])
            rmask = fl.rel_mask(names)
            rel_dims = [n for n, m in zip(names, rmask) if m]
            rs = fl.rel_action_stats(fdata, allowed, rmask)
            abs_std = np.asarray(stats["action"]["std"])
            stats["action"] = {**stats["action"], **rs}
            pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
            rmask_t = torch.tensor(rmask, device=args.device)
            rel_tf = lambda b: fl.to_rel(b, rmask_t)   # noqa: E731
            args._rel_dims, args._rel_mask = rel_dims, rmask.tolist()
            log(f"rel actions on {len(rel_dims)} joints {rel_dims}: action[t+k] - state[t] over "
                f"{int(rs['count'][0])} steps; std {np.round(rs['std'], 4).tolist()} "
                f"(absolute std {np.round(abs_std, 4).tolist()})")
        if args.wrist_scale > 1:
            wkeys = [k for k in cfg.image_features if "wrist" in k]
            rt = rel_tf
            rel_tf = lambda b: fl.upscale(rt(b) if rt is not None else b, wkeys, args.wrist_scale)   # noqa: E731
            args._wrist_keys = wkeys
            log(f"wrist scale {args.wrist_scale} (bilinear) on {wkeys}")
        if args.aug_shift > 0:   # training batches only (validation and inference see the plain images)
            akeys = list(cfg.image_features)
            vt = rel_tf
            train_tf = lambda b: (vt(fl.random_shift(b, akeys, args.aug_shift)) if vt is not None   # noqa: E731
                                  else fl.random_shift(b, akeys, args.aug_shift))
            log(f"aug: random shift up to {args.aug_shift} px on {akeys} (training batches only)")
    else:
        it = None
    if (args.wrist_scale > 1 or args.aug_shift > 0) and (args.policy != "act" or args.loader != "fast"):
        sys.exit("--wrist-scale / --aug-shift need --policy act --loader fast: stop")
    if train_tf is None:
        train_tf = rel_tf
    train = ConcatDataset(train_sets)
    allowed_lr, off = [], 0
    for s in (train_sets if it is None else []):
        allowed_lr.append(allowed_rows(s, drop) + off)
        off += len(s)
    if it is None:
        allowed = np.concatenate(allowed_lr)
        log(f"sampling {len(allowed)} of {len(train)} train rows (drop the last {drop} frames per episode)")
        dl = DataLoader(train, batch_size=args.batch, sampler=InfiniteRandom(allowed, args.seed), num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers else None, drop_last=True)
        val_all = ConcatDataset(val_sets)
        vidx = np.random.default_rng(1).choice(len(val_all), size=min(len(val_all), args.val_batches * args.batch),
                                               replace=False)
        val_dl = DataLoader(torch.utils.data.Subset(val_all, sorted(vidx.tolist())), batch_size=args.batch,
                            shuffle=False, num_workers=args.workers, drop_last=False)
        it = iter(dl)

    if args.cudnn_bench:
        torch.backends.cudnn.benchmark = True
    if args.channels_last:
        policy.to(memory_format=torch.channels_last)
    ema = EMA(policy) if args.ema else None   # before compile: the EMA copy stays a plain module
    if args.compile:
        mods = [policy.model] if args.policy == "act" else [policy.diffusion.unet, policy.diffusion.rgb_encoder]
        for m in mods:
            m.compile()
        log(f"torch.compile on {[type(m).__name__ for m in mods]}")
    params = policy.get_optim_params()
    opt_cfg = cfg.get_optimizer_preset()
    if args.fused_adam:
        optimizer = torch.optim.AdamW(params, lr=opt_cfg.lr, betas=opt_cfg.betas, eps=opt_cfg.eps,
                                      weight_decay=opt_cfg.weight_decay, fused=True)
    else:
        optimizer = opt_cfg.build(params)
    sch = cfg.get_scheduler_preset()
    scheduler = sch.build(optimizer, args.steps) if sch is not None else None
    grad_clip = cfg.get_optimizer_preset().grad_clip_norm

    step = 0
    ck_root = os.path.join(args.out, "checkpoints")
    if args.resume and os.path.isdir(ck_root) and os.listdir(ck_root):
        last = os.path.join(ck_root, sorted(os.listdir(ck_root))[-1])
        st = torch.load(os.path.join(last, "train_state.pt"), map_location="cpu", weights_only=False)
        policy.load_state_dict(st["policy"])
        optimizer.load_state_dict(st["optimizer"])
        if scheduler is not None and st.get("scheduler"):
            scheduler.load_state_dict(st["scheduler"])
        step = st["step"]
        if ema is not None and st.get("ema") is not None:
            ema.model.load_state_dict(st["ema"])
            ema.n = step
        log(f"resumed from {last} at step {step}")
    elif args.init_from:   # weights of another run's checkpoint, fresh optimizer, its step count continued
        from safetensors.torch import load_model
        load_model(policy, os.path.join(args.init_from, "model.safetensors"))
        step = int(os.path.basename(os.path.normpath(args.init_from)))
        log(f"weights from {args.init_from}; fresh optimizer (lr {opt_cfg.lr}); "
            f"step count continues at {step}")

    def save(tag):
        d = os.path.join(ck_root, f"{step:07d}")
        os.makedirs(d, exist_ok=True)
        (ema.model if ema is not None else policy).save_pretrained(d)
        pre.save_pretrained(d)
        post.save_pretrained(d)
        if args.rel_actions:   # read by policy_runner.py: the action is relative to the observed joints
            json.dump({"rel_actions": True, "base": "observation.state[:action_dim] of the chunk's observation",
                       "dims": args._rel_dims, "mask": args._rel_mask}, open(os.path.join(d, "rel_actions.json"), "w"))
        if args.wrist_scale > 1:   # read by policy_runner.py: upsample these images the same way before pre()
            json.dump({"keys": args._wrist_keys, "scale": args.wrist_scale, "mode": "bilinear",
                       "align_corners": False}, open(os.path.join(d, "image_scale.json"), "w"))
        torch.save({"policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None, "step": step,
                    "ema": ema.model.state_dict() if ema is not None else None},
                   os.path.join(d, "train_state.pt"))
        for old in sorted(os.listdir(ck_root)):   # optimizer state only in the newest checkpoint (disk)
            f = os.path.join(ck_root, old, "train_state.pt")
            if old != os.path.basename(d) and os.path.exists(f):
                os.remove(f)
        log(f"checkpoint {d} ({tag})")
        if wb is not None:
            wb.log({"checkpoint_step": step}, step=step)

    policy.train()
    met = open(os.path.join(args.out, "metrics.jsonl"), "a")
    t0, t_data, t_gpu, acc = time.time(), 0.0, 0.0, {}
    peak = (args.peak_tflops or (989.0 if args.amp else 494.7)) * 1e12
    prof = None
    flops_step = None   # model FLOPs of one training step (forward + backward), counted once on the first step
    while step < args.steps:
        ta = time.time()
        batch = next(it)
        tb = time.time()
        batch = pre(train_tf(batch) if train_tf is not None else batch)
        count = flops_step is None
        if count:
            from torch.utils.flop_counter import FlopCounterMode
            fc = FlopCounterMode(display=False)
            fc.__enter__()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
            if args.nosync and args.policy == "act":
                loss, out = act_loss(policy, batch)
            else:
                loss, out = policy.forward(batch)
        if not args.nosync and not math.isfinite(loss.item()):
            save("non-finite loss")
            sys.exit(f"step {step}: loss {loss.item()}: stop")
        loss.backward()
        if count:
            fc.__exit__(None, None, None)
            flops_step = fc.get_total_flops()
            log(f"model FLOPs per training step (forward + backward, batch {args.batch}): {flops_step / 1e12:.3f} T; "
                f"MFU peak {peak / 1e12:.0f} TFLOPS ({'bf16' if args.amp else 'tf32'} dense)")
        gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()
        if hasattr(policy, "update"):
            policy.update()
        if ema is not None:
            ema.update(policy)
        step += 1
        tc = time.time()
        t_data += tb - ta
        t_gpu += tc - tb
        vals = {"loss": loss.detach(), "grad_norm": gn.detach(),
                **{kk: vv for kk, vv in (out or {}).items() if isinstance(vv, (float, torch.Tensor))}}
        if not args.nosync:
            vals = {k: (v.item() if isinstance(v, torch.Tensor) else v) for k, v in vals.items()}
        for k, v in vals.items():
            acc[k] = acc.get(k, 0.0) + v
        if prof is not None:
            prof.step()
            if step >= 30 + args.profile:
                prof.stop()
                ka = prof.key_averages()
                log("profile, by GPU time:" + chr(10) + ka.table(sort_by="cuda_time_total", row_limit=15))
                log("profile, by CPU time:" + chr(10) + ka.table(sort_by="self_cpu_time_total", row_limit=15))
                for ev in prof.key_averages(group_by_stack_n=12):
                    if "Synchronize" in ev.key:
                        log(f"{ev.key} x{ev.count} cpu {ev.cpu_time_total / 1e3:.1f} ms, stack:" + chr(10) +
                            chr(10).join("    " + f for f in ev.stack))
                prof.export_chrome_trace(os.path.join(args.out, "profile_trace.json"))
                return
        if step == 30 and args.profile:
            from torch.profiler import ProfilerActivity, profile
            prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True)
            prof.start()
        if step % args.log_every == 0:
            acc = {k: (float(v) if isinstance(v, torch.Tensor) else v) for k, v in acc.items()}   # one sync here
            if not math.isfinite(acc["loss"]):
                save("non-finite loss")
                sys.exit(f"steps up to {step}: mean loss {acc['loss']}: stop")
            row = {"step": step, **{k: v / args.log_every for k, v in acc.items()},
                   "lr": optimizer.param_groups[0]["lr"], "s_per_step": (time.time() - t0) / args.log_every,
                   "data_wait_frac": t_data / max(t_data + t_gpu, 1e-9),
                   "mfu": flops_step / ((time.time() - t0) / args.log_every) / peak if flops_step else 0.0,
                   "tflops_per_s": flops_step / ((time.time() - t0) / args.log_every) / 1e12 if flops_step else 0.0,
                   "gpu_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0}
            if step % args.val_every == 0:
                v, nb = val_loss(ema.model if ema is not None else policy, pre, val_dl, args.val_batches, rel_tf)
                row.update(v)
                row["val_batches"] = nb
            met.write(json.dumps(row) + "\n")
            met.flush()
            log(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
            t0, t_data, t_gpu, acc = time.time(), 0.0, 0.0, {}
        if step % args.save_every == 0:
            save("periodic")
        if args.stop_at and time.time() > args.stop_at:
            save("time limit")
            log(f"stopped at step {step}: --stop-at reached")
            if wb is not None:
                wb.finish()
            return
    save("final")
    log(f"done: {step} steps")
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
