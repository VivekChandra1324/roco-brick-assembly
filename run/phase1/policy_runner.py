"""Policy runner: a trained ACT / Diffusion policy drives Segment B in the simulator.

Used by sim_place_gate.py when POLICY_CKPT=<checkpoint dir> is set (a folder from run/hpc/train_policy.py:
config.json, model.safetensors, policy_preprocessor*.json/.safetensors, policy_postprocessor*). The controller
still does the pick, the carry and the hand-over pose; the policy moves the brick from the hand-over pose to first
contact (Segment B, the part it was trained on); the controller then presses (a replay test showed that the
press does not work open loop).

The observation is built exactly as run/phase1/to_lerobot.py builds the training frames (--target cmd
--segment b, LeRobot 0.4.4 dataset):
  observation.state              measured 23 joints (JOINT_NAMES order) + press force (0 before contact)
  observation.environment_state  target_vector(T_tip, tip_seat_T_cmd) + target_vector(T_tip, T_pick) + [arm]
                                 T_tip from camera_views FK (as to_lerobot.Kinematics), T_pick = brick start
                                 pose @ inv(grasp_off_cmd), arm +1 tip_r / -1 tip_l
  observation.images.workspace   Workspace_Camera, dimmed outside the target + seat masks (mask_projection.dim)
  observation.images.wrist_*     raw wrist cameras
  all images resized to 320x240 (cv2.INTER_AREA), float in [0, 1], CHW.
Known differences from training (logged, not hidden): the training images went through H.264 (CRF 18); the
training pairs state row i with image row i+1 (the render lags one row), while at inference the newest image
is one row old (a causal controller cannot look ahead).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

CAMS = {"workspace": "Workspace_Camera", "wrist_left": "Wrist_Left_Camera", "wrist_right": "Wrist_Right_Camera"}
SIZE = (320, 240)


def target_vector(T_tip, T_goal):
    """Same as to_lerobot.target_vector: goal in the tip frame (dx, dy, dz, sin yaw, cos yaw)."""
    T_tip, T_goal = np.asarray(T_tip, float), np.asarray(T_goal, float)
    R = T_tip[:3, :3]
    d = R.T @ (T_goal[:3, 3] - T_tip[:3, 3])
    Rr = R.T @ T_goal[:3, :3]
    yaw = math.atan2(Rr[1, 0], Rr[0, 0])
    return np.array([d[0], d[1], d[2], math.sin(yaw), math.cos(yaw)])


def rgb(img):
    """Same as demo_recorder.DemoRecorder._rgb: uint8 HxWx3 or None."""
    if img is None:
        return None
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[0] == 0 or a.shape[2] < 3:
        return None
    a = a[:, :, :3]
    if a.dtype != np.uint8:
        a = (np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8) if a.max() <= 1.0 else a.astype(np.uint8)
    return np.ascontiguousarray(a)


def frame_images(raw, mask_target=None, mask_seat=None):
    """{key: uint8 240x320x3} from the raw camera images, as to_lerobot.episode_frames."""
    import cv2
    import mask_projection as mproj
    out = {}
    for k, cam in CAMS.items():
        img = rgb(raw.get(cam))
        if img is None:
            raise RuntimeError(f"no image from {cam}")
        if k == "workspace":
            if mask_target is None or mask_seat is None:
                raise RuntimeError("no target / seat mask for the workspace image")
            m = np.maximum(np.asarray(mask_target)[..., 0] if np.ndim(mask_target) == 3 else mask_target,
                           np.asarray(mask_seat)[..., 0] if np.ndim(mask_seat) == 3 else mask_seat)
            img = mproj.dim(img, np.where(m > 127, 255, 0).astype(np.uint8))
        out[k] = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
    return out


def observation(q, force, T_tip, T_tip_seat_cmd, T_pick, arm, images):
    """The LeRobot frame (numpy) of one control row."""
    env = np.concatenate([target_vector(T_tip, T_tip_seat_cmd), target_vector(T_tip, T_pick), [arm]])
    obs = {"observation.state": np.concatenate([np.asarray(q, float), [float(force)]]).astype(np.float32),
           "observation.environment_state": env.astype(np.float32)}
    for k, v in images.items():
        obs[f"observation.images.{k}"] = v
    return obs


class Kinematics:
    """to_lerobot.Kinematics: the tip frames tip_l / tip_r from the URDF (camera_views)."""

    def __init__(self):
        import camera_views as cv
        self.cv = cv
        self.m, self.d, _ = cv.load_robot()

    def tip(self, names, q, ee):
        self.cv.fk(self.m, self.d, self.cv.q_from(self.m, names, q))
        return self.cv.frame_T(self.m, self.d, ee)


class Policy:
    """A trained LeRobot policy + its saved pre/post processors; act(obs) -> 23 joint commands."""

    def __init__(self, ckpt, device="cuda"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        self.torch = torch
        cfg = PreTrainedConfig.from_pretrained(ckpt)
        cfg.device = device
        self.type = cfg.type
        # rel_actions.json (train_policy.py --rel-actions): the chunk is relative to the joints of the observation
        # it was predicted from; act() adds them back (base = state[:A] when the action queue is refilled)
        rp = os.path.join(ckpt, "rel_actions.json")
        self.rel = os.path.exists(rp)
        self.rel_mask = None
        if self.rel:   # "mask": 1 = relative joint, 0 = absolute (no mask: every dimension relative)
            m = json.load(open(rp)).get("mask")
            self.rel_mask = 1.0 if m is None else np.asarray(m, dtype=np.float64)
        if self.rel and cfg.type != "act":
            raise RuntimeError("rel_actions.json on a non-ACT checkpoint")
        if self.rel and getattr(cfg, "temporal_ensemble_coeff", None) is not None:
            raise RuntimeError("relative actions with temporal ensembling: not supported")
        self.base = None
        # image_scale.json (train_policy.py --wrist-scale): these images were upsampled before the backbone
        sp = os.path.join(ckpt, "image_scale.json")
        self.img_scale = json.load(open(sp)) if os.path.exists(sp) else None
        self.policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=ckpt,
                                                       preprocessor_overrides={"device_processor": {"device": device}})
        self.device = device
        self.ckpt = ckpt
        self.n_calls = 0
        self.t_infer = 0.0

    def reset(self, seed=None):
        """New brick: clear the policy's queues; seed torch (Diffusion samples noise) so a rollout repeats."""
        if seed is not None:
            self.torch.manual_seed(int(seed))
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(int(seed))
        self.policy.reset()
        self.base = None

    def act(self, obs):
        torch = self.torch
        b = {}
        for k, v in obs.items():
            t = torch.from_numpy(np.ascontiguousarray(v))
            if k.startswith("observation.images."):
                t = t.permute(2, 0, 1).float().div_(255.0)
            b[k] = t.unsqueeze(0)
        if self.img_scale is not None:   # as fast_loader.upscale in training
            s = self.img_scale
            for k in s["keys"]:
                b[k] = torch.nn.functional.interpolate(b[k], scale_factor=s["scale"], mode=s["mode"],
                                                       align_corners=s["align_corners"])
        b["task"] = ["pick the target brick and press it onto its seat"]
        t0 = time.time()
        if self.rel and len(self.policy._action_queue) == 0:   # a new chunk is predicted from this observation
            self.base = np.asarray(obs["observation.state"], dtype=np.float64).reshape(-1)
        with torch.inference_mode():
            a = self.post(self.policy.select_action(self.pre(b)))
        self.t_infer += time.time() - t0
        self.n_calls += 1
        a = np.asarray(a.detach().float().cpu().numpy()).reshape(-1)
        if self.rel:
            a = a + self.rel_mask * self.base[:len(a)]
        return a


def describe(ckpt):
    c = json.load(open(os.path.join(ckpt, "config.json")))
    keys = ("type", "chunk_size", "n_action_steps", "n_obs_steps", "horizon", "num_inference_steps")
    return {k: c.get(k) for k in keys if k in c}
