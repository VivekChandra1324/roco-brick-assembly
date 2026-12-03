#!/usr/bin/env python3
"""Run NaivePolicy demo and save a perspective-view MP4 (no WebRTC required).

Recording matches the WebRTC client: it copies the live viewport camera
(`/OmniverseKit_Persp`) pose and lens parameters set by Env.setup_bricksim().

Live MCP snapshot (2026-07-06, streaming demo):
  viewport camera:     /OmniverseKit_Persp
  render product res:  1280 x 720
  world position:      [-0.4, 1.0, 0.6]
  world orient (wxyz): [-0.1257, -0.0993, 0.6122, 0.7743]
  focalLength:         18.148
  horizontalAperture:  20.955
  verticalAperture:    15.291
  clippingRange:       [0.01, 1e7]
  focusDistance:       400
"""

from __future__ import annotations

import asyncio
from datetime import datetime

import numpy as np
from isaacsim.core.prims import SingleXFormPrim
from isaacsim.core.utils.stage import get_current_stage
from isaacsim.sensors.camera import Camera
from pxr import Usd, UsdGeom

from rocobrick.env.Env import Env
from rocobrick.policy.NaivePolicy import Policy
from rocobrick.utils import *

# WebRTC streams this viewport render product at this resolution.
VIEWPORT_CAMERA = "/OmniverseKit_Persp"
RECORDING_CAMERA = "/World/RecordingCamera"
RECORDING_RESOLUTION = (1280, 720)

# Env.setup_bricksim() look-at (eye/target); runtime pose is read from VIEWPORT_CAMERA.
SPECTATOR_EYE = np.array([-0.40, 1.0, 0.60])
SPECTATOR_TARGET = np.array([0.0, -0.20, 0.30])

OUTPUT_FPS = 30.0
RECORD_EVERY_N_STEPS = 1
TAIL_FRAMES = 180
MAX_FRAMES = 60_000
RECORDINGS_DIR = "recordings"
CAMERA_WARMUP_STEPS = 30


def _read_world_pose(prim_path: str) -> tuple[list[float], list[float]]:
    stage = get_current_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Camera prim not found: {prim_path}")
    world_xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t = world_xf.ExtractTranslation()
    r = world_xf.ExtractRotationQuat()
    position = [float(t[0]), float(t[1]), float(t[2])]
    orientation = [
        float(r.GetReal()),
        float(r.GetImaginary()[0]),
        float(r.GetImaginary()[1]),
        float(r.GetImaginary()[2]),
    ]
    return position, orientation


def _copy_camera_lens(src_path: str, dst_path: str) -> dict:
    stage = get_current_stage()
    src = UsdGeom.Camera(stage.GetPrimAtPath(src_path))
    dst = UsdGeom.Camera(stage.GetPrimAtPath(dst_path))
    dst.GetFocalLengthAttr().Set(src.GetFocalLengthAttr().Get())
    dst.GetHorizontalApertureAttr().Set(src.GetHorizontalApertureAttr().Get())
    dst.GetVerticalApertureAttr().Set(src.GetVerticalApertureAttr().Get())
    dst.GetClippingRangeAttr().Set(src.GetClippingRangeAttr().Get())
    dst.GetFocusDistanceAttr().Set(src.GetFocusDistanceAttr().Get())
    return {
        "focalLength": src.GetFocalLengthAttr().Get(),
        "horizontalAperture": src.GetHorizontalApertureAttr().Get(),
        "verticalAperture": src.GetVerticalApertureAttr().Get(),
        "clippingRange": list(src.GetClippingRangeAttr().Get() or (0.0, 0.0)),
        "focusDistance": src.GetFocusDistanceAttr().Get(),
    }


class PerspectiveRecorder:
    """Record the same third-person perspective view as the WebRTC client."""

    def __init__(self):
        self.cam = None
        self.resolution = RECORDING_RESOLUTION
        self.source_camera = VIEWPORT_CAMERA

    def setup(self):
        stage = get_current_stage()
        viewport_prim = stage.GetPrimAtPath(VIEWPORT_CAMERA)
        if not viewport_prim.IsValid():
            raise RuntimeError(
                f"Viewport camera {VIEWPORT_CAMERA!r} not found. "
                "Ensure Env.setup_bricksim() ran before recording."
            )

        if not stage.GetPrimAtPath(RECORDING_CAMERA).IsValid():
            UsdGeom.Camera.Define(stage, RECORDING_CAMERA)

        lens = _copy_camera_lens(VIEWPORT_CAMERA, RECORDING_CAMERA)
        position, orientation = _read_world_pose(VIEWPORT_CAMERA)
        SingleXFormPrim(prim_path=RECORDING_CAMERA, name="RecordingCamera").set_world_pose(
            position=position,
            orientation=orientation,
        )

        self.cam = Camera(
            prim_path=RECORDING_CAMERA,
            name="RecordingCamera",
            resolution=RECORDING_RESOLUTION,
            frequency=int(OUTPUT_FPS),
        )
        self.cam.initialize()

        print("Recording matches WebRTC viewport camera:")
        print(f"  source:      {VIEWPORT_CAMERA}")
        print(f"  recording:   {RECORDING_CAMERA}")
        print(f"  position:    {position}")
        print(f"  orientation: {orientation}")
        print(f"  lens:        {lens}")
        print(f"  resolution:  {self.resolution[0]}x{self.resolution[1]} @ {OUTPUT_FPS} fps")
        print(f"  (Env eye/target reference: {SPECTATOR_EYE.tolist()} -> {SPECTATOR_TARGET.tolist()})")

    def capture_rgb(self) -> np.ndarray:
        if self.cam is None:
            raise RuntimeError("PerspectiveRecorder.setup() was not called")
        return self.cam.get_rgb()


def rgb_to_bgr(frame: np.ndarray) -> np.ndarray:
    import cv2

    img = np.asarray(frame)
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[-1] == 4:
        img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGBA2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(img)


def open_video_writer(path: str, width: int, height: int):
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, OUTPUT_FPS, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {path}")
    return writer


async def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, RECORDINGS_DIR)
    os.makedirs(out_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, f"demo_{timestamp}.mp4")

    env = Env(
        root_dir=script_dir,
        user_config_path="../config/user_config.json",
        system_config_path="../config/system_config.json",
    )
    await env.reset()
    await env.play()

    recorder = PerspectiveRecorder()
    recorder.setup()
    for _ in range(CAMERA_WARMUP_STEPS):
        await env.step()

    await env.get_robot_ready()

    my_policy = Policy(env)
    total_planned_tasks = len(my_policy.plan)

    writer = None
    frame_count = 0
    sim_step = 0
    done_tail = 0
    policy_finished = False
    loop = asyncio.get_running_loop()

    print("Recording perspective view (same framing as WebRTC client)")
    print(f"Planned assembly steps: {total_planned_tasks}")
    print(f"Output video: {out_path}")

    try:
        while frame_count < MAX_FRAMES:
            obs = env.get_observations()
            q = my_policy.get_action(obs)
            env.robot_apply_action(q)
            await env.step()
            sim_step += 1

            if sim_step % RECORD_EVERY_N_STEPS != 0:
                continue

            frame = await loop.run_in_executor(None, recorder.capture_rgb)
            bgr = rgb_to_bgr(frame)

            if writer is None:
                height, width = bgr.shape[:2]
                writer = open_video_writer(out_path, width, height)
                print(f"Video size: {width}x{height}")

            await loop.run_in_executor(None, writer.write, bgr)
            frame_count += 1

            if (
                not policy_finished
                and total_planned_tasks > 0
                and my_policy.task_id >= total_planned_tasks
            ):
                policy_finished = True
                print("Policy finished all planned steps; recording tail...")

            if policy_finished:
                done_tail += 1
                if done_tail >= TAIL_FRAMES:
                    print("Recording complete.")
                    break

            if frame_count % 300 == 0:
                print(f"  recorded {frame_count} frames...")

    finally:
        if writer is not None:
            await loop.run_in_executor(None, writer.release)
            print(f"Saved {frame_count} frames to: {out_path}")
        else:
            print("No frames were recorded.")
