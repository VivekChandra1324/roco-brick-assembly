"""WORKSPACE_CAM=1: one fixed camera beside the table, aimed at the plate (Nov 7, 2026).

Why (`run/phase1/camera_views.py`): the head camera
sees 0 % of the plate in the home pose; tilted down, the hand hides the seat in
83-86 % of the place frames. A camera beside the table, placed like BrickSim's
own "front" D435 (assemble_brick env: 0.72 m to the robot's right of the work
area, 0.42 m above the table, looking across it), sees the seat in 95-100 % of
the place frames of the type2/18 pilot, for both arms. A plate-only lens makes
a 2x1 brick 26-39 px at a 224 px input (a whole-bin view: 2-9 px).

Robot frame, metres. Camera poses here use the OpenCV convention (x right,
y down, z forward); USD cameras look along -Z with +Y up: R_usd = R_cv diag(1,-1,-1).
Pure maths at the top (tested in tests/test_workspace_camera.py); `add()` needs Kit.
"""
from __future__ import annotations

import numpy as np

W, H = 640, 480
H_APERTURE = 2.65                      # same film width as the robot's cameras (any value works)
PLATE_C = np.array([0.42, 0.0])        # plate centre, locked for every task (user_config)
PLATE_HALF = 0.128                     # 32 studs / 2
PLATE_Z = 0.5532                       # plate top (layer-0 seat height, measured)
EYE = np.array([0.42, -0.72, 0.97])    # BrickSim front-camera offset moved to our plate
TARGET = np.array([0.42, 0.0, PLATE_Z + 0.03])
FIT_HEIGHT = 0.15                      # lens fits the plate plus a structure this tall (~15 layers)
NAME, PRIM = "Workspace_Camera", "/World/WorkspaceCamera"


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = eye
    return T


def fit_focal(T_cv, pts, w=W, h=H, margin=0.95):
    """Largest focal length (px) that keeps every point inside the image."""
    P = (np.asarray(pts, float) - T_cv[:3, 3]) @ T_cv[:3, :3]
    return margin * min((w / 2) / np.max(np.abs(P[:, 0] / P[:, 2])), (h / 2) / np.max(np.abs(P[:, 1] / P[:, 2])))


def plate_box(height=FIT_HEIGHT):
    return np.array([[PLATE_C[0] + sx * PLATE_HALF, PLATE_C[1] + sy * PLATE_HALF, PLATE_Z + dz]
                     for sx in (-1, 1) for sy in (-1, 1) for dz in (0.0, height)])


def usd_from_cv(T_cv):
    T = np.array(T_cv, float).copy()
    T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    return T


def cv_from_usd(T_usd):
    return usd_from_cv(T_usd)          # the flip is its own inverse


def usd_lens(f_px, w=W, h=H, h_aperture=H_APERTURE):
    """USD camera attributes giving fx = fy = f_px at w x h (square pixels)."""
    return dict(focalLength=f_px * h_aperture / w, horizontalAperture=h_aperture,
                verticalAperture=h_aperture * h / w)


def design(eye=EYE, target=TARGET, height=FIT_HEIGHT):
    """(T_cv in the robot frame, focal length px)."""
    T = look_at(eye, target)
    return T, fit_focal(T, plate_box(height))


def add(env, eye=EYE, target=TARGET, height=FIT_HEIGHT, fps=30):
    """Create the camera prim and its Isaac Sim sensor (RGB + depth); register it
    in env.cameras. Returns a dict with the designed pose and focal length."""
    from pxr import Gf, UsdGeom
    from isaacsim.core.utils.stage import get_current_stage
    from isaacsim.sensors.camera import Camera
    T_cv, f = design(eye, target, height)
    T_world = np.asarray(env.robot_pin.BASE_T) @ usd_from_cv(T_cv)
    stage = get_current_stage()
    cam = UsdGeom.Camera.Define(stage, PRIM)
    for k, v in usd_lens(f).items():
        cam.GetPrim().GetAttribute(k).Set(float(v))
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 10.0))
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(Gf.Matrix4d(T_world.T.tolist()))     # Gf is row-major, translation in the last row
    sensor = Camera(prim_path=PRIM, name=NAME, resolution=(W, H), frequency=fps)
    sensor.initialize()
    sensor.add_distance_to_image_plane_to_frame()
    env.cameras[NAME] = sensor
    return {"T_cv_robot": T_cv, "f_px": f, "prim": PRIM, "name": NAME}


def check(env, info):
    """After play: the pose the simulator reports and the sensor's intrinsics
    against the design. Returns (position error m, angle error deg, fx)."""
    T_meas = cv_from_usd(env.get_prim_robot_T(info["prim"]))
    dp = float(np.linalg.norm(T_meas[:3, 3] - info["T_cv_robot"][:3, 3]))
    R = T_meas[:3, :3].T @ info["T_cv_robot"][:3, :3]
    da = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))
    try:
        fx = float(np.asarray(env.cameras[info["name"]].get_intrinsics_matrix())[0, 0])
    except Exception:
        fx = float("nan")
    return dp, da, fx
