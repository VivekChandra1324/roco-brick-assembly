"""The cuRobo robot model of the Vega (planner side, runs in the cuRobo environment).

ROBOT_YML     the robot config the planner loads (CUROBO_ROBOT_YML; a relative path is taken from the repo root).
load()        the config as a dict, with `asset_root_path` / `urdf_path` made absolute under the repo, so the
              YAML files can name them relative to the repo root.
SPHERE_BUFFER the collision-sphere buffer in metres (CUROBO_SPHERE_BUFFER, default 0.0: the fitted spheres as is).
"""
import os

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ROBOT_YML = os.path.join(REPO, os.environ.get("CUROBO_ROBOT_YML", "run/phase1/curobo/vega_1u_refit_hull.yml"))
SPHERE_BUFFER = float(os.environ.get("CUROBO_SPHERE_BUFFER", "0.0"))


def load(path=ROBOT_YML):
    """The robot config dict; relative asset paths resolved against the repo root."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    kin = cfg["kinematics"]
    for key in ("asset_root_path", "urdf_path"):
        if kin.get(key) and not os.path.isabs(kin[key]):
            kin[key] = os.path.join(REPO, kin[key])
    return cfg


def quat_from_mat(T):
    """Unit quaternion (w, x, y, z), cuRobo's order, of the rotation part of a 4x4 transform."""
    R = np.asarray(T)[:3, :3]
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)
