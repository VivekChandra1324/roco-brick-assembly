"""Lock the base plate's CENTRE at a fixed robot-frame coordinate, per task.

Why this exists. `Task_Config.Base_Plate.Position` is not where the plate lands.
bricksim's `legolization_json_to_topology_json` gives the plate (part 0) a pose
hint that shifts it under each task's structure, so the plate centre is

    plate centre = Position + Rz(yaw_plate) . hint_task

and moves from task to task (17 distinct hints over the 49 released tasks,
up to 88 mm). To hold the plate still, each task gets its own Position:

    Position_task = wanted centre - Rz(yaw_plate) . hint_task

This needs no starter-file change: the run tools already write one config per
task (`oracle_run.make_user_config`), and this module only edits the Position
inside that per-task copy. The hint is recomputed exactly as `Task.py` does.

Checked against the simulator's own output (Sep 21, 2026): for type2/18 the
predicted plate centre (0.2840, 0.1140) equals the centre of its four traced
brick seats to the millimetre, and every traced seat sits at Position + grid.

Frames: robot x forward, y left. The config uses world axes; the robot base is
`Robot_Base_Frame` (position + yaw). Both yaws must be +90 deg, which is what
this project uses; anything else raises instead of guessing.
"""
from __future__ import annotations

import json
import math
import os

_HALF_SQRT2 = math.sqrt(0.5)


def _yaw_deg(quat_wxyz):
    w, x, y, z = quat_wxyz
    if abs(x) > 1e-6 or abs(y) > 1e-6:
        raise ValueError(f"only pure yaw rotations are supported, got {quat_wxyz}")
    return math.degrees(2.0 * math.atan2(z, w))


def _check_yaw90(quat_wxyz, what):
    yaw = _yaw_deg(quat_wxyz)
    if abs(yaw - 90.0) > 1e-3:
        raise ValueError(f"{what} yaw is {yaw:.4f} deg; plate_lock assumes +90 deg")


def world_to_robot_xy(world_xy, base_xy):
    """Robot base turned +90 deg about z: robot x = world y - base y, robot y = -(world x - base x)."""
    return (world_xy[1] - base_xy[1], -(world_xy[0] - base_xy[0]))


def robot_to_world_xy(robot_xy, base_xy):
    return (base_xy[0] - robot_xy[1], base_xy[1] + robot_xy[0])


def hint_to_robot(hint_xy):
    """A plate-frame offset, with the plate turned +90 deg, as a ROBOT-frame offset.

    Plate +90: plate-frame (hx, hy) -> world (-hy, hx). World -> robot (base +90):
    robot x = world y, robot y = -world x  ->  (hx, hy). The two turns cancel."""
    return (hint_xy[0], hint_xy[1])


def plate_hint(task_path, task_type, plate_dim):
    """The plate's pose-hint offset (plate frame, metres), exactly as Task.py builds it."""
    from bricksim.topology.legolization import legolization_json_to_topology_json
    name = "structure.json" if str(task_type) == "2" else "structure_goal.json"
    graph = json.load(open(os.path.join(task_path, name)))
    topo = legolization_json_to_topology_json(graph, include_base_plate=True,
                                              base_plate_size=plate_dim)
    hints = [h for h in topo.get("pose_hints", []) if h["part"] == 0]
    if not hints:
        raise RuntimeError(f"no plate pose hint for {task_path}")
    return (float(hints[0]["pos"][0]), float(hints[0]["pos"][1]))


def locked_position(position, base_xy, hint_xy, lock_x=None, lock_y=None):
    """New world `Position` putting the plate centre at the wanted robot x and/or y.

    An axis passed as None keeps the given Position on that axis (unlocked)."""
    cur_robot = world_to_robot_xy(position[:2], base_xy)
    off = hint_to_robot(hint_xy)
    new_robot = (cur_robot[0] if lock_x is None else lock_x - off[0],
                 cur_robot[1] if lock_y is None else lock_y - off[1])
    wx, wy = robot_to_world_xy(new_robot, base_xy)
    return [round(wx, 6), round(wy, 6), float(position[2])]


def plate_centre_robot(position, base_xy, hint_xy):
    p = world_to_robot_xy(position[:2], base_xy)
    off = hint_to_robot(hint_xy)
    return (p[0] + off[0], p[1] + off[1])


def _lock_value(cfg_plate, key, env_key):
    """Env wins over config. 'off' (or empty in the env) disables the axis."""
    raw = os.environ.get(env_key)
    if raw is None:
        raw = cfg_plate.get(key)
    if raw is None or (isinstance(raw, str) and raw.strip().lower() in ("", "off", "none")):
        return None
    return float(raw)


def apply_plate_lock(cfg, task_path, task_type):
    """Edit cfg in place (one per-task copy). Returns a provenance dict, or None."""
    plate = cfg["Task_Config"]["Base_Plate"]
    lock_x = _lock_value(plate, "Lock_Centre_Robot_X", "PLATE_LOCK_X")
    lock_y = _lock_value(plate, "Lock_Centre_Robot_Y", "PLATE_LOCK_Y")
    if lock_x is None and lock_y is None:
        return None
    base = cfg["Robot_Config"]["Robot_Base_Frame"]
    _check_yaw90(base["Orientation"], "Robot_Base_Frame")
    _check_yaw90(plate["Orientation"], "Base_Plate")
    hint = plate_hint(task_path, task_type, plate["Dimension"])
    before = list(plate["Position"])
    plate["Position"] = locked_position(before, base["Position"][:2], hint,
                                        lock_x=lock_x, lock_y=lock_y)
    centre = plate_centre_robot(plate["Position"], base["Position"][:2], hint)
    return {"lock_x": lock_x, "lock_y": lock_y, "hint": hint,
            "position_config": before, "position_used": plate["Position"],
            "plate_centre_robot": [round(centre[0], 6), round(centre[1], 6)]}
