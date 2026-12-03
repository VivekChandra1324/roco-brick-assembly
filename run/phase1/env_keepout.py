"""An Env that keeps the packer's bricks away from the plate.

The packer (`arrange_parts_in_workspace`, inside `Env.setup_task`) avoids the
prims listed in the workspace's `lego:workspace_obstacles` relationship, at
its fixed 1.6 cm clearance. Measured Sep 25: no brick
closer than 3 cm to the plate edge can be picked, so its 1.7 cm bricks are
lost. This subclass adds ONE phantom prim -- the plate footprint grown by
PHANTOM_M on every side -- to that relationship before the parent packs, so
the packer keeps every brick at least that far from the plate. The phantom
has no physics and is drawn translucent; nothing else sees it.

No starter file is edited: `Env.setup_task` runs unchanged after the phantom
exists. The plate centre is computed as `plate_lock.py` does (Position + the
task's pose hint), so it is right whether or not the plate lock is on.

Use: KeepOutEnv(root_dir, user_config_path, system_config_path, phantom_m=0.03)
"""
from __future__ import annotations

import os
import sys

from pxr import Gf, Sdf, UsdGeom

from rocobrick.env.Env import Env

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plate_lock as pl  # noqa: E402

PHANTOM_PATH = "/World/PlateKeepOut"
STUD = 0.008


class KeepOutEnv(Env):
    def __init__(self, *a, phantom_m=0.03, phantom_h=0.02, extra_boxes=(), **kw):
        super().__init__(*a, **kw)
        self.phantom_m = float(phantom_m)
        self.phantom_h = float(phantom_h)
        # extra keep-out boxes in the ROBOT frame: (x0, x1, y0, y1); the packer
        # avoids them too (Sep 25: the bands beside the shoulders are pickable
        # but cuRobo cannot carry from them, so no brick may spawn there)
        self.extra_boxes = [tuple(float(v) for v in b) for b in extra_boxes]
        self.phantom = None

    def _plate_centre_world(self, task_config):
        plate = self.config["Task_Config"]["Base_Plate"]
        base = self.config["Robot_Config"]["Robot_Base_Frame"]["Position"][:2]
        hint = pl.plate_hint(self.config["Task_Config"]["Task_Path"],
                             self.config["Task_Config"]["Task_Type"], plate["Dimension"])
        cx, cy = pl.plate_centre_robot(plate["Position"], base, hint)
        wx, wy = pl.robot_to_world_xy((cx, cy), base)
        side = (plate["Dimension"][0] * STUD, plate["Dimension"][1] * STUD)
        return wx, wy, side

    def setup_task(self, task_config):
        from isaacsim.core.utils.stage import get_current_stage
        stage = get_current_stage()
        wx, wy, (sx, sy) = self._plate_centre_world(task_config)
        m, h = self.phantom_m, self.phantom_h
        cube = UsdGeom.Cube.Define(stage, Sdf.Path(PHANTOM_PATH))
        cube.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(wx, wy, h / 2))
        xf.AddScaleOp().Set(Gf.Vec3d(sx + 2 * m, sy + 2 * m, h))
        cube.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.5, 0.0)])
        cube.CreateDisplayOpacityAttr([0.25])
        UsdGeom.Imageable(cube).MakeInvisible()   # the packer reads its shape only; RTX drew it solid (Oct 30)
        ws = stage.GetPrimAtPath("/World/LegoWorkspace")
        ws.GetRelationship("lego:workspace_obstacles").AddTarget(Sdf.Path(PHANTOM_PATH))
        self.phantom = {"path": PHANTOM_PATH, "centre_world": [wx, wy], "margin_m": m,
                        "size_world": [sx + 2 * m, sy + 2 * m, h], "extra": []}
        base = self.config["Robot_Config"]["Robot_Base_Frame"]["Position"][:2]
        for i, (x0, x1, y0, y1) in enumerate(self.extra_boxes):
            cxr, cyr = (x0 + x1) / 2, (y0 + y1) / 2
            ewx, ewy = pl.robot_to_world_xy((cxr, cyr), base)
            path = f"{PHANTOM_PATH}_{i}"
            c2 = UsdGeom.Cube.Define(stage, Sdf.Path(path))
            c2.GetSizeAttr().Set(1.0)
            x2 = UsdGeom.Xformable(c2)
            x2.ClearXformOpOrder()
            x2.AddTranslateOp().Set(Gf.Vec3d(ewx, ewy, h / 2))
            # robot x extent -> world y size, robot y extent -> world x size
            x2.AddScaleOp().Set(Gf.Vec3d(y1 - y0, x1 - x0, h))
            c2.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.2, 0.2)])
            c2.CreateDisplayOpacityAttr([0.25])
            UsdGeom.Imageable(c2).MakeInvisible()
            ws.GetRelationship("lego:workspace_obstacles").AddTarget(Sdf.Path(path))
            self.phantom["extra"].append({"path": path, "robot_box": [x0, x1, y0, y1],
                                          "centre_world": [ewx, ewy], "size_world": [y1 - y0, x1 - x0, h]})
        print(f"[keepout] phantom obstacle {self.phantom}", flush=True)
        return super().setup_task(task_config)


def keepout_margin(cfg):
    """The plate keep-out margin (m) for the packer: env PLATE_KEEPOUT_MM wins
    ('off' disables), else Storage_Config.Plate_KeepOut_M, else None (plain Env)."""
    raw = os.environ.get("PLATE_KEEPOUT_MM")
    if raw is not None:
        raw = raw.strip().lower()
        return None if raw in ("", "off", "none", "0") else float(raw) / 1000.0
    v = cfg["Env_Config"]["Storage_Config"].get("Plate_KeepOut_M")
    return None if v in (None, 0, "off") else float(v)


def extra_keepout_boxes(cfg):
    """Extra robot-frame keep-out boxes: env KEEPOUT_BOXES ('x0:x1:y0:y1;...')
    wins, else Storage_Config.KeepOut_Boxes_Robot (list of [x0, x1, y0, y1])."""
    raw = os.environ.get("KEEPOUT_BOXES")
    if raw is not None:
        return [tuple(float(v) for v in b.split(":")) for b in raw.split(";") if b.strip()]
    return [tuple(b) for b in cfg["Env_Config"]["Storage_Config"].get("KeepOut_Boxes_Robot", [])]


def make_env(run_dir, cfg_path, cfg, system_config_path="../config/system_config.json"):
    """Env, or KeepOutEnv when the config (or PLATE_KEEPOUT_MM / KEEPOUT_BOXES) asks for a keep-out."""
    m = keepout_margin(cfg)
    boxes = extra_keepout_boxes(cfg)
    if m is None and not boxes:
        return Env(root_dir=run_dir, user_config_path=cfg_path, system_config_path=system_config_path)
    print(f"[keepout] packer keep-out around the plate: {0 if m is None else m * 1000:.0f} mm; "
          f"extra boxes {boxes}", flush=True)
    return KeepOutEnv(root_dir=run_dir, user_config_path=cfg_path,
                      system_config_path=system_config_path, phantom_m=m or 0.0, extra_boxes=boxes)
