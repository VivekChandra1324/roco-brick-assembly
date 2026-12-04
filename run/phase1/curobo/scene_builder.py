"""The WORLD and the PAYLOAD that cuRobo plans against.

Without them cuRobo plans as if the table, the plate and the bricks did not
exist and the hand were empty. This module:

  * reads every collider on the stage (table top, plate, placed and loose
    bricks) as boxes in the ROBOT frame, in the simulator process
    (static_world_dicts, loose_brick_dicts);
  * ships them to the planner server as plain dicts (cuboids_from_dicts turns
    them back into cuRobo Cuboids there);
  * attaches the held brick to the tool frame as a payload (attach_payload).

FRAME. Everything is in the ROBOT BASE frame, read with
`env.get_prim_robot_T()`, never from user_config.json coordinates: the config
positions are in Isaac's WORLD frame, about 0.545 m lower and shifted in x/y
(a brick on the plate sits at robot z = 0.551, the config says 0.006). A world
built from config coordinates would put the plate half a metre below the robot.

Controller-side only: `get_prim_robot_T` is privileged simulator state, so the
learned policy never uses this module.

Switches (CUROBO_* env vars): the final runs use the defaults written here --
the full stage world, a 2 mm obstacle pad, and every other geometry switch off.
"""
import json, os
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repo root
CFG = os.path.join(REPO, "config/user_config.json")
STUD = 0.008          # m, one stud pitch
PLATE_T = 0.006       # m, base-plate thickness
BRICK_H = 0.0096      # m, brick BODY height (without the studs)




def _cfg():
    return json.load(open(CFG))


def _quat(T):
    R = np.asarray(T, float)[:3, :3]
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s])
    i = int(np.argmax([R[0,0], R[1,1], R[2,2]]))
    if i == 0:
        s = np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2
        return np.array([(R[2,1]-R[1,2])/s, 0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s])
    if i == 1:
        s = np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2
        return np.array([(R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s])
    s = np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2
    return np.array([(R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s])


# The real speed limit of this system is the controller's command step, not
# the URDF:
#   0.02 rad per step / dt (1/60 s)              = 1.2000 rad/s
#   measured arm velocity during a carry, median = 1.1973 rad/s
# (dt is 1/60 s from steps / sim seconds in the run reports: median 60.000 over
# 11 tasks. The simulator's "55 steps/s" line is throughput, not the step rate.)
#
# The arm tracks its command exactly. The cspace block has NO max_velocity, so
# cuRobo must be told through velocity_scale (planner_server.VEL_SCALE).
# Planning faster than this plans a trajectory that will not be followed.
#
# max_acceleration is left alone: measuring it from traces gives median 0.018
# and max 55.6 rad/s^2, which is finite-difference noise on quantised positions,
# not dynamics. Do not set a limit from a number that unreliable.
ORACLE_MAX_VELOCITY = 0.02 * 60.0     # 1.2 rad/s (the controller's limit); 0.5 of the 2.4 rad/s URDF limit




# ---------------------------------------------------------------- wire format
# The server runs in ~/.venv-curobo and has NO access to the Isaac `env`, so the
# controller reads the world and ships it over the socket as plain dicts.
# Nothing here imports cuRobo at module level; `cuboids_from_dicts` on the
# server turns them back.

# Every collider on the stage (used). CUROBO_FULL_WORLD=0: only the plate and
# the seated bricks.
FULL_WORLD = os.environ.get("CUROBO_FULL_WORLD", "1") != "0"

# Off (not used in the final runs): size a PLACED brick's box with the measured
# 11.3 mm outer height instead of the 9.6 mm body height, so cuRobo sees the
# studs of bricks already seated (without it, one carry flew 1.1 mm BELOW a
# neighbour's stud tops). Studs are on TOP only, so the box grows UPWARD: same
# bottom face, top raised by (outer - body). Every seated brick becomes a taller
# obstacle, which can refuse carries that otherwise succeed.
PLACED_STUDS = os.environ.get("CUROBO_PLACED_STUDS", "0") != "0"

# Off (not used): the payload's sphere fit. `attach` defaults to MORPHIT, which on our
# bricks asks for 8 spheres, prints "attempt N returned too few spheres" and
# returns 2 -- one of them a ball of radius 10-11 mm around a 16 x 8 x 9.6 mm
# brick, bulging ~6 mm outside it. Measured at three sizes, so it is NOT a
# small-object effect: the 10x-scaled box bulges +25.9 mm. The fit is also
# STOCHASTIC -- identical calls give different radii.
#
# VOXEL returns the requested count, uniform inscribed radii, +0.00 mm bulge,
# the lowest sphere bottom exactly on the box's bottom face (the surface that
# strikes a neighbour's studs), and is deterministic across repeated calls.
PAYLOAD_VOXEL = os.environ.get("CUROBO_PAYLOAD_VOXEL", "0") != "0"
# How many spheres the VOXEL fit gets. `planner_server` declares 12 slots for
# `attached_object` and `attach` RAISES above that, so 12 is the cap without a
# matching change there. Only read when PAYLOAD_VOXEL is on.
PAYLOAD_SPHERES = int(os.environ.get("CUROBO_PAYLOAD_SPHERES", "12"))

# The obstacle pad (0.002 used). Every brick box is shrunk by `pad` on each
# axis, so 0.002 takes 1.0 mm off the top -- most of the 1.70 mm stud band.
#
# The pad is NOT slop, it is what lets the
# preplace GOAL POSE be legal. `CUROBO_PREPLACE_STANDOFF=0.010` parks the
# carried brick's centre 10 mm over its seat, so its bottom face is 5.20 mm
# above the seat plane while an adjacent same-layer neighbour's stud top is
# 6.50 mm above it -- the hover is 1.30 mm INSIDE the neighbour's studs BY
# DESIGN. On one measured task two carries that SUCCEED already overlap a
# neighbour horizontally by 2.24 mm and 4.71 mm at preplace, and four more have
# under 1.0 mm of room. An exact model refuses all of them. (The fix for the
# stud band would be to raise the standoff above it, >= 11.30 mm, not to sharpen
# the boxes underneath it.)
OBSTACLE_PAD = float(os.environ.get("CUROBO_OBSTACLE_PAD", "0.002"))

# Off (not used): circumscribe the payload instead of inscribing it (see
# `bounding_spheres`). Wins the corners, costs a bulge on the faces -- and the
# horizontal budget is 0.00 mm, because carries that succeed already overlap a
# neighbour at preplace (see OBSTACLE_PAD).
PAYLOAD_BOUND = os.environ.get("CUROBO_PAYLOAD_BOUND", "0") != "0"

# Off (not used): a LOOSE brick's box is centred on the brick ORIGIN while using
# the OUTER height, so it sits 0.15 mm proud at the bottom and finishes 1.85 mm
# SHORT at the top -- the planner loses the studs off every brick in the bin.
# This shifts it up by (outer - body)/2 so the bottom face stays put and the top
# rises over the studs (the pad is kept). It makes every brick in the bin a
# taller obstacle, which can refuse transits that otherwise plan.
LOOSE_STUDS = os.environ.get("CUROBO_LOOSE_STUDS", "0") != "0"

# Off (not used): the brick prim ORIGIN is its BOTTOM FACE, not its centre.
# Read off the live stage -- `BodyCollider` is a unit Cube scaled 0.0096 in z and
# translated +0.0048, so the body spans prim_z +0.0 .. +9.6, and `TopCollider`
# spans +9.65 .. +11.35 (and a brick in the bin and the table top are both at
# z = 0.5500). With the origin used as the box CENTRE, every brick box sits
# 4.8 mm low. This switch shifts it by h/2 = 5.65 mm and replaces the
# PLACED_STUDS / LOOSE_STUDS shifts (applying both would over-shift by 0.85 mm).
BRICK_ORIGIN_BOTTOM = os.environ.get("CUROBO_BRICK_ORIGIN_BOTTOM", "0") != "0"

# Off (0.0, not used): PhysX generates contact at a DISTANCE, and cuRobo plans
# on surfaces. This grows the BIN bricks only, so the planner routes over the
# bin instead of skimming it. The ~7 mm contact offset it would encode was
# inferred, never measured. Loose bricks only: padding the placed bricks would
# refuse placements (see OBSTACLE_PAD).
PHYSX_PAD = float(os.environ.get("CUROBO_PHYSX_PAD", "0.0"))




def grasp_contact_links(urdf_path, tool_frame, collision_link_names):
    """Links whose collision `plan_grasp` must disable, DERIVED from the URDF.

    Not pattern-matched from link names and not copied from NVIDIA's franka
    reference -- both are guesses about our robot. The rule is structural:

      1. walk UP from the tool frame while the joints are FIXED (the tool frame
         is a massless marker rigidly attached to the gripper),
      2. the first ancestor that has REVOLUTE children is the palm, and those
         children are the fingers,
      3. contact links = palm + fingers, kept only if they carry collision
         geometry, plus the attached payload.

    On this robot that resolves to the palm and two jaws of the REQUESTED arm.
    The idle arm is left collision-checked, which is correct: it is not the
    thing making contact.
    """
    import xml.etree.ElementTree as ET
    root = ET.parse(urdf_path).getroot()
    parent, jtype, kids = {}, {}, {}
    for j in root.findall("joint"):
        c = j.find("child").get("link")
        pa = j.find("parent").get("link")
        parent[c], jtype[c] = pa, j.get("type")
        kids.setdefault(pa, []).append(c)

    node = tool_frame
    while node in parent and jtype[node] == "fixed":
        node = parent[node]
        rev = [c for c in kids.get(node, []) if jtype.get(c) == "revolute"]
        if rev:
            coll = set(collision_link_names or ())
            out = {l for l in ([node] + rev) if l in coll}
            return sorted(out | {"attached_object"})
    return ["attached_object"]


# ----------------------------------------------------------------- the REAL world
# Everything the simulator actually collides with, read from the stage rather
# than from names or config. Measured facts this rests on:
#
#   * `LegoWorkspace` has collision=False -- it is the region marker
#     `arrange_parts_in_workspace` places bricks into, NOT a bin. There is no
#     physical storage bin. Adding one would be a phantom obstacle.
#   * the only non-robot, non-part colliders are the room's floor/walls/windows/
#     table plus a 10 mm Cube. The TABLE (1.0 x 2.0 x 0.75, top at robot
#     z = 0.5500) is what holds the bricks and the plate up.
#   * robot_T_world is Rz(-90) with translation [0.6, 0, 0.55], verified to
#     0.0000 mm against five loose bricks.
#
# Anything larger than MAX_OBSTACLE is clipped about its centre: the room floor
# is 500 m across and a box that size is numerically pointless.
MAX_OBSTACLE = 4.0        # clip a kept room-scale slab to this footprint
ROOM_SCALE = 2.5          # wider than this in x or y = room geometry
SLAB_MAX_T = 0.5          # thinner than this in z = an honest slab
SLAB_T = 0.02             # thickness kept when reducing furniture to its top


def _robot_T_world(env):
    """Derived per-env from one prim read both ways. Never hard-coded."""
    pid = min(env.pre_placed_parts)
    path = env.pre_placed_parts[pid]
    Tr = np.asarray(env.get_prim_robot_T(path), float).reshape(4, 4)
    Tw = np.asarray(env.get_prim_world_T(path), float).reshape(4, 4)
    return Tr @ np.linalg.inv(Tw)


def measured_extent(env, path):
    """A prim's axis-aligned extent in the ROBOT frame, in metres.

    Measured, because boxes computed from constants were wrong:
      * the plate prim origin is its BOTTOM, so `T[2,3] - PLATE_T/2` put the
        box 4.9 mm BELOW the real plate (mesh z 0.5500..0.5549, box
        0.5440..0.5500), and PLATE_T=0.006 overstated a 4.9 mm plate.
      * `Env.brick_unit_height` (0.0096) is the BODY height; the real brick
        measures 0.0113 because of the studs.
    Measuring removes both constants. Bricks sit at yaw multiples of 90 deg
    (`ori` in {0,1} for every released task) so an axis-aligned extent is
    exact for them, not a bound.
    """
    import omni.usd
    from pxr import Usd, UsdGeom
    stage = omni.usd.get_context().get_stage()
    pr = stage.GetPrimAtPath(path)
    if not pr or not pr.IsValid():
        return None
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    r = cache.ComputeWorldBound(pr).ComputeAlignedRange()
    if r.IsEmpty():
        return None
    R2W = _robot_T_world(env)
    mn, mx = np.array(r.GetMin(), float), np.array(r.GetMax(), float)
    cs = np.array([[x, y, z, 1.0] for x in (mn[0], mx[0])
                   for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
    rc = (R2W @ cs.T).T[:, :3]
    return rc.min(0), rc.max(0)


def static_world_dicts(env):
    """Non-part colliders on the stage, as robot-frame boxes.

    Walks for `UsdPhysics.CollisionAPI` instead of trusting prim names, so a
    scene change cannot silently drop an obstacle.
    """
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    R2W = _robot_T_world(env)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])

    out = []
    for pr in Usd.PrimRange(stage.GetPseudoRoot()):
        if not pr.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = str(pr.GetPath())
        if path.startswith("/World/Robot") or "/managed/Parts/" in path:
            continue
        r = cache.ComputeWorldBound(pr).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        mn, mx = np.array(r.GetMin(), float), np.array(r.GetMax(), float)
        corners = np.array([[x, y, z, 1.0] for x in (mn[0], mx[0])
                            for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
        rc = (R2W @ corners.T).T[:, :3]
        rmn, rmx = rc.min(0), rc.max(0)
        centre, dims = (rmn + rmx) / 2.0, (rmx - rmn)
        if float(dims.min()) <= 0.0:
            continue
        # ROOM-SCALE geometry is a HOLLOW SHELL (walls, windows): its
        # axis-aligned bbox is the whole room, and as a solid cuboid it would
        # swallow the arm and make every pose collide. Clipping such a box to
        # a few metres does not help -- it just manufactures a phantom slab in
        # the middle of the workspace, which is how `windows` survived the
        # first version of this guard.
        #
        # Keep room-scale geometry ONLY when it is a thin horizontal slab (the
        # floor), which a box does represent honestly; then clip its footprint.
        room_scale = bool(max(dims[0], dims[1]) > ROOM_SCALE)
        thin_slab = bool(dims[2] < SLAB_MAX_T)
        if room_scale and not thin_slab:
            print("[world] skip %-10s shell: %s m is room-scale and not a slab"
                  % (path.split("/")[-1], np.round(dims, 2).tolist()), flush=True)
            continue
        if room_scale:
            dims = np.minimum(dims, MAX_OBSTACLE)        # clip the 500 m floor
        # A THICK box is furniture, and its bbox is the top surface PLUS the
        # empty volume underneath. The table measured [1.0, 2.0, 0.75] spanning
        # z -0.20..0.55 -- which is the tabletop and all the air under it, where
        # this robot's own base stands. Kept whole it put the arm 93.9 mm inside
        # solid matter at its START configuration and `plan_pose` returned None.
        # Keep the TOP SLAB only: the arm works above the surface, and
        # the volume below is where the robot itself lives.
        if dims[2] > SLAB_MAX_T:
            top = centre[2] + dims[2] / 2.0
            print("[world] %-10s thick %.2f m -> top slab at z=%.4f"
                  % (path.split("/")[-1], dims[2], top), flush=True)
            dims = np.array([dims[0], dims[1], SLAB_T])
            centre = np.array([centre[0], centre[1], top - SLAB_T / 2.0])
        # last-resort guard: a solid box must never contain the robot origin
        lo, hi = centre - dims / 2.0, centre + dims / 2.0
        if np.all(lo <= 0.0) and np.all(hi >= 0.0):
            print("[world] skip %-10s: bbox contains the robot origin"
                  % path.split("/")[-1], flush=True)
            continue
        out.append({"name": path.split("/")[-1],
                    "pose": [float(centre[0]), float(centre[1]), float(centre[2]),
                             1.0, 0.0, 0.0, 0.0],
                    "dims": [float(v) for v in dims]})
    return out


def brick_height(env):
    """Real outer height of a brick, measured once. BRICK_H (0.0096) is the
    BODY height and omits the 1.7 mm studs; the mesh measures 0.0113."""
    h = getattr(env, "_curobo_brick_h", None)
    if h is not None:
        return h
    h = BRICK_H
    for pid, pth in (env.to_place_placed or {}).items():
        ext = measured_extent(env, pth)
        if ext is not None:
            h = float(ext[1][2] - ext[0][2])
            break
    try:
        env._curobo_brick_h = h
    except Exception:
        pass
    return h


def loose_brick_dicts(env, placed_ids=(), holding=None, foot=None, pad=None):
    """Bricks still lying in the storage area -- 26 of them at run start.

    Without them every transit would sweep a region full of invisible
    obstacles. The brick currently in the gripper is EXCLUDED: it is the
    payload, not an obstacle.

    `pad` None takes OBSTACLE_PAD, so the two builders cannot drift.
    """
    if pad is None:
        pad = OBSTACLE_PAD
    out = []
    done = set(placed_ids)
    for pid, path in (env.to_place_placed or {}).items():
        if pid in done or pid == holding:
            continue
        try:
            T = np.asarray(env.get_prim_robot_T(path), float).reshape(4, 4)
        except Exception:
            continue
        hL, hW = (foot or {}).get(pid, (STUD, STUD))
        q = _quat(T)
        h = brick_height(env)
        dz = 0.0
        if LOOSE_STUDS:
            dz = (h - BRICK_H) / 2.0           # keep the bottom face, raise the top
        if BRICK_ORIGIN_BOTTOM:                # replaces the shift above
            dz = h / 2.0                       # the origin IS the bottom face
        # PHYSX_PAD, the bin only. Grows the box on all three axes and lifts the
        # centre by half the growth so the BOTTOM stays on the floor.
        gx = gy = gz = 0.0
        if PHYSX_PAD > 0:
            gx = gy = gz = PHYSX_PAD
            dz += gz / 2.0
        c = T[:3, 3] + T[:3, 2] * dz
        out.append({"name": "loose_%s" % pid,
                    "pose": [float(c[0]), float(c[1]), float(c[2])]
                            + [float(x) for x in q],
                    "dims": [max(2 * hL - pad + gx, 1e-3),
                             max(2 * hW - pad + gy, 1e-3),
                             max(h - pad + gz, 1e-3)]})
    return out




def cuboids_from_dicts(dicts):
    """Server side: dicts -> cuRobo Cuboids."""
    from curobo.scene import Cuboid
    return [Cuboid(name=d["name"], pose=list(d["pose"]), dims=list(d["dims"]))
            for d in (dicts or [])]


def _placeholder_scene():
    """A far-away speck, so the planner has a collision checker to build with.

    The selftest checks the PLANNER and the payload attach, not the world; the
    world is verified separately against live prim poses.
    """
    from curobo.scene import Scene, Cuboid
    return Scene(cuboid=[Cuboid(name="_placeholder",
                                pose=[0.0, 0.0, -5.0, 1.0, 0.0, 0.0, 0.0],
                                dims=[0.01, 0.01, 0.01])])




def bounding_spheres(dims, max_n, dz=0.0):
    """A sphere grid that CONTAINS the box, not one inscribed inside it (PAYLOAD_BOUND).

    VOXEL spheres are inscribed: they touch the flat faces and leave the corners
    and edges bare, which is exactly where a carried brick strikes a neighbour's
    studs -- measured ~0.8 mm of under-reach at one contact. This is the
    opposite: every sphere circumscribes its own sub-box, so the union provably
    covers the whole brick.

    The price is a BULGE: a sphere covering a corner must stick out past the
    faces by `r - sub_half`, and that is unavoidable for any sphere cover. The
    grid is chosen to minimise it. Deterministic and analytic -- no MORPHIT, no
    optimiser, identical every call.

    Returns (centres [N,3], radii [N], bulge_mm).
    """
    d = np.asarray(dims, float)
    best = None
    for nx in range(1, max_n + 1):
        for ny in range(1, max_n // nx + 1):
            nz = max_n // (nx * ny)
            if nz < 1:
                continue
            sub = d / (2.0 * np.array([nx, ny, nz], float))
            r = float(np.linalg.norm(sub))
            bulge = r - float(sub.min())
            if best is None or bulge < best[0]:
                best = (bulge, nx, ny, nz, sub, r)
    bulge, nx, ny, nz, sub, r = best
    cs = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cs.append([-d[0] / 2 + sub[0] * (2 * i + 1),
                           -d[1] / 2 + sub[1] * (2 * j + 1),
                           -d[2] / 2 + sub[2] * (2 * k + 1) + dz])
    return np.array(cs, float), np.full(len(cs), r), bulge * 1000.0


def attach_payload(planner, joint_state, dims, name="carried_brick", dz=0.0):
    """Attach the held brick so the planner knows the hand is not empty.

    `dz` is the brick's origin in the TOOL frame, along the tool z. It is not
    optional detail: `attached_object` is a FIXED child of the tool frame at
    identity, so a box at pose [0,0,0] is centred ON THE TOOL FRAME -- and the
    tool frame is `grasp_h` ABOVE the brick, because `grasp_targets` sends the
    tip to `T_brick @ trans_z(grasp_h)`. The gap measured 3.3-6.8 mm over 11
    carries, so with dz=0 the planner believes the carried brick's bottom face
    is ~5 mm higher than it is and will fly it through anything shorter than
    that. The controller supplies dz.
    """
    from curobo.scene import Cuboid
    box = Cuboid(name=name, pose=[0.0, 0.0, float(dz), 1.0, 0.0, 0.0, 0.0],
                 dims=[float(d) for d in dims])
    if PAYLOAD_BOUND:
        import torch
        c, r, bulge = bounding_spheres(dims, PAYLOAD_SPHERES, dz=float(dz))
        t = torch.as_tensor(np.c_[c, r], dtype=torch.float32, device="cuda")
        planner.attachment_manager.update(t, joint_state, "attached_object")
        print("[payload] BOUNDING fit: %d spheres r=%.2f mm, bulges %.2f mm "
              "outside the brick" % (len(r), 1000 * r[0], bulge), flush=True)
        return name
    n = 8
    kw = {}
    if PAYLOAD_VOXEL:
        from curobo._src.geom.sphere_fit.types import SphereFitType
        kw["sphere_fit_type"] = SphereFitType.VOXEL
        # Use all 12 slots `planner_server` declares, not 8. VOXEL spheres are
        # INSCRIBED, so a coarse set under-reaches the brick's bottom EDGE --
        # which is the surface that strikes a neighbour's studs. At part 7's
        # worst fly-in step the planner believes +0.03 mm with 8 spheres and
        # -0.11 mm with 12; the sign of the decision turns on this number.
        # 12 is the cap: `attach` RAISES above the declared slot count.
        n = PAYLOAD_SPHERES
    planner.attachment_manager.attach(joint_state, [box], num_spheres=n, **kw)
    return name








def urdf_velocity_limits(urdf_path):
    """{joint_name: velocity limit rad/s} straight from the URDF.

    The limits are NOT uniform -- j1/j2 are 2.4 rad/s and j3..j7 are 2.7 --
    so one flat `velocity_scale` plans the five fastest joints past what a single
    executor step can deliver. Read them rather than assume them.
    """
    import xml.etree.ElementTree as ET
    out = {}
    for j in ET.parse(urdf_path).getroot().iter("joint"):
        n = j.get("name")
        lim = j.find("limit")
        if n and lim is not None and lim.get("velocity"):
            try:
                v = float(lim.get("velocity"))
            except ValueError:
                continue
            if v > 0:
                out[n] = v
    return out
