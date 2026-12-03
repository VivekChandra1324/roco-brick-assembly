"""Where do the cameras look, and what would a better workspace view be? (Nov 7, 2026)

Offline, no simulator. Robot frame (base `vega_1u`), metres, radians.

Camera model (from robot_assets/DexMate/vega_1u_gripper.usda, read-only):
  headcam is a child of the URDF link `zed_depth_frame`, local translate
  (0, -0.1, 0.05), orient 180 deg about x; focalLength 1.93, horizontalAperture
  2.65 -> fx = fy = 640 * 1.93 / 2.65 = 466.1 px at 640x480, cx 320, cy 240.
  A USD camera looks along its local -Z with +Y up.

Scene (config/user_config.json, memory notes):
  table top z 0.55; plate 32x32 studs (0.256 m) centred (0.42, 0.00), top ~z 0.553;
  bin (Storage_Config) x 0.24..0.66, y -0.45..0.45 on the table.

Arms: the cuRobo collision spheres (run/phase1/curobo/vega_1u.yml) at the joint
values RECORDED in the type2/18 pilot episodes (RECORD_DEMO), so the occlusion
test uses the real motions.

Modes:
  validate   draw the projected plate, bin and arm spheres on real head frames
  sweep      head tilt sweep (head_j1 x head_j3)
  fixed      candidate fixed workspace cameras
Outputs go to OUT (default: ./camera_views_out).
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
URDF = os.path.join(REPO, "robot_assets", "DexMate", "vega_1u_gripper.urdf")
SPHERES_YML = os.path.join(REPO, "run", "phase1", "curobo", "vega_1u.yml")
PILOT = os.path.join(REPO, "run", "tasks", "type2_18", "20261031_1852_record_demo", "demos")
W, H, F = 640, 480, 640 * 1.93 / 2.65
TABLE_Z = 0.55
PLATE_C, PLATE_HALF, PLATE_Z = np.array([0.42, 0.0]), 0.128, 0.5532
BIN_X, BIN_Y = (0.24, 0.66), (-0.45, 0.45)
STUD = 0.008
RES = 224                                  # policy input size (square resize)


# ---------- geometry helpers (pure numpy; tested in tests/test_camera_views.py)
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def look_at(eye, target, up=(0, 0, 1)):
    """4x4 pose of an OpenCV camera (x right, y down, z forward) at eye looking at target."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:                 # looking straight down: pick x = -y_robot
        x = np.array([0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = eye
    return T


def project(T_cam, pts, f=F, w=W, h=H):
    """OpenCV camera pose T_cam (robot frame), points (N,3) -> pixels (N,2), depth (N,)."""
    P = (np.asarray(pts, float) - T_cam[:3, 3]) @ T_cam[:3, :3]
    z = P[:, 2]
    uv = np.full((len(P), 2), np.nan)
    ok = z > 1e-6
    uv[ok, 0] = f * P[ok, 0] / z[ok] + w / 2
    uv[ok, 1] = f * P[ok, 1] / z[ok] + h / 2
    return uv, z


def in_image(uv, w=W, h=H):
    return np.isfinite(uv[:, 0]) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)


def grid(xr, yr, z, n=21):
    xs, ys = np.linspace(*xr, n), np.linspace(*yr, n)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], axis=1)


def brick_pixels(T_cam, centre, f=F, w=W, h=H, size=(2, 1)):
    """Pixel area of a brick's TOP face (size in studs) at `centre`, at full
    resolution and after a square resize to RES x RES."""
    hx, hy = size[0] * STUD / 2, size[1] * STUD / 2
    c = np.asarray(centre, float)
    quad = c + np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]])
    uv, z = project(T_cam, quad, f, w, h)
    if not np.all(z > 0):
        return 0.0, 0.0
    x, y = uv[:, 0], uv[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return area, area * (RES / w) * (RES / h)


def ray_blocked(cam_o, pt, centres, radii, margin=0.0):
    """True if the segment cam_o -> pt passes through any sphere (excluding the
    last 1 cm before the point, so a brick held in the fingers does not count
    as blocking its own seat at contact)."""
    d = pt - cam_o
    L = np.linalg.norm(d)
    d = d / L
    oc = centres - cam_o
    t = np.clip(oc @ d, 0.0, L - 0.01)
    closest = cam_o + t[:, None] * d
    return bool(np.any(np.linalg.norm(centres - closest, axis=1) < radii + margin))


# ---------- robot model (pinocchio) and spheres
def load_robot():
    import pinocchio as pin
    import yaml
    m = pin.buildModelFromUrdf(URDF)
    d = m.createData()
    cfg = yaml.safe_load(open(SPHERES_YML))["kinematics"]["collision_spheres"]
    names = {m.frames[i].name for i in range(m.nframes)}
    sph = []
    for link, lst in cfg.items():
        cand = [link, link.replace("L_ee_link_", "").replace("R_ee_link_", "")]
        fr = next((c for c in cand if c in names), None)
        if fr is None:
            continue
        for s in lst:
            if s["radius"] > 0:
                sph.append((fr, np.array(s["center"], float), float(s["radius"])))
    return m, d, sph


def q_from(m, names, values):
    import pinocchio as pin
    q = pin.neutral(m)
    for n, v in zip(names, values):
        if m.existJointName(n):
            j = m.joints[m.getJointId(n)]
            q[j.idx_q] = v
    return q


def fk(m, d, q):
    import pinocchio as pin
    pin.framesForwardKinematics(m, d, q)


def frame_T(m, d, name):
    T = np.eye(4)
    fid = m.getFrameId(name)
    T[:3, :3] = d.oMf[fid].rotation
    T[:3, 3] = d.oMf[fid].translation
    return T


# The USD's zed_depth_frame has the URDF link's POSITION but not its axes: at
# q = 0 the USD export stores orient wxyz (0.5, -0.5, 0.5, -0.5), while URDF FK
# gives Rz(pi) Rx(pi/2). The fixed correction C = R_fk(q=0)^T R_usd turns the
# URDF frame into the USD frame (checked: the projected arms land on the real
# head images, see `validate`).
_R_USD_ZED_Q0 = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
_C = {}


def _zed_correction(m):
    if "C" not in _C:
        import pinocchio as pin
        d0 = m.createData()
        pin.framesForwardKinematics(m, d0, pin.neutral(m))
        R_fk = d0.oMf[m.getFrameId("zed_depth_frame")].rotation
        _C["C"] = R_fk.T @ _R_USD_ZED_Q0
    return _C["C"]


def head_cam_T(m, d):
    """OpenCV pose of the head camera (robot frame) from the current FK."""
    T_local = np.eye(4)
    T_local[:3, :3] = rot_x(math.pi)
    T_local[:3, 3] = (0.0, -0.1, 0.05)
    T_zed = frame_T(m, d, "zed_depth_frame")
    T_zed[:3, :3] = T_zed[:3, :3] @ _zed_correction(m)
    T_usd = T_zed @ T_local
    T = T_usd.copy()
    T[:3, :3] = T_usd[:3, :3] @ np.diag([1.0, -1.0, -1.0])      # USD (-Z fwd, +Y up) -> OpenCV
    return T


def sphere_world(m, d, sph):
    c, r = [], []
    for fr, cl, rad in sph:
        T = frame_T(m, d, fr)
        c.append(T[:3, :3] @ cl + T[:3, 3])
        r.append(rad)
    return np.array(c), np.array(r)


def episodes():
    eps = []
    for p in sorted(glob.glob(os.path.join(PILOT, "ep_*"))):
        z = np.load(os.path.join(p, "low_dim.npz"))
        meta = json.load(open(os.path.join(p, "meta.json")))
        eps.append(dict(dir=p, q=z["q"], phase=z["phase"], brick=z["brick_T"], meta=meta))
    return eps


# ---------- scoring one camera
def score_camera(cam_fn, m, d, sph, eps, f=F, w=W, h=H, every=3):
    """cam_fn(q) -> OpenCV camera pose. Returns coverage and visibility numbers."""
    names = eps[0]["meta"]["joint_names"]
    q_home = q_from(m, names, eps[0]["q"][0])
    fk(m, d, q_home)
    T = cam_fn()
    plate = grid(PLATE_C[0] + np.array([-1, 1]) * PLATE_HALF, PLATE_C[1] + np.array([-1, 1]) * PLATE_HALF, PLATE_Z)
    binp = grid(BIN_X, BIN_Y, TABLE_Z)
    uvp, _ = project(T, plate, f, w, h)
    uvb, _ = project(T, binp, f, w, h)
    tall = plate.copy(); tall[:, 2] += 0.10                      # top of a 10-layer structure
    uvt, _ = project(T, tall, f, w, h)
    px_c = brick_pixels(T, (PLATE_C[0], PLATE_C[1], PLATE_Z), f, w, h)[1]
    corners = [(PLATE_C[0] + sx * PLATE_HALF, PLATE_C[1] + sy * PLATE_HALF, PLATE_Z) for sx in (-1, 1) for sy in (-1, 1)]
    px_min = min(brick_pixels(T, c, f, w, h)[1] for c in corners)
    view = np.degrees(math.asin(max(-1.0, min(1.0, (T[2, 3] - PLATE_Z) / np.linalg.norm(T[:3, 3] - np.r_[PLATE_C, PLATE_Z])))))
    # seat / pick visibility along the recorded motions (arms as spheres)
    seen = {"pick": [0, 0], "place": [0, 0]}
    for e in eps:
        seat = np.array(e["meta"]["seat_T"])[:3, 3]
        pick = e["brick"][0][:3, 3]
        for i in range(0, len(e["q"]), every):
            ph = e["meta"]["phases"][int(e["phase"][i])]
            if ph not in ("pick", "place"):
                continue
            fk(m, d, q_from(m, names, e["q"][i]))
            Tc = cam_fn()
            C, R = sphere_world(m, d, sph)
            tgt = pick if ph == "pick" else seat
            uv, z = project(Tc, tgt[None], f, w, h)
            vis = bool(in_image(uv, w, h)[0]) and not ray_blocked(Tc[:3, 3], tgt, C, R)
            seen[ph][0] += vis
            seen[ph][1] += 1
    fk(m, d, q_home)
    return dict(plate_in=float(in_image(uvp, w, h).mean()), bin_in=float(in_image(uvb, w, h).mean()),
                tall_in=float(in_image(uvt, w, h).mean()),
                brick2x1_px224_centre=round(px_c, 1), brick2x1_px224_worst=round(px_min, 1),
                elev_deg=round(view, 1), dist_m=round(float(np.linalg.norm(T[:3, 3] - np.r_[PLATE_C, PLATE_Z])), 2),
                pick_visible=round(seen["pick"][0] / max(1, seen["pick"][1]), 2),
                seat_visible_place=round(seen["place"][0] / max(1, seen["place"][1]), 2))


# ---------- drawing (synthetic view: plate, bin, spheres)
def draw_view(T, m, d, sph, path, title, f=F, w=W, h=H, base=None):
    import cv2
    img = base.copy() if base is not None else np.full((h, w, 3), 235, np.uint8)
    def poly(pts, col, thick=2):
        uv, z = project(T, pts, f, w, h)
        if np.all(z > 0):
            cv2.polylines(img, [uv.astype(np.int32)], True, col, thick)
    pc, ph_ = PLATE_C, PLATE_HALF
    poly(np.array([[pc[0]-ph_, pc[1]-ph_, PLATE_Z], [pc[0]+ph_, pc[1]-ph_, PLATE_Z], [pc[0]+ph_, pc[1]+ph_, PLATE_Z], [pc[0]-ph_, pc[1]+ph_, PLATE_Z]]), (0, 140, 0), 2)
    poly(np.array([[BIN_X[0], BIN_Y[0], TABLE_Z], [BIN_X[1], BIN_Y[0], TABLE_Z], [BIN_X[1], BIN_Y[1], TABLE_Z], [BIN_X[0], BIN_Y[1], TABLE_Z]]), (200, 100, 0), 2)
    C, R = sphere_world(m, d, sph)
    uv, z = project(T, C, f, w, h)
    for (u, v), zz, r in zip(uv, z, R):
        if zz > 0 and np.isfinite(u):
            cv2.circle(img, (int(u), int(v)), max(1, int(f * r / zz)), (60, 60, 200), 1)
    cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    cv2.imwrite(path, img)


def main():
    import cv2
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = os.environ.get("OUT", os.path.join(os.getcwd(), "camera_views_out"))
    os.makedirs(out, exist_ok=True)
    m, d, sph = load_robot()
    eps = episodes()
    names = eps[0]["meta"]["joint_names"]
    hj = {n: names.index(n) for n in ("head_j1", "head_j2", "head_j3")}
    print(f"[cam] {len(sph)} arm spheres, {len(eps)} pilot episodes, fx {F:.1f}")

    if mode in ("validate", "all"):
        # 1. frame check: FK of zed_depth_frame at q = 0 vs the USD's exported pose
        import pinocchio as pin
        fk(m, d, pin.neutral(m))
        T0 = frame_T(m, d, "zed_depth_frame")
        print("[cam] zed_depth_frame at q=0:", T0[:3, 3].round(4), "(USD export: -0.0252 0.0250 1.1647)")
        # 2. overlay on real head frames
        for e in eps[:1] + eps[2:3]:
            for i in (int(np.where(e["phase"] == 0)[0][100]), int(np.where(e["phase"] == 2)[0][60])):
                fk(m, d, q_from(m, names, e["q"][i]))
                cap = cv2.VideoCapture(os.path.join(e["dir"], "Head_Camera.mp4"))
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, fr = cap.read()
                draw_view(head_cam_T(m, d), m, d, sph, os.path.join(out, f"validate_{os.path.basename(e['dir'])}_f{i}.png"),
                          "projected: plate green, bin blue, arm spheres red", base=fr if ok else None)
        print("[cam] validation overlays written")

    if mode in ("sweep", "all"):
        rows = []
        home = eps[0]["q"][0].copy()
        for a1 in np.round(np.arange(-0.2, 1.49, 0.1), 2):
            for a3 in np.round(np.arange(-1.3, 1.49, 0.1), 2):
                def cam(a1=a1, a3=a3):
                    return head_cam_T(m, d)
                # set the head joints in every recorded q (the head moves with the robot)
                eps_h = []
                for e in eps:
                    q = e["q"].copy()
                    q[:, hj["head_j1"]] = a1
                    q[:, hj["head_j3"]] = a3
                    eps_h.append(dict(e, q=q))
                q0 = home.copy(); q0[hj["head_j1"]] = a1; q0[hj["head_j3"]] = a3
                fk(m, d, q_from(m, names, q0))
                T = head_cam_T(m, d)
                uv, _ = project(T, grid(PLATE_C[0] + np.array([-1, 1]) * PLATE_HALF, PLATE_C[1] + np.array([-1, 1]) * PLATE_HALF, PLATE_Z))
                if in_image(uv).mean() < 0.5:          # skip views that miss most of the plate
                    rows.append(dict(head_j1=a1, head_j3=a3, plate_in=round(float(in_image(uv).mean()), 2)))
                    continue
                s = score_camera(cam, m, d, sph, eps_h, every=6)
                rows.append(dict(head_j1=a1, head_j3=a3, **s))
        json.dump(rows, open(os.path.join(out, "head_sweep.json"), "w"), indent=1)
        good = [r for r in rows if "bin_in" in r]
        print(f"[cam] head sweep: {len(rows)} poses, {len(good)} see >= 50% of the plate")
        base_q = home.copy()
        fk(m, d, q_from(m, names, base_q))
        print("[cam] current home view:", score_camera(lambda: head_cam_T(m, d), m, d, sph, eps, every=6))

    if mode in ("fixed", "all"):
        tgt = np.array([0.45, 0.0, TABLE_Z])                       # between plate and bin centre
        cands = {
            "front_low   (x1.10 z0.95)": (1.10, 0.0, 0.95),
            "front_mid   (x1.00 z1.15)": (1.00, 0.0, 1.15),
            "front_high  (x0.90 z1.35)": (0.90, 0.0, 1.35),
            "front_left  (x0.95 y+0.55 z1.15)": (0.95, 0.55, 1.15),
            "side_left   (x0.45 y+0.95 z1.10)": (0.45, 0.95, 1.10),
            "overhead    (x0.47 z1.45)": (0.47, 0.0, 1.45),
            "behind_high (x-0.15 z1.55)": (-0.15, 0.0, 1.55),
        }
        rows = []
        for name, eye in cands.items():
            T = look_at(eye, tgt)
            # focal length that just fits the bin (all 4 corners) with 5 % margin
            corners = np.array([[x, y, TABLE_Z] for x in BIN_X for y in BIN_Y])
            P = (corners - T[:3, 3]) @ T[:3, :3]
            f_fit = 0.95 * min((W / 2) / np.max(np.abs(P[:, 0] / P[:, 2])), (H / 2) / np.max(np.abs(P[:, 1] / P[:, 2])))
            for fname, f in (("fx466 (head lens)", F), (f"fx{f_fit:.0f} (fits bin)", f_fit)):
                s = score_camera(lambda T=T: T, m, d, sph, eps, f=f, every=3)
                rows.append(dict(camera=name, lens=fname, **s))
                print(f"[cam] {name:34s} {fname:18s} {s}")
            fk(m, d, q_from(m, names, eps[2]["q"][int(np.where(eps[2]["phase"] == 2)[0][60])]))
            draw_view(T, m, d, sph, os.path.join(out, f"fixed_{name.split()[0]}.png"), name, f=f_fit)
        # plate-focused: aim at the plate centre, lens fitted to the plate plus a
        # 10-layer structure (the place phase; the bin is the wrist camera's job)
        ptgt = np.array([PLATE_C[0], PLATE_C[1], PLATE_Z + 0.03])
        box = np.array([[PLATE_C[0] + sx * PLATE_HALF, PLATE_C[1] + sy * PLATE_HALF, PLATE_Z + dz]
                        for sx in (-1, 1) for sy in (-1, 1) for dz in (0.0, 0.10)])
        for name in ("front_mid   (x1.00 z1.15)", "front_high  (x0.90 z1.35)",
                     "front_left  (x0.95 y+0.55 z1.15)", "side_left   (x0.45 y+0.95 z1.10)"):
            T = look_at(cands[name], ptgt)
            P = (box - T[:3, 3]) @ T[:3, :3]
            f = 0.95 * min((W / 2) / np.max(np.abs(P[:, 0] / P[:, 2])), (H / 2) / np.max(np.abs(P[:, 1] / P[:, 2])))
            s = score_camera(lambda T=T: T, m, d, sph, eps, f=f, every=3)
            hfov = 2 * math.degrees(math.atan(W / 2 / f))
            rows.append(dict(camera="PLATE " + name, lens=f"fx{f:.0f} (fits plate, HFOV {hfov:.0f} deg)", **s))
            print(f"[cam] PLATE {name:28s} fx{f:.0f} HFOV {hfov:.0f}  {s}")
            fk(m, d, q_from(m, names, eps[2]["q"][int(np.where(eps[2]["phase"] == 2)[0][60])]))
            draw_view(T, m, d, sph, os.path.join(out, f"plate_{name.split()[0]}.png"), "PLATE " + name, f=f)
        json.dump(rows, open(os.path.join(out, "fixed_cameras.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
