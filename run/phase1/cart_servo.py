#!/usr/bin/env python3
"""MoveL: the Cartesian straight-line servo (docs/how_it_works.md).

One arm, seven joints, a 6-D task (tip position + orientation). The tip follows
a straight line p(s) = p0 + s (p1 - p0), s in [0, 1], at a fixed orientation R.
Every control step, from the MEASURED configuration q:

    e     = [ p(s) - p_m ;  log(R R_m^T) ]                    (6-vector, world frame)
    q_dot = J^T (J J^T + lambda^2 I)^-1 (K e)  +  (I - J^+ J) k_n grad H(q)

  * lambda^2 = 0 when sigma_min(J) >= EPS, else LAMBDA_MAX^2 (1 - sigma_min/EPS)^2
    (Nakamura-Hanafusa / Chiaverini: exact away from a singularity, bounded near one)
  * H(q) = sum_i log(u_i (1 - u_i)), u_i the joint's position in its range: a
    joint-limit barrier in the null space (7 joints, 6-D task: one dimension).
    Zero pull at mid-range, unbounded near a stop. (The quadratic mid-range
    pull is kept as NULL_MODE="mid"; it let 3 of 87 lifts touch the 2 % rule.)
  * W = diag(1, 1, w_z, 1, 1, 1) optionally weights vertical tracking (the press)
  * the target point advances along the line only while the tracking error is
    below TRACK_ADVANCE (a carrot that waits for the arm)

Rules checked EVERY step (the maps' own rules, so a line that fails here is a
real discrepancy with the maps, not luck):
  * every joint >= MARGIN_FRAC of its range from a stop
  * |elbow j4| >= ELBOW_MIN rad
  * over every STEP_M (10 mm) of tip travel no joint moved more than JUMP_MAX
  * at the end: tip within END_POS (1 mm) and END_ROT (1 deg) of p1, R
A violated rule STOPS the line and returns the reason and where it happened --
it never pushes through.

This module is pure: it needs a Robot_Pin (Pinocchio) for FK and Jacobians and
integrates q itself in `run_line` (kinematic, offline). The simulator executor
calls `servo_step` with the measured q each physics step instead.
"""
from __future__ import annotations

import math

import numpy as np

EPS = 0.02            # sigma_min below which damping starts
LAMBDA_MAX = 0.05     # damping at a full singularity
K_POS = 10.0          # 1/s
K_ROT = 10.0          # 1/s
K_NULL = 0.1          # null-space gain (Sep 30: 0.05, 0.1, 0.2 all pass the gate; 0.5 made a jump)
NULL_MODE = "barrier"  # "barrier" (default, Sep 30: fixed 3 of 3 margin stops) or "mid"
QDOT_MAX = 1.2        # rad/s, the executor cap used everywhere in this project
MARGIN_FRAC = 0.02
ELBOW_MIN = 0.35
JUMP_MAX = 0.30
STEP_M = 0.010
END_POS = 0.001
END_ROT = math.radians(1.0)
TRACK_ADVANCE = 0.003  # m: the carrot waits while the tip lags more than this


# ------------------------------------------------------------------ math
def damping(sigma_min, eps=EPS, lam_max=LAMBDA_MAX):
    """lambda^2 from the smallest singular value (Chiaverini's schedule)."""
    if sigma_min >= eps:
        return 0.0
    return lam_max ** 2 * (1.0 - sigma_min / eps) ** 2


def dls_inverse(J, W=None):
    """Damped least-squares inverse of a 6xn Jacobian, optionally task-weighted.
    Returns (J_dls (n x 6), sigma_min, lambda^2)."""
    Jw = J if W is None else W @ J
    s = np.linalg.svd(Jw, compute_uv=False)
    smin = float(s[-1]) if len(s) else 0.0
    lam2 = damping(smin)
    Jd = Jw.T @ np.linalg.inv(Jw @ Jw.T + lam2 * np.eye(Jw.shape[0]))
    if W is not None:
        Jd = Jd @ W                     # q_dot = (WJ)^+ W e
    return Jd, smin, lam2


def null_projector(J):
    """I - J^+ J with the exact pseudo-inverse (the projector must be exact
    even when the task inverse is damped)."""
    return np.eye(J.shape[1]) - np.linalg.pinv(J) @ J


def grad_mid(q, lo, hi):
    """Gradient of H(q) = -sum ((q - mid)/range)^2: points toward mid-range."""
    rng = hi - lo
    return -2.0 * (q - (lo + hi) / 2.0) / rng ** 2


def grad_barrier(q, lo, hi):
    """Gradient of H(q) = sum_i log(u_i (1 - u_i)), u_i = (q_i - lo_i) / range_i:
    a joint-limit barrier. Zero at mid-range like grad_mid, but it grows without
    bound near a stop, so the null space pushes hardest exactly where the
    margin is thinnest (the quadratic pull is weakest there)."""
    rng = hi - lo
    u = np.clip((q - lo) / rng, 1e-6, 1 - 1e-6)
    return (1.0 / u - 1.0 / (1.0 - u)) / rng


def rot_log(R):
    """Rotation vector (axis * angle) of a rotation matrix."""
    c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    if abs(a - math.pi) < 1e-6:        # 180 deg: take the axis from the diagonal
        ax = np.sqrt(np.clip((np.diag(R) + 1.0) / 2.0, 0.0, None))
        return a * ax
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(a))
    return a * w


def pose_error(p_target, R_target, T_meas):
    """6-vector [position error; rotation-vector error], world frame."""
    return np.concatenate([p_target - T_meas[:3, 3], rot_log(R_target @ T_meas[:3, :3].T)])


# ------------------------------------------------------------------ robot
class ArmModel:
    """The arm's joints, limits and the tip frame, on a Robot_Pin."""

    def __init__(self, robot, ee, arm_joint_names):
        import pinocchio as pin
        self.pin = pin
        self.r = robot
        self.m = robot.pin_model
        self.d = robot.pin_data
        self.ee = ee
        self.fid = self.m.getFrameId(ee)
        self.iq = [self.m.joints[self.m.getJointId(n)].idx_q for n in arm_joint_names]
        self.iv = [self.m.joints[self.m.getJointId(n)].idx_v for n in arm_joint_names]
        self.lo = np.array(self.m.lowerPositionLimit[self.iq])
        self.hi = np.array(self.m.upperPositionLimit[self.iq])

    def fk_jac(self, qfull):
        pin = self.pin
        pin.computeJointJacobians(self.m, self.d, qfull)
        pin.updateFramePlacements(self.m, self.d)
        T = self.d.oMf[self.fid].homogeneous.copy()
        J = pin.getFrameJacobian(self.m, self.d, self.fid, pin.LOCAL_WORLD_ALIGNED)[:, self.iv]
        return T, J


def servo_step(arm, qfull, p_target, R_target, w_z=1.0):
    """One control step: returns (q_dot for the arm joints, e, sigma_min, lambda^2)."""
    T, J = arm.fk_jac(qfull)
    e = pose_error(p_target, R_target, T)
    K = np.array([K_POS] * 3 + [K_ROT] * 3)
    W = None if w_z == 1.0 else np.diag([1, 1, w_z, 1, 1, 1])
    Jd, smin, lam2 = dls_inverse(J, W)
    qa = qfull[arm.iq]
    g = grad_barrier(qa, arm.lo, arm.hi) if NULL_MODE == "barrier" else grad_mid(qa, arm.lo, arm.hi)
    qdot = Jd @ (K * e) + null_projector(J) @ (K_NULL * g)
    peak = np.abs(qdot).max()
    if peak > QDOT_MAX:
        qdot *= QDOT_MAX / peak
    return qdot, e, smin, lam2


def check_rules(arm, qa, q_checkpoint, travelled_since_cp):
    """The per-step rules. Returns '' or the name of the rule that failed."""
    rng = arm.hi - arm.lo
    if (np.minimum(qa - arm.lo, arm.hi - qa) < MARGIN_FRAC * rng).any():
        return "margin"
    if abs(qa[3]) < ELBOW_MIN:
        return "elbow"
    if travelled_since_cp >= STEP_M - 1e-9 and np.abs(qa - q_checkpoint).max() > JUMP_MAX:
        return "jump"
    return ""


def run_line(arm, qfull0, p1, R=None, v=0.05, dt=1.0 / 60.0, w_z=1.0, max_steps=6000):
    """Kinematic MoveL from the current tip pose to p1 at fixed orientation R
    (default: the start orientation). Integrates q exactly (offline).

    Returns dict(ok, reason, s, steps, q_end, max_track_err, max_rot_err,
    min_margin, min_sigma, path)."""
    q = qfull0.copy()
    T0, _ = arm.fk_jac(q)
    p0 = T0[:3, 3].copy()
    R = T0[:3, :3].copy() if R is None else R
    L = float(np.linalg.norm(p1 - p0))
    s = 0.0
    qa_cp = q[arm.iq].copy()
    p_cp = p0.copy()
    out = dict(ok=False, reason="", s=0.0, steps=0, max_track_err=0.0, max_rot_err=0.0,
               min_margin=1.0, min_sigma=1e9, path=[q[arm.iq].copy()])
    for k in range(max_steps):
        target = p0 + s * (p1 - p0)
        qdot, e, smin, _ = servo_step(arm, q, target, R, w_z)
        q[arm.iq] = q[arm.iq] + qdot * dt
        T, _ = arm.fk_jac(q)
        qa = q[arm.iq]
        pos_err = float(np.linalg.norm(target - T[:3, 3]))
        # line deviation: distance from the tip to the LINE (not to the carrot)
        d = T[:3, 3] - p0
        u = (p1 - p0) / L if L > 0 else np.zeros(3)
        dev = float(np.linalg.norm(d - np.dot(d, u) * u)) if L > 0 else pos_err
        rot_err = float(np.linalg.norm(rot_log(R @ T[:3, :3].T)))
        out["max_track_err"] = max(out["max_track_err"], dev)
        out["max_rot_err"] = max(out["max_rot_err"], rot_err)
        rng = arm.hi - arm.lo
        out["min_margin"] = min(out["min_margin"], float((np.minimum(qa - arm.lo, arm.hi - qa) / rng).min()))
        out["min_sigma"] = min(out["min_sigma"], smin)
        travelled = float(np.linalg.norm(T[:3, 3] - p_cp))
        why = check_rules(arm, qa, qa_cp, travelled)
        if why:
            out.update(reason=why, s=s, steps=k + 1, q_end=q.copy())
            return out
        if travelled >= STEP_M:
            qa_cp, p_cp = qa.copy(), T[:3, 3].copy()
            out["path"].append(qa.copy())
        if pos_err < TRACK_ADVANCE and L > 0:
            s = min(1.0, s + v * dt / L)
        if s >= 1.0 and pos_err <= END_POS and rot_err <= END_ROT:
            out.update(ok=True, s=1.0, steps=k + 1, q_end=q.copy())
            return out
    out.update(reason="timeout", s=s, steps=max_steps, q_end=q.copy())
    return out
