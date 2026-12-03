"""The guarded press: align, then press with a bounded force (pure, no Kit).

Measured Oct 1 (probe, type2/44, 0.1 mm steps, BrickSim's own pair numbers):
  * on the true seat every brick snaps after 0-0.1 mm, at 0.5-1.1 N;
  * a brick 4 mm off sits ON the studs: BrickSim's position_error stays at
    4.0 mm while the force climbs to 2-7 N, and it never snaps. The planar
    gate is 2 mm, so no force can fix a lateral error;
  * the brick starts to slip in the jaws at about 2 N (jaws hold by friction,
    Max_Force 0.1). The snap gate needs >= 1 N.
So: (1) touch down lightly, (2) measure the brick's lateral error to its
seat in the PLATE frame and shift the hand to cancel it, (3) press with an
admittance law that holds the force near F_TARGET (1.5 N, the old baseline's
PRESS_SERVO_N) -- inside the 1-2 N window.

The arm is a stiff position-controlled robot, so force control is done the
industrial way: an admittance law turns the force error into a small motion of
the commanded tip height (no joint-torque control).
"""
from __future__ import annotations

import numpy as np

F_TARGET = 1.5        # N: >= 1 N (snap gate), below ~2 N (slip in the jaws)
V_DOWN = 0.002        # m/s: approach speed while the force is below target
K_ADMIT = 0.002       # m/s per N: back-off rate above target
V_UP = 0.002          # m/s: fastest back-off
ALIGN_TOL = 0.0005    # m: lateral error that triggers a re-alignment
ALIGN_LIFT = 0.0015   # m: lift before a lateral correction
ALIGN_TRIES = 3


def place_tilt_rejected(tilt_deg, max_deg):
    """PLACE_TILT_MAX_DEG (Nov 26): a placed brick tilted more than max_deg from vertical at the
    end of its press counts as failed; max_deg <= 0 = off."""
    if max_deg <= 0 or tilt_deg is None:
        return False
    return float(tilt_deg) > max_deg
# guarded_steps (Oct 1): quick steps as the old press, with a force cap and a
# jam guard. A slow push lets a tall stack yield (type2/143 part 9: 0.91 N
# after 6 mm at 2 mm/s; one quick 0.5 mm step snapped it in the old run).
STEP_M = 0.0005       # m per step
STEP_RAMP = 3         # physics steps to make one step (0.5 mm in 0.05 s = 10 mm/s)
STEP_PERIOD = 9       # physics steps per step incl. the dwell
F_CAP = 3.0           # N: no deeper step above this (slip starts ~2 N)
JAM_MM = 3.0          # mm: placed bricks pushed this far = a jam, stop going deeper
# grip servo during the press (the old baseline's PRESS_SERVO_N cell): jaws
# commanded shut, the gripper drive's maxForce raised 0.03 per step while the
# press force is under F_TARGET, capped at 0.5. Measured Oct 1: layer-1 bricks
# sit on 4-9 stud-hole pairs, so the press force spreads and no pair reached
# the 1 N gate before the brick slipped in a jaw held at the stock 0.1.
GRIP_STEP = 0.03
GRIP_MAX = 0.5


def admittance_step(z_off, F, dt, f_target=F_TARGET, v_down=V_DOWN, k=K_ADMIT,
                    v_up=V_UP, z_min=-0.003, z_max=0.006):
    """New commanded depth below the seat (m, positive = down).
    Below target: move down at v_down. Above: move up at k*(F - target),
    at most v_up. Clamped to [z_min, z_max]."""
    if F < f_target:
        dz = v_down * dt
    else:
        dz = -min(k * (F - f_target), v_up) * dt
    return float(np.clip(z_off + dz, z_min, z_max))


def lateral_error(T_seat, T_brick):
    """The brick's in-plane error to its seat, as a WORLD vector (m), and
    its size. Measured in the seat (plate) frame, so a turned plate is
    handled; the out-of-plane part is dropped."""
    rel = np.linalg.inv(np.asarray(T_seat, float)) @ np.asarray(T_brick, float)
    e_local = np.array([rel[0, 3], rel[1, 3], 0.0])
    e_world = np.asarray(T_seat, float)[:3, :3] @ e_local
    return e_world, float(np.linalg.norm(e_local[:2]))
