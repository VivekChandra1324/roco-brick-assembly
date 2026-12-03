"""Client for the cuRobo planning server (SS162).

OFFLINE / ORACLE-SIDE ONLY. Standard library only -- it must import cleanly in
the Isaac Sim venv, which has no cuRobo. The shipped policy must never import
this module; it lives under `oracle/` for that reason.

Every failure path returns None so the caller falls back to the existing
joint-linear carry. The server refuses a plan unless the chained carry+descent
AND the press all solve, so `plan()` returning a result means the whole
operation is usable.
"""
import json
import os
import socket

SOCKET = os.environ.get("CUROBO_SOCKET", "/tmp/curobo_carry.sock")
TIMEOUT = float(os.environ.get("CUROBO_TIMEOUT", "20"))

# Counters, printed by the oracle at the end of a run. A lever that fires zero
# times looks exactly like a clean null (SS123), so these are not optional.
STATS = {"asked": 0, "planned": 0, "refused": 0, "unreachable": 0}


def _rpc(payload):
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(TIMEOUT)
        s.connect(SOCKET)
    except OSError:
        STATS["unreachable"] += 1
        return None
    try:
        with s, s.makefile("rwb") as f:
            f.write((json.dumps(payload) + "\n").encode())
            f.flush()
            line = f.readline()
        return json.loads(line) if line else None
    except (OSError, ValueError):
        STATS["unreachable"] += 1
        return None


def available():
    r = _rpc({"cmd": "ping"})
    return bool(r and r.get("ok"))




def plan(joint_names, ee, q_start, lock, T_pre, T_seat, T_press, drop,
         q_ref=None, world=None, payload=None, payload_dz=0.0):
    """Chained carry+descent+press, or None.

    q_start / the returned configs are full vectors in `joint_names` order.
    T_seat / T_press are 4x4 row-major, flattened to 16 floats.
    Returns (approach, descent, q_press) or None.
    """
    STATS["asked"] += 1
    r = _rpc({"joint_names": list(joint_names), "ee": ee,
              "q_start": [float(v) for v in q_start],
              "lock": {k: float(v) for k, v in lock.items()},
              "T_pre": [float(v) for v in T_pre],
              "T_seat": [float(v) for v in T_seat],
              "T_press": [float(v) for v in T_press],
              "drop": float(drop),
              "q_ref": ([float(v) for v in q_ref] if q_ref is not None else None),
              # §182: the server has no access to the Isaac env, so the world
              # travels with the request as plain dicts.
              "world": world or [],
              "payload": ([float(v) for v in payload] if payload else None),
              # SS289: the brick origin in the TOOL frame. Without it the
              # payload box sits on the tool frame, ~5 mm above the brick.
              "payload_dz": float(payload_dz)})
    if not r or not r.get("ok"):
        STATS["refused"] += 1
        # The server always says WHY it refused, and this discarded it: 8 of 15
        # refusals on type2/44 left no trace on either side, because the only
        # refusal paths that print are the two in `handle`. A refusal with no
        # reason is not a measurement.
        why = (r or {}).get("why") or "no reply from the server"
        STATS.setdefault("why", {})
        STATS["why"][why] = STATS["why"].get(why, 0) + 1
        print("[curobo] refused: %s" % why, flush=True)
        return None
    STATS["planned"] += 1
    return r.get("approach") or [], r.get("descent") or [], r.get("press")


def plan_transit(joint_names, ee, q_start, lock, T_goal=None, q_goal=None,
                 straight=True, axis="z", world=None, payload=None, tag="?",
                 q_ref=None, contact_start=False, payload_dz=0.0):
    """A1/B4: a straight-line pose leg, then an optional flight to a config.

    Returns a list of full joint vectors, or None. Unlike the oracle's own
    `_upright_carry_path`, every config here has been through cuRobo's collision
    check -- SS257 measured that an unvalidated straight line costs 20 points.
    """
    STATS["transit_asked"] = STATS.get("transit_asked", 0) + 1
    r = _rpc({"kind": "transit",
              "joint_names": list(joint_names), "ee": ee,
              "q_start": [float(v) for v in q_start],
              "lock": {k: float(v) for k, v in lock.items()},
              "T_goal": ([float(v) for v in T_goal] if T_goal is not None else None),
              "q_goal": ([float(v) for v in q_goal] if q_goal is not None else None),
              "straight": bool(straight), "axis": axis, "tag": tag,
              # SS262: names the IK BRANCH the caller needs to end in.
              "q_ref": ([float(v) for v in q_ref] if q_ref is not None else None),
              "world": world or [], "payload": payload,
              # SS289: the brick origin in the TOOL frame. Without it the
              # payload box sits on the tool frame, ~5 mm above the brick.
              "payload_dz": float(payload_dz),
              # the leg BEGINS in contact by construction (B4: the press has
              # driven the fingers down among the seated bricks)
              "contact_start": bool(contact_start),
              # the place request's fields, unused here but the server reads
              # `ee`/`lock` from the same envelope
              })
    if not r or not r.get("ok"):
        why = (r or {}).get("why") or "no reply from the server"
        STATS.setdefault("transit_why", {})
        STATS["transit_why"][why] = STATS["transit_why"].get(why, 0) + 1
        print("[curobo] transit %s refused: %s" % (tag, why), flush=True)
        return None
    STATS["transit_ok"] = STATS.get("transit_ok", 0) + 1
    return r.get("path") or None




def summary():
    head = ("[curobo] asked %d, planned %d, refused %d, server unreachable %d"
            % (STATS["asked"], STATS["planned"], STATS["refused"],
               STATS["unreachable"]))
    for why, n in sorted(STATS.get("why", {}).items(), key=lambda kv: -kv[1]):
        head += "\n[curobo]   refused x%-3d %s" % (n, why)
    return head
