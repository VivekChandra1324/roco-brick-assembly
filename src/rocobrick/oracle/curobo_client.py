"""Client for the cuRobo planning server (run/phase1/curobo/planner_server.py).

Controller-side only. Standard library only -- it must import cleanly in the
Isaac Sim venv, which has no cuRobo. The learned policy never imports it; it
lives under `oracle/` (the package name for the scripted controller's helpers)
for that reason.

The controller uses plan_transit (every MoveJ). plan() is the older chained
carry+descent+press request, kept but not used by the final pipeline.
Every failure path returns None, so the caller can react to a refusal.
"""
import json
import os
import socket

SOCKET = os.environ.get("CUROBO_SOCKET", "/tmp/curobo_carry.sock")
TIMEOUT = float(os.environ.get("CUROBO_TIMEOUT", "20"))

# Counters, printed by the controller at the end of a run. A mechanism that
# fires zero times looks exactly like one that has no effect, so these are not
# optional.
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
              # the server has no access to the Isaac env, so the world
              # travels with the request as plain dicts
              "world": world or [],
              "payload": ([float(v) for v in payload] if payload else None),
              # the brick origin in the TOOL frame. Without it the payload
              # box sits on the tool frame, ~5 mm above the brick.
              "payload_dz": float(payload_dz)})
    if not r or not r.get("ok"):
        STATS["refused"] += 1
        # Keep the server's reason: a refusal with no reason is not a measurement.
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
    """An optional straight-line pose leg, then an optional flight to a config (MoveJ).

    Returns a list of full joint vectors, or None. Every config has been through
    cuRobo's collision check against `world`, with `payload` (the held brick's
    box) attached to the tool.
    """
    STATS["transit_asked"] = STATS.get("transit_asked", 0) + 1
    r = _rpc({"kind": "transit",
              "joint_names": list(joint_names), "ee": ee,
              "q_start": [float(v) for v in q_start],
              "lock": {k: float(v) for k, v in lock.items()},
              "T_goal": ([float(v) for v in T_goal] if T_goal is not None else None),
              "q_goal": ([float(v) for v in q_goal] if q_goal is not None else None),
              "straight": bool(straight), "axis": axis, "tag": tag,
              # names the IK BRANCH the caller needs to end in
              "q_ref": ([float(v) for v in q_ref] if q_ref is not None else None),
              "world": world or [], "payload": payload,
              # the brick origin in the TOOL frame. Without it the payload
              # box sits on the tool frame, ~5 mm above the brick.
              "payload_dz": float(payload_dz),
              # the leg BEGINS in contact by construction (after a press the
              # fingers are down among the seated bricks)
              "contact_start": bool(contact_start),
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
