"""RECORD_DEMO=1: one episode per brick, for imitation learning (Nov 1).

An episode is one brick: from the start of its pick to the end of its retreat
(or its failure recovery). The planner is the teacher; the episode keeps what
a learned policy would see (robot cameras, joint states) and what it would
output (the commanded joint targets), plus privileged labels (brick pose,
press force, phase) and the result.

Raw format (a converter to LeRobot runs offline, later):
  <root>/ep_<NNNN>_part<k>/meta.json     task, part, arm, size, layer, target
                                          seat pose (robot frame), result, settings
  <root>/ep_<NNNN>_part<k>/low_dim.npz   per recorded step: step, q, q_cmd,
                                          force, brick_T, phase
  <root>/ep_<NNNN>_part<k>/<camera>.mp4  one video per robot camera, one frame
                                          per recorded step
  <root>/index.jsonl                     one line per episode (dir, part, ok, steps)

Units: metres, radians, newtons. Frame: robot base. Joint order: `joint_names`
in meta.json (sim_pick_gate.JOINT_NAMES).

Pure Python (numpy, cv2): no Kit; tested in tests/test_demo_recorder.py.
"""
from __future__ import annotations

import json
import os

import numpy as np

PHASES = ["pick", "carry", "place", "release", "recover"]


class _Cv2Writer:
    """MPEG-4 part 2 through OpenCV (the rec1 codec)."""
    def __init__(self, path, w, h, fps, crf):
        import cv2
        self.w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not self.w.isOpened():
            raise RuntimeError(f"video writer failed for {path}")

    def write(self, rgb):
        self.w.write(rgb[:, :, ::-1])     # RGB -> BGR for cv2

    def release(self):
        self.w.release()


class _H264Writer:
    """H.264 (libx264) through PyAV, constant quality `crf` (18 = visually
    lossless; Nov 14). One encode at a known quality; every frame is written."""
    def __init__(self, path, w, h, fps, crf):
        import av
        if w % 2 or h % 2:
            raise RuntimeError(f"h264 needs an even frame size, got {w}x{h}")
        self.av = av
        self.c = av.open(path, "w")
        self.s = self.c.add_stream("libx264", rate=int(fps))
        self.s.width, self.s.height, self.s.pix_fmt = w, h, "yuv420p"
        self.s.options = {"crf": str(crf), "preset": "veryfast"}

    def write(self, rgb):
        for pkt in self.s.encode(self.av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            self.c.mux(pkt)

    def release(self):
        for pkt in self.s.encode(None):
            self.c.mux(pkt)
        self.c.close()


WRITERS = {"mp4v": _Cv2Writer, "h264": _H264Writer}


class DemoRecorder:
    def __init__(self, root, cams, fps=30, joint_names=None, codec="mp4v", crf=18):
        self.root, self.cams, self.fps = root, list(cams), fps
        self.codec, self.crf = codec, crf
        if codec not in WRITERS:
            raise ValueError(f"unknown codec {codec}")
        self.joint_names = list(joint_names or [])
        os.makedirs(root, exist_ok=True)
        self.n_ep = 0
        self.ep = None

    # ---- episode
    def start(self, meta):
        if self.ep is not None:
            self.end({"ok": False, "stage": "not_closed"})
        d = os.path.join(self.root, f"ep_{self.n_ep:04d}_part{meta.get('part', 'x')}")
        os.makedirs(d, exist_ok=True)
        self.ep = {"dir": d, "meta": dict(meta), "rows": [], "writers": {}, "shape": {},
                   "cam_fail": {c: 0 for c in self.cams}, "phase": 0}
        self.n_ep += 1

    def phase(self, name):
        if self.ep is not None:
            self.ep["phase"] = PHASES.index(name)

    def step(self, k, q, q_cmd, force, brick_T, images, extra=None, arrays=None):
        """One recorded step. images: {camera: HxWx3 (or HxWx4) array or None}.
        extra: optional {name: float} stored per step as `x_<name>` (NaN when missing).
        arrays: optional {name: 1-D array} stored per step as `<name>` (NaN rows when missing)."""
        if self.ep is None:
            return
        e = self.ep
        for name, v in (arrays or {}).items():
            v = np.asarray(v, float).ravel().copy()
            col = e.setdefault("arrays", {}).setdefault(name, [])
            col.extend([np.full(v.shape, np.nan)] * (len(e["rows"]) - len(col)))
            col.append(v)
        for name, v in (extra or {}).items():
            col = e.setdefault("extra", {}).setdefault(name, [])
            col.extend([float("nan")] * (len(e["rows"]) - len(col)))
            col.append(float(v))
        e["rows"].append((int(k), np.asarray(q, float).copy(),
                          np.asarray(q if q_cmd is None else q_cmd, float).copy(),
                          float("nan") if force is None else float(force),
                          np.asarray(brick_T, float).copy(), e["phase"]))
        for c in self.cams:
            img = self._rgb(images.get(c))
            if c not in e["writers"]:
                if img is None:
                    # no frame yet: fix the size from the first good frame;
                    # until then count the miss (the row stays, frames lag)
                    e["cam_fail"][c] += 1
                    continue
                h, w = img.shape[:2]
                wr = WRITERS[self.codec](os.path.join(e["dir"], f"{c}.mp4"), w, h, self.fps, self.crf)
                e["writers"][c], e["shape"][c] = wr, (h, w)
                # pad the frames missed before the first good one (black)
                for _ in range(e["cam_fail"][c]):
                    wr.write(np.zeros((h, w, 3), np.uint8))
            if img is None or img.shape[:2] != e["shape"][c]:
                e["cam_fail"][c] += 1
                img = np.zeros(e["shape"][c] + (3,), np.uint8)
            e["writers"][c].write(img)

    def end(self, result):
        if self.ep is None:
            return None
        e, self.ep = self.ep, None
        for wr in e["writers"].values():
            wr.release()
        n = len(e["rows"])
        if n:
            np.savez_compressed(os.path.join(e["dir"], "low_dim.npz"),
                                step=np.array([r[0] for r in e["rows"]]),
                                q=np.stack([r[1] for r in e["rows"]]),
                                q_cmd=np.stack([r[2] for r in e["rows"]]),
                                force=np.array([r[3] for r in e["rows"]]),
                                brick_T=np.stack([r[4] for r in e["rows"]]),
                                phase=np.array([r[5] for r in e["rows"]], np.int8),
                                **{k: np.stack(v + [np.full(v[0].shape, np.nan)] * (n - len(v)))
                                   for k, v in e.get("arrays", {}).items()},
                                **{f"x_{k}": np.array(v + [float("nan")] * (n - len(v)))
                                   for k, v in e.get("extra", {}).items()})
        meta = dict(e["meta"], **{"result": result, "steps": n, "fps": self.fps,
                                  "cameras": self.cams, "camera_misses": e["cam_fail"],
                                  "video_codec": self.codec,
                                  "phases": PHASES, "joint_names": self.joint_names})
        with open(os.path.join(e["dir"], "meta.json"), "w") as f:
            json.dump(meta, f, indent=1, default=_json_default)
        line = {"dir": os.path.basename(e["dir"]), "part": e["meta"].get("part"),
                "ok": bool(result.get("ok")), "steps": n, "camera_misses": e["cam_fail"]}
        with open(os.path.join(self.root, "index.jsonl"), "a") as f:
            f.write(json.dumps(line) + "\n")
        return e["dir"]

    @staticmethod
    def _rgb(img):
        if img is None:
            return None
        a = np.asarray(img)
        if a.ndim != 3 or a.shape[0] == 0 or a.shape[2] < 3:
            return None
        a = a[:, :, :3]
        if a.dtype != np.uint8:
            a = (np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8) if a.max() <= 1.0 else a.astype(np.uint8)
        return np.ascontiguousarray(a)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)
