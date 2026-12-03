"""One chain of episodes per task: the first pass and its retry runs joined
(Nov 17, 2026).

A task is recorded as a tree of runs. The first pass places the bricks in
order; when a brick fails, a retry run restores the scene saved BEFORE that
brick (snapshots/before_part<K>.json) and tries it again with one method
(`*_r<n>m<k>`, ONLY=K). The method run that succeeds saves snapshots/after.json
and a continuation run (`*_r<n>c`) restores it and places the rest. Every
retry run names its parent in `RESTORE_FROM` (settings.txt).

The chain of a task is the path from the first pass to the best leaf run:
  - from a parent run, only the episodes recorded BEFORE the scene the child
    restored (before brick K: the episodes before the first attempt of K;
    after.json: all episodes of the parent);
  - from the leaf run, all episodes.
Every episode on that path happened in the scene the next one starts from, so
the chain is one consistent history of the task. Episodes off the path (the
failed method runs, the bricks a first pass placed after the failed brick)
are not in the chain.

Method of a run: the settings that differ from the first pass (the recipe),
without the retry bookkeeping. "recipe" = no setting changed (the first pass,
a plain restart, a continuation).

Pure Python: no Kit, no numpy.
"""
from __future__ import annotations

import json
import os
import re
import sys

# settings that only steer the retry machinery or the recording, not the controller
CONTROL_KEYS = {"RESTORE_FROM", "ONLY", "SNAPSHOT_AFTER", "SNAPSHOT", "RETRY_PLAIN", "VIDEO",
                "TASK_MODE", "VIDEO_FULL", "CUROBO_TIMEOUT", "GATE_SCRIPT",
                "RETRY_IDX"}   # Nov 26: the retry index only changes the teacher noise draw (teacher_noise.py)

_SNAP = re.compile(r"before_part(\d+)\.json$")


def parse_settings(text):
    """The `settings:` line of settings.txt -> {KEY: value}."""
    for line in text.splitlines():
        if line.startswith("settings:"):
            out = {}
            for tok in line[len("settings:"):].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    out[k] = v
            return out
    return {}


def restore_ref(settings):
    """RESTORE_FROM -> (task dir, run name, snapshot file name), or None.
    The path is absolute on the VM; only the part after run/tasks/ is used."""
    p = settings.get("RESTORE_FROM")
    if not p:
        return None
    p = p.replace("\\", "/")
    i = p.find("run/tasks/")
    parts = (p[i + len("run/tasks/"):] if i >= 0 else p).split("/")
    if len(parts) < 4 or parts[-2] != "snapshots":
        raise ValueError(f"unexpected RESTORE_FROM {p}")
    return parts[-4], parts[-3], parts[-1]


def snap_part(snap_name):
    """before_part<K>.json -> K; after.json -> None."""
    m = _SNAP.search(snap_name)
    if m:
        return int(m.group(1))
    if snap_name == "after.json":
        return None
    raise ValueError(f"unknown snapshot {snap_name}")


def method_of(settings, recipe):
    """Settings of a run that differ from the recipe, as 'K=V,K=V' (sorted), or 'recipe'."""
    diff = sorted(f"{k}={v}" for k, v in settings.items()
                  if k not in CONTROL_KEYS and recipe.get(k) != v)
    gone = sorted(f"{k}=<unset>" for k in recipe if k not in CONTROL_KEYS and k not in settings)
    return ",".join(diff + gone) or "recipe"


def cut(episodes, snap_name):
    """The episodes of a parent run that happened before the restored scene.
    episodes: [{part, ok, ...}] in recording order."""
    k = snap_part(snap_name)
    if k is None:
        return list(episodes)
    for i, e in enumerate(episodes):
        if e["part"] == k:
            return list(episodes[:i])
    return None                      # brick K was never recorded in this run: cannot cut


def build(runs, first):
    """runs: {name: {"settings": dict, "episodes": [..], "summary": dict or None}};
    first: the name of the first pass. Returns the chain:
      {"runs": [names root..leaf], "steps": [(run, episode)], "leaf": name,
       "problems": [str], "complete": bool or None, "goal": int or None}
    Children are runs whose RESTORE_FROM points into a run of `runs`."""
    kids = {n: [] for n in runs}
    parent = {}
    for n, r in runs.items():
        ref = restore_ref(r["settings"])
        if ref is not None and ref[1] in runs:
            parent[n] = (ref[1], ref[2])
            kids[ref[1]].append(n)
    # every run that descends from the first pass
    reach, todo = [], [first]
    while todo:
        n = todo.pop()
        reach.append(n)
        todo += kids[n]

    def path(leaf):
        p = [leaf]
        while p[-1] != first:
            p.append(parent[p[-1]][0])
        return p[::-1]

    def steps(p):
        out, probs = [], []
        for a, b in zip(p, p[1:] + [None]):
            eps = runs[a]["episodes"]
            if b is not None:
                c = cut(eps, parent[b][1])
                if c is None:
                    probs.append(f"{a}: brick of {parent[b][1]} not recorded, cut impossible")
                    c = []
                eps = c
            out += [(a, e) for e in eps]
        return out, probs

    def score(leaf):
        s = runs[leaf].get("summary") or {}
        comp = s.get("competition") or {}
        st, _ = steps(path(leaf))
        done = {e["part"] for _, e in st if e.get("ok")}
        complete = comp.get("goal_bricks") is not None and comp.get("correct_bricks") == comp.get("goal_bricks")
        failed = sum(1 for _, e in st if not e.get("ok"))
        return (complete, len(done), -failed, comp.get("correct_bricks") or 0, leaf)

    # any run can end the chain (then all its episodes count): in a task that
    # stays incomplete, the first pass often holds more bricks than the
    # branch of a retry that failed
    leaf = max(reach, key=score)
    p = path(leaf)
    st, probs = steps(p)
    comp = (runs[leaf].get("summary") or {}).get("competition") or {}
    goal = comp.get("goal_bricks")
    return {"runs": p, "steps": st, "leaf": leaf, "problems": probs,
            "complete": None if goal is None else comp.get("correct_bricks") == goal,
            "goal": goal, "correct_parts": comp.get("correct_parts")}


def check(chain, snapshots):
    """Consistency of a chain against the saved scenes.
    snapshots: {(run, snapshot name): placed list} for the cuts of the chain.
    The bricks the chain placed before each cut must be the bricks the saved
    scene holds. Returns a list of problems (empty = consistent)."""
    probs = []
    placed = []
    by_run = {}
    for r, e in chain["steps"]:
        by_run.setdefault(r, []).append(e)
    for a in chain["runs"]:
        placed += [e["part"] for e in by_run.get(a, []) if e.get("ok")]
        for (run, snap), want in snapshots.items():
            if run == a:
                if sorted(set(placed)) != sorted(set(want)):
                    probs.append(f"{run}/{snap}: chain placed {sorted(set(placed))}, scene holds {sorted(set(want))}")
    dup = sorted({p for p in placed if placed.count(p) > 1})
    if dup:
        probs.append(f"bricks placed twice in the chain: {dup}")
    cp = chain.get("correct_parts")
    if chain.get("complete") and cp is not None and sorted(set(placed)) != sorted(cp):
        probs.append(f"leaf says complete ({sorted(cp)}) but the chain placed {sorted(set(placed))}")
    return probs


# ---- reading the run folders (file system) ----

def load_run(run_dir, meta_dir=None, dry=False):
    """Episodes of one run (demos/index.jsonl) plus settings, summary and brick
    rows (from meta_dir, default run_dir: the git-tracked run folder).
    dry=True: no episodes on this machine; one stand-in episode per brick row
    that reached the robot (stage not 0_unsupported), to plan the chains."""
    meta_dir = meta_dir or run_dir
    eps = []
    idx = os.path.join(run_dir, "demos", "index.jsonl")
    if os.path.exists(idx) and not dry:
        for line in open(idx):
            line = line.strip()
            if line:
                eps.append(json.loads(line))
    st = os.path.join(meta_dir, "settings.txt")
    settings = parse_settings(open(st).read()) if os.path.exists(st) else None
    summary, rows = None, []
    for f in sorted(os.listdir(meta_dir)) if os.path.isdir(meta_dir) else []:
        if f.startswith("place_") and f.endswith(".json"):
            try:
                d = json.load(open(os.path.join(meta_dir, f)))
                summary, rows = d.get("summary"), d.get("rows") or []
            except (OSError, ValueError):
                pass
    if dry:
        eps = [{"part": r["part"], "ok": bool(r.get("ok")), "dir": None}
               for r in rows if r.get("stage") != "0_unsupported"]
    return {"dir": run_dir, "meta_dir": meta_dir, "settings": settings, "episodes": eps,
            "summary": summary, "rows": rows}


def flags(row):
    """Mechanisms that fired inside one brick (a row of place_*.json)."""
    out = []
    for k, name in (("bin_rescue", "bin_rescue"), ("flip_used", "carry_flip"),
                    ("top_press", "top_press"), ("support_hold", "support_hold")):
        v = row.get(k)
        if isinstance(v, dict):
            v = v.get("on", v.get("used", bool(v)))
        if v:
            out.append(name)
    return out


def task_chain(task_dirs, first_label, retry_labels=None, meta_task_dir=None, dry=False):
    """Chain of one task. task_dirs: folders run/tasks/<task> that hold run
    folders with demos (several roots are allowed: e.g. rec1 and its retries
    unpacked apart). Runs named *_<first_label> are first passes; retry runs
    are kept when their name holds one of retry_labels (default first_label+'rt').
    Returns None when the task has no first pass with episodes."""
    retry_labels = retry_labels or [first_label + "rt"]
    runs = {}
    for td in task_dirs:
        if not os.path.isdir(td):
            continue
        for n in sorted(os.listdir(td)):
            d = os.path.join(td, n)
            if not os.path.isdir(d):
                continue
            is_first = n.endswith("_" + first_label)
            is_retry = any(f"_{l}_" in n or n.endswith(f"_{l}") for l in retry_labels) and not is_first
            if not (is_first or is_retry):
                continue
            md = os.path.join(meta_task_dir, n) if meta_task_dir else d
            r = load_run(d, md if os.path.isdir(md) else d, dry)
            if r["settings"] is None:
                continue
            if n in runs and not r["episodes"]:
                continue
            runs[n] = r
    firsts = sorted(n for n in runs if n.endswith("_" + first_label) and runs[n]["episodes"])
    if not firsts:
        return None
    # several first passes (a run cut by a preemption and started again): the
    # one the retries descend from, else the latest
    best = None
    for f in firsts:
        c = build(runs, f)
        key = (bool(c["complete"]), len({e["part"] for _, e in c["steps"] if e.get("ok")}), f)
        if best is None or key > best[0]:
            best = (key, c)
    chain = best[1]
    recipe = runs[chain["runs"][0]]["settings"]
    chain["method"] = {n: method_of(runs[n]["settings"], recipe) for n in chain["runs"]}
    chain["recipe"] = recipe
    chain["first_passes"] = firsts
    snaps = {}
    for a, b in zip(chain["runs"], chain["runs"][1:]):
        snap = restore_ref(runs[b]["settings"])[2]
        f = os.path.join(runs[a]["meta_dir"], "snapshots", snap)
        try:
            snaps[(a, snap)] = json.load(open(f)).get("placed") or []
        except (OSError, ValueError):
            chain["problems"].append(f"{a}/{snap}: snapshot not readable")
    chain["problems"] += check(chain, snaps)
    chain["checked_cuts"] = len(snaps)
    chain["run_info"] = runs
    return chain


def main(argv=None):
    """episode_chain.py <label> [<tasks root>] [--retry-labels a,b] [--list]
    Prints the chain of every task (runs, bricks, methods, problems); with
    --list only the run folders and episode folders of the chains (for tar:
    the files a conversion needs: demos/index.jsonl, the episode folders,
    settings.txt, place_*.json and the snapshots of the cuts). Read-only."""
    import argparse
    import glob
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("root", nargs="?", default="run/tasks")
    ap.add_argument("--retry-labels")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    rl = a.retry_labels.split(",") if a.retry_labels else None
    n_t = n_c = n_e = 0
    for td in sorted(glob.glob(os.path.join(a.root, "type2_*"))):
        c = task_chain([td], a.label, rl)
        if c is None:
            continue
        n_t += 1
        n_c += bool(c["complete"])
        n_e += len(c["steps"])
        if a.list:
            for r in c["runs"]:
                d = c["run_info"][r]["dir"]
                for f in ["settings.txt", "demos/index.jsonl"] + sorted(
                        os.path.relpath(p, d) for p in glob.glob(os.path.join(d, "place_*.json"))):
                    print(os.path.join(d, f))
            for a_, b_ in zip(c["runs"], c["runs"][1:]):
                print(os.path.join(c["run_info"][a_]["dir"], "snapshots", restore_ref(c["run_info"][b_]["settings"])[2]))
            for r, e in c["steps"]:
                print(os.path.join(c["run_info"][r]["dir"], "demos", e["dir"]))
        else:
            ok = sum(1 for _, e in c["steps"] if e.get("ok"))
            print(f"{os.path.basename(td)}: {'complete' if c['complete'] else 'incomplete'}, {ok} placed of "
                  f"{c['goal']}, {len(c['steps'])} episodes, runs {len(c['runs'])}, cuts checked "
                  f"{c['checked_cuts']}, methods {sorted(set(c['method'].values()))}, problems {c['problems'] or 'none'}")
    if not n_t:
        print(f"REFUSING: no task with a first pass labelled {a.label} and episodes under {a.root}")
        sys.exit(2)
    if not a.list:
        print(f"tasks {n_t}, complete {n_c}, chain episodes {n_e}")


if __name__ == "__main__":
    main()
