#!/usr/bin/env python3
"""Summary of policy evaluation runs (run/phase1/eval_policies.sh).

    python run/phase1/eval_summary.py [--tasks-root run/tasks] [--prefix ev_] [--out file.md]

A run is run/tasks/<task>/<stamp>_<label> with label <prefix><checkpoint>_s<seed> (e.g. ev_act50k_s11). Per brick
the run's place_*.json row: ok, and rec["policy"] (end reason, tip-to-seat at the end). Per checkpoint:
  bricks ok / tried (per-brick success), structures complete (all bricks ok), bricks before the first failure,
  the competition score of the run (INDEX.md "competition a/b"), policy end reasons, median sideways
  tip-to-seat error at the end of Segment B; the spread is shown per seed. Only finished runs (with a
  place_*.json) count; the title line says how many were found.
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict


def run_rows(run_dir):
    f = glob.glob(os.path.join(run_dir, "place_*.json"))
    if not f:
        return None
    j = json.load(open(f[0]))
    return j.get("rows", j) if isinstance(j, dict) else j


def competition(task_dir, stamp_label):
    idx = os.path.join(task_dir, "INDEX.md")
    if not os.path.exists(idx):
        return None
    stamp, label = stamp_label.split("_", 2)[0] + "_" + stamp_label.split("_", 2)[1], stamp_label.split("_", 2)[2]
    for line in open(idx, encoding="utf-8"):
        c = [x.strip() for x in line.split("|")]
        if len(c) > 5 and c[1] == stamp and c[2] == label:
            m = re.search(r"competition (\d+)/(\d+)", c[4])
            return (int(m.group(1)), int(m.group(2))) if m else None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-root", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tasks"))
    ap.add_argument("--prefix", default="ev_")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    by_ck = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(a.tasks_root, "*", f"*_{a.prefix}*"))):
        name = os.path.basename(d)
        m = re.match(rf"^(\d{{8}}_\d{{4}})_{re.escape(a.prefix)}(.+)_s(\d+)$", name)
        if not m:
            continue
        rows = run_rows(d)
        if rows is None:
            continue
        task = os.path.basename(os.path.dirname(d))
        by_ck[m.group(2)].append({"task": task, "seed": int(m.group(3)), "rows": rows,
                                  "comp": competition(os.path.dirname(d), name)})
    out = [f"# Policy evaluation ({sum(len(v) for v in by_ck.values())} runs)", ""]
    out.append("| checkpoint | runs | bricks ok / tried | per-brick | structures complete | bricks before 1st fail "
               "(mean) | competition (mean %) | per seed: per-brick | policy ends | sideways mm at end (median) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    detail = []
    for ck in sorted(by_ck):
        runs = by_ck[ck]
        tried = ok = full = 0
        before, comp, ends, side = [], [], defaultdict(int), []
        seed_rate = defaultdict(lambda: [0, 0])
        for r in runs:
            # a failed attempt that was retried (older runs) is not a brick of its own: the retry row counts
            rows = [x for x in r["rows"] if "part" in x and not x.get("retried")]
            n_ok = sum(1 for x in rows if x.get("ok"))
            tried += len(rows)
            ok += n_ok
            full += int(len(rows) > 0 and n_ok == len(rows) and (r["comp"] is None or r["comp"][0] == r["comp"][1]))
            first = next((i for i, x in enumerate(rows) if not x.get("ok")), len(rows))
            before.append(first)
            if r["comp"]:
                comp.append(100.0 * r["comp"][0] / r["comp"][1])
            seed_rate[r["seed"]][0] += n_ok
            seed_rate[r["seed"]][1] += len(rows)
            for x in rows:
                p = x.get("policy") or {}
                ends[p.get("end", "none" if p.get("used", True) else "not used")] += 1
                e = p.get("end_tip_to_seat_mm")
                if e:
                    side.append((e[0] ** 2 + e[1] ** 2) ** 0.5)
            detail.append(f"| {ck} | {r['task']} | {r['seed']} | {n_ok}/{len(rows)} | {first} | "
                          f"{'%d/%d' % r['comp'] if r['comp'] else '-'} |")
        ps = ", ".join(f"s{s}: {v[0]}/{v[1]}" for s, v in sorted(seed_rate.items()))
        comp_s = f"{st.mean(comp):.1f}" if comp else "-"
        ends_s = ", ".join(f"{k} {v}" for k, v in sorted(ends.items())) if side else "-"
        side_s = f"{st.median(side):.1f}" if side else "-"
        out.append(f"| {ck} | {len(runs)} | {ok}/{tried} | {100.0 * ok / max(tried, 1):.1f} % | {full}/{len(runs)} | "
                   f"{st.mean(before):.1f} | {comp_s} | {ps} | {ends_s} | {side_s} |")
    out += ["", "| checkpoint | task | seed | bricks ok | before 1st fail | competition |", "|---|---|---|---|---|---|"]
    out += detail
    text = "\n".join(out)
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
