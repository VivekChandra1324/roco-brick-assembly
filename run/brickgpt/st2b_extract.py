#!/usr/bin/env python3
"""StableText2Brick -> one compact JSONL row per structure, plus statistics (Nov 26, 2026). OFFLINE.

    uv run --no-project --with pyarrow python run/brickgpt/st2b_extract.py [raw dir] [out.jsonl]

Input: the 7 parquet files of huggingface.co/datasets/AvaLovelace/StableText2Brick (MIT), downloaded
to datasets/stabletext2brick/raw/ (git-ignored). Only the light
columns are read; stability_scores (a 20x20x20 float grid per row, ~3 GB unpacked) is skipped: every
structure in the dataset is already stable by the paper's own analysis (all brick scores > 0).

The bricks string: one line per brick, "hxw (x,y,z)": h studs along x, w along y (so 2x4 and 4x2 are
the same brick turned 90 deg), (x,y) the stud nearest the origin, z the layer (1 brick tall), grid 20^3.
Our library (config/lego_library.json): 2x4, 2x6, 2x2, 1x2, 1x4, 1x6, 1x8 -- no 1x1.

Output row: id, object_id, category_id, split, caption (the first one), bricks [[h,w,x,y,z], ...],
plus n, layers, sizes, has_1x1, in_library (every brick in our library), hanging (bricks above layer 0
with no brick under any of their studs: they need a subassembly, so the structure is not 0-group).

Manifests (only structures that use our library; exact duplicate brick lists removed, the first kept):
  tier1_0group.jsonl    hanging == 0: buildable bottom-up one brick at a time; step 2 runs on these
  tier2_hanging.jsonl   hanging >= 1: parked; only after ACT is trained and evaluated (Nov 26 plan)
The split is the dataset's own train/test; it is by object (checked: no object_id in both).
"""
from __future__ import annotations

import collections
import glob
import json
import os
import re
import statistics
import sys

LIBRARY = {(2, 4), (2, 6), (2, 2), (1, 2), (1, 4), (1, 6), (1, 8)}   # (short, long) studs
LINE = re.compile(r"^\s*(\d+)x(\d+)\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*$")
CATEGORY = {   # ShapeNet synset ids of the 21 categories (dataset card)
    "02801938": "basket", "02818832": "bed", "02828884": "bench", "02843684": "birdhouse",
    "02871439": "bookshelf", "02876657": "bottle", "02880940": "bowl", "02924116": "bus",
    "02942699": "camera", "02958343": "car", "03001627": "chair", "03467517": "guitar",
    "03593526": "jar", "03797390": "mug", "03928116": "piano", "03991062": "pot",
    "04256520": "sofa", "04379243": "table", "04460130": "tower", "04468005": "train",
    "04530566": "vessel"}


def parse(text):
    out = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        m = LINE.match(ln)
        if not m:
            raise ValueError(f"cannot parse brick line {ln!r}")
        out.append([int(g) for g in m.groups()])
    return out


def size_key(h, w):
    return (min(h, w), max(h, w))


def cells(b):
    h, w, x, y, _ = b
    return {(x + i, y + j) for i in range(h) for j in range(w)}


def hanging(bricks):
    """Bricks above layer 0 with no brick of the layer below under any of their studs."""
    occ = collections.defaultdict(set)
    for b in bricks:
        occ[b[4]] |= cells(b)
    return sum(1 for b in bricks if b[4] > 0 and not cells(b) & occ[b[4] - 1])


def dedup(rows):
    """Drop exact duplicate brick lists (same bricks, any line order); keep the first. -> (kept, dropped)"""
    seen, kept, dropped = set(), [], 0
    for r in rows:
        k = tuple(sorted(map(tuple, r["bricks"])))
        if k in seen:
            dropped += 1
            continue
        seen.add(k)
        kept.append(r)
    return kept, dropped


def row_of(r, split):
    b = parse(r["bricks"])
    sizes = collections.Counter(f"{a}x{c}" for a, c in (size_key(h, w) for h, w, *_ in b))
    return {"id": r["structure_id"], "object_id": r["object_id"], "category_id": r["category_id"],
            "category": CATEGORY.get(r["category_id"], "?"), "split": split,
            "caption": (r["captions"] or [""])[0], "bricks": b, "n": len(b),
            "layers": 1 + max(z for *_, z in b) if b else 0, "sizes": dict(sizes),
            "has_1x1": "1x1" in sizes,
            "in_library": all(size_key(h, w) in LIBRARY for h, w, *_ in b), "hanging": hanging(b)}


def main():
    import pyarrow.parquet as pq
    raw = sys.argv[1] if len(sys.argv) > 1 else "datasets/stabletext2brick/raw"
    out = sys.argv[2] if len(sys.argv) > 2 else "datasets/stabletext2brick/structures.jsonl"
    files = sorted(glob.glob(os.path.join(raw, "*.parquet")))
    if len(files) != 7:
        sys.exit(f"expected 7 parquet files in {raw}, found {len(files)}: stop")
    rows = []
    for f in files:
        split = os.path.basename(f).split("-")[0]
        t = pq.read_table(f, columns=["structure_id", "object_id", "category_id", "captions", "bricks"])
        rows += [row_of(r, split) for r in t.to_pylist()]
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    n = [r["n"] for r in rows]
    print(f"structures {len(rows)} (train {sum(r['split'] == 'train' for r in rows)}, "
          f"test {sum(r['split'] == 'test' for r in rows)}), objects {len({r['object_id'] for r in rows})}")
    print(f"bricks per structure: min {min(n)}, median {statistics.median(n)}, max {max(n)}")
    print(f"layers: min {min(r['layers'] for r in rows)}, median "
          f"{statistics.median(r['layers'] for r in rows)}, max {max(r['layers'] for r in rows)}")
    tot = collections.Counter()
    for r in rows:
        tot.update(r["sizes"])
    print("brick sizes (all bricks):", dict(tot.most_common()))
    lib = [r for r in rows if r["in_library"]]
    print(f"with a 1x1: {sum(r['has_1x1'] for r in rows)}; every brick in our library: {len(lib)}")
    for cap in (20, 40, 60, 100):
        print(f"  in library and <= {cap} bricks: {sum(r['n'] <= cap for r in lib)}")
    by = collections.Counter(r["category"] for r in lib)
    print("in library, per category:", dict(by.most_common()))
    # the dataset's split must be by object, or test shapes leak into train
    tr = {r["object_id"] for r in rows if r["split"] == "train"}
    te = {r["object_id"] for r in rows if r["split"] == "test"}
    if tr & te:
        sys.exit(f"{len(tr & te)} objects are in both train and test: stop")
    lib, dropped = dedup(lib)
    print(f"in library: {dropped} exact duplicates dropped, {len(lib)} left")
    d = os.path.dirname(out)
    for name, part in (("tier1_0group", [r for r in lib if r["hanging"] == 0]),
                       ("tier2_hanging", [r for r in lib if r["hanging"] > 0])):
        with open(os.path.join(d, name + ".jsonl"), "w") as fh:
            for r in part:
                fh.write(json.dumps(r) + "\n")
        sp = collections.Counter(r["split"] for r in part)
        sz = collections.Counter(k for r in part for k in r["sizes"])
        print(f"{name}: {len(part)} structures (train {sp['train']}, test {sp['test']}), "
              f"{len({r['object_id'] for r in part})} objects, "
              f"<=20 / <=40 bricks: {sum(r['n'] <= 20 for r in part)} / {sum(r['n'] <= 40 for r in part)}; "
              f"structures using each size: {dict(sorted(sz.items()))}")
        if name == "tier2_hanging":
            print("  hanging bricks per structure:",
                  dict(sorted(collections.Counter(min(r['hanging'], 5) for r in part).items())), "(5 = 5 or more)")
    print(f"wrote {out} and the two manifests")


if __name__ == "__main__":
    main()
