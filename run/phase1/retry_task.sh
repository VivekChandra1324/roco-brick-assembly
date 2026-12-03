#!/bin/bash -l
# Retry a failed brick from the scene before it (used by teacher_task.sh).
#   run/phase1/retry_task.sh <task run dir> <label> [KEY=VAL ...]
# <task run dir> is a finished run of run_task.sh (with its snapshots/). The
# KEY=VAL settings are the ones that run used (they are kept for every retry).
#
# Loop: find the first failed brick k of the current run. retry_diagnose.py
# chooses the attempts from its failure (each a list of KEY=VAL; {k} becomes the
# failed part; RETRY_PLAIN=1 sets nothing: a restore is not bit-exact, so a plain
# restart can succeed). For each attempt: restore snapshots/before_part<k>.json and
# run ONLY brick k (SNAPSHOT_AFTER=1 saves the scene after it). On the first
# success, continue the rest of the task from that scene with the plain settings,
# and repeat with that run. If no attempt works, stop (the bricks after k are the
# cascade of the original run). Every attempt is its own run_task run (its own
# folder, INDEX.md row and recorded episodes).
cd "$(dirname "$0")/../.." || exit 1
RUN=${1%/}; LABEL=$2; shift 2
TT=$(basename "$(dirname "$RUN")")
MAX_ROUNDS=10

# the first failed part of a run (empty: none); its record order is the build order
first_fail() {
  python3 - "$1" <<'EOF'
import ast, sys, os
for l in open(os.path.join(sys.argv[1], "run.log"), errors="replace"):
    if l.startswith("[place] {"):
        r = ast.literal_eval(l[8:].strip())
        # a brick skipped by SUPPORT_CHECK is not retried: nothing holds it
        if not r.get("ok") and r.get("stage") != "0_unsupported":
            print(r["part"]); break
EOF
}
part_ok() {   # part_ok <run dir> <part>: exit 0 if that part is ok in the run
  python3 - "$1" "$2" <<'EOF'
import ast, sys, os
ok = any(ast.literal_eval(l[8:].strip()).get("ok") and ast.literal_eval(l[8:].strip())["part"] == int(sys.argv[2])
         for l in open(os.path.join(sys.argv[1], "run.log"), errors="replace") if l.startswith("[place] {"))
sys.exit(0 if ok else 1)
EOF
}
newest() { ls -td run/tasks/$TT/*_$1 2>/dev/null | head -1; }   # $1 may hold a glob

cur=$RUN
for round in $(seq 1 "$MAX_ROUNDS"); do
  k=$(first_fail "$cur")
  if [ -z "$k" ]; then echo "=== retry $TT: no failed brick left in $cur"; exit 0; fi
  snap=$cur/snapshots/before_part$k.json
  if [ ! -f "$snap" ]; then echo "=== retry $TT: no snapshot $snap, stop"; exit 1; fi
  echo "=== retry $TT round $round: part $k failed in $(basename "$cur")"
  fixed=""
  i=0
  dg=$(python3 run/phase1/retry_diagnose.py "$cur" "$k")
  echo "    failure class: ${dg%%|*}"
  IFS=';' read -ra MS <<< "${dg#*|}"
  for m in "${MS[@]}"; do
    i=$((i + 1))
    m=${m//\{k\}/$k}
    lab="${LABEL}_r${round}m$i"
    echo "    method $i: $m"
    run/phase1/run_task.sh "$snap" "$lab" ONLY=$k SNAPSHOT_AFTER=1 "$@" $m > /dev/null
    d=$(newest "rs${k}_$lab")
    if [ -n "$d" ] && part_ok "$d" "$k"; then
      echo "    method $i FIXED part $k ($(basename "$d"))"
      fixed=$d; break
    fi
    echo "    method $i failed ($(basename "$d"))"
  done
  if [ -z "$fixed" ]; then echo "=== retry $TT: part $k not fixed by ${#MS[@]} methods, stop"; exit 0; fi
  after=$fixed/snapshots/after.json
  if [ ! -f "$after" ]; then echo "=== retry $TT: no after.json in $fixed, stop"; exit 1; fi
  if python3 -c "import json,sys; s=json.load(open('$after')); sys.exit(0 if s['index'] >= len(s['parts_order']) else 1)"; then
    echo "=== retry $TT: part $k was the last brick, task complete"; exit 0
  fi
  # the continuation; once more if it wrote no brick record (Kit can die at
  # start-up on a port conflict, and an empty run would read as "no failed
  # brick left")
  for try in 1 2; do
    run/phase1/run_task.sh "$after" "${LABEL}_r${round}c" "$@" > /dev/null
    cur=$(newest "rs*_${LABEL}_r${round}c")
    [ "$(grep -c '^\[place\] {' "$cur/run.log" 2>/dev/null)" -gt 0 ] && break
    echo "    continuation wrote no brick record (try $try): $(basename "$cur")"
    cur=""
  done
  if [ -z "$cur" ]; then echo "=== retry $TT: the continuation does not start, stop"; exit 1; fi
  echo "    continued: $(basename "$cur"): $(tail -1 "run/tasks/$TT/INDEX.md" | cut -d'|' -f5)"
done
echo "=== retry $TT: $MAX_ROUNDS rounds used, stop"
