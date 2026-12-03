#!/bin/bash
# One task run with video and full logs, stored where it can be found again.
#   run/phase1/run_task.sh <type2/NN> <label> [KEY=VAL ...]
#   run/phase1/run_task.sh <run>/snapshots/before_part<k>.json <label> [...]   restart at brick k
# Writes run/tasks/<type2_NN>/<YYYYMMDD_HHMM>_<label>/ with run.log,
# place_*.json, settings.txt and video.mp4 (videos are git-ignored), appends one
# row to run/tasks/<type2_NN>/INDEX.md. RUN_COMMIT=1: also git-commits the run's logs and the index.
# Starts the planner server if it is not running. Runs in the foreground.
set -u
cd "$(dirname "$0")/../.."
TASK=$1; LABEL=$2; shift 2
# TASK is "type2/NN" (a folder under Multiple_Tasks/tasks), or a snapshot of an earlier run
if [[ "$TASK" == *.json ]]; then
  # a snapshot (snapshots/before_part<k>.json of an earlier run): restart at
  # brick k from that exact scene and continue the task from there
  TPATH=$(python3 -c "import json;print(json.load(open('$TASK'))['task_path'])")
  CKPART=$(python3 -c "import json;print(json.load(open('$TASK'))['part'])")
  TT=$(echo "$TPATH" | sed 's|.*tasks/||' | tr '/' '_')
  LABEL="rs${CKPART}_$LABEL"
  set -- RESTORE_FROM=$PWD/$TASK "$@"
else
  TPATH=Multiple_Tasks/tasks/$TASK
  TT=$(echo "$TASK" | tr '/' '_')
fi
D=run/tasks/$TT/$(date +%Y%m%d_%H%M)_$LABEL
mkdir -p "$D"
if ! ps -eo args | grep -q "[p]lanner_server.py"; then
  SL=$(run/phase1/start_gate_server.sh)
  until grep -q "^\[curobo-server\] READY\|Traceback" $SL; do sleep 3; done
fi
{ echo "task: $TASK"; echo "label: $LABEL"; echo "started: $(date '+%Y-%m-%d %H:%M')";
  echo "commit: $(git rev-parse --short HEAD)"; echo "settings: VIDEO=1 TASK_MODE=1 SNAPSHOT=1 $*"; } > "$D/settings.txt"
# KIT_START_GAP=<s> (Nov 20, default 0 = off): parallel runs start at least <s>
# seconds apart (two Kit apps starting together fail with "Address already in
# use"). A background sleep keeps the lock for <s> seconds after our start.
if [ "${KIT_START_GAP:-0}" -gt 0 ]; then
  exec 8>/tmp/kit_start.lock; flock 8
  sleep "$KIT_START_GAP" 8>&8 &
  exec 8>&-
fi
WATCHDOG_S=${WATCHDOG_S:-600} GATE_SCRIPT=sim_place_gate.py \
  run/phase1/run_gate.sh "$PWD/$D" TASK_MODE=1 VIDEO=1 SNAPSHOT=1 TASK_PATH=$TPATH "$@" > /dev/null 2>&1
# the index row: placed, the first failure, the video path
ROW=$(python3 - "$D" "$LABEL" "$*" <<'EOF'
import ast, sys, json, re, os
d, label, settings = sys.argv[1:4]
rows = [ast.literal_eval(l[8:].strip()) for l in open(os.path.join(d, "run.log")) if l.startswith("[place] {")]
ok = sum(1 for r in rows if r.get("ok"))
first = next((r for r in rows if not r.get("ok")), None)
ff = "-" if first is None else f"part {first['part']}: {first.get('stage')} {(first.get('reason') or '')[:40]} (video {first.get('video_s', {}).get('start', '?')} s)"
broken = " SCENE BROKEN" if any(r.get("stage") == "scene_broken" for r in rows) else ""
vid = os.path.join(d, "video.mp4") if os.path.exists(os.path.join(d, "video.mp4")) else "none"
comp = [json.loads(l.split("COMPETITION", 1)[1]) for l in open(os.path.join(d, "run.log")) if l.startswith("[place] COMPETITION")]
if comp and "correct_bricks" in comp[0]:
    c = comp[0]; xc = c.get("export_lego_check", {})
    broken += f" — competition {c['correct_bricks']}/{c['goal_bricks']}" + ("" if xc.get("agree") else f", export_lego DISAGREES ({len(xc.get('real_mismatches', xc.get('mismatches', [])))})")
elif comp:
    broken += " — competition check error"
print(f"| {os.path.basename(d)[:13]} | {label} | `{settings or 'defaults'}` | {ok} of {len(rows)}{broken} | {ff} | `{vid}` |")
EOF
)
IDX=run/tasks/$TT/INDEX.md
[ -f $IDX ] || printf "# %s — every run\n\nVideos are git-ignored.\n\n| date | label | settings | placed | first failure (video time) | video |\n|---|---|---|---|---|---|\n" "$TASK" > $IDX
echo "$ROW" >> $IDX
echo "$ROW"
[ "${RUN_COMMIT:-0}" = 1 ] && ( flock 9
git add "$D" $IDX
git commit -q -m "Task run $TASK $LABEL: $(echo "$ROW" | cut -d'|' -f5 | xargs)" -- "$D" $IDX || true
) 9>/tmp/run_task_git.lock
