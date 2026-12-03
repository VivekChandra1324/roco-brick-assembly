#!/bin/bash -l
# Policy evaluation in the simulator (Nov 29, 2026): every checkpoint x task x noise seed, one first pass each,
# STOP_ON_FAIL=0 (the run goes on after a failed brick: per-brick and "before the first failure" both count).
#   run/phase1/eval_policies.sh <parallel> <name>=<checkpoint dir>[@KEY=VAL,...] [...] -- <task> [...]
#   (e.g. act50kte=<dir>@POLICY_ACT_ENSEMBLE=0.01: inference settings per checkpoint entry;
#    teacher=none: no policy, the controller drives Segment B too: the upper bound under the same flags)
#   EVAL_SEEDS="11 12 13" (default; the data used 2 and 3; SEEDS also read, but never exported to the runs)  EVAL_DEADLINE=<epoch s> (no new run after it)
#   EVAL_ORDER=seed: jobs ordered seed-first (all checkpoints on seed 11, then 12, ...); default checkpoint-first
# Runs: run/tasks/<task>/<stamp>_ev_<name>_s<seed>; summary: run/phase1/eval_summary.py.
# Same recording and noise switches as the data (the masks and the hand-over need them); TEACHER_SEED = the seed.
# A job waits for its checkpoint (model.safetensors) to appear, so later checkpoints can be copied in while the
# batch runs. Resumable: a job whose run folder already has its place_*.json is skipped.
cd "$(dirname "$0")/../.." || exit 1
P=$1; shift
CKS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do CKS+=("$1"); shift; done
shift
TASKS="$*"
SEEDS=${EVAL_SEEDS:-${SEEDS:-11 12 13}}
export -n SEEDS   # never pass SEEDS on: the simulator reads an env var SEEDS (plate_opt.py) as one number
export EVAL_DEADLINE=${EVAL_DEADLINE:-0}
export REC="RECORD_DEMO=1 WORKSPACE_CAM=1 RECORD_MASKS=1 RECORD_MASK_CAMS=Workspace_Camera,Wrist_Left_Camera,Wrist_Right_Camera RECORD_CODEC=h264 RECORD_FULL=1"
export NOISE="BIN_NOISE_MM=2.5 BIN_NOISE_DEG=2.5 GRASP_NOISE_MM=2 GRASP_NOISE_DEG=0 HANDOVER_NOISE_MM=2.5 PLACE_TILT_MAX_DEG=5"
export KIT_START_GAP=45
export EVAL_SLOTS=$P   # simulators at once on the VM, counting runs of another batch (a batch can replace one)
if ! ps -eo args | grep -q "[p]lanner_server.py"; then
  SL=$(run/phase1/start_gate_server.sh)
  until grep -q "^\[curobo-server\] READY\|Traceback" "$SL"; do sleep 3; done
fi
echo "=== eval start $(date +%T): ${CKS[*]} -- $TASKS, seeds $SEEDS, parallel $P"
jobs_() {   # EVAL_ORDER=seed: seed outermost, so every checkpoint gets one full seed before any gets a second
  if [ "${EVAL_ORDER:-}" = seed ]; then
    for s in $SEEDS; do for ck in "${CKS[@]}"; do for t in $TASKS; do echo "$ck|$t|$s"; done; done; done
  else
    for ck in "${CKS[@]}"; do for t in $TASKS; do for s in $SEEDS; do echo "$ck|$t|$s"; done; done; done
  fi
}
jobs_ |
xargs -P "$P" -I{} bash -c '
  IFS="|" read -r ck t s <<< "{}"; n=${ck%%=*}; d=${ck#*=}; X=""
  case "$d" in *@*) X=$(echo "${d#*@}" | tr "," " "); d=${d%%@*};; esac    # name=dir@KEY=VAL,KEY=VAL
  L=ev_${n}_s$s; TT=$(echo "$t" | tr / _)
  done_=$(ls -d run/tasks/$TT/*_"$L"/place_*.json 2>/dev/null | head -1)
  [ -n "$done_" ] && { echo "=== $L $t: already done"; exit 0; }
  ps -eo args | grep -q "^/bin/bash run/phase1/run_task.sh $t $L " && { echo "=== $L $t: running (another batch)"; exit 0; }
  PC="POLICY_CKPT=$d"; [ "$d" = none ] && PC=""    # teacher=none: the controller alone, same flags (baseline)
  until [ "$d" = none ] || [ -f "$d/model.safetensors" ]; do
    [ "$EVAL_DEADLINE" -gt 0 ] && [ $(date +%s) -ge "$EVAL_DEADLINE" ] && { echo "=== $L $t: deadline, no checkpoint"; exit 0; }
    sleep 60
  done
  # one slot per simulator on the whole VM (runs of an older batch count too): wait under a lock, start, release
  exec 9>/tmp/eval_slots.lock; flock 9
  while [ $(ps -eo args | grep -c "^/bin/bash run/phase1/[r]un_task.sh") -ge "$EVAL_SLOTS" ]; do sleep 20; done
  [ "$EVAL_DEADLINE" -gt 0 ] && [ $(date +%s) -ge "$EVAL_DEADLINE" ] && { echo "=== $L $t: deadline, skipped"; exit 0; }
  echo "=== $L $t start $(date +%T)"
  run/phase1/run_task.sh "$t" "$L" PRESET=v1 STOP_ON_FAIL=0 $REC TEACHER_SEED=$s $NOISE $PC $X > /dev/null 2>&1 9>&- &
  rp=$!; sleep 10; flock -u 9; exec 9>&-
  wait $rp
  echo "=== $L $t end $(date +%T): $(grep "| $L |" run/tasks/$TT/INDEX.md | tail -1 | cut -d"|" -f5)"'
echo "=== eval end $(date +%T)"
