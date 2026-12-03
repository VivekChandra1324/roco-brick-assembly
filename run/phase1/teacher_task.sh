#!/bin/bash -l
# The scripted teacher that records the demonstrations:
#   run/phase1/teacher_task.sh <type2/NN> <label> [KEY=VAL ...]
# One task from step 0 with PRESET=v1 and STOP_ON_FAIL=1, then up to 2 retries per failed brick from the
# snapshot before it (retry_task.sh), each with a fresh noise draw (RETRY_IDX=1, 2; teacher_noise.py keys
# every draw by seed, task, brick and retry index). The attempts depend on the failure (retry_diagnose.py).
# After a fix the task continues from the scene after that brick. The KEY=VAL settings
# (recording, TEACHER_SEED, the noise switches, PLACE_TILT_MAX_DEG, ...) go to every run.
# The chain of runs is joined by to_lerobot.py --chain <label> (episode_chain.py): only the
# successful attempt of each brick is in it.
cd "$(dirname "$0")/../.." || exit 1
T=$1; LABEL=$2; shift 2
TT=$(echo "$T" | tr / _)
run/phase1/run_task.sh "$T" "$LABEL" PRESET=v1 STOP_ON_FAIL=1 "$@"
RUN=$(ls -td run/tasks/$TT/*_"$LABEL" 2>/dev/null | head -1)
if [ -z "$RUN" ]; then echo "=== teacher $T $LABEL: no run folder, stop"; exit 1; fi
run/phase1/retry_task.sh "$RUN" "${LABEL}rt" PRESET=v1 STOP_ON_FAIL=1 "$@"
echo "=== teacher $T $LABEL done $(date +%T)"
