#!/bin/bash
#SBATCH -J lego-decode
#SBATCH -p general
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH -t 04:00:00
#SBATCH -o decode-%j.out
#SBATCH --mail-type=NONE
# Decode the camera frames of every LeRobot dataset once to uint8 .npy arrays, on a CPU partition. A GPU job with
# few CPUs cannot decode 3 AV1 cameras per sample fast enough; training reads these arrays instead.
#   export LEGO=<project folder>; sbatch -A <account> --export=ALL run/hpc/decode.sbatch [dataset ...]
#   (default: every dataset under $LEGO/data/lerobot)
# Output: $LEGO/data/frames/<dataset>/{workspace,wrist_left,wrist_right}.npy + frames.json. A dataset whose
# frames.json exists is skipped (rerun = resume).
set -uo pipefail
source "$LEGO/repo/run/hpc/env.sh"
echo "$(date) $(hostname) job $SLURM_JOB_ID, $SLURM_CPUS_PER_TASK CPUs"
cd "$LEGO/repo" || exit 1
DS=${*:-$(ls "$LEGO/data/lerobot")}
rc=0
for d in $DS; do
  out=$LEGO/data/frames/$d
  [ -f "$out/frames.json" ] && { echo "$d: already decoded"; continue; }
  echo "$(date +%T) $d"
  apptainer exec --bind "$APPTAINER_RUN_BINDS" "$LEROBOT_SIF" \
    python run/hpc/decode_frames.py "$LEGO/data/lerobot/$d" "$out" --workers $((SLURM_CPUS_PER_TASK - 4)) || rc=1
done
du -sh "$LEGO/data/frames"/* 2>/dev/null
echo "$(date) rc=$rc"
exit $rc
