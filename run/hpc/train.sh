#!/bin/bash
# Run run/hpc/train_policy.py in the container $LEROBOT_SIF inside a running Slurm GPU job.
#   run/hpc/train.sh <jobid> <act|diffusion> <run name> [train_policy.py args ...]
# From the login node: srun --jobid=<jobid> --overlap joins the running job. The run lives in
# $LEGO/runs/<run name>/ (train.log, metrics.jsonl, split.json, checkpoints/); the console goes to
# $LEGO/logs/<run name>.out. Started with nohup, so it does not need the SSH session.
set -uo pipefail
source "$LEGO/repo/run/hpc/env.sh"
J=$1; P=$2; NAME=$3; shift 3
OUT=$LEGO/runs/$NAME
mkdir -p "$OUT"
cd "$LEGO/repo" || exit 1
nohup srun --jobid="$J" --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:1 \
  apptainer exec --nv --bind "$APPTAINER_RUN_BINDS" "$LEROBOT_SIF" \
  python run/hpc/train_policy.py --policy "$P" --out "$OUT" "$@" > "$LEGO/logs/$NAME.out" 2>&1 < /dev/null &
echo "started $NAME on job $J (srun pid $!): $LEGO/logs/$NAME.out"
