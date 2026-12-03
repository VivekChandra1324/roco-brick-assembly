#!/bin/bash
# Start a training run ON a GPU node of a running Slurm job (log in to the node first). Images are read from a
# node-local copy of the decoded frames ($LOCAL_FRAMES, default /tmp/$USER/lego_frames): random 230 KB reads from a
# shared Lustre file system gave 22 rows/s and starved the GPU (ACT 2 s/step, 98 % data wait).
# W&B online (key in $LEGO/.wandb_key or WANDB_API_KEY, read by train_policy.py).
#   run/hpc/train_node.sh <act|diffusion> <run name> [train_policy.py args ...]
set -uo pipefail
source "$LEGO/repo/run/hpc/env.sh"
P=$1; NAME=$2; shift 2
F=${LOCAL_FRAMES:-/tmp/$USER/lego_frames}
[ -f "$F/hand2_cmd_b/frames.json" ] || { echo "no local frames in $F: copy $LEGO/data/frames there first"; exit 1; }
OUT=$LEGO/runs/$NAME
mkdir -p "$OUT"
cd "$LEGO/repo" || exit 1
export APPTAINERENV_WANDB_MODE=${WANDB_MODE_RUN:-online}
nohup apptainer exec --nv --bind "$APPTAINER_RUN_BINDS" --bind "$F" "$LEROBOT_SIF" \
  python run/hpc/train_policy.py --policy "$P" --out "$OUT" --frames "$F" --wandb --run-name "$NAME" "$@" \
  > "$LEGO/logs/$NAME.out" 2>&1 < /dev/null &
echo "started $NAME on $(hostname) (pid $!): $LEGO/logs/$NAME.out"
