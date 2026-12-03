#!/bin/bash
#SBATCH -J lego-sif-build
#SBATCH -p interactive
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o build-%j.out
#SBATCH --mail-type=NONE
# Build containers/lerobot.sif from run/hpc/lerobot.def on a CPU node (no GPU needed to build).
# Usage (login node): export LEGO=<project folder>; sbatch -A <account> --export=ALL $LEGO/repo/run/hpc/build.sbatch
set -euo pipefail
source "$LEGO/repo/run/hpc/env.sh"
unset APPTAINER_BIND
# The run-time pass-through (APPTAINERENV_*) and TMPDIR point at $LEGO paths that do not exist inside a build
# (a build fails on them); the build keeps only APPTAINER_TMPDIR / APPTAINER_CACHEDIR on the host.
unset $(compgen -v APPTAINERENV_) TMPDIR
DEF=$LEGO/repo/run/hpc/lerobot.def
OUT=$LEGO/containers/lerobot.sif
echo "[$(date)] $(hostname): building $OUT from $DEF (tmp=$APPTAINER_TMPDIR cache=$APPTAINER_CACHEDIR)"
apptainer build --force "$OUT.tmp" "$DEF"
mv -f "$OUT.tmp" "$OUT"
echo "[$(date)] built $(du -h "$OUT" | cut -f1)"
apptainer exec "$OUT" cat /opt/requirements.lock > $LEGO/containers/lerobot.requirements.lock
echo "HOME caches after build:"; ls -d $HOME/.apptainer/cache $HOME/.cache/uv 2>/dev/null || echo "ok: none"
echo "BUILD OK"
