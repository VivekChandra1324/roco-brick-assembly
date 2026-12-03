#!/bin/bash
# Install the cuRobo motion planner in its own environment (it needs a different Python stack than Isaac Sim).
#   run/setup/install_curobo.sh
# Creates $CUROBO_VENV (default ~/.venv-curobo) with the exact packages of run/setup/curobo_requirements.txt
# and cuRobo from source ($CUROBO_SRC, default ~/curobo-src) at the commit the results were made with.
# run/phase1/start_gate_server.sh starts the planner server from that environment (CUROBO_PY).
# uv runs with --no-config: the project's own overrides (pyproject.toml) must not change these pins.
# Needs: uv, git, an NVIDIA driver for CUDA 12.8, and a C++/CUDA toolchain for cuRobo's extensions.
set -euo pipefail
cd "$(dirname "$0")/../.."
COMMIT=8e734f3ced1df898990bcd92de40abce475907db     # NVlabs/curobo, Jul 23, 2026
SRC=${CUROBO_SRC:-$HOME/curobo-src}
VENV=${CUROBO_VENV:-$HOME/.venv-curobo}
[ -d "$SRC/.git" ] || git clone -q https://github.com/NVlabs/curobo.git "$SRC"
git -C "$SRC" fetch -q origin
git -C "$SRC" checkout -q "$COMMIT"
[ -x "$VENV/bin/python" ] || uv venv -q --no-config "$VENV" --python 3.11
uv pip install -q --no-config --python "$VENV/bin/python" -r run/setup/curobo_requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install -q --no-config --python "$VENV/bin/python" --no-build-isolation -e "$SRC"
"$VENV/bin/python" -c "
import torch, curobo
from curobo.motion_planner import MotionPlanner
print('curobo ok:', curobo.__file__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
