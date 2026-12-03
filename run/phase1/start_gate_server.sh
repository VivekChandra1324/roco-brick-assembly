#!/usr/bin/env bash
# Start the cuRobo planner server (in the cuRobo environment, run/setup/install_curobo.sh) with the
# settings every simulator run uses. Prints the log path.
# Stop it by PID (never `pkill -f`):  ps -eo pid,args | grep "[p]lanner_server.py"
#   $1  log file (default run/phase1/results/sim_place_gate/server_<time>.log)
set -euo pipefail
cd "$(dirname "$0")/../.."
LOG=${1:-run/phase1/results/sim_place_gate/server_$(date +%m%d_%H%M%S).log}
mkdir -p "$(dirname "$LOG")"
env CUROBO_ROBOT_YML=run/phase1/curobo/vega_1u_refit_hull.yml \
    CUROBO_WORLD=1 CUROBO_SPHERE_BUFFER=0.0 CUROBO_TRANSIT_ONLY=1 \
    CUROBO_GRASP_CONTACT=1 CUROBO_GRAPH_BOOST=1 CUROBO_GRAPH_ATTEMPT=1 \
    CUROBO_SIM_RATE=1 CUROBO_DETERMINISTIC=${CUROBO_DETERMINISTIC:-1} CUROBO_DIAG=0 CUROBO_FEAS_EPS=0 \
    CUROBO_ACT_DIST=0.001 CUROBO_HOLD_ROT=0.03 \
    CUROBO_DUMP_DIR="${CUROBO_DUMP_DIR:-$PWD/run/phase1/results/sim_place_gate/refusals}" \
    setsid nohup "${CUROBO_PY:-$HOME/.venv-curobo/bin/python}" run/phase1/curobo/planner_server.py > "$LOG" 2>&1 &
echo "$LOG"
