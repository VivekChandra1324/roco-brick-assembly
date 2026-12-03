#!/bin/bash
# Watchdog runner for the simulator gates: GATE_SCRIPT=sim_pick_gate.py | sim_place_gate.py
# one gate run with a watchdog: a Kit that stops logging for 240 s is killed (Kit hangs on errors)
cd "$(dirname "$0")/../.." || exit 1; export OMNI_KIT_ACCEPT_EULA=YES
O=$1; shift; mkdir -p $O
# the run gets its OWN process group (setsid), so the watchdog kills only this
# run. (Oct 1: it killed every gate process on the machine, so one silent run
# took five parallel runs down with it.)
LIMIT=${WATCHDOG_S:-240}
setsid env "$@" OUT=$O CUROBO_TIMEOUT=240 xvfb-run -a uv run bricksim ./run/phase1/${GATE_SCRIPT:-sim_pick_gate.py} > $O/run.log 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  sleep 20
  age=$(( $(date +%s) - $(stat -c %Y $O/run.log) ))
  if grep -qE "\[(gate|place)\] DONE" $O/run.log; then break; fi
  if [ $age -gt $LIMIT ] || grep -q "Traceback" $O/run.log; then
    echo "WATCHDOG: log silent ${age}s or traceback -- killing" >> $O/run.log
    kill -- -$PID 2>/dev/null; sleep 5; kill -9 -- -$PID 2>/dev/null
    break
  fi
done
wait $PID 2>/dev/null
echo "=== RUN END $(date +%H:%M:%S)" >> $O/run.log
