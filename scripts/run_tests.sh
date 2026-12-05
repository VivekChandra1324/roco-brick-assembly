#!/bin/bash
# Run the unit tests (no simulator needed). One command:
#   scripts/run_tests.sh            # all tests (about 6 s)
#   scripts/run_tests.sh -m "not slow"
# Uses ./.venv-test (made on the first run from requirements-test.txt with uv),
# or the active full environment when RUN_TESTS_PYTHON is set
# (e.g. RUN_TESTS_PYTHON=.venv/bin/python on the simulator VM: then the tests
# that need bricksim, lerobot, torch, pinocchio run too).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1          # Windows: read the sources as UTF-8 (Linux does this already)
PY=${RUN_TESTS_PYTHON:-}
if [ -z "$PY" ]; then
  if [ -x .venv-test/bin/python ]; then PY=.venv-test/bin/python
  elif [ -x .venv-test/Scripts/python.exe ]; then PY=.venv-test/Scripts/python.exe
  else
    uv venv -q -p 3.11 .venv-test
    if [ -x .venv-test/bin/python ]; then PY=.venv-test/bin/python; else PY=.venv-test/Scripts/python.exe; fi
    # --no-config: ignore the simulator package indexes in pyproject.toml; the test packages come from PyPI
    uv pip install -q --no-config --python "$PY" -r requirements-test.txt
  fi
fi
exec "$PY" -m pytest -q -p no:cacheprovider "$@" tests
