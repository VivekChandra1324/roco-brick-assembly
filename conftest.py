"""Test setup: the repo root and src/ go on sys.path.

Two test tiers:
  * light (CI, any OS): numpy, scipy, pyyaml, pytest (`requirements-test.txt`).
  * full (the simulator machine): the whole `uv sync` environment.

Tests that need a full-environment package skip themselves (`pytest.importorskip`).
Without the real `bricksim` package, a small stub of `bricksim.core` and
`bricksim.topology.ordering` is installed, so the pure-logic modules that import
it can be tested; the files that need the real
package are then not collected.
"""
import importlib.util
import os
import sys
import types

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

NEEDS_REAL_BRICKSIM = [
    "tests/test_achieved.py",         # eval/achieved.py -> eval/scorer.py -> bricksim.topology
    "tests/test_scorer.py",           # eval/scorer.py -> bricksim.topology.legolization
]

if importlib.util.find_spec("bricksim"):
    collect_ignore = []
else:
    collect_ignore = list(NEEDS_REAL_BRICKSIM)
    for name in ("bricksim", "bricksim.core", "bricksim.topology", "bricksim.topology.ordering"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["bricksim.core"].__dict__.update(
        {k: (lambda *a, **kw: None) for k in
         ("are_parts_connected", "compute_connection_transform", "get_assembly_debug_infos",
          "compute_connection_local_transform", "create_connection", "get_assembled_connections",
          "get_disassembled_connections", "lookup_physics_connection", "compute_graph_transform")})
    sys.modules["bricksim.topology.ordering"].bfs_sort_connections = lambda topo, *a, **kw: topo
