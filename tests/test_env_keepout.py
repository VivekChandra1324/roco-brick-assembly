"""keepout_margin() of run/phase1/env_keepout.py (no Kit: the module's Env
import is stubbed)."""
import importlib.util
import os
import sys
import types

_d = os.path.join(os.path.dirname(__file__), "..", "run", "phase1")
sys.path.insert(0, _d)
sys.modules.setdefault("pxr", types.SimpleNamespace(Gf=None, Sdf=None, UsdGeom=None))
sys.modules.setdefault("rocobrick.env.Env", types.SimpleNamespace(Env=object))
_s = importlib.util.spec_from_file_location("ek", os.path.join(_d, "env_keepout.py"))
ek = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ek)


def _cfg(v=None):
    st = {"Size": [0.7, 0.4, 0.1], "Position": [0.0, -0.16, 0.05]}
    if v is not None:
        st["Plate_KeepOut_M"] = v
    return {"Env_Config": {"Storage_Config": st}}


def test_config_value_and_env_override(monkeypatch):
    monkeypatch.delenv("PLATE_KEEPOUT_MM", raising=False)
    assert ek.keepout_margin(_cfg()) is None
    assert ek.keepout_margin(_cfg(0.03)) == 0.03
    monkeypatch.setenv("PLATE_KEEPOUT_MM", "50")
    assert ek.keepout_margin(_cfg(0.03)) == 0.05
    monkeypatch.setenv("PLATE_KEEPOUT_MM", "off")
    assert ek.keepout_margin(_cfg(0.03)) is None


def test_extra_boxes_from_env_and_config(monkeypatch):
    monkeypatch.delenv("KEEPOUT_BOXES", raising=False)
    cfg = _cfg(0.03)
    assert ek.extra_keepout_boxes(cfg) == []
    cfg["Env_Config"]["Storage_Config"]["KeepOut_Boxes_Robot"] = [[0.22, 0.43, 0.22, 0.42]]
    assert ek.extra_keepout_boxes(cfg) == [(0.22, 0.43, 0.22, 0.42)]
    monkeypatch.setenv("KEEPOUT_BOXES", "0.22:0.43:0.22:0.42;0.22:0.43:-0.42:-0.22")
    assert ek.extra_keepout_boxes(cfg) == [(0.22, 0.43, 0.22, 0.42), (0.22, 0.43, -0.42, -0.22)]
