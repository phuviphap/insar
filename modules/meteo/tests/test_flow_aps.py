"""Tests for APS / tropo helpers and ``_ps_plot_tca`` in ``modules.python.s1.stamps.flow``."""

from __future__ import annotations

import json

import numpy as np
import pytest


def _flow_module():
    """Import ``flow`` (heavy deps: pandas, scipy, matplotlib, …). Skip if incomplete env."""
    pytest.importorskip("numpy")
    try:
        import modules.python.s1.stamps.flow as flow_mod

        return flow_mod
    except ImportError as e:
        pytest.skip(
            "Install project requirements to import flow.py: "
            f"pip install -r requirements.txt ({e})"
        )


def test_tropo_method_uses_era5():
    flow = _flow_module()
    _tropo_method_uses_era5 = flow._tropo_method_uses_era5
    assert _tropo_method_uses_era5("a_era5") is True
    assert _tropo_method_uses_era5("a_era5-h") is True
    assert _tropo_method_uses_era5("a_era5-w") is True
    assert _tropo_method_uses_era5("a_era5_custom") is True
    assert _tropo_method_uses_era5("  A_ERA5  ") is True
    assert _tropo_method_uses_era5("a_l") is False
    assert _tropo_method_uses_era5("a_eh") is False
    assert _tropo_method_uses_era5(None) is False


def test_merge_parms_aps_json_writes_and_merges(tmp_path):
    flow = _flow_module()
    _merge_parms_aps_json = flow._merge_parms_aps_json
    orbit = tmp_path / "INSAR_ORBIT"
    (orbit / "process").mkdir(parents=True)
    root = str(orbit)
    _merge_parms_aps_json(root, {"era_datapath": "D:/cache/era5", "UTC_sat": "06:00:00"})
    p = orbit / "process" / "parms_aps.json"
    assert p.is_file()
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    assert data["era_datapath"] == "D:/cache/era5"
    _merge_parms_aps_json(root, {"cds_auto_download": True})
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    assert data["era_datapath"] == "D:/cache/era5"
    assert data["cds_auto_download"] is True


def test_ps_plot_tca_linear_and_era5():
    """``_ps_plot_tca`` maps ``tropo_method`` strings to ``tca*.mat`` fields (incl. ERA5 flags 39–41)."""
    flow = _flow_module()
    StaMPSStep = flow.StaMPSStep
    ph = np.array([[1.0, 2.0], [3.0, 4.0]])
    aps = {
        "ph_tropo_linear": ph * 10,
        "ph_tropo_era5": ph * 100,
        "ph_tropo_era5_hydro": ph * 200,
        "ph_tropo_era5_wet": ph * 300,
    }
    corr, fig, flg = StaMPSStep._ps_plot_tca(None, aps, "a_l")
    assert flg == 1
    assert np.allclose(corr, ph * 10)
    assert "linear" in fig

    c5, fig5, f5 = StaMPSStep._ps_plot_tca(None, aps, "a_era5")
    assert f5 == 39
    assert np.allclose(c5, ph * 100)
    assert "era5" in fig5.lower()

    ch, _, fh = StaMPSStep._ps_plot_tca(None, aps, "a_era5-h")
    assert fh == 40
    assert np.allclose(ch, ph * 200)

    cw, _, fw = StaMPSStep._ps_plot_tca(None, aps, "a_era5-w")
    assert fw == 41
    assert np.allclose(cw, ph * 300)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
