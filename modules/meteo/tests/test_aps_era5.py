"""Unit tests for ERA5 APS helpers (no CDS network)."""

import numpy as np

from modules.meteo.aps_era5.delays import column_ld_lw_m, _svp_hpa
from modules.meteo.aps_era5.pipeline import _era5_ordinals_needed_for_ifgs
from modules.meteo.paths import default_era5_datapath, repo_root
from modules.meteo.aps_era5.slant_ifg import (
    ifg_phase_from_sar_date_columns,
    sar_phase_from_slant_m,
    zenith_to_slant_m,
)


def test_default_era5_datapath_under_data():
    p = default_era5_datapath()
    assert p.name == "era5_cache"
    assert p.parent.name == "data"
    assert p.parent.parent == repo_root()


def test_svp_positive():
    t = np.array([280.0, 250.0])
    s = _svp_hpa(t)
    assert np.all(s > 0)


def test_column_ld_lw_finite():
    n = 20
    z = np.linspace(0, 12000, n)
    t = 280.0 - 0.0065 * z
    p = 1013.25 * np.exp(-z / 8000.0)
    rh = 50.0 * np.ones(n)
    gloc = 9.81
    ld, lw, xi = column_ld_lw_m(z, t, p, rh, gloc)
    assert ld.shape == xi.shape and lw.shape == xi.shape
    assert np.all(np.isfinite(ld)) and np.all(np.isfinite(lw))


def test_era5_ordinals_subset_when_drop_ifg():
    """With drop_ifg_index, only master/slave ordinals of kept IFGs are needed."""
    n_ifg = 3
    ifgday = np.array(
        [
            [100.0, 110.0],
            [100.0, 120.0],
            [110.0, 120.0],
        ],
        dtype=float,
    )
    # Drop IFGs 2 and 3 (1-based) → keep IFG 0 only → ordinals {100, 110}
    drop = np.array([1, 2], dtype=int)
    need = _era5_ordinals_needed_for_ifgs(ifgday, n_ifg, drop)
    assert need is not None
    assert np.array_equal(np.sort(need), [100.0, 110.0])


def test_era5_ordinals_none_when_no_drop():
    assert _era5_ordinals_needed_for_ifgs(np.zeros((1, 2)), 1, np.array([], dtype=int)) is None


def test_ifg_phase_shape():
    day = np.array([738000, 738030, 738060], dtype=float)
    ifgday = np.array([[738000.0, 738030.0], [738000.0, 738060.0]])
    uniq = np.unique(day)
    n_date = len(uniq)
    n_ps = 5
    ph_sar = np.random.randn(n_ps, n_date) * 0.1
    out = ifg_phase_from_sar_date_columns(ph_sar, ifgday, day)
    assert out.shape == (n_ps, 2)


def test_slant_phase_roundtrip():
    z = np.ones((3, 4))
    inc = np.full((3, 4), 0.5)
    s = zenith_to_slant_m(z, inc)
    ph = sar_phase_from_slant_m(s, 0.056)
    assert ph.shape == (3, 4)


if __name__ == "__main__":
    test_svp_positive()
    print("  ok: test_svp_positive")
    test_column_ld_lw_finite()
    print("  ok: test_column_ld_lw_finite")
    test_ifg_phase_shape()
    print("  ok: test_ifg_phase_shape")
    test_slant_phase_roundtrip()
    print("  ok: test_slant_phase_roundtrip")
    print("All tests passed.")
