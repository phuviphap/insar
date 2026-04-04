"""
Slant delays and interferometric phase (rad) from zenith delays — TRAIN ``aps_weather_model_InSAR.m``.
"""

from __future__ import annotations

import numpy as np


def zenith_to_slant_m(zh_m: np.ndarray, inc_rad: np.ndarray) -> np.ndarray:
    """Divide zenith delay by cos(incidence) -> slant (same units)."""
    c = np.cos(np.clip(inc_rad, 0.05, np.pi / 2 - 0.01))
    return zh_m / c


def sar_phase_from_slant_m(d_slant_m: np.ndarray, wavelength_m: float) -> np.ndarray:
    """TRAIN: ``ph_SAR = -4*pi/lambda * d_slant`` with ``lambda`` in metres."""
    lam = float(wavelength_m)
    return -4.0 * np.pi / lam * d_slant_m


def ifg_phase_from_sar_date_columns(
    ph_sar: np.ndarray,
    ifgday: np.ndarray,
    day: np.ndarray,
) -> np.ndarray:
    """
    Build ``ph_tropo`` (n_ps, n_ifg) as ``ph_SAR[:, i_master] - ph_SAR[:, i_slave]``
    per IFG (TRAIN ``aps_weather_model_InSAR.m``).

    Parameters
    ----------
    ph_sar
        (n_ps, n_date) SAR phase per unique acquisition date (same ordering as ``uniq``).
    ifgday
        (n_ifg, 2) master / slave ordinal days (from ``ps['ifgday']``).
    day
        1D array of image ordinal days (``ps['day']`` flattened).
    """
    ifgday = np.asarray(ifgday, dtype=np.float64)
    day = np.asarray(day, dtype=np.float64).ravel()
    uniq = np.unique(day)

    def _ix(dv: float) -> int:
        j = np.where(np.abs(uniq - float(dv)) < 0.51)[0]
        if j.size == 0:
            return -1
        return int(j[0])

    n_ifg = ifgday.shape[0]
    n_ps = ph_sar.shape[0]
    out = np.zeros((n_ps, n_ifg), dtype=np.float64)
    for k in range(n_ifg):
        im = _ix(ifgday[k, 0])
        is_ = _ix(ifgday[k, 1])
        if im < 0 or is_ < 0:
            out[:, k] = np.nan
            continue
        out[:, k] = ph_sar[:, im] - ph_sar[:, is_]
    return out
