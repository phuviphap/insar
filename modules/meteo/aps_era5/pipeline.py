"""
End-to-end ERA5 APS: download (optional), delays, ``tca{psver}.mat`` for StaMPS Python.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
import scipy.io as sio

from modules.meteo.aps_era5.cds_retrieve import (
    download_era5_pressure_levels_batch,
    era5_nc_path,
)
from modules.meteo.aps_era5.delays import delays_ps_for_netcdf
from modules.meteo.aps_era5.slant_ifg import (
    ifg_phase_from_sar_date_columns,
    sar_phase_from_slant_m,
    zenith_to_slant_m,
)
from modules.meteo.aps_era5.tca_io import merge_save_tca
from modules.meteo.paths import default_era5_datapath

if TYPE_CHECKING:
    from modules.python.prestamps.ps_parms import Parms


def _ordinal_to_yyyymmdd(ordinal: float) -> str:
    return datetime.fromordinal(int(ordinal)).strftime("%Y%m%d")


def _area_nwse_from_lonlat(
    lon: np.ndarray,
    lat: np.ndarray,
    buf: float,
) -> tuple[float, float, float, float]:
    """Copernicus ``area``: North, West, South, East."""
    return (
        float(np.nanmax(lat) + buf),
        float(np.nanmin(lon) - buf),
        float(np.nanmin(lat) - buf),
        float(np.nanmax(lon) + buf),
    )


def _ordinal_matches(dord: float, ords: np.ndarray) -> bool:
    """Match MATLAB ordinal days (float) with small tolerance; same idea as ``slant_ifg._ix``."""
    if ords.size == 0:
        return False
    return bool(np.any(np.abs(ords.astype(np.float64) - float(dord)) < 0.51))


def _drop_ifg_0based(parms: "Parms") -> np.ndarray:
    """``drop_ifg_index`` is 1-based (MATLAB); return 0-based indices to drop."""
    raw = parms.get("drop_ifg_index")
    if raw is None:
        return np.array([], dtype=int)
    arr = np.asarray(raw, dtype=np.int64).ravel()
    if arr.size == 0:
        return np.array([], dtype=int)
    return (arr - 1).astype(int)


def _orbit_direction_from_stack(current_result: str) -> Optional[str]:
    """
    Read StaMPS ``input/orbit.txt`` (first line: ASCENDING / DESCENDING).

    ``current_result`` in the Python flow is usually ``.../<stack>/process``; ``orbit.txt``
    lives next to ``process`` under ``.../<stack>/input/orbit.txt``. We try both layouts.
    """
    cr = os.path.abspath(str(current_result))
    candidates = [
        os.path.join(cr, "input", "orbit.txt"),
        os.path.join(os.path.dirname(cr), "input", "orbit.txt"),
    ]
    p = next((c for c in candidates if os.path.isfile(c)), None)
    if not p:
        return None
    try:
        with open(p, encoding="utf-8", errors="ignore") as f:
            line = f.readline().strip().upper()
    except OSError:
        return None
    if line.startswith("ASC") or "ASCENDING" in line:
        return "ASCENDING"
    if line.startswith("DESC") or "DESCENDING" in line:
        return "DESCENDING"
    return None


def _era5_ordinals_needed_for_ifgs(
    ifgday: np.ndarray,
    n_ifg: int,
    drop_0: np.ndarray,
) -> Optional[np.ndarray]:
    """
    If only a subset of IFGs is used (``drop_ifg_index``), return the union of master/slave
    ordinal days for **kept** IFGs. Otherwise return None = need all dates in ``day``.
    """
    if drop_0.size == 0:
        return None
    keep = np.setdiff1d(np.arange(n_ifg, dtype=int), drop_0)
    if keep.size == 0:
        return None
    if keep.size >= n_ifg:
        return None
    sub = np.asarray(ifgday, dtype=np.float64)[keep, :]
    return np.unique(sub.ravel())


def compute_era5_tca(
    *,
    current_result: str,
    patch_dir: str,
    parms: "Parms",
    aps_parms: Dict[str, Any],
    psver: int = 2,
) -> str:
    """
    Build ``step6/tca{psver}.mat`` with ``ph_tropo_era5*`` fields (rad).

    If ``aps_parms["era_datapath"]`` is missing or empty, NetCDF files are stored under
    ``<repo>/data/era5_cache`` (or ``INSAR_ERA5_CACHE`` if set).

    **Downloads:** Ordinarily one NetCDF per unique SAR acquisition in ``ps['day']``. If
    ``parms['drop_ifg_index']`` leaves only some IFGs (e.g. ``--unwrap-only-ifg``), CDS
    downloads are restricted to the master/slave dates of those IFGs only; other date
    columns are left zero (IFGs that are dropped get ~0 ERA5 tropo in ``tca``).

    Returns path to written ``tca`` file.
    """
    # ── Resolve orbit direction (used for both era_datapath and UTC_sat lists) ──
    # List convention: [0] = DESCENDING, [1] = ASCENDING.
    # Priority: parms_aps orbit_direction → stack input/orbit.txt → in.json → DESCENDING.
    _orbit_dir = str(aps_parms.get("orbit_direction", "")).strip().upper()
    if not _orbit_dir:
        _orbit_dir = _orbit_direction_from_stack(current_result) or ""
    if not _orbit_dir:
        try:
            import json as _json
            _in_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "in.json")
            with open(os.path.abspath(_in_path), "r") as _f:
                _in_cfg = _json.load(_f)
            _orbit_dir = str(
                (_in_cfg.get("stamps") or {}).get("orbit", {}).get("direction", "")
                or (_in_cfg.get("search") or {}).get("direction", "")
            ).strip().upper()
        except Exception:
            pass
    if not _orbit_dir:
        _orbit_dir = "DESCENDING"
    if _orbit_dir not in ("ASCENDING", "DESCENDING"):
        _orbit_dir = "ASCENDING" if "ASC" in _orbit_dir else "DESCENDING"
    _is_asc = _orbit_dir == "ASCENDING"

    # ── era_datapath: single root dir; files stored under .../DESCENDING or .../ASCENDING ──
    era_datapath_root = aps_parms.get("era_datapath")
    if era_datapath_root is None or (isinstance(era_datapath_root, str) and not str(era_datapath_root).strip()):
        era_datapath_root = os.environ.get("INSAR_ERA5_CACHE") or str(default_era5_datapath())
    era_datapath = os.path.abspath(os.path.join(str(era_datapath_root), _orbit_dir))
    os.makedirs(era_datapath, exist_ok=True)
    print(f"         -> ERA5 NetCDF cache: {era_datapath}")

    # ── UTC_sat: string "HH:MM:SS" or list ["desc_time", "asc_time"] ────────
    _utc_sat_raw = aps_parms.get("UTC_sat") or "06:00:00"
    if isinstance(_utc_sat_raw, list):
        utc_sat = _utc_sat_raw[1] if (_is_asc and len(_utc_sat_raw) > 1) else _utc_sat_raw[0]
        print(f"         -> ERA5: UTC_sat selected '{utc_sat}' for orbit direction '{_orbit_dir}'")
    else:
        utc_sat = _utc_sat_raw

    if isinstance(utc_sat, str):
        parts = utc_sat.replace(";", ":").split(":")
        hour_utc = int(parts[0]) if parts else 6
    else:
        hour_utc = int(utc_sat) if utc_sat else 6

    buf = float(aps_parms.get("region_buffer_deg", 2.0))
    rlat = aps_parms.get("region_lat_range")
    rlon = aps_parms.get("region_lon_range")
    cds_dataset = str(aps_parms.get("cds_dataset", "reanalysis-era5-pressure-levels"))
    auto_dl = bool(aps_parms.get("cds_auto_download", False))
    pressure_levels = aps_parms.get("cds_pressure_levels")
    cds_max_workers = int(aps_parms.get("cds_max_workers", 4))

    ps_path = os.path.join(current_result, patch_dir, f"step4/ps{psver}.mat")
    hgt_path = os.path.join(current_result, patch_dir, f"step4/hgt{psver}.mat")
    la_path = os.path.join(current_result, patch_dir, f"step4/la{psver}.mat")
    if not os.path.isfile(ps_path):
        raise FileNotFoundError(ps_path)
    ps = sio.loadmat(ps_path)
    lonlat = ps["lonlat"]
    lon = lonlat[:, 0].astype(np.float64)
    lat = lonlat[:, 1].astype(np.float64)
    day = ps["day"].astype(np.float64).ravel()
    ifgday = np.asarray(ps["ifgday"], dtype=np.float64)
    n_ifg = int(ps["n_ifg"][0, 0])

    hgt = sio.loadmat(hgt_path)["hgt"].astype(np.float64).ravel()
    if hgt.size != lon.size:
        raise ValueError("hgt length mismatch vs lonlat")

    la = sio.loadmat(la_path)["la"]
    inc = np.asarray(la, dtype=np.float64).ravel()
    if inc.size == 1:
        inc = np.full(lon.shape, inc[0], dtype=np.float64)
    elif inc.size != lon.size:
        inc = np.resize(inc, lon.shape)

    uniq = np.unique(day)
    n_date = uniq.size

    drop_0 = _drop_ifg_0based(parms)
    ords_needed = _era5_ordinals_needed_for_ifgs(ifgday, n_ifg, drop_0)
    if ords_needed is not None:
        print(
            f"         -> ERA5: using {len(ords_needed)} SAR date(s) for kept IFGs only "
            f"(drop_ifg_index set; skipping NetCDF for other acquisition dates)"
        )

    if rlat is not None and rlon is not None:
        area = (float(max(rlat)) + buf, float(min(rlon)) - buf, float(min(rlat)) - buf, float(max(rlon)) + buf)
    else:
        area = _area_nwse_from_lonlat(lon, lat, buf)

    lam = float(parms.get("lambda"))

    zhd_sar = np.zeros((lon.size, n_date), dtype=np.float64)
    zwd_sar = np.zeros((lon.size, n_date), dtype=np.float64)

    # ── Phase 1: batch-download tất cả NetCDF còn thiếu ──────────────────────
    if auto_dl:
        missing_ymds = []
        for dord in uniq:
            if ords_needed is not None and not _ordinal_matches(float(dord), ords_needed):
                continue
            ymd = _ordinal_to_yyyymmdd(float(dord))
            nc_path = era5_nc_path(era_datapath, ymd, hour_utc)
            if not os.path.isfile(nc_path) or os.path.getsize(nc_path) == 0:
                missing_ymds.append(ymd)

        if missing_ymds:
            print(
                f"         -> ERA5: downloading {len(missing_ymds)} NetCDF(s) in parallel "
                f"(max_workers={cds_max_workers}) ...",
                flush=True,
            )
            dl_results = download_era5_pressure_levels_batch(
                era_datapath=era_datapath,
                dates_yyyymmdd=missing_ymds,
                hour_utc=hour_utc,
                area_nwse=area,
                cds_dataset=cds_dataset,
                pressure_levels=pressure_levels,
                max_workers=cds_max_workers,
            )
            failed_dl = [ymd for ymd, out in dl_results.items() if out is None]
            if failed_dl:
                print(
                    f"         -> ERA5: WARNING — download failed for {len(failed_dl)} date(s): {failed_dl}. "
                    "Linear APS will be used for those dates (column = 0).",
                    flush=True,
                )

    # ── Phase 2: tính delay tuần tự theo từng ngày ────────────────────────────
    skipped_ymds: list = []
    for j, dord in enumerate(uniq):
        if ords_needed is not None and not _ordinal_matches(float(dord), ords_needed):
            # No ERA5 for this acquisition; column stays zero → IFGs that only use dropped
            # dates get ~0 tropo here; kept IFGs use downloaded dates only.
            continue
        ymd = _ordinal_to_yyyymmdd(float(dord))
        nc_path = era5_nc_path(era_datapath, ymd, hour_utc)
        if not os.path.isfile(nc_path):
            print(
                f"         -> ERA5: WARNING — NetCDF missing for {ymd}; "
                "using linear APS for this date (column = 0).",
                flush=True,
            )
            skipped_ymds.append(ymd)
            continue
        # After CDS returns, most wall time is local: open NetCDF + per-PS column integration (no tqdm).
        _nps = int(lon.size)
        print(
            f"         -> ERA5: computing zenith delays for {_nps} PS from {os.path.basename(nc_path)} "
            f"(this can take minutes; not frozen)",
            flush=True,
        )
        zhd_col, zwd_col = delays_ps_for_netcdf(nc_path, lon, lat, hgt)
        print(f"         -> ERA5: finished column for SAR date {ymd} (UTC {hour_utc:02d}:00)", flush=True)
        zhd_sar[:, j] = zhd_col
        zwd_sar[:, j] = zwd_col

    if skipped_ymds:
        print(
            f"         -> ERA5: {len(skipped_ymds)} date(s) had no NetCDF — linear APS used: {skipped_ymds}",
            flush=True,
        )

    zd_tot = zhd_sar + zwd_sar
    inc2d = np.broadcast_to(inc[:, np.newaxis], zd_tot.shape)
    st_tot = zenith_to_slant_m(zd_tot, inc2d)
    st_h = zenith_to_slant_m(zhd_sar, inc2d)
    st_w = zenith_to_slant_m(zwd_sar, inc2d)

    ph_tot = sar_phase_from_slant_m(st_tot, lam)
    ph_h = sar_phase_from_slant_m(st_h, lam)
    ph_w = sar_phase_from_slant_m(st_w, lam)

    ph_tropo_era5 = ifg_phase_from_sar_date_columns(ph_tot, ifgday, day)
    ph_tropo_era5_hydro = ifg_phase_from_sar_date_columns(ph_h, ifgday, day)
    ph_tropo_era5_wet = ifg_phase_from_sar_date_columns(ph_w, ifgday, day)

    if ph_tropo_era5.shape[1] != n_ifg:
        raise ValueError(f"ERA5 IFG matrix has {ph_tropo_era5.shape[1]} cols, expected n_ifg={n_ifg}")

    # Reference to ref_ps (same as StaMPS linear APS convention).
    # ph_tropo must be relative — subtract the value at the reference PS so that
    # the reference point has zero tropo correction in every IFG.
    ref_idx = None
    if "ref_ps" in ps:
        _rp = np.asarray(ps["ref_ps"]).ravel()
        if _rp.size > 0 and np.isfinite(_rp[0]):
            ref_idx = int(_rp[0]) - 1   # MATLAB 1-indexed → 0-indexed
    if ref_idx is None or ref_idx < 0 or ref_idx >= ph_tropo_era5.shape[0]:
        # Fallback: use spatial mean across all PS (removes DC offset)
        print("         -> ERA5: ref_ps not found; referencing to spatial mean per IFG")
        ph_tropo_era5 -= np.nanmean(ph_tropo_era5, axis=0, keepdims=True)
        ph_tropo_era5_hydro -= np.nanmean(ph_tropo_era5_hydro, axis=0, keepdims=True)
        ph_tropo_era5_wet -= np.nanmean(ph_tropo_era5_wet, axis=0, keepdims=True)
    else:
        print(f"         -> ERA5: referencing to ref_ps index {ref_idx}")
        ph_tropo_era5 -= ph_tropo_era5[[ref_idx], :]
        ph_tropo_era5_hydro -= ph_tropo_era5_hydro[[ref_idx], :]
        ph_tropo_era5_wet -= ph_tropo_era5_wet[[ref_idx], :]

    out_path = os.path.join(current_result, patch_dir, f"step6/tca{psver}.mat")
    prev_linear = out_path if os.path.isfile(out_path) else None
    merge_save_tca(
        out_path,
        {
            "ph_tropo_era5": ph_tropo_era5,
            "ph_tropo_era5_hydro": ph_tropo_era5_hydro,
            "ph_tropo_era5_wet": ph_tropo_era5_wet,
        },
        keep_linear_from=prev_linear,
    )
    return out_path


def compute_era5_tca_from_step(stamps_step: Any) -> str:
    """Convenience: ``StaMPSStep`` instance with ``current_result``, ``patch_dir``, ``parms``."""
    stamps_step._aps_parms()
    return compute_era5_tca(
        current_result=stamps_step.current_result,
        patch_dir=stamps_step.patch_dir,
        parms=stamps_step.parms,
        aps_parms=stamps_step.aps_parms,
        psver=2,
    )
