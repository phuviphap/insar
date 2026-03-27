"""
Zenith hydrostatic / wet delays (m) from ERA5 pressure-level fields.
Equations follow TRAIN ``aps_weather_model_SAR.m`` / ``aps_load_era.m`` (Jolivet et al. 2011).
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid

# TRAIN constants (aps_weather_model_SAR.m)
Rd = 287.05
Rv = 461.495
k1 = 0.776
k2 = 0.716
k3 = 3.75e3
g0 = 9.80665
Rmax = 6378137.0
Rmin = 6356752.0


def _svp_hpa(T_k: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure (hPa), Buck + ice blend (TRAIN aps_load_era.m)."""
    T = np.asarray(T_k, dtype=np.float64)
    svpw = 6.1121 * np.exp((17.502 * (T - 273.16)) / (240.97 + T - 273.16))
    svpi = 6.1121 * np.exp((22.587 * (T - 273.16)) / (273.86 + T - 273.16))
    tempbound1 = 273.16
    tempbound2 = 250.16
    wgt = (T - tempbound2) / (tempbound1 - tempbound2)
    svp = svpi + (svpw - svpi) * wgt**2
    svp = np.where(T > tempbound1, svpw, svp)
    svp = np.where(T < tempbound2, svpi, svp)
    return svp


def _geometric_height_m(Geopot: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Geopotential (m2/s2) -> geometric height Z (m)."""
    H = Geopot / g0
    g = 9.80616 * (1 - 0.002637 * np.cos(np.radians(2 * lat_deg)) + 0.0000059 * (np.cos(np.radians(2 * lat_deg))) ** 2)
    Re = np.sqrt(1.0 / ((np.cos(np.radians(lat_deg)) ** 2) / Rmax**2 + (np.sin(np.radians(lat_deg)) ** 2) / Rmin**2))
    return (H * Re) / (g / g0 * Re - H)


def column_ld_lw_m(
    Z_m: np.ndarray,
    T_k: np.ndarray,
    P_hpa: np.ndarray,
    RH_pct: np.ndarray,
    glocal: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Integrated hydrostatic (Ld) and wet (Lw) zenith delays on vertical grid ``XI`` (m),
    TRAIN lines 356-389 (simplified single-column ``gm``).
    """
    Z_m = np.asarray(Z_m, dtype=np.float64).ravel()
    T_k = np.asarray(T_k, dtype=np.float64).ravel()
    P_hpa = np.asarray(P_hpa, dtype=np.float64).ravel()
    RH_pct = np.asarray(RH_pct, dtype=np.float64).ravel()

    svp = _svp_hpa(T_k)
    Ye_hpa = (RH_pct / 100.0) * svp
    Ye_pa = Ye_hpa * 100.0
    Yp_pa = P_hpa * 100.0

    zref = 15000.0
    zincr = 15.0
    XI = np.arange(0.0, zref + zincr, zincr, dtype=np.float64)

    YT = np.interp(XI, Z_m, T_k)
    YeI = np.interp(XI, Z_m, Ye_pa)
    YPI = np.interp(XI, Z_m, Yp_pa)

    tmp1 = (k2 - (Rd * k1 / Rv)) * YeI / YT + k3 * YeI / (YT**2)
    # MATLAB: Lw = 1e-6 * -1 * flipud(cumtrapz(flipud(XI), flipud(tmp1)))
    tmp1_flip = np.flip(tmp1)
    XI_flip = np.flip(XI)
    cum = cumulative_trapezoid(tmp1_flip, XI_flip, initial=0.0)
    Lw = -1e-6 * np.flip(cum)

    gm = float(glocal)
    i_top = int(np.round(zref / zincr)) + 1
    i_top = min(i_top, YPI.size - 1)
    Ld = 1e-6 * ((k1 * Rd / gm) * (YPI - YPI[i_top]))

    return Ld, Lw, XI


def zenith_delays_at_height_m(
    Ld_prof: np.ndarray,
    Lw_prof: np.ndarray,
    XI: np.ndarray,
    h_m: float,
    vertres: float = 5.0,
) -> tuple[float, float]:
    """Sample integrated dry/wet zenith delay (m) at target height ``h_m``."""
    cdI = np.arange(0.0, float(np.max(XI)) + vertres, vertres, dtype=np.float64)
    LdI = np.interp(cdI, XI, Ld_prof)
    LwI = np.interp(cdI, XI, Lw_prof)
    if h_m < 0:
        h_m = 0.0
    idx = int(np.round(h_m / vertres))
    idx = max(0, min(idx, LdI.size - 1))
    return float(LdI[idx]), float(LwI[idx])


def load_era5_netcdf_arrays(path: str):
    """Open CDS ERA5 NetCDF and return (Temp, RH, Geopot, P_hPa, lat, lon) on (lat,lon,level)."""
    try:
        import xarray as xr
    except ImportError as e:
        raise ImportError("Reading ERA5 requires xarray and netcdf4. pip install xarray netcdf4") from e

    ds = xr.open_dataset(path)
    for extra in ("valid_time", "number", "expver"):
        if extra in ds.dims:
            try:
                ds = ds.isel({extra: 0}, drop=True)
            except Exception:
                pass

    def _get(*names):
        for n in names:
            if n in ds:
                return ds[n]
        raise KeyError(f"None of {names} in {list(ds.data_vars)}")

    t = _get("t", "temperature")
    r = _get("r", "relative_humidity")
    z = _get("z", "geopotential")
    lev_name = "level" if "level" in t.dims else ("pressure_level" if "pressure_level" in t.dims else None)
    if lev_name is None:
        raise RuntimeError("Cannot find level dimension in ERA5 file")
    lat_name = "latitude" if "latitude" in t.dims else "lat"
    lon_name = "longitude" if "longitude" in t.dims else "lon"
    try:
        t = t.transpose(lat_name, lon_name, lev_name)
        r = r.transpose(lat_name, lon_name, lev_name)
        z = z.transpose(lat_name, lon_name, lev_name)
    except Exception as e:
        raise RuntimeError(f"ERA5 transpose failed (dims={t.dims}): {e}") from e

    lev = np.asarray(t.coords[lev_name].values, dtype=np.float64)
    Ta = np.asarray(t.values, dtype=np.float64)
    Ra = np.asarray(r.values, dtype=np.float64)
    Za = np.asarray(z.values, dtype=np.float64)
    # TRAIN: flip level (ECMWF order) — surface at high index
    Ta = Ta[:, :, ::-1]
    Ra = Ra[:, :, ::-1]
    Za = Za[:, :, ::-1]
    lev = lev[::-1]

    lats = np.asarray(t.coords[lat_name].values, dtype=np.float64)
    lons = np.asarray(t.coords[lon_name].values, dtype=np.float64)

    P_hpa = np.broadcast_to(lev.reshape(1, 1, -1), Ta.shape)

    if np.nanmax(lons) > 180.5:
        lons = ((lons + 180.0) % 360.0) - 180.0

    return Ta, Ra, Za, P_hpa, lats, lons, lev


def delays_ps_for_netcdf(
    path: str,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    hgt_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Zenith hydrostatic and wet delay (m) at each scatterer from one ERA5 NetCDF.

    Parameters
    ----------
    lon_deg, lat_deg, hgt_m
        Shape (n_ps,). Longitude in degrees (``-180..180`` or ``0..360``).
    """
    from scipy.interpolate import RegularGridInterpolator

    Ta, Ra, Za, P_hpa, lats, lons, _lev = load_era5_netcdf_arrays(path)
    n_ps = lon_deg.size
    # Monotonic increasing axes for RegularGridInterpolator
    if lats[0] > lats[-1]:
        Ta = Ta[::-1, :, :]
        Ra = Ra[::-1, :, :]
        Za = Za[::-1, :, :]
        P_hpa = P_hpa[::-1, :, :]
        lats = lats[::-1]
    if lons[0] > lons[-1]:
        Ta = Ta[:, ::-1, :]
        Ra = Ra[:, ::-1, :]
        Za = Za[:, ::-1, :]
        P_hpa = P_hpa[:, ::-1, :]
        lons = lons[::-1]

    lonq = np.asarray(lon_deg, dtype=np.float64).ravel()
    latq = np.asarray(lat_deg, dtype=np.float64).ravel()
    # Match ERA5 longitude convention
    if np.nanmax(lons) <= 180.5 and np.nanmin(lonq) < 0:
        pass
    elif np.nanmax(lons) > 180.5:
        lonq = np.where(lonq < 0, lonq + 360.0, lonq)

    pts = np.column_stack((latq, lonq))
    nl = Ta.shape[2]
    Tp = np.zeros((n_ps, nl), dtype=np.float64)
    Rp = np.zeros((n_ps, nl), dtype=np.float64)
    Zp = np.zeros((n_ps, nl), dtype=np.float64)
    Pp = np.zeros((n_ps, nl), dtype=np.float64)
    for k in range(nl):
        Ta_k = np.ascontiguousarray(Ta[:, :, k])
        Ra_k = np.ascontiguousarray(Ra[:, :, k])
        Za_k = np.ascontiguousarray(Za[:, :, k])
        P_k = np.ascontiguousarray(P_hpa[:, :, k])
        fi_T = RegularGridInterpolator((lats, lons), Ta_k, bounds_error=False, fill_value=np.nan)
        fi_R = RegularGridInterpolator((lats, lons), Ra_k, bounds_error=False, fill_value=np.nan)
        fi_Z = RegularGridInterpolator((lats, lons), Za_k, bounds_error=False, fill_value=np.nan)
        fi_P = RegularGridInterpolator((lats, lons), P_k, bounds_error=False, fill_value=np.nan)
        Tp[:, k] = fi_T(pts)
        Rp[:, k] = fi_R(pts)
        Zp[:, k] = fi_Z(pts)
        Pp[:, k] = fi_P(pts)

    zhd = np.zeros(n_ps, dtype=np.float64)
    zwd = np.zeros(n_ps, dtype=np.float64)
    hgt_m = np.asarray(hgt_m, dtype=np.float64).ravel()
    for i in range(n_ps):
        lat_i = float(latq[i])
        gloc = float(
            9.80616
            * (1.0 - 0.002637 * np.cos(np.radians(2 * lat_i)) + 0.0000059 * (np.cos(np.radians(2 * lat_i))) ** 2)
        )
        Z_m = _geometric_height_m(Zp[i, :], np.full(Zp.shape[1], lat_i))
        Ld, Lw, XI = column_ld_lw_m(Z_m, Tp[i, :], Pp[i, :], Rp[i, :], gloc)
        zh, zw = zenith_delays_at_height_m(Ld, Lw, XI, hgt_m[i])
        zhd[i] = zh
        zwd[i] = zw
    return zhd, zwd
