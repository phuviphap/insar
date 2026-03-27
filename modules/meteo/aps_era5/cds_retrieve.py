"""
Copernicus CDS ERA5 pressure-level downloads (optional ``cdsapi``).

Requires a CDS account and ``~/.cdsapirc`` (API URL + key), see:
https://cds.climate.copernicus.eu/how-to-api

For dataset ``reanalysis-era5-pressure-levels``, accept the licence on the CDS website
(Download tab → *Manage licences*) or API may return 403 *required licences not accepted*.

Cache layout: ``<era_datapath>/YYYYMMDD/era5_pl_YYYYMMDD_HHMM.nc``
"""

from __future__ import annotations

import os
import time
from typing import List, Optional, Sequence, Tuple

# Default ERA5 pressure levels (hPa)
DEFAULT_PRESSURE_LEVELS: List[str] = [
    "1000",
    "975",
    "950",
    "925",
    "900",
    "875",
    "850",
    "800",
    "750",
    "700",
    "650",
    "600",
    "550",
    "500",
    "400",
    "300",
    "250",
    "200",
    "150",
    "100",
]


def _ensure_cdsapi():
    try:
        import cdsapi  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "ERA5 download requires cdsapi. Install: pip install cdsapi "
            "and configure ~/.cdsapirc (see Copernicus CDS)."
        ) from e
    return __import__("cdsapi")


def era5_nc_path(era_datapath: str, date_yyyymmdd: str, hour: int) -> str:
    """Target NetCDF path for one date and integer hour (UTC)."""
    sub = os.path.join(era_datapath, date_yyyymmdd)
    fname = f"era5_pl_{date_yyyymmdd}_{hour:02d}00.nc"
    return os.path.join(sub, fname)


def download_era5_pressure_levels(
    *,
    era_datapath: str,
    date_yyyymmdd: str,
    hour_utc: int,
    area_nwse: Tuple[float, float, float, float],
    cds_dataset: str = "reanalysis-era5-pressure-levels",
    pressure_levels: Optional[Sequence[str]] = None,
    sleep_s: float = 0.0,
) -> str:
    """
    Download one ERA5 pressure-level NetCDF via CDS if missing.

    Parameters
    ----------
    area_nwse
        Copernicus ``area``: (North, West, South, East) in degrees.
        Avoid extremely small boxes (e.g. sub-0.25°); CDS/MARS may fail with
        *non-empty area crop/mask* if the selection does not cover grid points.
    """
    hour_utc = int(hour_utc) % 24
    out = era5_nc_path(era_datapath, date_yyyymmdd, hour_utc)
    if os.path.isfile(out) and os.path.getsize(out) > 0:
        return out

    os.makedirs(os.path.dirname(out), exist_ok=True)
    y, m, d = date_yyyymmdd[:4], date_yyyymmdd[4:6], date_yyyymmdd[6:8]
    levels = list(pressure_levels) if pressure_levels else DEFAULT_PRESSURE_LEVELS
    tstr = f"{hour_utc:02d}:00"

    cdsapi = _ensure_cdsapi()
    client = cdsapi.Client()
    req = {
        "product_type": "reanalysis",
        "data_format": "netcdf",
        "variable": [
            "geopotential",
            "temperature",
            "relative_humidity",
        ],
        "pressure_level": levels,
        "year": y,
        "month": m,
        "day": d,
        "time": tstr,
        "area": list(area_nwse),
    }
    client.retrieve(cds_dataset, req, out)
    if sleep_s > 0:
        time.sleep(sleep_s)
    return out
