"""Tests for cds_retrieve.

- Default tests: no network; ``cdsapi`` is mocked where needed.
- Live CDS: set ``INSAR_TEST_CDS=1``, ``pip install cdsapi``, ``~/.cdsapirc``, and on
  https://cds.climate.copernicus.eu/ accept the **ERA5 pressure levels** dataset licence
  (tab Download → *Manage licences*). Otherwise CDS returns 403 *licences not accepted*.

  Live area uses ``search.bbox`` from ``in.json`` (``[lon_min, lat_min, lon_max, lat_max]``)
  plus ``region_buffer_deg``-style padding (default 2°, same as ``aps_era5.pipeline``;
  override with ``INSAR_ERA5_BUF_DEG``). Alternative config path: ``INSAR_IN_JSON``.
"""

from __future__ import annotations

import importlib.util
import json
import os
from unittest.mock import MagicMock, patch

import pytest

from modules.meteo.paths import repo_root

project_root = str(repo_root())

# Load module file directly so aps_era5.__init__ (numpy/pipeline) is not imported.
_CDS_PATH = os.path.join(
    project_root,
    "modules",
    "meteo",
    "aps_era5",
    "cds_retrieve.py",
)
_spec = importlib.util.spec_from_file_location("cds_retrieve_standalone", _CDS_PATH)
cds = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(cds)
era5_nc_path = cds.era5_nc_path
download_era5_pressure_levels = cds.download_era5_pressure_levels


def _search_bbox_to_area_nwse(
    bbox: list[float], *, buf_deg: float
) -> tuple[float, float, float, float]:
    """``in.json`` search.bbox → Copernicus ``area`` (N, W, S, E); same corners as ``pipeline`` with ranges."""
    lon_min, lat_min, lon_max, lat_max = bbox
    return (
        float(lat_max + buf_deg),
        float(lon_min - buf_deg),
        float(lat_min - buf_deg),
        float(lon_max + buf_deg),
    )


def _load_search_bbox_from_in_json(root: str) -> list[float]:
    path = os.environ.get("INSAR_IN_JSON") or os.path.join(root, "in.json")
    if not os.path.isfile(path):
        pytest.skip(f"missing {path} (set INSAR_IN_JSON to override)")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    bbox = data.get("search", {}).get("bbox") or data.get("BBOX")
    if not bbox or len(bbox) != 4 or not all(x is not None for x in bbox):
        pytest.skip(f"search.bbox (or BBOX) missing/invalid in {path}")
    return [float(x) for x in bbox]


def test_search_bbox_to_area_nwse():
    bbox = [105.0, 20.0, 107.0, 22.0]
    assert _search_bbox_to_area_nwse(bbox, buf_deg=2.0) == (24.0, 103.0, 18.0, 109.0)


def test_era5_nc_path():
    p = era5_nc_path("/data/era5", "20220327", 12)
    assert p.replace("\\", "/").endswith("20220327/era5_pl_20220327_1200.nc")


def test_download_returns_cached_without_cds(tmp_path):
    day = "20220327"
    sub = tmp_path / day
    sub.mkdir()
    out = sub / "era5_pl_20220327_1200.nc"
    out.write_bytes(b"\x00")
    got = download_era5_pressure_levels(
        era_datapath=str(tmp_path),
        date_yyyymmdd=day,
        hour_utc=12,
        area_nwse=(21.0, 105.0, 20.0, 106.0),
    )
    assert os.path.normpath(got) == os.path.normpath(str(out))


def test_download_wraps_hour_utc(tmp_path):
    """hour_utc is reduced mod 24 before path / cache check."""
    day = "20220327"
    sub = tmp_path / day
    sub.mkdir()
    out = sub / "era5_pl_20220327_0100.nc"
    out.write_bytes(b"x")
    got = download_era5_pressure_levels(
        era_datapath=str(tmp_path),
        date_yyyymmdd=day,
        hour_utc=25,
        area_nwse=(21.0, 105.0, 20.0, 106.0),
    )
    assert os.path.normpath(got) == os.path.normpath(str(out))


@patch.object(cds, "_ensure_cdsapi")
def test_download_missing_calls_retrieve(mock_ensure, tmp_path):
    fake_cds = MagicMock()
    client = MagicMock()
    fake_cds.Client.return_value = client
    mock_ensure.return_value = fake_cds

    out = download_era5_pressure_levels(
        era_datapath=str(tmp_path),
        date_yyyymmdd="20220327",
        hour_utc=12,
        area_nwse=(21.0, 105.0, 20.0, 106.0),
        pressure_levels=["1000", "850"],
    )

    fake_cds.Client.assert_called_once()
    client.retrieve.assert_called_once()
    call_args = client.retrieve.call_args[0]
    assert call_args[0] == "reanalysis-era5-pressure-levels"
    req = call_args[1]
    assert req["year"] == "2022"
    assert req["month"] == "03"
    assert req["day"] == "27"
    assert req["time"] == "12:00"
    assert req["pressure_level"] == ["1000", "850"]
    assert req["data_format"] == "netcdf"
    assert req["area"] == [21.0, 105.0, 20.0, 106.0]
    assert out.replace("\\", "/").endswith("20220327/era5_pl_20220327_1200.nc")


@pytest.mark.skipif(
    os.environ.get("INSAR_TEST_CDS") != "1",
    reason="set INSAR_TEST_CDS=1 for live CDS (network + ~/.cdsapirc + pip install cdsapi)",
)
def test_download_live_cds_smoke(tmp_path):
    """One real ERA5-PL request: ``in.json`` ``search.bbox`` + buffer, two levels."""
    try:
        import cdsapi  # noqa: F401
    except ImportError as e:
        pytest.skip(f"install cdsapi in this interpreter: pip install cdsapi ({e})")
    cred = os.path.expanduser("~/.cdsapirc")
    if not os.path.isfile(cred):
        pytest.skip(f"missing CDS credentials file: {cred}")

    _cds_era5_pl_licence_url = (
        "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels"
        "?tab=download#manage-licences"
    )
    buf = float(os.environ.get("INSAR_ERA5_BUF_DEG", "2.0"))
    bbox = _load_search_bbox_from_in_json(project_root)
    area_nwse = _search_bbox_to_area_nwse(bbox, buf_deg=buf)
    try:
        out = download_era5_pressure_levels(
            era_datapath=str(tmp_path),
            date_yyyymmdd="20220327",
            hour_utc=12,
            area_nwse=area_nwse,
            pressure_levels=["1000", "850"],
        )
    except Exception as e:
        err = str(e).lower()
        if "403" in str(e) and ("licence" in err or "license" in err):
            pytest.skip(
                "CDS 403: accept the ERA5 pressure-levels licence, then retry — "
                + _cds_era5_pl_licence_url
            )
        raise
    assert os.path.isfile(out)
    assert os.path.getsize(out) > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
