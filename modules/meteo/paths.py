"""Repo root resolution for ``modules/meteo`` (depth-stable)."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return INSAR repository root (parent of ``modules``)."""
    return Path(__file__).resolve().parents[2]


def default_era5_datapath() -> Path:
    """Default NetCDF cache for ERA5 APS: ``<repo>/data/era5_cache``."""
    return repo_root() / "data" / "era5_cache"
