"""
Meteorology / APS tooling under ``modules/meteo/``:

- ``aps_era5`` — ERA5 NetCDF, delays, ``tca`` merge
- CLI — run from repo root: ``python -m modules.meteo.sweep``, ``compare_ifg``, ``visualize_tca``, ``compare_tca_stats``

Import: ``from modules.meteo.aps_era5.pipeline import compute_era5_tca``

Tests: ``pytest modules/meteo/tests`` (repo root).
"""

from .paths import default_era5_datapath, repo_root

__all__ = ["default_era5_datapath", "repo_root"]
