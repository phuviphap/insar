# type: ignore
"""
Pre-made water mask GeoTIFFs (e.g. ``data/mask/water_YYYYMMDD.tif``) — shared by
``stamps_py`` (CSV export) and ``WaterMaskProcessor`` (post-STAMPS / vinsar).

Config under ``in.json["water_mask"]``:
  static_mask_source   : ``"auto"`` | ``"path"``
  static_mask_path     : explicit file when source is ``path`` (relative = repo root)
  static_mask_folder   : folder scanned when source is ``auto`` (default ``data/mask``)

Auto mode picks the file matching ``water_<8-digit date>.tif`` / ``.tiff`` with the
latest date in the filename.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional, Union

__all__ = ["resolve_static_water_mask_path"]


def resolve_static_water_mask_path(
    project_root: Union[str, Path],
    wm_cfg: Dict[str, Any],
    *,
    verbose: bool = True,
) -> Optional[str]:
    """
    Resolve a single-band water mask GeoTIFF path from ``wm_cfg``.

    Returns:
        Absolute path to an existing file, or ``None`` if not found / not configured.
    """
    project_root = Path(project_root).resolve()
    source = str(wm_cfg.get("static_mask_source", "auto")).lower().strip()

    if source == "path":
        raw = str(wm_cfg.get("static_mask_path", "") or "").strip()
        if not raw:
            if verbose:
                print("   -> Warning: static_mask_source=path but static_mask_path is empty")
            return None
        p = Path(raw)
        if not p.is_absolute():
            p = project_root / p
        p = p.resolve()
        if p.is_file():
            if verbose:
                print(f"   -> Using water mask from path: {p}")
            return str(p)
        if verbose:
            print(f"   -> Warning: static water mask path not found: {p}")
        return None

    # auto: newest water_YYYYMMDD.tif(f) in folder
    folder = str(wm_cfg.get("static_mask_folder", "") or "").strip()
    mask_folder = project_root / folder if folder else project_root / "data" / "mask"
    mask_folder = mask_folder.resolve()
    if not mask_folder.is_dir():
        if verbose:
            print(f"   -> Warning: water mask folder not found: {mask_folder}")
        return None

    pat = re.compile(r"water_(\d{8})\.(?:tif|tiff)$", re.IGNORECASE)
    candidates: list[tuple[str, Path]] = []
    try:
        for fname in mask_folder.iterdir():
            if not fname.is_file():
                continue
            m = pat.match(fname.name)
            if m:
                candidates.append((m.group(1), fname.resolve()))
    except OSError as e:
        if verbose:
            print(f"   -> Warning: cannot read water mask folder {mask_folder}: {e}")
        return None

    if not candidates:
        if verbose:
            print(
                f"   -> Warning: no water_YYYYMMDD.tif/.tiff files found in {mask_folder}"
            )
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen = candidates[0][1]
    if verbose:
        print(f"   -> Auto-selected water mask (newest date in name): {chosen.name}")
    return str(chosen)
