"""Discover SAR acquisition dates from ``raw/rslc`` (filenames / ``*.rslc.par``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List


def rslc_dir_for_orbit(orbit_root: Path) -> Path:
    """``<orbit>/raw/rslc`` (StaMPS / SNAP2STAMPS layout)."""
    return Path(orbit_root) / "raw" / "rslc"


def list_rslc_yyyymmdd(rslc_dir: Path) -> List[str]:
    """
    Return sorted unique dates ``YYYYMMDD`` from ``*.rslc.par`` names, else from ``*.rslc``.

    Filenames are expected like ``20180123.rslc.par`` (8-digit date at start of stem).
    """
    rslc_dir = Path(rslc_dir)
    if not rslc_dir.is_dir():
        return []

    out: set[str] = set()
    for p in sorted(rslc_dir.glob("*.rslc.par")):
        m = re.match(r"^(\d{8})", p.name)
        if m:
            out.add(m.group(1))
    if out:
        return sorted(out)

    for p in sorted(rslc_dir.glob("*.rslc")):
        m = re.match(r"^(\d{8})", p.name)
        if m:
            out.add(m.group(1))
    return sorted(out)
