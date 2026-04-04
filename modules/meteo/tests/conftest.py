"""Pytest for ``modules.meteo``: ensure INSAR repo root is importable as ``modules``."""

from __future__ import annotations

import sys
from pathlib import Path

_repo = Path(__file__).resolve().parents[3]
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))
