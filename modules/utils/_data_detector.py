# type: ignore
"""
Data detector utilities for SAR sensor data.
Provides functions to identify and extract metadata from different SAR sensor data formats.
"""
import os
import re


# -------------------------------------------------------------------------
# Capella Space SAR data detection
# -------------------------------------------------------------------------
# Capella filenames follow the pattern:
#   CAPELLA_<sat>_<mode>_<prod>_<pol>_<YYYYMMDDHHmmss>_<YYYYMMDDHHmmss>[_extended].<ext>
# Example: CAPELLA_C03_SP_GEO_HH_20220115145812_20220115145833.tif

_CAPELLA_PATTERN = re.compile(
    r'^CAPELLA_[A-Z0-9]+_[A-Z]+_[A-Z]+_[A-Z]+_(\d{14})_\d{14}',
    re.IGNORECASE
)


def is_capella_file(filename: str) -> bool:
    """Return True if filename matches Capella Space SAR naming convention."""
    name = os.path.basename(filename)
    return bool(_CAPELLA_PATTERN.match(name))


def extract_date_from_capella(filename: str) -> str:
    """Extract YYYYMMDD date from Capella filename. Returns None if not matched."""
    name = os.path.basename(filename)
    m = _CAPELLA_PATTERN.match(name)
    if m:
        return m.group(1)[:8]  # First 8 chars of 14-digit datetime
    return None


def get_capella_dim_file(folder: str) -> str:
    """
    Find the first .dim file in the given folder (non-recursive).
    Returns the full path to the .dim file, or None if not found.
    """
    if not os.path.exists(folder):
        return None
    for item in os.listdir(folder):
        if item.lower().endswith('.dim'):
            return os.path.join(folder, item)
    return None


# -------------------------------------------------------------------------
# Detector registry — sensor-agnostic date extraction
# -------------------------------------------------------------------------

class _CapellaDetector:
    """Detector for Capella Space SAR data."""

    @staticmethod
    def matches(filename: str) -> bool:
        return is_capella_file(filename)

    @staticmethod
    def extract_date(filename: str) -> str:
        return extract_date_from_capella(filename)


class _TSXDetector:
    """Detector for TerraSAR-X / TanDEM-X data."""

    _TSX_PATTERN = re.compile(r'(\d{8})T', re.IGNORECASE)

    @classmethod
    def matches(cls, filename: str) -> bool:
        name = os.path.basename(filename)
        return name.startswith(('TSX1_SAR__', 'TDX1_SAR__'))

    @classmethod
    def extract_date(cls, filename: str) -> str:
        name = os.path.basename(filename)
        m = cls._TSX_PATTERN.search(name)
        return m.group(1) if m else None


_DETECTORS = [_CapellaDetector, _TSXDetector]


def detect_data_type(filename: str):
    """
    Detect the SAR data type of a file/folder name.

    Returns a detector object with an `extract_date(filename)` method,
    or None if the data type is not recognised.
    """
    for detector in _DETECTORS:
        if detector.matches(filename):
            return detector
    return None
