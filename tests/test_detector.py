"""Tests for modules/utils/_data_detector.py"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.utils._data_detector import (
    is_capella_file,
    extract_date_from_capella,
    detect_data_type,
    _TSXDetector,
    _CapellaDetector,
)


class TestCapellaDetector:
    def test_valid_capella_filename(self):
        fname = "CAPELLA_C03_SP_GEO_HH_20220115145812_20220115145833.tif"
        assert is_capella_file(fname) is True

    def test_invalid_capella_filename(self):
        assert is_capella_file("S1A_IW_SLC__1SDV_20200901T.zip") is False

    def test_extract_date_capella(self):
        fname = "CAPELLA_C03_SP_GEO_HH_20220115145812_20220115145833.tif"
        assert extract_date_from_capella(fname) == "20220115"

    def test_extract_date_capella_no_match(self):
        assert extract_date_from_capella("random_file.tif") is None

    def test_detector_matches(self):
        fname = "CAPELLA_C03_SP_GEO_HH_20220115145812_20220115145833.tif"
        assert _CapellaDetector.matches(fname) is True

    def test_detector_extract_date(self):
        fname = "CAPELLA_C03_SP_GEO_HH_20220115145812_20220115145833.tif"
        assert _CapellaDetector.extract_date(fname) == "20220115"


class TestTSXDetector:
    def test_tsx_filename(self):
        fname = "TSX1_SAR__MGD_SE___HH_20200901T120000.tar.gz"
        assert _TSXDetector.matches(fname) is True

    def test_tdx_filename(self):
        fname = "TDX1_SAR__MGD_SE___HH_20210301T080000.tar.gz"
        assert _TSXDetector.matches(fname) is True

    def test_non_tsx_filename(self):
        assert _TSXDetector.matches("CAPELLA_C01_SP_GEO_HH_20220101000000_20220101000010.tif") is False

    def test_extract_date_tsx(self):
        fname = "TSX1_SAR__MGD_SE___HH_20200901T120000.tar.gz"
        date = _TSXDetector.extract_date(fname)
        assert date == "20200901"


class TestDetectDataType:
    def test_detects_capella(self):
        fname = "CAPELLA_C03_SP_GEO_HH_20220115145812_20220115145833.tif"
        detector = detect_data_type(fname)
        assert detector is _CapellaDetector

    def test_detects_tsx(self):
        fname = "TSX1_SAR__MGD_SE___HH_20200901T120000.tar.gz"
        detector = detect_data_type(fname)
        assert detector is _TSXDetector

    def test_unknown_returns_none(self):
        assert detect_data_type("S1A_IW_SLC__1SDV_20200901.zip") is None
