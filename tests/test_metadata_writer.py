"""Tests for modules/utils/metadata_writer.py (ISO 19115 XML generation)"""
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.utils.metadata_writer import ISO19115Writer, write_metadata

_SAMPLE_CONFIG = {
    "ITYPE": 1,
    "PROJECT_NAME": "test_project",
    "BBOX": [105.5, 20.0, 106.5, 21.0],
    "DOWNLOAD_RANGE": ["20200901", "20201231"],
    "DA": 0.4,
    "MAX_PERP": 150.0,
    "ENGINE": "PYTHON",
    "STAMPS": "NORMAL",
}

_SAMPLE_STATS = {
    "n_points": 1234,
    "mean_coherence": 0.72,
    "mean_rmse": 0.0035,
    "date_min": "20200901",
    "date_max": "20201231",
}

_NS = {
    "gmd": "http://www.isotc211.org/2005/gmd",
    "gco": "http://www.isotc211.org/2005/gco",
    "gml": "http://www.opengis.net/gml/3.2",   # updated to GML 3.2 (INSPIRE fix)
}


class TestISO19115Writer:
    def _write_and_parse(self, csv_path, direction="DESCENDING", config=None, stats=None):
        cfg = config or _SAMPLE_CONFIG
        qs = stats or _SAMPLE_STATS
        writer = ISO19115Writer(csv_path, direction, cfg, qs)
        xml_path = writer.write()
        return ET.parse(xml_path).getroot(), xml_path

    def test_xml_file_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "INSAR_20200901_TEST_PATCH_1_cr.csv")
            open(csv_path, "w").close()
            root, xml_path = self._write_and_parse(csv_path)
            assert os.path.exists(xml_path)
            assert xml_path.endswith("_metadata.xml")

    def test_root_element_is_md_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test_cr.csv")
            open(csv_path, "w").close()
            root, _ = self._write_and_parse(csv_path)
            assert "MD_Metadata" in root.tag

    def test_file_identifier_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test_cr.csv")
            open(csv_path, "w").close()
            root, _ = self._write_and_parse(csv_path)
            fid = root.find(
                f"{{{_NS['gmd']}}}fileIdentifier/{{{_NS['gco']}}}CharacterString"
            )
            assert fid is not None and len(fid.text) > 0

    def test_bounding_box_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test_cr.csv")
            open(csv_path, "w").close()
            root, _ = self._write_and_parse(csv_path)
            west = root.find(
                f".//{{{_NS['gmd']}}}westBoundLongitude/{{{_NS['gco']}}}Decimal"
            )
            assert west is not None
            assert float(west.text) == _SAMPLE_CONFIG["BBOX"][0]

    def test_temporal_extent_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test_cr.csv")
            open(csv_path, "w").close()
            root, _ = self._write_and_parse(csv_path)
            begin = root.find(f".//{{{_NS['gml']}}}beginPosition")
            assert begin is not None
            assert begin.text == "2020-09-01"

    def test_reference_system_epsg4326(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test_cr.csv")
            open(csv_path, "w").close()
            root, _ = self._write_and_parse(csv_path)
            code_el = root.find(
                f".//{{{_NS['gmd']}}}referenceSystemIdentifier"
                f"//{{{_NS['gmd']}}}code/{{{_NS['gco']}}}CharacterString"
            )
            assert code_el is not None
            assert code_el.text == "EPSG:4326"

    def test_lineage_contains_sensor_info(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test_cr.csv")
            open(csv_path, "w").close()
            root, _ = self._write_and_parse(csv_path)
            stmt = root.find(
                f".//{{{_NS['gmd']}}}LI_Lineage"
                f"/{{{_NS['gmd']}}}statement/{{{_NS['gco']}}}CharacterString"
            )
            assert stmt is not None
            assert "VINSAR" in stmt.text

    def test_write_metadata_convenience(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test_cr.csv")
            open(csv_path, "w").close()
            xml_path = write_metadata(csv_path, "ASCENDING", _SAMPLE_CONFIG, _SAMPLE_STATS)
            assert os.path.exists(xml_path)
