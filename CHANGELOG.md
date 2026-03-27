# Changelog

All notable changes to VINSAR are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.0.0] — 2026-03-14

### Added
- ISO 19115 metadata writer (`modules/utils/metadata_writer.py`): automatically
  generates an ISO 19139-compliant XML file alongside every CSV output, including
  spatial extent, temporal extent, CRS (EPSG:4326), sensor lineage, and data
  quality metrics (RMSE, coherence).
- Offline XML validation (`validate_xml()`) using `lxml` with ISO 19139 / APISO
  schema; falls back to well-formedness check when `lxml` is unavailable.
- `tools/sample_metadata.py`: standalone script to generate and validate a sample
  metadata XML from `in.json` without running the full pipeline.
- Unit tests (`tests/test_detector.py`, `tests/test_metadata_writer.py`): 21 tests
  covering sensor detection and ISO 19115 XML generation.
- `__version__ = "1.0.0"` added to `vinsar.py`.
- Top-level `README.md` with installation, configuration, and usage instructions.

### Fixed
- Dual-mode incorrectly enabled for single-orbit projects (`a2ad688`).
- Orbit processing path resolution (`7a3a05d`).
- TomoSAR import error (`fd1eb9c`).
- Incorrect file path detection (`5f27a29`).
- Wrong SNAP graph path bindings (`310d86a`).
- Single and dual orbit processing logic (`a4f6984`).
- Graph path resolution for all sensors (`4ae5389`).
- Import paths across S1, TSX, Capella modules (`4ef286e`).

---

## [Unreleased]

### Removed
- Top-level `tests/` (unit tests for `modules/utils/_data_detector.py` and
  `metadata_writer.py`). APS / ERA5 coverage remains in `modules/meteo/tests/`.
- `tools/sample_metadata.py`. Sample validation and XML generation are still
  available via `modules.utils.metadata_writer` (`write_metadata`, `validate_xml`);
  see README.

### Planned
- CHANGELOG entries for all future releases.
- Automated CI/CD pipeline with pytest integration.
- ISO 19115 metadata for Shapefile outputs (`.shp` + sidecar `.xml`).
