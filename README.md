# VINSAR — SAR Interferometry Processing System

End-to-end InSAR time-series displacement processing framework supporting
Sentinel-1, TerraSAR-X, and Capella Space sensors.

---

## Features

- Multi-sensor support: Sentinel-1 (ESA), TerraSAR-X/TanDEM-X (DLR), Capella Space
- Dual-orbit processing (ASCENDING + DESCENDING) with 3D decomposition
- StaMPS PS/DS persistent scatterer and distributed scatterer analysis
- TomoSAR tomographic InSAR (PSDS and ComSAR modes)
- Python and MATLAB StaMPS engine backends
- ISO 19115 metadata output (ISO 19139 XML) for each CSV result
- Web API (Flask) + Desktop GUI (CustomTkinter) interfaces

---

## Requirements

- Python ≥ 3.10
- SNAP (ESA Sentinel Application Platform) with GPT
- Core Python packages: `numpy`, `scipy`, `pandas`, `geopandas`, `shapely`, `lxml`
- Optional: `statsmodels` (STL decomposition), `pykalman` (Kalman filtering)

Install dependencies:

```bash
pip install numpy scipy pandas geopandas shapely lxml statsmodels pykalman jenkspy
```

---

## Quick Start

### 1. Configure `in.json`

Key parameters:

| Parameter | Description | Example |
|---|---|---|
| `ITYPE` | Sensor type: 1=S1, 2=TSX, 3=Capella | `1` |
| `PROJECT_NAME` | Project identifier | `"london"` |
| `BBOX` | Bounding box `[lon_min, lat_min, lon_max, lat_max]` | `[-0.07, 51.47, 0.05, 51.53]` |
| `DOWNLOAD_RANGE` | Date range `["YYYYMMDD", "YYYYMMDD"]` | `["20200901", "20201231"]` |
| `ENGINE` | Processing engine: `"PYTHON"` or `"MATLAB"` | `"PYTHON"` |
| `DIRECTION` | Orbit direction: `"DESCENDING"`, `"ASCENDING"`, or `""` (both) | `""` |
| `DA` | Amplitude dispersion threshold (PS selection) | `0.4` |
| `MAX_PERP` | Max perpendicular baseline (m) | `150` |

### 2. Configure `control.json`

Enable/disable each processing stage:

```json
{
    "download_run": false,
    "initialize_run": true,
    "mamanger_run": true,
    "master_select_run": true,
    "coreg_ifg_run": true,
    "stamps_export_run": true,
    "stamps_run": true,
    "crlink_run": false
}
```

### 3. Run

```bash
python vinsar.py
```

---

## Project Structure

```
insar/
├── vinsar.py               # Main entry point
├── snap2stamps.py          # SNAP2STAMPS phase dispatcher
├── stamps_py.py            # StaMPS processing (Python engine)
├── stamps_mat.py           # StaMPS processing (MATLAB engine)
├── in.json                 # Input configuration
├── control.json            # Pipeline stage flags
│
├── modules/
│   ├── snap2stamps/
│   │   ├── s1/             # Sentinel-1 SNAP processing
│   │   ├── tsx/            # TerraSAR-X SNAP processing
│   │   └── capella/        # Capella SNAP processing
│   ├── python/
│   │   ├── s1/             # S1 StaMPS Python flow
│   │   ├── tsx/            # TSX StaMPS Python flow
│   │   └── capella/        # Capella StaMPS Python flow
│   ├── meteo/              # APS / ERA5 helpers; tests in meteo/tests/
│   └── utils/
│       ├── metadata_writer.py   # ISO 19115 XML metadata generator
│       ├── crlink.py            # GNSS corner reflector linking
│       └── _data_detector.py   # Sensor file detection registry
│
├── config/
│   ├── config.json         # Project-level configuration
│   └── parser.py           # Configuration manager
│
├── results/                # Processing outputs (CSV, shapefiles)
├── process/                # Intermediate processing data
├── data/                   # Input SAR imagery (incl. optional ERA5 cache)
└── web/                    # Web API (Flask) + React frontend
```

---

## Output Format

Each processing run produces per-patch CSV files in `results/<project>/output/`:

| Column | Description |
|---|---|
| `CODE` | Point identifier (e.g. `PS_0`) |
| `LON`, `LAT` | WGS84 coordinates |
| `HEIGHT` | Ellipsoidal height (m) |
| `COHERENCE` | Mean coherence (0–1) |
| `VLOS` | Mean LOS velocity (m/yr) |
| `INC` | Incidence angle (degrees) |
| `DYYYYMMDD` | Displacement per acquisition date (m) |
| `RMSE_RAW` | Raw phase residual RMSE |
| `MODEL_USED` | Time-series model applied |

An ISO 19115 XML metadata file (`*_metadata.xml`) is automatically generated
alongside each CSV.

---

## ISO 19115 Metadata

VINSAR automatically generates standards-compliant ISO 19115 metadata (ISO 19139
XML encoding) for each output dataset.

To validate an existing metadata XML offline (from the repo root, with `lxml` installed):

```bash
python -c "from modules.utils.metadata_writer import validate_xml; print(validate_xml(r'path/to/file_metadata.xml'))"
```

To upload for online validation (INSPIRE), use any `*_metadata.xml` produced next to your CSV outputs: open https://inspire.ec.europa.eu/validator and upload the file.

---

## Running Tests

Automated tests for APS / ERA5 / meteo tooling live under `modules/meteo/tests/`. Run from the repository root:

```bash
pip install pytest
pytest modules/meteo/tests/ -v
```

---

## Adding a New Sensor

To register a new SAR sensor:

1. Create `modules/snap2stamps/<sensor>/` with `__init__.py` (Manager class) and `bin/` processing stages
2. Create `modules/python/<sensor>/stamps/flow.py` with `run_normal()`
3. Register in `modules/snap2stamps/__init__.py` — add `elif itype == N` branch
4. Add detector to `modules/utils/_data_detector.py` — subclass and append to `_DETECTORS`

---

## License

BSD 3-Clause — see [LICENSE](LICENSE)
