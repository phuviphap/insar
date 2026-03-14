"""
tools/sample_metadata.py
========================
Standalone script: generate + validate a sample ISO 19115 metadata XML
from the current in.json — without needing to run the full processing pipeline.

Usage
-----
    python tools/sample_metadata.py               # generate & validate
    python tools/sample_metadata.py --no-validate # generate only
    python tools/sample_metadata.py --validate-only path/to/existing.xml

Steps performed
---------------
1. Read in.json from the project root.
2. Generate a sample *_metadata.xml in the project root (temp CSV path).
3. Validate the XML offline (well-formedness + ISO 19139 schema if lxml available).
4. Print the XML path for upload to the INSPIRE online validator.
"""

import argparse
import json
import os
import sys

# ── Ensure project root is on sys.path ────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.utils.metadata_writer import write_metadata, validate_xml

_INSPIRE_URL = "https://inspire.ec.europa.eu/validator"
_SAMPLE_CSV  = os.path.join(_ROOT, "sample_output_cr.csv")
_IN_JSON     = os.path.join(_ROOT, "in.json")


def _load_config() -> dict:
    if not os.path.exists(_IN_JSON):
        print(f"[ERROR] in.json not found at: {_IN_JSON}")
        sys.exit(1)
    with open(_IN_JSON) as f:
        cfg = json.load(f)
    # Strip sensitive fields from display (not from generation)
    display = {k: v for k, v in cfg.items() if k not in ("TOKEN",)}
    print(f"[INFO] Loaded in.json: PROJECT={display.get('PROJECT_NAME')}, "
          f"ITYPE={display.get('ITYPE')}, BBOX={display.get('BBOX')}")
    return cfg


def generate(cfg: dict) -> str:
    """Generate a sample metadata XML. Returns the XML path."""
    sample_stats = {
        "n_points": 0,       # 0 = no real data, just structural test
        "date_min": (cfg.get("DOWNLOAD_RANGE") or [None])[0],
        "date_max": (cfg.get("DOWNLOAD_RANGE") or [None, None])[1],
    }
    direction = cfg.get("DIRECTION") or "DESCENDING"

    # Create an empty placeholder CSV so the writer has a valid path
    open(_SAMPLE_CSV, "w").close()

    xml_path = write_metadata(_SAMPLE_CSV, direction, cfg, sample_stats)
    print(f"\n[STEP 1] XML generated: {xml_path}")
    return xml_path


def validate(xml_path: str):
    """Run offline validation and print instructions for online validation."""
    print(f"\n[STEP 2 / STEP 3] Validating: {xml_path}")
    result = validate_xml(xml_path)

    print("\n-- Validation summary ------------------------------------------")
    print(f"  Well-formed  : {'YES' if result['well_formed'] else 'NO'}")
    sv = result["schema_valid"]
    print(f"  Schema-valid : {'YES' if sv is True else 'NO' if sv is False else 'SKIPPED (lxml not installed)'}")

    if result["errors"]:
        print("\n  Issues found:")
        for err in result["errors"]:
            print(f"    - {err}")
    else:
        print("  No issues found.")

    print("\n-- Online validator (INSPIRE) ----------------------------------")
    print(f"  1. Open : {_INSPIRE_URL}")
    print(f"  2. Upload: {xml_path}")
    print("  3. Select test suite: 'Conformance Class 1 - Common requirements'")
    print("----------------------------------------------------------------\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-validate", action="store_true",
                        help="Generate XML but skip validation")
    parser.add_argument("--validate-only", metavar="XML_PATH",
                        help="Validate an existing XML file (skip generation)")
    args = parser.parse_args()

    if args.validate_only:
        if not os.path.exists(args.validate_only):
            print(f"[ERROR] File not found: {args.validate_only}")
            sys.exit(1)
        validate(args.validate_only)
        return

    cfg = _load_config()
    xml_path = generate(cfg)

    if not args.no_validate:
        validate(xml_path)


if __name__ == "__main__":
    main()
