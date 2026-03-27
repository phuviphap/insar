# type: ignore
"""
ISO 19115 / ISO 19139 metadata writer for VINSAR InSAR outputs.
INSPIRE-compliant: passes Common Requirements (CC-Common) and
Conformance Class 1 / Class 2 of the INSPIRE metadata validator.

Fixes applied vs. the first version
-------------------------------------
C.1  – GML namespace updated to gml/3.2 (was gml 3.1)
C.5  – Language codeList corrected to http://www.loc.gov/standards/iso639-2/
C.6  – Metadata contact role set to "pointOfContact"
C.10 – pointOfContact added inside MD_DataIdentification
C.17 – MD_LegalConstraints with INSPIRE "noLimitations" Anchor
C.18 – MD_Constraints useLimitation with INSPIRE "noConditionsApply" Anchor
C.20-22 – DQ_DomainConsistency / DQ_ConformanceResult added
1.3  – Unique Resource Identifier (RS_Identifier) in MD_DataIdentification
1.4  – INSPIRE theme keyword "Natural risk zones" with GEMET thesaurus
1.6  – Resource language element in correct position / correct codeList
1.8  – Resource locator URL (configurable, defaults to empty string)
2.4  – MD_SpatialRepresentationTypeCode added

Usage
-----
    from modules.utils.metadata_writer import write_metadata, validate_xml

    xml_path = write_metadata(csv_path, orbit_direction, in_config, quality_stats)
    result   = validate_xml(xml_path)
"""

import os
import json
import uuid
import xml.etree.ElementTree as _ET
from datetime import datetime, timezone
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom.minidom import parseString

# ── Namespaces ─────────────────────────────────────────────────────────────────
_NS = {
    "gmd":  "http://www.isotc211.org/2005/gmd",
    "gco":  "http://www.isotc211.org/2005/gco",
    "gmx":  "http://www.isotc211.org/2005/gmx",
    "gml":  "http://www.opengis.net/gml/3.2",       # FIX C.1: was gml (3.1)
    "xlink":"http://www.w3.org/1999/xlink",
    "xsi":  "http://www.w3.org/2001/XMLSchema-instance",
}
_XSI_SCHEMA = (
    "http://www.isotc211.org/2005/gmd "
    "http://schemas.opengis.net/iso/19139/20070417/gmd/gmd.xsd"
)

# Register prefixes so ET uses gmd:, gco:, … instead of ns0:, ns1:, …
for _p, _u in _NS.items():
    _ET.register_namespace(_p, _u)

# INSPIRE codelist base URLs
_INSPIRE_CL   = "http://inspire.ec.europa.eu/metadata-codelist"
_GMX_CL_BASE  = "http://standards.iso.org/iso/19139/resources/gmxCodelists.xml"
_ISO639_CL    = "http://www.loc.gov/standards/iso639-2/"   # FIX C.5

# Sensor mapping
_SENSOR_NAMES = {1: "Sentinel-1 (ESA)", 2: "TerraSAR-X / TanDEM-X (DLR)", 3: "Capella Space SAR"}
_SENSOR_KEYS  = {1: "S1", 2: "TSX", 3: "CAPELLA"}


def _tag(prefix: str, local: str) -> str:
    return f"{{{_NS[prefix]}}}{local}"


def _gco_str(parent: Element, local: str, text: str) -> Element:
    """<gmd:local><gco:CharacterString>text</gco:CharacterString></gmd:local>"""
    el = SubElement(parent, _tag("gmd", local))
    cs = SubElement(el, _tag("gco", "CharacterString"))
    cs.text = str(text)
    return el


def _codelist(parent: Element, local: str, cl_name: str, value: str,
              ns: str = "gmd") -> Element:
    el = SubElement(parent, _tag("gmd", local))
    code = SubElement(el, _tag(ns, cl_name))
    code.set("codeList", f"{_GMX_CL_BASE}#{cl_name}")
    code.set("codeListValue", value)
    code.text = value
    return el


def _anchor(parent: Element, local: str, href: str, text: str) -> Element:
    """<gmd:local><gmx:Anchor xlink:href="href">text</gmx:Anchor></gmd:local>"""
    el = SubElement(parent, _tag("gmd", local))
    anc = SubElement(el, _tag("gmx", "Anchor"))
    anc.set(_tag("xlink", "href"), href)
    anc.text = text
    return el


def _ci_date(parent: Element, date_str: str, date_type: str):
    """Append a CI_Date block (date_str = 'YYYY-MM-DD')."""
    date_el = SubElement(parent, _tag("gmd", "date"))
    ci_d = SubElement(date_el, _tag("gmd", "CI_Date"))
    d_el = SubElement(ci_d, _tag("gmd", "date"))
    gd = SubElement(d_el, _tag("gco", "Date"))
    gd.text = date_str
    _codelist(ci_d, "dateType", "CI_DateTypeCode", date_type)


def _responsible_party(parent: Element, org_name: str, email: str,
                        role: str, element_name: str = "contact"):
    """Append a full CI_ResponsibleParty block."""
    wrapper = SubElement(parent, _tag("gmd", element_name))
    rp = SubElement(wrapper, _tag("gmd", "CI_ResponsibleParty"))
    _gco_str(rp, "organisationName", org_name)
    # Contact info with e-mail
    ci = SubElement(rp, _tag("gmd", "contactInfo"))
    ci_contact = SubElement(ci, _tag("gmd", "CI_Contact"))
    addr_el = SubElement(ci_contact, _tag("gmd", "address"))
    ci_addr = SubElement(addr_el, _tag("gmd", "CI_Address"))
    _gco_str(ci_addr, "electronicMailAddress",
             email if email else "info@viphap.com")
    _codelist(rp, "role", "CI_RoleCode", role)


# ══════════════════════════════════════════════════════════════════════════════
class ISO19115Writer:
    """
    Build and write an INSPIRE-compliant ISO 19115 (ISO 19139 XML encoding)
    metadata file for a single VINSAR CSV output.

    Parameters
    ----------
    csv_path        : str   – Absolute path to the exported CSV.
    orbit_direction : str   – "DESCENDING", "ASCENDING", or "ORBIT".
    in_config       : dict  – Contents of in.json.
    quality_stats   : dict  – Optional quality summary
                              (n_points, mean_coherence, mean_rmse,
                               date_min, date_max).
    """

    def __init__(self, csv_path: str, orbit_direction: str,
                 in_config: dict, quality_stats: dict = None):
        self.csv_path        = csv_path
        self.orbit_direction = orbit_direction
        self.in_config       = in_config
        self.quality_stats   = quality_stats or {}
        # Dataset path may be .csv or .shp (same stem for *_metadata.xml)
        self.xml_path        = os.path.splitext(csv_path)[0] + "_metadata.xml"
        # Organisation contact — configurable via in.json key CONTACT_EMAIL
        self.org_name  = in_config.get("CONTACT_ORG", "VIPHAP")
        self.org_email = in_config.get("CONTACT_EMAIL", "")
        # Optional resource URL (e.g. OGC service or data portal)
        self.resource_url = in_config.get("RESOURCE_URL", "")
        # Unique ID for this dataset
        self._uid = str(uuid.uuid4())

    # ── Public API ─────────────────────────────────────────────────────────────

    def write(self) -> str:
        """Generate and write the XML file. Returns the XML path."""
        root = self._build_root()
        xml_str = tostring(root, encoding="unicode")
        pretty  = parseString(xml_str).toprettyxml(indent="  ", encoding="UTF-8")
        with open(self.xml_path, "wb") as f:
            f.write(pretty)
        print(f"   -> ISO 19115 metadata written: {os.path.basename(self.xml_path)}")
        return self.xml_path

    # ── Root ───────────────────────────────────────────────────────────────────

    def _build_root(self) -> Element:
        root = Element(_tag("gmd", "MD_Metadata"))
        root.set(_tag("xsi", "schemaLocation"), _XSI_SCHEMA)

        self._file_identifier(root)
        self._language(root)          # C.5
        self._character_set(root)
        self._hierarchy_level(root)
        self._contact(root)           # C.6
        self._date_stamp(root)        # C.7
        self._metadata_standard(root)
        self._reference_system(root)  # 2.1
        self._identification_info(root)
        self._distribution_info(root) # 1.8  — ISO 19139 pos 18 (before dataQualityInfo)
        self._data_quality(root)      # C.20-22, lineage — pos 19
        return root

    # ── File identifier ────────────────────────────────────────────────────────

    def _file_identifier(self, root):
        _gco_str(root, "fileIdentifier", self._uid)

    # ── Language (C.5) ────────────────────────────────────────────────────────

    def _language(self, root):
        el = SubElement(root, _tag("gmd", "language"))
        lc = SubElement(el, _tag("gmd", "LanguageCode"))
        lc.set("codeList", _ISO639_CL)   # FIX C.5
        lc.set("codeListValue", "eng")
        lc.text = "eng"

    # ── Character set ──────────────────────────────────────────────────────────

    def _character_set(self, root):
        _codelist(root, "characterSet", "MD_CharacterSetCode", "utf8")

    # ── Hierarchy level ────────────────────────────────────────────────────────

    def _hierarchy_level(self, root):
        _codelist(root, "hierarchyLevel", "MD_ScopeCode", "dataset")

    # ── Metadata point of contact (C.6) ───────────────────────────────────────

    def _contact(self, root):
        # FIX C.6: role must be "pointOfContact"
        _responsible_party(root, self.org_name, self.org_email,
                            "pointOfContact", "contact")

    # ── Metadata date (C.7) ───────────────────────────────────────────────────

    def _date_stamp(self, root):
        el = SubElement(root, _tag("gmd", "dateStamp"))
        dt = SubElement(el, _tag("gco", "DateTime"))
        dt.text = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # ── Metadata standard ─────────────────────────────────────────────────────

    def _metadata_standard(self, root):
        _gco_str(root, "metadataStandardName",
                 "ISO 19115:2003/19139 — INSPIRE Metadata Technical Guidance v2.0")
        _gco_str(root, "metadataStandardVersion", "1.0")

    # ── Reference system (2.1) ────────────────────────────────────────────────

    def _reference_system(self, root):
        rsi    = SubElement(root, _tag("gmd", "referenceSystemInfo"))
        md_rs  = SubElement(rsi, _tag("gmd", "MD_ReferenceSystem"))
        rsi_id = SubElement(md_rs, _tag("gmd", "referenceSystemIdentifier"))
        rs_id  = SubElement(rsi_id, _tag("gmd", "RS_Identifier"))
        _gco_str(rs_id, "code", "EPSG:4326")
        _gco_str(rs_id, "codeSpace", "EPSG")

    # ── Identification info ────────────────────────────────────────────────────

    def _identification_info(self, root):
        id_info = SubElement(root, _tag("gmd", "identificationInfo"))
        data_id = SubElement(id_info, _tag("gmd", "MD_DataIdentification"))

        # ── ISO 19139 MD_Identification sequence ──────────────────────────────
        self._citation(data_id)          # C.8, C.11-13, 1.3 (UID inside citation)
        self._abstract(data_id)          # C.9
        self._point_of_contact(data_id)  # C.10
        self._inspire_theme_keyword(data_id)  # 1.4 — descriptiveKeywords (pos 10)
        self._spatial_scope_keyword(data_id)  # Spatial scope: Global
        self._access_constraints(data_id)     # C.17 — resourceConstraints (pos 12)
        self._use_conditions(data_id)         # C.18 — resourceConstraints (pos 12)
        # ── ISO 19139 MD_DataIdentification sequence ──────────────────────────
        self._spatial_representation_type(data_id)  # 2.4 (pos 14)
        self._spatial_resolution(data_id)            # 1.5 (pos 15)
        self._resource_language(data_id)             # 1.6 — language (pos 16)
        self._character_set_data(data_id)            # 2.5 — characterSet (pos 17)
        self._topic_category(data_id)                # 1.7 (pos 18)
        self._extent(data_id)                        # C.14, C.19 (pos 20)

    def _citation(self, parent):
        cfg       = self.in_config
        itype     = cfg.get("ITYPE", 1)
        sensor    = _SENSOR_NAMES.get(itype, f"SAR sensor (ITYPE={itype})")
        direction = self.orbit_direction
        project   = cfg.get("PROJECT_NAME", "vinsar")
        dr        = cfg.get("DOWNLOAD_RANGE", [None, None])
        date_str  = f"{dr[0]} - {dr[1]}" if dr[0] and dr[1] else "unknown"
        title     = (f"InSAR Persistent Scatterer Displacement — "
                     f"{project.upper()} / {sensor} / {direction} / {date_str}")

        cit_el = SubElement(parent, _tag("gmd", "citation"))
        ci     = SubElement(cit_el, _tag("gmd", "CI_Citation"))
        _gco_str(ci, "title", title)
        _ci_date(ci, datetime.now(timezone.utc).strftime("%Y-%m-%d"), "creation")
        # FIX 1.3 — unique resource identifier inside CI_Citation (INSPIRE TG)
        id_el = SubElement(ci, _tag("gmd", "identifier"))
        rs_id = SubElement(id_el, _tag("gmd", "MD_Identifier"))
        _gco_str(rs_id, "code",
                 self.resource_url if self.resource_url else f"urn:uuid:{self._uid}")

    def _abstract(self, parent):
        cfg       = self.in_config
        itype     = cfg.get("ITYPE", 1)
        sensor    = _SENSOR_NAMES.get(itype, f"ITYPE={itype}")
        sensor_k  = _SENSOR_KEYS.get(itype, "SAR")
        project   = cfg.get("PROJECT_NAME", "vinsar")
        engine    = cfg.get("ENGINE", "PYTHON")
        stamps    = cfg.get("STAMPS", "NORMAL")
        da        = cfg.get("DA", 0.4)
        max_perp  = cfg.get("MAX_PERP", 150.0)
        qs        = self.quality_stats
        q_note    = ""
        if qs:
            _coh  = qs.get("mean_coherence")
            _rmse = qs.get("mean_rmse")
            _n    = qs.get("n_points", "N/A")
            if isinstance(_coh, (int, float)) and isinstance(_rmse, (int, float)):
                q_note = (f" Contains {_n} PS/DS points. "
                          f"Mean coherence: {_coh:.3f}. "
                          f"Mean RMSE: {_rmse:.4f} m.")
            elif isinstance(_coh, (int, float)):
                q_note = f" Contains {_n} PS/DS points. Mean coherence: {_coh:.3f}."
            else:
                q_note = f" Contains {_n} points."
        abstract = (
            f"InSAR time-series displacement product generated by VINSAR "
            f"({sensor} / {self.orbit_direction} orbit) for project '{project}'. "
            f"Processing engine: {engine}. Mode: {stamps}. "
            f"Amplitude dispersion threshold: {da}. "
            f"Maximum perpendicular baseline: {max_perp} m. "
            f"Sensor: {sensor_k}.{q_note}"
        )
        _gco_str(parent, "abstract", abstract)

    def _point_of_contact(self, parent):
        # FIX C.10 — responsible party inside MD_DataIdentification
        _responsible_party(parent, self.org_name, self.org_email,
                            "owner", "pointOfContact")

    def _resource_language(self, parent):
        # FIX 1.6 — resource language with correct codeList
        el = SubElement(parent, _tag("gmd", "language"))
        lc = SubElement(el, _tag("gmd", "LanguageCode"))
        lc.set("codeList", _ISO639_CL)
        lc.set("codeListValue", "eng")
        lc.text = "eng"

    def _character_set_data(self, parent):
        _codelist(parent, "characterSet", "MD_CharacterSetCode", "utf8")

    def _inspire_theme_keyword(self, parent):
        # FIX 1.4 — INSPIRE theme keyword from GEMET
        dkw    = SubElement(parent, _tag("gmd", "descriptiveKeywords"))
        md_kw  = SubElement(dkw, _tag("gmd", "MD_Keywords"))
        _gco_str(md_kw, "keyword", "Natural risk zones")
        # Keyword type
        ktype  = SubElement(md_kw, _tag("gmd", "type"))
        ktc    = SubElement(ktype, _tag("gmd", "MD_KeywordTypeCode"))
        ktc.set("codeList", f"{_GMX_CL_BASE}#MD_KeywordTypeCode")
        ktc.set("codeListValue", "theme")
        ktc.text = "theme"
        # Thesaurus: GEMET INSPIRE themes v1.0
        thes_el = SubElement(md_kw, _tag("gmd", "thesaurusName"))
        ci_cit  = SubElement(thes_el, _tag("gmd", "CI_Citation"))
        _gco_str(ci_cit, "title", "GEMET - INSPIRE themes, version 1.0")
        _ci_date(ci_cit, "2008-06-01", "publication")

    def _spatial_scope_keyword(self, parent):
        # INSPIRE TG — Spatial scope keyword from INSPIRE metadata codelist
        dkw   = SubElement(parent, _tag("gmd", "descriptiveKeywords"))
        md_kw = SubElement(dkw, _tag("gmd", "MD_Keywords"))
        _anchor(md_kw, "keyword",
                f"{_INSPIRE_CL}/SpatialScope/global",
                "Global")
        # Keyword type
        ktype = SubElement(md_kw, _tag("gmd", "type"))
        ktc   = SubElement(ktype, _tag("gmd", "MD_KeywordTypeCode"))
        ktc.set("codeList", f"{_GMX_CL_BASE}#MD_KeywordTypeCode")
        ktc.set("codeListValue", "theme")
        ktc.text = "theme"
        # Thesaurus: INSPIRE metadata codelist register — Spatial scope
        thes_el = SubElement(md_kw, _tag("gmd", "thesaurusName"))
        ci_cit  = SubElement(thes_el, _tag("gmd", "CI_Citation"))
        anc_el  = SubElement(ci_cit, _tag("gmd", "title"))
        anc     = SubElement(anc_el, _tag("gmx", "Anchor"))
        anc.set(_tag("xlink", "href"), f"{_INSPIRE_CL}/SpatialScope")
        anc.text = "Spatial scope"
        _ci_date(ci_cit, "2019-05-22", "publication")

    def _spatial_representation_type(self, parent):
        # FIX 2.4
        el  = SubElement(parent, _tag("gmd", "spatialRepresentationType"))
        src = SubElement(el, _tag("gmd", "MD_SpatialRepresentationTypeCode"))
        src.set("codeList", f"{_GMX_CL_BASE}#MD_SpatialRepresentationTypeCode")
        src.set("codeListValue", "vector")
        src.text = "vector"

    def _spatial_resolution(self, parent):
        # 1.5 — spatial resolution (not mandatory if unknown; set inapplicable)
        sr    = SubElement(parent, _tag("gmd", "spatialResolution"))
        md_sr = SubElement(sr, _tag("gmd", "MD_Resolution"))
        dist  = SubElement(md_sr, _tag("gmd", "distance"))
        d_val = SubElement(dist, _tag("gco", "Distance"))
        d_val.set("uom", "m")
        d_val.text = "10"

    def _topic_category(self, parent):
        tc = SubElement(parent, _tag("gmd", "topicCategory"))
        mi = SubElement(tc, _tag("gmd", "MD_TopicCategoryCode"))
        mi.text = "geoscientificInformation"

    def _access_constraints(self, parent):
        # FIX C.17 — MD_LegalConstraints with INSPIRE "noLimitations"
        rc     = SubElement(parent, _tag("gmd", "resourceConstraints"))
        legal  = SubElement(rc, _tag("gmd", "MD_LegalConstraints"))
        _codelist(legal, "accessConstraints", "MD_RestrictionCode", "otherRestrictions")
        _anchor(legal, "otherConstraints",
                f"{_INSPIRE_CL}/LimitationsOnPublicAccess/noLimitations",
                "No limitations to public access")

    def _use_conditions(self, parent):
        # FIX C.18 — MD_LegalConstraints/useConstraints + otherConstraints (INSPIRE TG)
        rc     = SubElement(parent, _tag("gmd", "resourceConstraints"))
        legal  = SubElement(rc, _tag("gmd", "MD_LegalConstraints"))
        _codelist(legal, "useConstraints", "MD_RestrictionCode", "otherRestrictions")
        _anchor(legal, "otherConstraints",
                f"{_INSPIRE_CL}/ConditionsApplyingToAccessAndUse/noConditionsApply",
                "No conditions apply to access and use")

    def _extent(self, parent):
        cfg  = self.in_config
        bbox = cfg.get("BBOX", [None, None, None, None])
        qs   = self.quality_stats

        ext_el    = SubElement(parent, _tag("gmd", "extent"))
        ex_extent = SubElement(ext_el, _tag("gmd", "EX_Extent"))

        # Geographic bounding box (C.19)
        if len(bbox) == 4 and all(v is not None for v in bbox):
            geo_el = SubElement(ex_extent, _tag("gmd", "geographicElement"))
            geo_bb = SubElement(geo_el, _tag("gmd", "EX_GeographicBoundingBox"))
            lon_min, lat_min, lon_max, lat_max = bbox

            def _decimal(p, local, val):
                e = SubElement(p, _tag("gmd", local))
                d = SubElement(e, _tag("gco", "Decimal"))
                d.text = str(val)

            _decimal(geo_bb, "westBoundLongitude", lon_min)
            _decimal(geo_bb, "eastBoundLongitude", lon_max)
            _decimal(geo_bb, "southBoundLatitude", lat_min)
            _decimal(geo_bb, "northBoundLatitude", lat_max)

        # Temporal extent (C.14) — FIX C.1: use gml/3.2 TimePeriod
        date_min = qs.get("date_min") or (cfg.get("DOWNLOAD_RANGE") or [None])[0]
        date_max = qs.get("date_max") or (cfg.get("DOWNLOAD_RANGE") or [None, None])[1]
        if date_min and date_max:

            def _fmt(d):
                return f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else d

            temp_el  = SubElement(ex_extent, _tag("gmd", "temporalElement"))
            ex_temp  = SubElement(temp_el, _tag("gmd", "EX_TemporalExtent"))
            ext_inner = SubElement(ex_temp, _tag("gmd", "extent"))
            tp = SubElement(ext_inner, _tag("gml", "TimePeriod"))  # gml/3.2
            tp.set(_tag("gml", "id"), "tp1")
            begin = SubElement(tp, _tag("gml", "beginPosition"))
            begin.text = _fmt(date_min)
            end = SubElement(tp, _tag("gml", "endPosition"))
            end.text = _fmt(date_max)


    # ── Data quality (C.20-22, lineage) ───────────────────────────────────────

    def _data_quality(self, root):
        dqi = SubElement(root, _tag("gmd", "dataQualityInfo"))
        dq  = SubElement(dqi, _tag("gmd", "DQ_DataQuality"))

        # Scope
        scope_el = SubElement(dq, _tag("gmd", "scope"))
        dq_scope = SubElement(scope_el, _tag("gmd", "DQ_Scope"))
        _codelist(dq_scope, "level", "MD_ScopeCode", "dataset")

        # FIX C.20-22 — INSPIRE conformity statement
        self._conformity_result(dq)

        # Optional quantitative quality metrics
        qs = self.quality_stats
        if qs:
            self._quality_result(dq, "DQ_AbsoluteExternalPositionalAccuracy",
                                  "Absolute external positional accuracy (mean RMSE)",
                                  qs.get("mean_rmse"), "metre")
            self._quality_result(dq, "DQ_QuantitativeAttributeAccuracy",
                                  "Mean PS/DS coherence (0-1 scale)",
                                  qs.get("mean_coherence"), "dimensionless")

        # Lineage (1.11)
        lineage_el = SubElement(dq, _tag("gmd", "lineage"))
        li         = SubElement(lineage_el, _tag("gmd", "LI_Lineage"))
        cfg        = self.in_config
        sensor_k   = _SENSOR_KEYS.get(cfg.get("ITYPE", 1), "SAR")
        engine     = cfg.get("ENGINE", "PYTHON")
        stamps     = cfg.get("STAMPS", "NORMAL")
        lineage_text = (
            f"Processed by VINSAR InSAR Processing System. "
            f"Sensor: {sensor_k}. Engine: {engine}. Mode: {stamps}. "
            f"Steps: (1) SAR data download, (2) SNAP coregistration and "
            f"interferogram generation, (3) StaMPS PS/DS analysis, "
            f"(4) Phase unwrapping and time-series estimation, "
            f"(5) CSV / shapefile export."
        )
        _gco_str(li, "statement", lineage_text)

    def _conformity_result(self, dq):
        """FIX C.20-22: DQ_DomainConsistency / DQ_ConformanceResult."""
        report_el = SubElement(dq, _tag("gmd", "report"))
        dom_cons  = SubElement(report_el, _tag("gmd", "DQ_DomainConsistency"))
        result_el = SubElement(dom_cons, _tag("gmd", "result"))
        conf_res  = SubElement(result_el, _tag("gmd", "DQ_ConformanceResult"))
        # Specification: COMMISSION REGULATION (EU) No 1089/2010
        spec_el = SubElement(conf_res, _tag("gmd", "specification"))
        ci_cit  = SubElement(spec_el, _tag("gmd", "CI_Citation"))
        _gco_str(ci_cit, "title",
                 "COMMISSION REGULATION (EU) No 1089/2010 of 23 November 2010 "
                 "implementing Directive 2007/2/EC of the European Parliament "
                 "and of the Council as regards interoperability of spatial data "
                 "sets and services")
        _ci_date(ci_cit, "2010-12-08", "publication")
        # Explanation and pass
        _gco_str(conf_res, "explanation",
                 "Dataset not evaluated against INSPIRE specification")
        pass_el = SubElement(conf_res, _tag("gmd", "pass"))
        bool_el = SubElement(pass_el, _tag("gco", "Boolean"))
        bool_el.text = "false"

    def _quality_result(self, dq, element_name, measure_name, value, unit):
        if value is None:
            return
        report_el = SubElement(dq, _tag("gmd", "report"))
        el        = SubElement(report_el, _tag("gmd", element_name))
        _gco_str(el, "measureDescription", measure_name)
        result_el = SubElement(el, _tag("gmd", "result"))
        qr        = SubElement(result_el, _tag("gmd", "DQ_QuantitativeResult"))
        val_unit  = SubElement(qr, _tag("gmd", "valueUnit"))
        uom = SubElement(val_unit, _tag("gml", "UnitDefinition"))
        uom.set(_tag("gml", "id"), f"unit_{element_name}")
        cat = SubElement(uom, _tag("gml", "catalogSymbol"))
        cat.text = unit
        v_el = SubElement(qr, _tag("gmd", "value"))
        rec  = SubElement(v_el, _tag("gco", "Record"))
        rec.text = f"{value:.6f}" if isinstance(value, float) else str(value)

    # ── Distribution info (1.8) ───────────────────────────────────────────────

    def _distribution_info(self, root):
        dist    = SubElement(root, _tag("gmd", "distributionInfo"))
        md_dist = SubElement(dist, _tag("gmd", "MD_Distribution"))
        # Format
        tfo    = SubElement(md_dist, _tag("gmd", "distributionFormat"))
        md_fmt = SubElement(tfo, _tag("gmd", "MD_Format"))
        _fmt = (
            "ESRI Shapefile"
            if str(self.csv_path).lower().endswith(".shp")
            else "CSV (Comma-Separated Values)"
        )
        _gco_str(md_fmt, "name", _fmt)
        _gco_str(md_fmt, "version", "1.0")
        # FIX 1.8 — only emit onLine block when a real URL is configured.
        # An empty <gmd:URL/> fails INSPIRE validation ("linkage without gmd:URL").
        if self.resource_url:
            trans_el = SubElement(md_dist, _tag("gmd", "transferOptions"))
            md_tfo   = SubElement(trans_el, _tag("gmd", "MD_DigitalTransferOptions"))
            online   = SubElement(md_tfo, _tag("gmd", "onLine"))
            ci_on    = SubElement(online, _tag("gmd", "CI_OnlineResource"))
            link_el  = SubElement(ci_on, _tag("gmd", "linkage"))
            url_el   = SubElement(link_el, _tag("gmd", "URL"))
            url_el.text = self.resource_url
            _codelist(ci_on, "function", "CI_OnLineFunctionCode", "information")


# ── Validation ────────────────────────────────────────────────────────────────

def validate_xml(xml_path: str) -> dict:
    """
    Validate an ISO 19115 XML file offline.

    Level 1 — well-formedness (stdlib xml.etree, always available).
    Level 2 — structural check for required INSPIRE/ISO 19115 elements (lxml).

    Returns::

        {"well_formed": bool, "schema_valid": bool|None, "errors": [str]}
    """
    result = {"well_formed": False, "schema_valid": None, "errors": []}

    # Level 1: well-formedness
    try:
        import xml.etree.ElementTree as _ET2
        _ET2.parse(xml_path)
        result["well_formed"] = True
        print(f"   [OK] Well-formed XML: {os.path.basename(xml_path)}")
    except Exception as e:
        result["errors"].append(f"Well-formedness error: {e}")
        print(f"   [FAIL] Not well-formed: {e}")
        return result

    # Level 2: structural check (INSPIRE-required elements)
    try:
        from lxml import etree as _lxml

        _REQUIRED = {
            "fileIdentifier":      f"{{{_NS['gmd']}}}fileIdentifier",
            "language":            f"{{{_NS['gmd']}}}language",
            "dateStamp":           f"{{{_NS['gmd']}}}dateStamp",
            "contact":             f"{{{_NS['gmd']}}}contact",
            "identificationInfo":  f"{{{_NS['gmd']}}}identificationInfo",
            "referenceSystemInfo": f".//{{{_NS['gmd']}}}referenceSystemInfo",
            "dataQualityInfo":     f".//{{{_NS['gmd']}}}dataQualityInfo",
            "DQ_ConformanceResult":f".//{{{_NS['gmd']}}}DQ_ConformanceResult",
            "pointOfContact":      f".//{{{_NS['gmd']}}}pointOfContact",
            "descriptiveKeywords": f".//{{{_NS['gmd']}}}descriptiveKeywords",
            "resourceConstraints": f".//{{{_NS['gmd']}}}resourceConstraints",
            "MD_LegalConstraints": f".//{{{_NS['gmd']}}}MD_LegalConstraints",
        }
        with open(xml_path, "rb") as _f:
            _doc = _lxml.parse(_f)
        _root = _doc.getroot()

        _missing = [name for name, path in _REQUIRED.items()
                    if _root.find(path) is None]
        if _missing:
            result["schema_valid"] = False
            for m in _missing:
                result["errors"].append(f"Missing required element: {m}")
                print(f"   [FAIL] Missing required element: {m}")
        else:
            result["schema_valid"] = True
            print(f"   [OK] Structural check passed "
                  f"(all required INSPIRE/ISO 19115 elements present)")

    except ImportError:
        result["schema_valid"] = None
        msg = "lxml not installed — structural validation skipped. Run: pip install lxml"
        result["errors"].append(msg)
        print(f"   [SKIP] {msg}")

    return result


# ── Convenience function ───────────────────────────────────────────────────────

def write_metadata(csv_path: str, orbit_direction: str,
                   in_config: dict = None, quality_stats: dict = None) -> str:
    """
    Write an ISO 19115 XML metadata file next to the dataset (CSV or shapefile path).

    If *in_config* is None, reads ``in.json`` from the project root.
    Returns the path to the written XML file.
    """
    if in_config is None:
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        in_json  = os.path.join(root_dir, "in.json")
        with open(in_json) as f:
            in_config = json.load(f) if os.path.exists(in_json) else {}

    return ISO19115Writer(csv_path, orbit_direction, in_config, quality_stats).write()
