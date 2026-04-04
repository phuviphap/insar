#type:ignore
import os
import shutil
import subprocess
import sys
import time
import warnings
import xml.etree.ElementTree as ET
import json

import numpy as np
import rasterio
import rasterio.errors
from shapely.io import from_wkt

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)
s1_graphs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'graphs')) + os.sep
from config.parser import ConfigParser
from modules.snap2stamps.s1.bin._3_find_bursts import Burst

warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)


def _resolve_frame_for_direction(frame_val, direction):
    """Resolve search.frame to an int: it may be a single number or [desc_frame, asc_frame]."""
    if frame_val is None:
        return None
    d = (direction or "DESCENDING").upper()
    if isinstance(frame_val, (list, tuple)):
        if len(frame_val) >= 2:
            try:
                idx = 0 if d == "DESCENDING" else 1
                return int(frame_val[idx])
            except (TypeError, ValueError, IndexError):
                return None
        if len(frame_val) == 1:
            try:
                return int(frame_val[0])
            except (TypeError, ValueError):
                return None
        return None
    try:
        return int(frame_val)
    except (TypeError, ValueError):
        return None


def _extract_yyyymmdd_from_path(path):
    if not path:
        return None
    for part in path.replace("\\", "/").split("/"):
        if len(part) == 8 and part.isdigit():
            return part
    return None


def _imagery_scan_dirs_for_orbit(dir_p, frame_int):
    """Prefer ORBIT/FRAME/..., then ORBIT/... (no frame subfolder)."""
    out = []
    if frame_int is not None:
        fs = os.path.join(dir_p, str(frame_int))
        if os.path.isdir(fs):
            out.append(fs)
    out.append(dir_p)
    return out


def _collect_imagery_master_dims(imagery_root, base_proj, direction, frame_int, prefer_date=None):
    """Return list of (date_str, dim_path) for master candidates under imagery_root."""
    candidates = []
    proj_img_dir = os.path.join(imagery_root, base_proj)
    if not os.path.exists(proj_img_dir):
        return candidates
    for year_d in sorted(os.listdir(proj_img_dir)):
        year_p = os.path.join(proj_img_dir, year_d)
        if not os.path.isdir(year_p) or not year_d.isdigit():
            continue
        dir_p = os.path.join(year_p, direction)
        if not os.path.exists(dir_p):
            continue
        for sd in _imagery_scan_dirs_for_orbit(dir_p, frame_int):
            for date_d in sorted(os.listdir(sd)):
                date_p = os.path.join(sd, date_d)
                if not (os.path.isdir(date_p) and len(date_d) == 8 and date_d.isdigit()):
                    continue
                if prefer_date and date_d != prefer_date:
                    continue
                chosen = None
                for file in sorted(os.listdir(date_p)):
                    if not file.endswith(".dim"):
                        continue
                    if file.endswith("_M.dim"):
                        chosen = os.path.join(date_p, file)
                        break
                if chosen is None:
                    for file in sorted(os.listdir(date_p)):
                        if file.endswith(".dim"):
                            chosen = os.path.join(date_p, file)
                            break
                if chosen:
                    candidates.append((date_d, chosen))
    return candidates


def _path_has_orbit_segment(path, direction):
    """True if path contains ASCENDING or DESCENDING as a folder segment."""
    parts = os.path.normpath(path).replace("\\", "/").upper().split("/")
    return (direction or "").upper() in parts


def _norm_dim_path(p):
    try:
        return os.path.normpath(os.path.abspath(p)).replace("\\", "/").lower()
    except Exception:
        return os.path.normpath(p).replace("\\", "/").lower()


def _is_slave_dim_path(candidate_path, master_path):
    """Slave stack products are any .dim that is not the configured master file (no *_M.dim rule)."""
    if not master_path:
        return True
    return _norm_dim_path(candidate_path) != _norm_dim_path(master_path)


def _collect_imagery_slaves_walk(imagery_root, base_proj, direction, master_dim):
    """Full-tree walk: collect *.dim under the given orbit; skip the master file path only."""
    proj_img_dir = os.path.join(imagery_root, base_proj)
    if not os.path.exists(proj_img_dir):
        return []
    master_norm = _norm_dim_path(master_dim)
    out = []
    for dirpath, _, filenames in os.walk(proj_img_dir):
        if not _path_has_orbit_segment(dirpath, direction):
            continue
        for fn in filenames:
            if not fn.endswith(".dim"):
                continue
            full = os.path.join(dirpath, fn)
            if _norm_dim_path(full) == master_norm:
                continue
            out.append(full)
    return sorted(set(out))


class CoregIFG:
    ######################################################################################
    ## TOPSAR Coregistration and Interferogram formation ##
    ######################################################################################
    
    def __init__(self, max_perp, time_range: list = [None, None], project_name="default"):
        super().__init__()
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        self.bar_message = '\n#####################################################################\n'

        # Get BBOX: prioritize in.json, then use project config
        # For dual direction mode, use the same BBOX for both DESCENDING and ASCENDING
        bbox = None
        
        # First, try to get BBOX from in.json
        in_json_path = os.path.join(project_path, "in.json")
        if os.path.exists(in_json_path):
            try:
                with open(in_json_path, 'r') as f:
                    in_config = json.load(f)
                    if 'BBOX' in in_config and in_config['BBOX']:
                        bbox_from_json = in_config['BBOX']
                        if isinstance(bbox_from_json, list) and len(bbox_from_json) == 4:
                            if all(x is not None for x in bbox_from_json):
                                # Convert from [lon_min, lat_min, lon_max, lat_max] to dict format
                                bbox = {
                                    'lon_min': bbox_from_json[0],
                                    'lat_min': bbox_from_json[1],
                                    'lon_max': bbox_from_json[2],
                                    'lat_max': bbox_from_json[3]
                                }
            except (FileNotFoundError, json.JSONDecodeError, KeyError):
                pass
        
        # If BBOX not in in.json, get from project config
        if not bbox:
            if not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC"):
                # Base project: use DESCENDING config's BBOX for both directions
                try:
                    desc_config = self.config_parser.get_project_config(f"{self.project_name}_DESC")
                    bbox = desc_config.get('aoi_bbox', self.config.get('aoi_bbox', {}))
                except:
                    bbox = self.config.get('aoi_bbox', {})
            else:
                # Sub-project: use its own BBOX
                bbox = self.config.get('aoi_bbox', {})
        
        # Ensure BBOX values exist
        if not bbox or 'lon_min' not in bbox:
            raise ValueError(f"BBOX not found in in.json or config for project {self.project_name}")
        
        self.polygon = f"POLYGON (({bbox['lon_min']} {bbox['lat_min']},{bbox['lon_max']} {bbox['lat_min']},{bbox['lon_max']} {bbox['lat_max']},{bbox['lon_min']} {bbox['lat_max']},{bbox['lon_min']} {bbox['lat_min']}))"

        self.outlog = self.config["project_definition"]["log_folder"] + 'coreg_ifg_proc_stdout.log'
        self.graphxml = s1_graphs_dir + 'coreg_ifg_computation_subset.xml'
        self.graph2run = s1_graphs_dir + 'coreg_ifg2run.xml'

        self.out_file = open(self.outlog, 'a')
        self.err_file = self.out_file

        message = '## Coregistration and Interferogram computation started:\n'
        print(message)
        self.out_file.write(message)
        
        self.prepare_folder()
        self.load_cache_files()
        
        self.max_perp = max_perp
        self.time_range = time_range
        
    def prepare_folder(self):
        # Create base folders
        for folder in [self.config["project_definition"]["coreg_folder"], self.config["project_definition"]["ifg_folder"], self.config["project_definition"]["log_folder"]]:
            if not os.path.exists(folder):
                os.makedirs(folder)
        
        # Create direction-specific subfolders for coreg and ifg
        data_folder = self.config["project_definition"]["data_folder"]
        coreg_folder = self.config["project_definition"]["coreg_folder"]
        ifg_folder = self.config["project_definition"]["ifg_folder"]
        
        # Check if we have both directions (dual mode)
        slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
        slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
        has_desc = os.path.exists(slaves_desc_folder) and os.listdir(slaves_desc_folder)
        has_asc = os.path.exists(slaves_asc_folder) and os.listdir(slaves_asc_folder)
        # When slaves_folder is empty (root_folder workflow), fall back to config direction
        if not has_desc and not has_asc:
            _dir = self.config.get('search_parameters', {}).get('direction', '').upper()
            has_desc = _dir == 'DESCENDING'
            has_asc = _dir == 'ASCENDING'
        
        # Always create direction-specific subfolders for consistency with export stage
        for d in ["DESCENDING", "ASCENDING"]:
            os.makedirs(os.path.join(coreg_folder, d), exist_ok=True)
            os.makedirs(os.path.join(ifg_folder, d), exist_ok=True)
        self.dual_direction_mode = has_desc and has_asc
        
    def load_cache_files(self):
        """Loads cache files for broken and baseline checks."""
        self.cache_broken_path = self.config["cache_files"]["broken_cache"]
        self.baseline_cache_path = self.config["cache_files"]["baseline_cache"]
        self.broken_entries = self.load_cache(self.cache_broken_path)
        self.bs_entries = self.load_cache(self.baseline_cache_path)

    def load_cache(self, cache_path):
        """Loads a cache file into a set for fast lookup."""
        if os.path.exists(cache_path):
            with open(cache_path, "r") as cb_file:
                return set(line.strip() for line in cb_file.readlines())
        return set()
    
    def parse_bbox(self, dim_file):
        """Parses a .dim XML file and extracts necessary metadata"""
        if ".zip" in dim_file:
            dim_file = dim_file.split("master")[0] + "master/" + dim_file.split("master/")[-1][0:8] + "/" + dim_file.split("/")[-1].split(".zip")[0][17:25] +"_M.dim"
        tree = ET.parse(dim_file)
        root = tree.getroot()
        # Extract bounding box coordinates
        bbox_params = {
            'first_near_lat': float(root.find(".//MDATTR[@name='first_near_lat']").text),
            'first_near_long': float(root.find(".//MDATTR[@name='first_near_long']").text),
            'first_far_lat': float(root.find(".//MDATTR[@name='first_far_lat']").text),
            'first_far_long': float(root.find(".//MDATTR[@name='first_far_long']").text),
            'last_near_lat': float(root.find(".//MDATTR[@name='last_near_lat']").text),
            'last_near_long': float(root.find(".//MDATTR[@name='last_near_long']").text),
            'last_far_lat': float(root.find(".//MDATTR[@name='last_far_lat']").text),
            'last_far_long': float(root.find(".//MDATTR[@name='last_far_long']").text)
        }
        
        return bbox_params

    def parse_baseline(self, dim_file):
        print("Checking valid baseline...")
        """Parses a .dim XML file and extracts necessary metadata"""
        tree = ET.parse(dim_file)
        root = tree.getroot()
        
        # Extract Bperp info from Master to Slave
        # Positive value corresponds to a higher orbit in Master compared to Slave
        # Vice-versa, negative
        baseline_params = {
            'perp_bs': [float(f.text) for f in root.findall(".//MDATTR[@name='Perp Baseline']")][1]
        }
        
        return baseline_params

    def remove_poor_coreg(self, coreg_dim):
        shutil.rmtree(coreg_dim.replace(".dim", ".data"))
        shutil.rmtree(coreg_dim.replace("coreg", "ifg").replace(".dim", ".data"))
        os.remove(coreg_dim)
        os.remove(coreg_dim.replace("coreg", "ifg"))

    def check_coregistration(self, dim_file, window_size=128, stride=64, threshold=85):
        """
        Checks coregistration of SLV images against the MST image using a scanning window approach.
        
        - The function slides a window across the images and compares the non-zero pixel ratio.
        - If the SLV image has less than `threshold`% valid pixels compared to the MST image, 
        it is flagged as "poor coregistration detected".
        
        :param data_folder: Path to the directory containing the .img files.
        :param window_size: Size of the scanning window (default: 128x128).
        :param stride: Step size for the window movement (default: 64).
        :param threshold: Coregistration threshold percentage (default: 85%).
        """

        # Identify SLV and MST images
        slv_files = []
        mst_file = None

        data_folder = dim_file.replace(".dim", ".data")
        for file in os.listdir(data_folder):
            if file.endswith(".img"):
                if file.startswith("i") and "slv" in file:
                    slv_files.append(os.path.join(data_folder, file))
                elif file.startswith("i"):
                    mst_file = os.path.join(data_folder, file)  # Assume only one MST file

        if not mst_file or not slv_files:
            print("-> Missing required files.")
            return

        # Read MST image
        with rasterio.open(mst_file) as mst_src:
            mst_data = mst_src.read(1)  # Read first band
            height, width = mst_data.shape

        # Compare each SLV file
        for slv_file in slv_files:
            with rasterio.open(slv_file) as slv_src:
                slv_data = slv_src.read(1)  # Read first band

            # Sliding window computation
            total_valid_mst = 0
            total_valid_slv = 0

            for i in range(0, height - window_size + 1, stride):
                for j in range(0, width - window_size + 1, stride):
                    # Extract window
                    slv_window = slv_data[i:i + window_size, j:j + window_size]

                    # Count non-zero pixels in each window
                    mst_valid_pixels = 128*128
                    slv_valid_pixels = np.count_nonzero(slv_window)

                    # Accumulate total valid pixels
                    total_valid_mst += mst_valid_pixels
                    if (slv_valid_pixels / mst_valid_pixels * 100) >= 85:
                        total_valid_slv += slv_valid_pixels

            # Compute overall overlap percentage (fraction of pixels presents in slv image compared to mst image)
            overlap_percentage = (total_valid_slv / total_valid_mst) * 100 if total_valid_mst > 0 else 0

            # Check coregistration condition
            if total_valid_slv == 0:
                print(f"-> {os.path.basename(slv_file)}: Poor coregistration detected (Empty image)\n")
                if os.path.exists(self.cache_broken_path):
                    with open(self.cache_broken_path, "a") as cb_file:
                        cb_file.write(f"{os.path.split(dim_file)[1]}\n")
                        cb_file.close()
                return False
            elif overlap_percentage < threshold:
                print(f"-> {os.path.basename(slv_file)}: Poor coregistration detected (Low overlap: {overlap_percentage:.2f}%)\n")
                if os.path.exists(self.cache_broken_path):
                    with open(self.cache_broken_path, "a") as cb_file:
                        cb_file.write(f"{os.path.split(dim_file)[1]}\n")
                        cb_file.close()
                return False
            else:
                print(f"-> {os.path.basename(slv_file)}: Good coregistration detected (Overlap: {overlap_percentage:.2f}% in pixels)\n")
                return True

    def check_overlapping(self, master_dim, coreg_dim):
        bbox_master = self.parse_bbox(master_dim)
        bbox_coreg = self.parse_bbox(coreg_dim)
        
        # Master BBOX
        LATMIN = min(bbox_master['first_near_lat'], bbox_master['first_far_lat'], bbox_master['last_near_lat'], bbox_master['last_far_lat'])
        LATMAX = max(bbox_master['first_near_lat'], bbox_master['first_far_lat'], bbox_master['last_near_lat'], bbox_master['last_far_lat'])
        LONMIN = min(bbox_master['first_near_long'], bbox_master['first_far_long'], bbox_master['last_near_long'], bbox_master['last_far_long'])
        LONMAX = max(bbox_master['first_near_long'], bbox_master['first_far_long'], bbox_master['last_near_long'], bbox_master['last_far_long'])
        master_polygon = from_wkt(f"POLYGON (({LONMIN} {LATMIN},{LONMAX} {LATMIN},{LONMAX} {LATMAX},{LONMIN} {LATMAX},{LONMIN} {LATMIN}))")
        
        # Coreg BBOX
        LATMIN = min(bbox_coreg['first_near_lat'], bbox_coreg['first_far_lat'], bbox_coreg['last_near_lat'], bbox_coreg['last_far_lat'])
        LATMAX = max(bbox_coreg['first_near_lat'], bbox_coreg['first_far_lat'], bbox_coreg['last_near_lat'], bbox_coreg['last_far_lat'])
        LONMIN = min(bbox_coreg['first_near_long'], bbox_coreg['first_far_long'], bbox_coreg['last_near_long'], bbox_coreg['last_far_long'])
        LONMAX = max(bbox_coreg['first_near_long'], bbox_coreg['first_far_long'], bbox_coreg['last_near_long'], bbox_coreg['last_far_long'])
        coreg_polygon = from_wkt(f"POLYGON (({LONMIN} {LATMIN},{LONMAX} {LATMIN},{LONMAX} {LATMAX},{LONMIN} {LATMAX},{LONMIN} {LATMIN}))")
        
        if master_polygon.intersects(coreg_polygon):
            print("-> Overlap detected. Checking coreg file...")
            intersection = master_polygon.intersection(coreg_polygon).area
            ref_area = coreg_polygon.area
            overlap_percentage = (intersection / ref_area) * 100
            if overlap_percentage >= 85:
                print(f"-> Spatial footprint has a best-fit of {overlap_percentage}\n\nChecking for digital dimension...")
                check_coreg = self.check_coregistration(coreg_dim)
                if check_coreg:
                    return True
                else:
                    return False
            else:
                if os.path.exists(self.cache_broken_path):
                    with open(self.cache_broken_path, "a") as cb_file:
                        cb_file.write(f"{master_dim[0:8]}_{coreg_dim}\n")
                        cb_file.close()
                return False
    def get_burst_count_from_dim(self, dim_file):
        """Parse the .dim XML file and return the number of bursts from burstList's count attribute (MDATTR)."""
        tree = ET.parse(dim_file)
        root = tree.getroot()
        count_elem = root.find('.//MDElem[@name="burstList"]/MDATTR[@name="count"]')
        if count_elem is not None and count_elem.text is not None:
            try:
                return int(count_elem.text)
            except Exception:
                pass
        # Fallback: If not found, return 0
        return 0
    def process(self):
        # Ensure burst detection has been performed (auto-detect from BBOX if not set)
        from modules.snap2stamps.s1.bin._3_find_bursts import Burst
        burst_detector = Burst(self.project_name)
        if not burst_detector.ensure_burst_detected():
            print("-> Warning: Could not auto-detect subswath. Attempting to continue with existing config...")
        
        # Check if we're in dual direction mode
        data_folder = self.config["project_definition"]["data_folder"]
        slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
        slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
        has_desc = os.path.exists(slaves_desc_folder) and any(os.listdir(slaves_desc_folder))
        has_asc = os.path.exists(slaves_asc_folder) and any(os.listdir(slaves_asc_folder))

        # If slaves_folder is empty, check imagery root_folder for available dates
        # Scan both DESCENDING and ASCENDING in imagery_root to correctly detect dual-mode.
        imagery_root = self.config.get('imagery', {}).get('root_folder', '').strip()
        if (not has_desc or not has_asc) and imagery_root:
            base_proj = (self.project_name.rsplit('_', 1)[0]
                         if self.project_name.endswith(('_DESC', '_ASC'))
                         else self.project_name)
            proj_img_dir = os.path.join(imagery_root, base_proj)
            if os.path.exists(proj_img_dir):
                for year_d in os.listdir(proj_img_dir):
                    year_p = os.path.join(proj_img_dir, year_d)
                    if not os.path.isdir(year_p) or not year_d.isdigit():
                        continue
                    for _dir, _flag in [('DESCENDING', 'has_desc'), ('ASCENDING', 'has_asc')]:
                        dir_p = os.path.join(year_p, _dir)
                        if not os.path.exists(dir_p):
                            continue
                        # Walk one level deeper (may have frame sub-folder)
                        for entry in os.listdir(dir_p):
                            entry_p = os.path.join(dir_p, entry)
                            if os.path.isdir(entry_p):
                                sub_entries = os.listdir(entry_p)
                                if any(len(e) == 8 and e.isdigit()
                                       for e in sub_entries):
                                    if _flag == 'has_desc':
                                        has_desc = True
                                    else:
                                        has_asc = True
                                elif len(entry) == 8 and entry.isdigit():
                                    # date folder directly under direction
                                    if _flag == 'has_desc':
                                        has_desc = True
                                    else:
                                        has_asc = True

        _in_json = os.path.join(project_path, "in.json")
        _in_cfg = json.load(open(_in_json)) if os.path.exists(_in_json) else {}
        _search = _in_cfg.get("search", {}) if isinstance(_in_cfg, dict) else {}
        _raw_dir = _search.get("direction") if _search else None
        if _raw_dir is None:
            _raw_dir = _in_cfg.get("DIRECTION")
        if isinstance(_raw_dir, str):
            _in_direction = _raw_dir.strip() or None
        else:
            _in_direction = _raw_dir if _raw_dir else None
        _force_single = bool(
            _search.get("force_single_direction") or _in_cfg.get("FORCE_SINGLE_DIRECTION")
        )

        if has_desc and has_asc and _force_single and _in_direction:
            # Explicit single-direction coreg: both slave trees exist but user only wants one orbit.
            print(f"-> Single direction (force_single_direction): {_in_direction}")
            slaves_folder = slaves_desc_folder if _in_direction.upper() == "DESCENDING" else slaves_asc_folder
            self._process_direction(_in_direction, slaves_folder)
        elif has_desc and has_asc:
            if _force_single and not _in_direction:
                print(
                    "-> Warning: force_single_direction is set but search.direction is empty; "
                    "running dual-orbit coreg (DESCENDING + ASCENDING)."
                )
            # Dual direction: both slave trees exist — ignore search.direction unless force_single.
            coreg_base = self.config["project_definition"]["coreg_folder"]
            coreg_desc_out = os.path.join(coreg_base, "DESCENDING")
            coreg_asc_out = os.path.join(coreg_base, "ASCENDING")
            desc_processed = (os.path.exists(coreg_desc_out)
                              and any(f.endswith('.dim') for f in os.listdir(coreg_desc_out)))
            asc_processed = (os.path.exists(coreg_asc_out)
                             and any(f.endswith('.dim') for f in os.listdir(coreg_asc_out)))

            if desc_processed and not asc_processed:
                print("-> Dual-mode additive: DESCENDING already processed. Running ASCENDING only.")
                self._process_direction("ASCENDING", slaves_asc_folder, additive=True)
            elif asc_processed and not desc_processed:
                print("-> Dual-mode additive: ASCENDING already processed. Running DESCENDING only.")
                self._process_direction("DESCENDING", slaves_desc_folder, additive=True)
            else:
                additive = desc_processed or asc_processed
                print("-> Dual direction mode detected. Processing DESCENDING and ASCENDING separately...")
                self._process_direction("DESCENDING", slaves_desc_folder, additive=additive)
                self._process_direction("ASCENDING", slaves_asc_folder, additive=additive)
        else:
            # Single direction mode: process current slaves_folder
            direction = "DESCENDING" if has_desc else "ASCENDING" if has_asc else "DESCENDING"
            slaves_folder = slaves_desc_folder if has_desc else slaves_asc_folder if has_asc else self.config["project_definition"]["slaves_folder"]
            self._process_direction(direction, slaves_folder)
    
    def _process_direction(self, direction, slaves_folder, additive=False):
        """Process coregistration and interferogram formation for a specific direction.

        additive=True: skip re-validation of already-processed pairs (no check_overlapping /
        check_coregistration). Only new pairs (no existing coreg .dim) are processed by SNAP.
        """
        print(f"\n-> Processing {direction} direction..." + (" [additive mode]" if additive else ""))

        # For dual-mode base projects, load direction-specific sub-project config so that
        # master path, frame, and subswath are correct for each direction.
        dir_config = self.config
        if not self.project_name.endswith(('_DESC', '_ASC')):
            suffix = '_DESC' if direction == 'DESCENDING' else '_ASC'
            sub_project_name = f"{self.project_name}{suffix}"
            try:
                dir_config = self.config_parser.get_project_config(sub_project_name)
            except Exception:
                pass  # Fall back to base config if sub-project config unavailable

        # Always use direction-specific output folders (from base config paths)
        coreg_folder = os.path.join(self.config["project_definition"]["coreg_folder"], direction)
        ifg_folder = os.path.join(self.config["project_definition"]["ifg_folder"], direction)

        # Get master folder for this direction
        data_folder = self.config["project_definition"]["data_folder"]
        master_folder = os.path.join(data_folder, "master", direction)

        # Compute imagery_root, base_proj, and frame once — used for both master and slave searches.
        # Use dir_config (direction-specific) for frame — DESC and ASC may differ.
        # imagery.root_folder may only be set in the base config, so fall back to self.config.
        imagery_root = (dir_config.get('imagery', {}).get('root_folder', '').strip()
                        or self.config.get('imagery', {}).get('root_folder', '').strip())
        base_proj = (self.project_name.rsplit('_', 1)[0]
                     if self.project_name.endswith(('_DESC', '_ASC'))
                     else self.project_name)
        frame_raw = (
            dir_config.get('search_parameters', {}).get('frame')
            or self.config.get('search_parameters', {}).get('frame')
        )
        _in_json_path = os.path.join(project_path, "in.json")
        if frame_raw is None and os.path.exists(_in_json_path):
            try:
                _inj = json.load(open(_in_json_path))
                frame_raw = _inj.get("search", {}).get("frame") or _inj.get("FRAME")
            except Exception:
                pass
        frame_int = _resolve_frame_for_direction(frame_raw, direction)

        # Find master .dim file
        # 1st: check direction-specific config's master path (set by master_sel)
        master_dim = None
        cfg_master = dir_config.get("project_definition", {}).get("master", "")
        if cfg_master and os.path.isfile(cfg_master) and cfg_master.endswith('.dim'):
            master_dim = cfg_master
        else:
            # 2nd fallback: scan local master_folder — prefer legacy *_M.dim, else any .dim
            if os.path.exists(master_folder):
                for folder in os.listdir(master_folder):
                    folder_path = os.path.join(master_folder, folder)
                    if os.path.isdir(folder_path):
                        dim_files = [f for f in os.listdir(folder_path) if f.endswith(".dim")]
                        pick = None
                        m_legacy = [f for f in dim_files if f.endswith("_M.dim")]
                        if m_legacy:
                            pick = sorted(m_legacy)[0]
                        elif dim_files:
                            pick = sorted(dim_files)[0]
                        if pick:
                            master_dim = os.path.join(folder_path, pick)
                            break

            # 3rd fallback: scan imagery_root for this direction/frame (frame list [D,A] resolved per orbit)
            if not master_dim and imagery_root:
                master_date_hint = _extract_yyyymmdd_from_path(cfg_master)
                candidate_masters = []
                if master_date_hint:
                    candidate_masters = _collect_imagery_master_dims(
                        imagery_root, base_proj, direction, frame_int, prefer_date=master_date_hint
                    )
                if not candidate_masters:
                    candidate_masters = _collect_imagery_master_dims(
                        imagery_root, base_proj, direction, frame_int, prefer_date=None
                    )
                if candidate_masters:
                    master_dim = candidate_masters[len(candidate_masters) // 2][1]
                    print(f"-> Found master in imagery_root: {master_dim}")

            # 4th fallback: dual additive — ASC may have no master in config yet; use DESC sub-project + imagery
            if (
                not master_dim
                and imagery_root
                and direction == "ASCENDING"
                and not self.project_name.endswith("_DESC")
            ):
                desc_name = f"{base_proj}_DESC"
                try:
                    desc_cfg = self.config_parser.get_project_config(desc_name)
                    dm = desc_cfg.get("project_definition", {}).get("master", "")
                    sibling_date = _extract_yyyymmdd_from_path(dm)
                    cand = []
                    if sibling_date:
                        cand = _collect_imagery_master_dims(
                            imagery_root, base_proj, direction, frame_int, prefer_date=sibling_date
                        )
                    if not cand:
                        cand = _collect_imagery_master_dims(
                            imagery_root, base_proj, direction, frame_int, prefer_date=None
                        )
                    if cand:
                        master_dim = cand[len(cand) // 2][1]
                        print(
                            f"-> Found ASC master using sibling project {desc_name} + imagery_root: {master_dim}"
                        )
                except Exception:
                    pass

        if not master_dim:
            print(f"-> Warning: No master .dim file found in {master_folder} or imagery_root or config")
            return

        k = 0
        sorted_slavesplittedfolder = []
        # Collect slave .dim files from slaves_folder
        if os.path.exists(slaves_folder):
            for folder in os.listdir(slaves_folder):
                folder_path = os.path.join(slaves_folder, folder)
                if os.path.isdir(folder_path):
                    for file in os.listdir(folder_path):
                        if not file.endswith(".dim"):
                            continue
                        fullp = os.path.join(folder_path, file)
                        if _is_slave_dim_path(fullp, master_dim):
                            sorted_slavesplittedfolder.append(fullp)
                elif folder.endswith(".dim"):
                    if _is_slave_dim_path(folder_path, master_dim):
                        sorted_slavesplittedfolder.append(folder_path)
        # If slaves_folder is empty, look for .dim files in imagery_root
        if not sorted_slavesplittedfolder and imagery_root:
            proj_img_dir = os.path.join(imagery_root, base_proj)
            if os.path.exists(proj_img_dir):
                for year_d in sorted(os.listdir(proj_img_dir)):
                    year_p = os.path.join(proj_img_dir, year_d)
                    if not os.path.isdir(year_p) or not year_d.isdigit():
                        continue
                    dir_p = os.path.join(year_p, direction)
                    if not os.path.exists(dir_p):
                        continue
                    for sd in _imagery_scan_dirs_for_orbit(dir_p, frame_int):
                        if not os.path.exists(sd):
                            continue
                        for date_d in sorted(os.listdir(sd)):
                            date_p = os.path.join(sd, date_d)
                            if not (os.path.isdir(date_p) and len(date_d) == 8 and date_d.isdigit()):
                                continue
                            for file in os.listdir(date_p):
                                if not file.endswith(".dim"):
                                    continue
                                fullp = os.path.join(date_p, file)
                                if _is_slave_dim_path(fullp, master_dim):
                                    sorted_slavesplittedfolder.append(fullp)
        # Fallback: full walk under imagery (handles frame/layout mismatch vs [desc,asc] frame list)
        if not sorted_slavesplittedfolder and imagery_root:
            walked = _collect_imagery_slaves_walk(imagery_root, base_proj, direction, master_dim)
            if walked:
                sorted_slavesplittedfolder = walked
                print(
                    f"-> Found {len(walked)} slave stack .dim file(s) under imagery_root "
                    f"({direction}) via full tree walk."
                )

        sorted_slavesplittedfolder = sorted(sorted_slavesplittedfolder)

        if not sorted_slavesplittedfolder:
            print(
                f"-> Warning: No slave .dim files for {direction}. "
                f"slaves_folder={slaves_folder}, imagery_root={imagery_root or '(empty)'}, frame={frame_int}."
            )

        # Extract master date from master_dim path
        tailm = os.path.basename(master_dim).split('_')[0] if master_dim else "00000000"
        
        if not None in self.time_range and len(self.time_range) > 1:
            start_time = int(self.time_range[0])
            end_time = int(self.time_range[1])
            sorted_slavesplittedfolder = [f for f in sorted_slavesplittedfolder if start_time <= int(os.path.split(f)[1].split("_")[0]) <= end_time]
        elif None in self.time_range:
            if len(self.time_range) <= 1 or (self.time_range[0] == None and self.time_range[1] == 0):
                pass
            elif self.time_range[0] == None and self.time_range[1] != None:
                sorted_slavesplittedfolder = [f for f in sorted_slavesplittedfolder if int(os.path.split(f)[1].split("_")[0]) <= int(self.time_range[1])]
            elif self.time_range[1] == None and self.time_range[0] != None:
                sorted_slavesplittedfolder = [f for f in sorted_slavesplittedfolder if int(os.path.split(f)[1].split("_")[0]) >= int(self.time_range[0])]
        
        # Initialize progress tracking
        total_pairs = len(sorted_slavesplittedfolder)
        
        successful_pairs = 0
        for dimfile in sorted_slavesplittedfolder:
            k += 1
            _, tail = os.path.split(dimfile)
            if tail[0:8] != tailm:
                message = f"[{k}] Processing slave file : {tail}\n"
                print(message)
                self.out_file.write(message)
                outputname = tailm + '_' + tail[0:8]
                if outputname + '.dim' in self.bs_entries:
                    print(f"Slave {outputname}: Poor Interferogram for PS processing. Skipping...")
                    continue
                check_outputname = [outputname + '.dim', outputname + '.data']

                if any(f in os.listdir(coreg_folder) for f in check_outputname) or any(f in os.listdir(ifg_folder) for f in check_outputname):
                    if additive:
                        # Additive mode: trust existing results, skip expensive re-validation.
                        print(f"-> {outputname}: already processed. Skipping re-validation (additive mode).\n")
                        successful_pairs += 1
                        percent = (successful_pairs / total_pairs * 100) if total_pairs > 0 else 100
                        print(f"PROGRESS:coreg_ifg_{direction}:{successful_pairs}/{total_pairs}:{percent:.1f}")
                        continue
                    print(f"Slave {tail[0:8]} is coregistered and does have interferogram. Validating spatial coverage...\n")
                    done_overlap = self.check_overlapping(master_dim, os.path.join(coreg_folder, outputname+'.dim'))
                    if not done_overlap:
                        continue
                    # Check baseline and remove weak interferogram in terms of baseline
                    baseline = self.parse_baseline(os.path.join(ifg_folder, outputname+'.dim'))["perp_bs"]
                    if abs(baseline) >= self.max_perp:
                        if os.path.exists(self.baseline_cache_path):
                            with open(self.baseline_cache_path, "a") as cb_file:
                                cb_file.write(f"{outputname+'.dim'}\n")
                                cb_file.close()
                        self.remove_poor_coreg(os.path.join(coreg_folder, outputname+'.dim'))
                        print(f"Slave {outputname}: Poor Interferogram (Bperp = {baseline} m) for PS processing. Skipping...")
                    else:
                        print(f"-> {outputname}: Valid baseline = {baseline}\n")
                        # Count as processed if already coregistered and has valid baseline
                        successful_pairs += 1
                        percent = (successful_pairs / total_pairs * 100) if total_pairs > 0 else 100
                        print(f"PROGRESS:coreg_ifg_{direction}:{successful_pairs}/{total_pairs}:{percent:.1f}")
                    continue

                # **Check if outputname is in broken_cache.txt**
                if outputname+'.dim' in self.broken_entries:
                    print(f"Skipping {outputname}: Broken coreg\n")
                    self.out_file.write(f"Skipping {outputname}: Broken coreg\n")
                    continue
                
                with open(self.graphxml, 'r') as file:
                    filedata = file.read()

                # Replace the target string
                filedata = filedata.replace('MASTER', master_dim)
                filedata = filedata.replace('SLAVE', dimfile)
                filedata = filedata.replace('OUTPUTCOREGFOLDER', coreg_folder)
                filedata = filedata.replace('OUTPUTIFGFOLDER', ifg_folder)
                filedata = filedata.replace('OUTPUTFILE', outputname)
                filedata = filedata.replace('POLYGON', self.polygon)

                # Write the file out again
                with open(self.graph2run, 'w') as file:
                    file.write(filedata)

                args = [self.config["snap_gpt"]["gptbin_path"], self.graph2run, '-c', str(self.config["computing_resources"]["cache"]), '-q', str(self.config["computing_resources"]["cpu"])]

                # Print progress right before subprocess starts
                if total_pairs > 0:
                    percent = ((k - 1) / total_pairs * 100) if total_pairs > 0 else 0
                    print(f"PROGRESS:coreg_ifg_{direction}:{k-1}/{total_pairs}:{percent:.1f}")
                    sys.stdout.flush()  # Ensure immediate output

                # **Launch the processing**
                process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                timeStarted = time.time()
                stdout = process.communicate()[0]
                print('SNAP STDOUT:{}'.format(stdout))

                timeDelta = time.time() - timeStarted  # Get execution time.
                print('[' + str(k) + '] Finished process in ' + str(timeDelta) + ' seconds.')
                self.out_file.write('[' + str(k) + '] Finished process in ' + str(timeDelta) + ' seconds.\n')

                if process.returncode != 0:
                    message = 'Error computing coregistration and interferogram generation of splitted slave ' + str(dimfile)
                    self.err_file.write(message + '\n')
                    print(message)
                    continue
                else:
                    message = 'Coregistration and Interferogram computation for data ' + str(tail) + ' successfully completed.\n'
                    print(message)
                    self.out_file.write(message)

                # Check overlapping then perform pixel check to ensure we have valid coreg data
                done_overlap = self.check_overlapping(master_dim, os.path.join(coreg_folder, outputname+'.dim'))
                if not done_overlap:
                    self.remove_poor_coreg(os.path.join(coreg_folder, outputname+'.dim'))
                    continue
                
                # Check baseline and remove weak interferogram in terms of baseline
                baseline = self.parse_baseline(os.path.join(ifg_folder, outputname+'.dim'))["perp_bs"]
                if abs(baseline) >= self.max_perp:
                    if os.path.exists(self.baseline_cache_path):
                        with open(self.baseline_cache_path, "r") as cb_file:
                            lines = cb_file.readlines()
                            cb_file.close()
                        lines.append(f"{outputname+'.dim'}\n")
                        lines = list(set(lines))
                        with open(self.baseline_cache_path, "w") as cb:
                            cb.writelines(lines)
                            cb.close()
                    self.remove_poor_coreg(os.path.join(coreg_folder, outputname+'.dim'))
                    print(f"Slave {outputname}: Poor Interferogram (Bperp = {baseline} m) for PS processing. Skipping...")
                else:
                    print(f"-> {outputname}: Valid baseline = {baseline}\n")
                    successful_pairs += 1
                    
                    # Update progress
                    percent = (successful_pairs / total_pairs * 100) if total_pairs > 0 else 100
                    print(f"PROGRESS:coreg_ifg_{direction}:{successful_pairs}/{total_pairs}:{percent:.1f}")
                    sys.stdout.flush()  # Ensure immediate output
                    
                print(self.bar_message)
                self.out_file.write(self.bar_message)
        
        print(f"-> Completed processing {direction} direction: {successful_pairs}/{total_pairs} successful pairs")

if __name__ == "__main__":
    CoregIFG(150.0).process()
    '''
    try:
        start_time = time.time()
        CoregIFG(150.0).process()
        end_time = time.time()
        print(f"Coregistration and Interferogram executes in {(end_time - start_time)/60} minutes.")
    except Exception as e:
        print(f"Coregistration and Interferogram fails due to\n{e}")
    '''


