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

project_path = os.path.abspath(os.path.join(__file__, '../../../..')).replace("/config", "")
sys.path.append(project_path)
from config.parser import ConfigParser
from modules.snap2stamps.bin._3_find_bursts import Burst
from modules.utils.imagery_db import ImageryDB

warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)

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
        
        imagery_root = self.config.get("imagery", {}).get("root_folder")
        base_project = self.project_name
        if base_project.endswith("_DESC") or base_project.endswith("_ASC"):
            base_project = base_project.rsplit("_", 1)[0]
        self.imagery_db = ImageryDB(imagery_root, project_name=base_project) if imagery_root else None

        # Ensure BBOX values exist
        if not bbox or 'lon_min' not in bbox:
            raise ValueError(f"BBOX not found in in.json or config for project {self.project_name}")
        
        self.polygon = f"POLYGON (({bbox['lon_min']} {bbox['lat_min']},{bbox['lon_max']} {bbox['lat_min']},{bbox['lon_max']} {bbox['lat_max']},{bbox['lon_min']} {bbox['lat_max']},{bbox['lon_min']} {bbox['lat_min']}))"

        self.outlog = self.config["project_definition"]["log_folder"] + 'coreg_ifg_proc_stdout.log'
        self.graphxml = self.config["project_definition"]["graphs_folder"] + 'coreg_ifg_computation_subset.xml'
        self.graph2run = self.config["project_definition"]["graphs_folder"] + 'coreg_ifg2run.xml'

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
        
        # Check if we have both directions (dual mode) - ImageryDB aware
        if self.imagery_db:
            # We check if there are products in the DB for each direction
            # If so, we assume dual mode if both are present
            from modules.utils.imagery_db import ImageryDB
            frame = self.config.get("search_parameters", {}).get("frame")
            products_desc = self.imagery_db.list_ready_products(direction="DESCENDING", frame=frame)
            products_asc = self.imagery_db.list_ready_products(direction="ASCENDING", frame=frame)
            has_desc = len(products_desc) > 0
            has_asc = len(products_asc) > 0
        else:
            slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
            slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
            has_desc = os.path.exists(slaves_desc_folder) and os.path.exists(slaves_desc_folder) and os.listdir(slaves_desc_folder)
            has_asc = os.path.exists(slaves_asc_folder) and os.path.exists(slaves_asc_folder) and os.listdir(slaves_asc_folder)
        
        if has_desc and has_asc:
            # Dual direction mode: create direction-specific subfolders
            os.makedirs(os.path.join(coreg_folder, "DESCENDING"), exist_ok=True)
            os.makedirs(os.path.join(coreg_folder, "ASCENDING"), exist_ok=True)
            os.makedirs(os.path.join(ifg_folder, "DESCENDING"), exist_ok=True)
            os.makedirs(os.path.join(ifg_folder, "ASCENDING"), exist_ok=True)
            self.dual_direction_mode = True
        else:
            # Single direction mode: use base folders
            self.dual_direction_mode = False
        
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
        from modules.snap2stamps.bin._3_find_bursts import Burst
        burst_detector = Burst(self.project_name)
        if not burst_detector.ensure_burst_detected():
            print("-> Warning: Could not auto-detect subswath. Attempting to continue with existing config...")
        
        # Check if we're in dual direction mode - ImageryDB aware
        data_folder = self.config["project_definition"]["data_folder"]
        if self.imagery_db:
            frame = self.config.get("search_parameters", {}).get("frame")
            products_desc = self.imagery_db.list_ready_products(direction="DESCENDING", frame=frame)
            products_asc = self.imagery_db.list_ready_products(direction="ASCENDING", frame=frame)
            has_desc = len(products_desc) > 0
            has_asc = len(products_asc) > 0
        else:
            slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
            slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
            has_desc = os.path.exists(slaves_desc_folder) and any(os.listdir(slaves_desc_folder))
            has_asc = os.path.exists(slaves_asc_folder) and any(os.listdir(slaves_asc_folder))
        
        if self.dual_direction_mode:
            # Dual direction mode: process both directions separately
            print("-> Dual direction mode detected. Processing DESCENDING and ASCENDING separately...")
            
            if has_desc:
                slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
                self._process_direction("DESCENDING", slaves_desc_folder)
            if has_asc:
                slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
                self._process_direction("ASCENDING", slaves_asc_folder)
        else:
            # Single direction mode: process current slaves_folder
            direction = "DESCENDING" if has_desc else "ASCENDING" if has_asc else "DESCENDING"
            slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
            slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
            slaves_folder = slaves_desc_folder if has_desc else slaves_asc_folder if has_asc else self.config["project_definition"]["slaves_folder"]
            self._process_direction(direction, slaves_folder)
    
    def _process_direction(self, direction, slaves_folder):
        """Process coregistration and interferogram formation for a specific direction."""
        print(f"\n-> Processing {direction} direction...")
        
        # Determine direction-specific output folders
        if self.dual_direction_mode:
            coreg_folder = os.path.join(self.config["project_definition"]["coreg_folder"], direction)
            ifg_folder = os.path.join(self.config["project_definition"]["ifg_folder"], direction)
        else:
            coreg_folder = self.config["project_definition"]["coreg_folder"]
            ifg_folder = self.config["project_definition"]["ifg_folder"]
        
        # Find master date first - from sub-project config or extraction
        master_date = None
        master_dim_from_config = None
        import re
        
        if self.dual_direction_mode:
            sub_project_name = f"{self.project_name}_{'DESC' if direction == 'DESCENDING' else 'ASC'}"
            try:
                sub_config = self.config_parser.get_project_config(sub_project_name)
                master_dim_from_config = sub_config["project_definition"].get("master")
                master_date_str = sub_config.get("processing_parameters", {}).get("old_master")
                if master_date_str:
                    match = re.search(r'(\d{8})', str(master_date_str))
                    if match:
                        master_date = match.group(1)
                
                if not master_date and master_dim_from_config:
                    match = re.search(r'(\d{8})', os.path.basename(master_dim_from_config))
                    if match:
                        master_date = match.group(1)
                
                if master_dim_from_config:
                    print(f"-> Master info from sub-project config ({sub_project_name}): date={master_date}, path={master_dim_from_config}")
            except:
                pass
        
        # Fallback to base config if not set
        if not master_dim_from_config:
            master_dim_from_config = self.config["project_definition"].get("master")
        if not master_date:
            master_date_str = self.config.get("processing_parameters", {}).get("old_master")
            if master_date_str:
                match = re.search(r'(\d{8})', str(master_date_str))
                if match:
                    master_date = match.group(1)
            
        # Final attempt to extract master date
        if not master_date and master_dim_from_config:
            match = re.search(r'(\d{8})', os.path.basename(master_dim_from_config))
            if match:
                master_date = match.group(1)

        # Final directory sanity check before listing
        os.makedirs(coreg_folder, exist_ok=True)
        os.makedirs(ifg_folder, exist_ok=True)

        sorted_slavesplittedfolder = []
        master_dim = None

        if self.imagery_db:
            # Use ImageryDB to find both master and slaves
            frame = self.config.get("search_parameters", {}).get("frame")
            start_date = self.config.get("search_parameters", {}).get("start_date")
            end_date = self.config.get("search_parameters", {}).get("end_date")
            products = self.imagery_db.list_ready_products(direction=direction, frame=frame, start_date=start_date, end_date=end_date)
            
            # 1. First priority: search by date in current products list (very flexible)
            if master_date:
                for p in products:
                    if master_date in os.path.basename(p["dim_path"]):
                        master_dim = p["dim_path"]
                        print(f"-> Master found in READY products (date match): {master_dim}")
                        break
            
            # 2. Second priority: direct ImageryDB query for specific date
            if not master_dim and master_date:
                print(f"-> Master not in current project list. Searching ImageryDB for date {master_date}...")
                prod = self.imagery_db.find_product(
                    project_name=self.imagery_db.project_name, 
                    direction=direction, 
                    date=master_date,
                    frame=frame, 
                    orbit=None
                )
                if prod:
                    master_dim = prod["dim_path"]
                    print(f"-> Master found via ImageryDB find_product: {master_dim}")

            # 3. Third priority: check the config path if it actually exists
            if not master_dim and master_dim_from_config:
                 abs_path = master_dim_from_config if os.path.isabs(master_dim_from_config) else os.path.abspath(os.path.join(project_path, master_dim_from_config))
                 if os.path.exists(abs_path):
                     master_dim = abs_path
                     print(f"-> Using existing master from config: {master_dim}")

            # Filter slaves: exclude the master (by path or by date)
            for p in products:
                dim_path = p["dim_path"]
                slave_date_match = re.search(r'(\d{8})', os.path.basename(dim_path))
                slave_date = slave_date_match.group(1) if slave_date_match else None
                
                is_master = False
                if dim_path == master_dim:
                    is_master = True
                elif slave_date and slave_date == master_date:
                    is_master = True
                
                if not is_master:
                    sorted_slavesplittedfolder.append(dim_path)
            print(f"-> Found {len(sorted_slavesplittedfolder)} slaves via ImageryDB")
        else:
            # Legacy fallback: Get master folder for this direction
            data_folder = self.config["project_definition"]["data_folder"]
            legacy_master_folder = os.path.join(data_folder, "master", direction)
            if not os.path.exists(legacy_master_folder):
                legacy_master_folder = os.path.join(data_folder, "master", "DESCENDING")  # Fallback
            
            # Legacy master discovery:
            # 1. Try any .dim in the date folder if master_date is known
            if not master_dim and master_date and os.path.exists(legacy_master_folder):
                 date_folder = os.path.join(legacy_master_folder, master_date)
                 if os.path.exists(date_folder):
                     dim_files = [f for f in os.listdir(date_folder) if f.endswith('.dim')]
                     if dim_files:
                         # Prioritize _M naming if present, but any .dim works
                         m_files = [f for f in dim_files if f.endswith('_M.dim')]
                         master_dim = os.path.join(date_folder, m_files[0] if m_files else dim_files[0])
                         print(f"-> Discovered master in legacy date folder: {master_dim}")

            # 2. Try the config path directly
            if not master_dim and master_dim_from_config:
                abs_path = master_dim_from_config if os.path.isabs(master_dim_from_config) else os.path.abspath(os.path.join(project_path, master_dim_from_config))
                if os.path.exists(abs_path):
                    master_dim = abs_path
                    print(f"-> Using master from config: {master_dim}")

            # 3. Fallback to scanning all folders in master/
            if not master_dim:
                if os.path.exists(legacy_master_folder):
                    for folder in os.listdir(legacy_master_folder):
                        folder_path = os.path.join(legacy_master_folder, folder)
                        if os.path.isdir(folder_path):
                            files = os.listdir(folder_path)
                            dim_files = [f for f in files if f.endswith('.dim')]
                            if dim_files:
                                m_files = [f for f in dim_files if f.endswith('_M.dim')]
                                master_dim = os.path.join(folder_path, m_files[0] if m_files else dim_files[0])
                                break
            
            # Ensure we have a master_date for slave filtering
            if master_dim and not master_date:
                match = re.search(r'(\d{8})', os.path.basename(master_dim))
                if match:
                    master_date = match.group(1)

            if os.path.exists(slaves_folder):
                for folder in os.listdir(slaves_folder):
                    folder_path = os.path.join(slaves_folder, folder)
                    if os.path.isdir(folder_path):
                        slave_date = os.path.basename(folder_path)
                        for file in os.listdir(folder_path):
                            if file.endswith('.dim') and not file.endswith('_M.dim'):
                                # Avoid adding master as slave if they share a folder structure
                                if slave_date != master_date:
                                    sorted_slavesplittedfolder.append(os.path.join(folder_path, file))
        
        if not master_dim or not os.path.exists(master_dim):
            print(f"-> Warning: No master .dim file found. master_path={master_dim}")
            return
        
        sorted_slavesplittedfolder = sorted(sorted_slavesplittedfolder)
        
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
                outputname = tailm + '_' + tail[0:8] + '_' + self.config["processing_parameters"]["iw1"]
                if outputname + '.dim' in self.bs_entries:
                    print(f"Slave {outputname}: Poor Interferogram for PS processing. Skipping...")
                    continue
                check_outputname = [outputname + '.dim', outputname + '.data']

                if any(f in os.listdir(coreg_folder) for f in check_outputname) or any(f in os.listdir(ifg_folder) for f in check_outputname):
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
                        lines.append(f"{outputname+'.dim'}\n")
                        lines = list(set(lines))
                        with open(self.baseline_cache_path, "w") as cb:
                            cb.writelines(lines)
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


