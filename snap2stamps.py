# type: ignore

import json
import os
import shutil
import sys
import time

project_path = os.path.abspath(os.path.dirname(__file__))
sys.path.append(project_path)

from config.parser import ConfigParser, Initialize
from modules.snap2stamps.bin._1_download import Download, SLC_Search
from modules.snap2stamps.bin._2_master_sel import MasterSelect
from modules.snap2stamps.bin._3_find_bursts import Burst
from modules.snap2stamps.bin._4_splitting_master import MasterSplitter
from modules.snap2stamps.bin._5_splitting_slaves import SlavesSplitter
from modules.snap2stamps.bin._6_coreg_ifg_topsar import CoregIFG
from modules.snap2stamps.bin._6b_coreg_ifg_topsar import ImageTiler
from modules.snap2stamps.bin._7_stamps_export import StaMPSExporter

with open(os.path.join(project_path, "in.json"), "r") as definition:
    defi = json.load(definition)
    ENGINE = defi["ENGINE"]
    if ENGINE == "PYTHON":
        from modules.snap2stamps.bin._9_0_stamps_prep_py import StaMPSPrep
    elif ENGINE == "MATLAB":
        from modules.snap2stamps.bin._9_0_stamps_prep_mat import StaMPSPrep

class Manager:
    def __init__(self, bbox, direction, frame, sub_swath: str = None, download_on: list = [None, None], max_date: int = None, reest_flag=1, identity_master=None, max_perp=150.0, da_threshold=0.45,
                 result_folder="", renew_flag=0, process_range=None,
                 stamps_flag='NORMAL', ptype=None,
                 stack_size=5, uni=0, project_name: str = "default"):
        super().__init__()
        self.bbox = bbox
        self.direction = direction
        self.frame = frame
        self.sub_swath = sub_swath
        self.max_date = max_date
        self.download_on = download_on
        self.reest_flag = reest_flag
        self.identity_master = identity_master
        self.max_perp = max_perp
        self.da_threshold = da_threshold
        self.result_folder = result_folder
        self.renew_flag = renew_flag
        self.process_range = process_range
        self.stamps_flag = stamps_flag
        self.project_name = project_name
        
        if self.stamps_flag != 'NORMAL' and ptype == None:
            print("TomoSAR requires processing type flag (comsar):\n-> 0: PSDS\n->1: ComSAR")
            sys.exit(0)
        self.ptype = ptype
        self.stack_size = stack_size
        self.uni = uni

        # List of Python files to execute
        self.python_files = [
            "_1_download.py",
            "_2_master_sel.py",
            "_6_coreg_ifg_topsar.py",
            "_7_stamps_export.py",
            "_9_0_stamps_prep.py",
        ]
        self.python_files = [
            os.path.join("modules/snap2stamps/bin", f)
            for f in self.python_files
        ]
        self.python_files = [f.replace("\\", "/") for f in self.python_files]

        # Initialize config parser
        config_path = os.path.join(project_path, 'config', 'config.json')
        self.config_parser = ConfigParser(config_path)
        self.config = self.config_parser.get_project_config(self.project_name)

        # Set attributes from config
        for section, values in self.config.items():
            if isinstance(values, dict):
                for key, value in values.items():
                    setattr(self, key.upper(), value)

        print("Running VINSAR:\n")
        for idx, file in enumerate(self.python_files):
            step_num = idx + 1
            if step_num == 1:
                step_name = "Download SLC Images"
            elif step_num == 2:
                step_name = "Select MASTER"
            elif step_num == 3:
                step_name = "Coregistration and Interferogram"
            elif step_num == 4:
                step_name = "StaMPS Export"
            elif step_num == 5:
                step_name = "StaMPS Preparation"
            else:
                step_name = file.split('_')[1]
            print(f"------ Step {step_num}: {step_name} ------\n")
        print(f"Using configuration for project: {self.project_name}")

        self.failed_scripts = {}
    
    def _verify_and_redownload_missing_products(self, frame_desc, frame_asc):
        """
        After downloads complete, verify all products across all direction-specific folders.
        Re-download any missing products before proceeding to splitting and master selection.
        """
        import json
        from datetime import datetime, timedelta
        from modules.utils.single_search_download import Search_Download
        
        print("\n-> Verifying all downloads are complete...")
        print("-> Checking for missing products across all direction-specific folders...")
        
        # Get base project folder from config
        base_config = self.config_parser.get_project_config(self.project_name)
        project_folder = os.path.dirname(base_config["project_definition"]["master_folder"].rstrip('/'))
        project_folder = os.path.dirname(project_folder)  # Go up from master/DESCENDING or master/ASCENDING
        project_folder = os.path.dirname(project_folder)  # Go up from master/ to data/
        
        # Determine which directions to check
        # If direction is specified, only check that direction
        # Otherwise, check both directions
        directions_to_check = []
        if self.direction:
            directions_to_check = [self.direction.upper()]
        else:
            directions_to_check = ['DESCENDING', 'ASCENDING']
        
        # Define all direction-specific folders using actual config paths
        folders_to_check = {}
        for direction in directions_to_check:
            # Try to get config for direction-specific project
            dir_project_name = f"{self.project_name}_{direction[:4]}" if not self.project_name.endswith(('_DESC', '_ASC')) else self.project_name
            try:
                dir_config = self.config_parser.get_project_config(dir_project_name)
                folders_to_check[direction] = {
                    'master': dir_config["project_definition"]["master_folder"],
                    'slaves': dir_config["project_definition"]["slaves_folder"]
                }
            except:
                # Fallback: construct paths manually
                folders_to_check[direction] = {
                    'master': os.path.join(project_folder, "data", "master", direction),
                    'slaves': os.path.join(project_folder, "data", "slaves", direction)
                }
        
        # Load datalake to get list of expected products
        datalake_path = base_config["search_parameters"].get("datalake")
        expected_products = {}  # {direction: {date: file_id}}
        
        # Also check download_cache to see what was supposed to be downloaded
        download_cache_path = base_config["cache_files"].get("download_cache")
        downloaded_file_ids = set()
        if download_cache_path and os.path.exists(download_cache_path):
            try:
                with open(download_cache_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            downloaded_file_ids.add(line)
            except Exception as e:
                print(f"-> Warning: Could not read download cache: {e}")
        
        if datalake_path and os.path.exists(datalake_path):
            try:
                with open(datalake_path, "r") as f:
                    datalake_data = json.load(f)
                    for entry in datalake_data:
                        if isinstance(entry, dict) and "properties" in entry:
                            props = entry["properties"]
                            file_id = props.get("fileID", "")
                            direction = props.get("flightDirection", "").upper()
                            if file_id and direction:
                                date_str = file_id[17:25] if len(file_id) > 25 else ""
                                if date_str and direction in directions_to_check:
                                    if direction not in expected_products:
                                        expected_products[direction] = {}
                                    expected_products[direction][date_str] = file_id
            except Exception as e:
                print(f"-> Warning: Could not read datalake for verification: {e}")
        
        # Check each direction folder for missing products
        missing_products = []  # List of (direction, date, file_id) tuples
        
        # Only check directions we're interested in
        for direction in directions_to_check:
            if direction not in folders_to_check:
                continue
            folders = folders_to_check[direction]
            direction_upper = direction.upper()
            print(f"\n-> Checking {direction_upper} folders...")
            
            # Get expected dates for this direction
            expected_dates = set()
            if direction_upper in expected_products:
                expected_dates = set(expected_products[direction_upper].keys())
            else:
                # If no datalake, check what dates exist in folders
                for folder_type, folder_path in folders.items():
                    if os.path.exists(folder_path):
                        for item in os.listdir(folder_path):
                            if os.path.isdir(os.path.join(folder_path, item)) and len(item) == 8 and item.isdigit():
                                expected_dates.add(item)
            
            # Filter expected_dates by download_on range if specified
            if self.download_on[0] is not None or self.download_on[1] is not None:
                filtered_expected_dates = set()
                for date_str in expected_dates:
                    # Check if date is within download_on range
                    if self.download_on[0] is not None and date_str < self.download_on[0]:
                        continue
                    if self.download_on[1] is not None and date_str > self.download_on[1]:
                        continue
                    filtered_expected_dates.add(date_str)
                expected_dates = filtered_expected_dates
            
            # Check each expected date
            for date_str in expected_dates:
                file_id = expected_products.get(direction_upper, {}).get(date_str, "")
                
                # Check if date folder exists in master or slaves
                found_in_master = False
                found_in_slaves = False
                
                master_folder = os.path.join(folders['master'], date_str)
                slaves_folder = os.path.join(folders['slaves'], date_str)
                
                has_incomplete_file = False
                
                if os.path.exists(master_folder):
                    master_files = [f for f in os.listdir(master_folder) if f.endswith('.zip')]
                    # Check for incomplete files (too small - less than 1GB)
                    for mf in master_files:
                        mf_path = os.path.join(master_folder, mf)
                        if os.path.getsize(mf_path) < 1024 * 1024 * 1024:  # Less than 1GB
                            print(f"-> Incomplete file detected: {direction_upper} {date_str} {mf} (too small)")
                            has_incomplete_file = True
                            break
                    if master_files and not has_incomplete_file:
                        found_in_master = True
                
                if not has_incomplete_file and os.path.exists(slaves_folder):
                    slave_files = [f for f in os.listdir(slaves_folder) if f.endswith('.zip')]
                    # Check for incomplete files (too small - less than 1GB)
                    for sf in slave_files:
                        sf_path = os.path.join(slaves_folder, sf)
                        if os.path.getsize(sf_path) < 1024 * 1024 * 1024:  # Less than 1GB
                            print(f"-> Incomplete file detected: {direction_upper} {date_str} {sf} (too small)")
                            has_incomplete_file = True
                            break
                    if slave_files and not has_incomplete_file:
                        found_in_slaves = True
                
                # Check for .tmp files (incomplete downloads)
                has_tmp = False
                if os.path.exists(master_folder):
                    has_tmp = any(f.endswith('.tmp') for f in os.listdir(master_folder))
                if not has_tmp and os.path.exists(slaves_folder):
                    has_tmp = any(f.endswith('.tmp') for f in os.listdir(slaves_folder))
                
                # If not found in either folder, has .tmp files, or has incomplete files, mark as missing
                if has_incomplete_file or has_tmp:
                    if has_tmp:
                        print(f"-> Incomplete download detected: {direction_upper} {date_str} (has .tmp files)")
                    missing_products.append((direction_upper, date_str, file_id))
                elif not found_in_master and not found_in_slaves:
                    print(f"-> Missing product: {direction_upper} {date_str}")
                    missing_products.append((direction_upper, date_str, file_id))
        
        # Re-download missing products
        if missing_products:
            print(f"\n-> Found {len(missing_products)} missing/incomplete products. Re-downloading...")
            
            # Group by direction for efficient downloading
            by_direction = {'DESCENDING': [], 'ASCENDING': []}
            for direction, date_str, file_id in missing_products:
                by_direction[direction].append((date_str, file_id))
            
            for direction, products in by_direction.items():
                if not products:
                    continue
                
                print(f"\n-> Re-downloading {len(products)} {direction} products...")
                
                # Get appropriate project name and frame
                # If project_name already has direction suffix, use it; otherwise add it
                if self.project_name.endswith(('_DESC', '_ASC')):
                    project_name = self.project_name
                else:
                    project_name = f"{self.project_name}_{direction[:4]}"  # maychai_DESC or maychai_ASC
                frame_to_use = frame_desc if direction == 'DESCENDING' else frame_asc
                
                # Ensure config is set up correctly
                try:
                    dir_config = self.config_parser.get_project_config(project_name)
                    dir_config['search_parameters']['direction'] = direction
                    dir_config['search_parameters']['frame'] = frame_to_use
                    self.config_parser.update_project_config(project_name, dir_config)
                except Exception as e:
                    print(f"-> Warning: Could not update config for {project_name}: {e}")
                    # Try to use base project config instead
                    try:
                        base_config = self.config_parser.get_project_config(self.project_name)
                        base_config['search_parameters']['direction'] = direction
                        base_config['search_parameters']['frame'] = frame_to_use
                        self.config_parser.update_project_config(self.project_name, base_config)
                        project_name = self.project_name
                    except:
                        print(f"-> Error: Could not set up config for {direction} direction")
                        continue
                
                # Download each missing product
                for date_str, file_id in products:
                    try:
                        product_date = datetime.strptime(date_str, "%Y%m%d")
                        start = product_date - timedelta(days=2)
                        end = product_date + timedelta(days=2)
                        
                        # Determine target folder (prefer slaves folder)
                        target_folder = os.path.join(folders_to_check[direction]['slaves'], date_str)
                        os.makedirs(target_folder, exist_ok=True)
                        
                        search_instance = Search_Download(project_name)
                        results = search_instance.search(start, end, direction)
                        
                        if results:
                            print(f"-> Found {len(results)} product(s) for {date_str}. Downloading...")
                            search_instance.download(results, target_folder)
                            
                            # Verify download succeeded
                            files_after = glob.glob(os.path.join(target_folder, '*.zip'))
                            if files_after:
                                print(f"-> Successfully re-downloaded {date_str}")
                            else:
                                print(f"-> WARNING: Re-download completed but no files found for {date_str}")
                        else:
                            print(f"-> No products found for {date_str}. May not be available.")
                        
                        time.sleep(1)
                    except Exception as e:
                        print(f"-> Error re-downloading {date_str}: {str(e)}")
                        import traceback
                        traceback.print_exc()
            
            print(f"\n-> Re-download verification complete.")
        else:
            print("-> All products verified. No missing products found.")
        
        return len(missing_products) == 0
    
    def _organize_products_by_direction(self):
        """
        Organize downloaded products by direction (ASC/DESC) into direction-specific folders.
        This is called after all products are downloaded when direction is not specified.
        Products are moved from base folders (master, slaves) to direction-specific folders.
        """
        import json
        
        # Get base project folder (without direction suffix)
        base_config = self.config_parser.get_project_config(self.project_name)
        project_folder = os.path.dirname(base_config["project_definition"]["master_folder"].replace("/master", "").replace("_DESC", "").replace("_ASC", ""))
        
        base_master_folder = os.path.join(project_folder, "data", "master")
        base_slaves_folder = os.path.join(project_folder, "data", "slaves")
        
        # Create direction-specific folders
        desc_master_folder = os.path.join(project_folder, "data", "master", "DESCENDING")
        desc_slaves_folder = os.path.join(project_folder, "data", "slaves", "DESCENDING")
        asc_master_folder = os.path.join(project_folder, "data", "master", "ASCENDING")
        asc_slaves_folder = os.path.join(project_folder, "data", "slaves", "ASCENDING")
        
        for folder in [desc_master_folder, desc_slaves_folder, asc_master_folder, asc_slaves_folder]:
            os.makedirs(folder, exist_ok=True)
        
        # Load datalake to get direction information for products
        fileid_to_direction = {}
        datalake_path = base_config["search_parameters"].get("datalake")
        if datalake_path and os.path.exists(datalake_path):
            try:
                with open(datalake_path, "r") as f:
                    datalake_data = json.load(f)
                    for entry in datalake_data:
                        if isinstance(entry, dict) and "properties" in entry:
                            props = entry["properties"]
                            file_id = props.get("fileID", "")
                            direction = props.get("flightDirection", "").upper()
                            if file_id and direction:
                                fileid_to_direction[file_id] = direction
            except Exception as e:
                print(f"Warning: Could not read datalake for direction info: {e}")
        
        if not fileid_to_direction:
            print("Warning: Could not load direction information from datalake. Attempting to infer from file structure...")
        
        moved_count = {"DESCENDING": 0, "ASCENDING": 0}
        
        # Organize products by direction
        # Check each date folder in master and slaves folders
        for base_folder, desc_folder, asc_folder, folder_type in [
            (base_master_folder, desc_master_folder, asc_master_folder, "master"),
            (base_slaves_folder, desc_slaves_folder, asc_slaves_folder, "slaves")
        ]:
            if not os.path.exists(base_folder):
                continue
            
            for date_folder in os.listdir(base_folder):
                date_path = os.path.join(base_folder, date_folder)
                if not os.path.isdir(date_path):
                    continue
                
                # Check products in this date folder to determine direction
                products = [f for f in os.listdir(date_path) if f.endswith('.zip')]
                if not products:
                    continue
                
                # Determine direction from products
                product_direction = None
                for product in products:
                    # Try to get direction from datalake using fileID
                    # FileID is typically the product name without .zip extension
                    file_id = product.replace('.zip', '')
                    
                    # Try exact match first
                    if file_id in fileid_to_direction:
                        product_direction = fileid_to_direction[file_id]
                        break
                    
                    # Try partial match (fileID prefix)
                    for stored_file_id, direction in fileid_to_direction.items():
                        if file_id in stored_file_id or stored_file_id.startswith(file_id.split('-')[0]):
                            product_direction = direction
                            break
                    
                    if product_direction:
                        break
                
                if not product_direction:
                    print(f"Warning: Could not determine direction for {date_folder} in {folder_type} folder, skipping organization")
                    continue
                
                # Move products to appropriate direction folder
                if 'DESCENDING' in product_direction or 'DESC' in product_direction:
                    target_folder = desc_folder
                    moved_count["DESCENDING"] += len(products)
                else:
                    target_folder = asc_folder
                    moved_count["ASCENDING"] += len(products)
                
                target_date_path = os.path.join(target_folder, date_folder)
                
                if not os.path.exists(target_date_path):
                    os.makedirs(target_date_path, exist_ok=True)
                
                # Move all files from base folder to direction-specific folder
                for item in os.listdir(date_path):
                    source_item = os.path.join(date_path, item)
                    target_item = os.path.join(target_date_path, item)
                    if not os.path.exists(target_item):
                        shutil.move(source_item, target_item)
                    elif os.path.isfile(source_item):
                        # If target exists and is a file, remove source to avoid duplicates
                        os.remove(source_item)
                
                # Remove empty date folder
                try:
                    if not os.listdir(date_path):
                        os.rmdir(date_path)
                except:
                    pass
        
        print(f"-> Organized products by direction: {moved_count['DESCENDING']} DESCENDING, {moved_count['ASCENDING']} ASCENDING")

    def run_stages(self):
        # Auto-detect mix mode/split processing if direction is not specified
        if not self.direction:
            print("Direction not specified. Automatically processing both ASCENDING and DESCENDING orbits separately.")
            print("-> Step 1: Download all products (both directions)")
            print("-> Step 2: Organize products by direction")
            print("-> Step 3: Process each direction independently")
            
            # Handle frame: can be a single number or list [desc_frame, asc_frame]
            # Extract frame information early so it's available for sub-project configs
            frame_desc = None
            frame_asc = None
            if isinstance(self.frame, list):
                frame_desc = self.frame[0] if len(self.frame) > 0 else None
                frame_asc = self.frame[1] if len(self.frame) > 1 else None
                print(f"-> Frame configuration: DESCENDING={frame_desc}, ASCENDING={frame_asc}")
            else:
                frame_desc = self.frame
                frame_asc = self.frame
                print(f"-> Using single frame number {self.frame} for both directions")
            
            # Initialize base project configuration (without direction suffix)
            with open("control.json", "r") as control_file:
                control = json.load(control_file)
            if control["initialize_run"]:
                print(f"############## Running: Step 1: Gather project structure ##############")
                Initialize(self.bbox, None, self.frame, self.sub_swath, self.max_perp, self.ptype, 
                        self.stack_size, self.uni, self.project_name)
                print("\n")
                time.sleep(2)
                
                # After Initialize, ensure config direction is explicitly set to None
                # This is critical to ensure both directions are searched
                base_config = self.config_parser.get_project_config(self.project_name)
                base_config['search_parameters']['direction'] = None
                self.config_parser.update_project_config(self.project_name, base_config)
                print("-> Config updated: direction set to None to search both ASCENDING and DESCENDING")
                time.sleep(0.5)  # Brief delay to ensure file is written
            
            # Download all products (both directions) to base folders
            if control["download_run"]:
                print(f"############## Running: Step 2: Download SLC Images (All Directions) ##############")
                print("-> Searching for new products (both ASCENDING and DESCENDING)...")
                
                # Verify config direction is None before searching
                verify_config = self.config_parser.get_project_config(self.project_name)
                config_direction = verify_config.get('search_parameters', {}).get('direction')
                if config_direction:
                    print(f"-> WARNING: Config direction is set to '{config_direction}'. Clearing it to search both directions...")
                    verify_config['search_parameters']['direction'] = None
                    self.config_parser.update_project_config(self.project_name, verify_config)
                    time.sleep(0.5)
                else:
                    print(f"-> Config verified: direction is None - will search both ASCENDING and DESCENDING")
                
                # Store frame information in config for search to use
                verify_config['search_parameters']['frame_desc'] = frame_desc
                verify_config['search_parameters']['frame_asc'] = frame_asc
                self.config_parser.update_project_config(self.project_name, verify_config)
                time.sleep(0.5)
                
                # Search without direction filter to get all products
                results = SLC_Search(self.max_date, self.download_on, self.project_name).search()
                time.sleep(2)
                downloader = Download(results, self.download_on, self.project_name)
                if results:
                    print(f"-> Found {len(results)} products. Downloading directly to direction-specific folders...")
                    download_success = downloader.download()  # No savepath needed - downloads directly to direction-specific folders
                    if not download_success:
                        print("WARNING: Some downloads failed, but continuing with available data...")
                    time.sleep(2)
                else:
                    print("-> No new products. Skip downloading and processing!")
                    return True
                
                # Verify all downloads are complete and re-download any missing products
                print(f"\n############## Verifying Downloads and Re-downloading Missing Products ##############")
                verification_success = self._verify_and_redownload_missing_products(frame_desc, frame_asc)
                if not verification_success:
                    print("-> WARNING: Some products could not be re-downloaded. Proceeding with available data...")
                time.sleep(2)
            
            # Ensure sub-project configs have correct direction and frame set
            desc_config = self.config_parser.get_project_config(f"{self.project_name}_DESC")
            desc_config['search_parameters']['direction'] = 'DESCENDING'
            desc_config['search_parameters']['frame_desc'] = frame_desc
            desc_config['search_parameters']['frame_asc'] = frame_asc  # Keep both for reference
            desc_config['search_parameters']['frame'] = frame_desc  # Set main frame for DESC
            self.config_parser.update_project_config(f"{self.project_name}_DESC", desc_config)
            
            asc_config = self.config_parser.get_project_config(f"{self.project_name}_ASC")
            asc_config['search_parameters']['direction'] = 'ASCENDING'
            asc_config['search_parameters']['frame_desc'] = frame_desc  # Keep both for reference
            asc_config['search_parameters']['frame_asc'] = frame_asc
            asc_config['search_parameters']['frame'] = frame_asc  # Set main frame for ASC
            self.config_parser.update_project_config(f"{self.project_name}_ASC", asc_config)
            
            # DESCENDING
            print("\n>>> Launching DESCENDING chain <<<")
            # Use appropriate frame for DESCENDING (already extracted above)
            man_desc = Manager(self.bbox, "DESCENDING", frame_desc, self.sub_swath, 
                               self.download_on, self.max_date, self.reest_flag, 
                               self.identity_master, self.max_perp, self.da_threshold, 
                               self.result_folder, self.renew_flag, self.process_range, 
                               self.stamps_flag, self.ptype, self.stack_size, 
                               self.uni, project_name=f"{self.project_name}_DESC")
            # Skip download step for sub-projects since products are already downloaded and organized
            with open("control.json", "r") as control_file:
                control = json.load(control_file)
            original_download_run = control.get("download_run", False)
            control["download_run"] = False  # Skip download for sub-projects
            with open("control.json", "w") as control_file:
                json.dump(control, control_file, indent=2)
            man_desc.run_stages()
            # Restore original download_run setting
            control["download_run"] = original_download_run
            with open("control.json", "w") as control_file:
                json.dump(control, control_file, indent=2)
            
            # ASCENDING
            print("\n>>> Launching ASCENDING chain <<<")
            # Use appropriate frame for ASCENDING
            frame_asc = self.frame[1] if isinstance(self.frame, list) else self.frame
            man_asc = Manager(self.bbox, "ASCENDING", frame_asc, self.sub_swath, 
                               self.download_on, self.max_date, self.reest_flag, 
                               self.identity_master, self.max_perp, self.da_threshold, 
                               self.result_folder, self.renew_flag, self.process_range, 
                               self.stamps_flag, self.ptype, self.stack_size, 
                               self.uni, project_name=f"{self.project_name}_ASC")
            # Skip download step for sub-projects
            control["download_run"] = False
            with open("control.json", "w") as control_file:
                json.dump(control, control_file, indent=2)
            man_asc.run_stages()
            # Restore original download_run setting
            control["download_run"] = original_download_run
            with open("control.json", "w") as control_file:
                json.dump(control, control_file, indent=2)
             
            return True

        # Initialize the project configuration
        with open("control.json", "r") as control_file:
            control = json.load(control_file)
        if control["initialize_run"]:
            print(
                f"############## Running: Step 1: Gather project structure ##############"
            )
            Initialize(self.bbox, self.direction, self.frame, self.sub_swath, self.max_perp, self.ptype, 
                    self.stack_size, self.uni, self.project_name)
            print("\n")
            time.sleep(2)

        # Do searching for data
        if control["download_run"]:
            print(f"############## Running: Step 2: Download SLC Images ##############")
            print("-> Searching for new products...")
            results = SLC_Search(self.max_date, self.download_on, self.project_name).search()
            time.sleep(2)
            downloader = Download(results, self.download_on, self.project_name)
            if results:
                print(f"-> Found {len(results)} products. Downloading...")
                download_success = downloader.download()  # Downloads directly to direction-specific folders
                if not download_success:
                    print("WARNING: Some downloads failed, but continuing with available data...")
                    print("-> The workflow will proceed with whatever data was successfully downloaded")
                    # Don't return False - continue with the workflow
                time.sleep(2)
            else:
                print("-> No new products. Skip downloading and processing!")
            
            # Verify all downloads are complete and re-download any missing products
            print(f"\n############## Verifying Downloads and Re-downloading Missing Products ##############")
            # Extract frame info for verification
            frame_desc = self.frame[0] if isinstance(self.frame, list) else self.frame
            frame_asc = self.frame[1] if isinstance(self.frame, list) else self.frame
            verification_success = self._verify_and_redownload_missing_products(frame_desc, frame_asc)
            if not verification_success:
                print("-> WARNING: Some products could not be re-downloaded. Proceeding with available data...")
            time.sleep(2)
            
        # Split master and slaves first (needed for master selection which requires .dim files)
        if control["master_split_run"]:
            print(f"############## Running: Step 3a: Splitting master products ##############")
            MasterSplitter(self.project_name).process()
            print("\n")
            time.sleep(2)
        if control["slave_split_run"]:
            print(f"############## Running: Step 3b: Splitting slave products ##############")
            SlavesSplitter(self.project_name).process()
            print("\n")
            time.sleep(2)
        
        # Select master (after splitting, so .dim files are available for baseline computation)
        if control["master_select_run"]:
            print(f"############## Running: Step 3c: Select MASTER ##############")
            selected_master = MasterSelect(self.reest_flag, self.identity_master, False, self.project_name).select_master()
            print("\n")
            time.sleep(2)

        if control["coreg_ifg_run"]:
            print(f"############## Running: Step 4: Coregistration and Interferogram ##############")
            if bool(self.renew_flag):
                with open(self.config['cache_files']['baseline_cache'], 'w') as f:
                    f.close()
            if bool(self.reest_flag) and bool(self.renew_flag):
                shutil.rmtree(self.config['project_definition']['coreg_folder'])
                shutil.rmtree(self.config['project_definition']['ifg_folder'])
                
            time.sleep(2)
            CoregIFG(self.max_perp, self.process_range, self.project_name).process()
            print('\n')
            time.sleep(2)
            
        if control["tiling_run"]:
            print(f"############## Running: Step 4b: Tiling ##############")
            ImageTiler(self.project_name).process()
            print('\n')
            time.sleep(2)

        # StaMPS export
        if control["stamps_export_run"]:
            print(f"############## Running: Step 5: StaMPS Export ##############")
            StaMPSExporter(self.stamps_flag, self.result_folder, self.renew_flag, None, self.project_name).process()
            print('\n')
            time.sleep(2)
        
        # StaMPS preparation
        if control["stamps_prep_run"]:
            print(f"############## Running: Step 6: StaMPS Preparation ##############")
            StaMPSPrep(self.stamps_flag, self.da_threshold, None, self.project_name).process()
            print('\n')
            time.sleep(2)
        return True

if __name__ == "__main__":
    # Parameters
    ## Phase 1: SNAP2STAMPS
    bbox = [106.691059, 20.837039, 106.776203, 20.899435]
    direction = 'DESCENDING'
    frame_no = 522
    max_date = 4
    download_range = [None, None] # ["20220901", None] means downloading from 01/09/2022 until now
    reest_flag = 1
    process_range = [None, None]
    identity_master = None
    max_perp = 150.0
    da_threshold = 0.4
    renew_flag = 1
    unified_flag = 0
    ministack_size = 5 
    ## Phase 2: STAMPS
    oobj = "normal"

    # Running phases
    session = Manager(bbox, direction, frame_no, download_range, max_date,
                      reest_flag, identity_master, max_perp, da_threshold,
                      renew_flag=renew_flag,
                      process_range=process_range,
                      stamps_flag='TOMO', ptype=0,
                      stack_size=ministack_size, uni=unified_flag, project_name="maychai")
    
    success = session.run_stages()
    if success:
        print("Workflow completed successfully!")
    else:
        print("Workflow failed! Please check the logs for details.")
        sys.exit(1)
    """
    try:
        Manager().run_stages()
    except Exception as e:
        print(f"Solution Execution Fails Due to\n{e}")
    """