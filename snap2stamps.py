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
                
                # Handle frame: can be a single number or list [desc_frame, asc_frame]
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
                    print("-> Products will be saved to master_DESC, master_ASC, slaves_DESC, slaves_ASC folders")
                    download_success = downloader.download()  # No savepath needed - downloads directly to direction-specific folders
                    if not download_success:
                        print("WARNING: Some downloads failed, but continuing with available data...")
                    time.sleep(2)
                else:
                    print("-> No new products. Skip downloading and processing!")
                    return True
            
            # Ensure sub-project configs have correct direction set
            desc_config = self.config_parser.get_project_config(f"{self.project_name}_DESC")
            desc_config['search_parameters']['direction'] = 'DESCENDING'
            self.config_parser.update_project_config(f"{self.project_name}_DESC", desc_config)
            
            asc_config = self.config_parser.get_project_config(f"{self.project_name}_ASC")
            asc_config['search_parameters']['direction'] = 'ASCENDING'
            self.config_parser.update_project_config(f"{self.project_name}_ASC", asc_config)
            
            # DESCENDING
            print("\n>>> Launching DESCENDING chain <<<")
            # Use appropriate frame for DESCENDING
            frame_desc = self.frame[0] if isinstance(self.frame, list) else self.frame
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
                print("-> Note: This step also includes burst finding and splitting for all products")
                print("-> Products will be saved to direction-specific folders (master_DESC, master_ASC, slaves_DESC, slaves_ASC)")
                download_success = downloader.download()  # Downloads directly to direction-specific folders
                if not download_success:
                    print("WARNING: Some downloads failed, but continuing with available data...")
                    print("-> The workflow will proceed with whatever data was successfully downloaded")
                    # Don't return False - continue with the workflow
                time.sleep(2)
            else:
                print("-> No new products. Skip downloading and processing!")
            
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