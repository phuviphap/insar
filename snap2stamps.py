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
    ENGINE = defi.get("project", {}).get("engine", "PYTHON")
    if ENGINE == "PYTHON":
        from modules.snap2stamps.bin._9_0_stamps_prep_py import StaMPSPrep
    elif ENGINE == "MATLAB":
        from modules.snap2stamps.bin._9_0_stamps_prep_mat import StaMPSPrep

class Manager:
    def __init__(self, bbox, direction, frame, download_on: list = [None, None], max_date: int = None, reest_flag=1, identity_master=None, max_perp=150.0, da_threshold=0.45,
                 result_folder="", renew_flag=0, process_range=None,
                 stamps_flag='NORMAL', ptype=None,
                 stack_size=5, uni=0, project_name: str = "default"):
        super().__init__()
        self.bbox = bbox
        self.direction = direction
        self.frame = frame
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
        
        # Flag to track if headers have been printed (class-level to persist across instances)
        if not hasattr(Manager, '_headers_printed'):
            Manager._headers_printed = False

        self.failed_scripts = {}

    def run_stages(self):
        # Print headers only once for the entire workflow (main project, not sub-projects)
        if not Manager._headers_printed and not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC"):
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
            Manager._headers_printed = True
        
        # Auto-detect mix mode/split processing if direction is not specified
        if not self.direction:
            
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
                Initialize(self.bbox, None, self.frame, self.max_perp, self.ptype, 
                        self.stack_size, self.uni, self.project_name)
                print("\n")
                time.sleep(2)
                
                # Note: Initialize already creates sub-projects (project_DESC and project_ASC) if base project name is provided
                # No need to update direction to None - sub-projects have their own directions set
                print("-> Project structure initialized")
                time.sleep(0.5)
            
            # Download all products (both directions) to base folders
            if control["download_run"]:
                print("\n>>> Launching Download <<<")
                print(f"############## Running: Step 2: Download SLC Images (All Directions) ##############")
                print("-> Searching for new products (both ASCENDING and DESCENDING)...")
                
                # Note: In dual-direction mode, we don't modify the base project config
                # Instead, we create sub-projects (_DESC and _ASC) which will have their own direction set
                # The base project name is only used temporarily for searching/downloading
                print(f"-> Dual-direction mode: Will search both ASCENDING and DESCENDING")
                
                # Get config for storing frame information (but don't persist direction=None)
                # Reload config first to get latest values
                self.config_parser.reload_config()
                verify_config = self.config_parser.get_project_config(self.project_name)
                
                # Preserve existing important values
                preserved_max_topo_err = verify_config.get('processing_parameters', {}).get('max_topo_err')
                preserved_current_result = verify_config.get('processing_parameters', {}).get('current_result')
                
                # Store frame information in config for search to use
                verify_config['search_parameters']['frame_desc'] = frame_desc
                verify_config['search_parameters']['frame_asc'] = frame_asc
                # Don't set direction=None - keep existing direction or default to DESCENDING
                if 'direction' not in verify_config.get('search_parameters', {}):
                    verify_config.setdefault('search_parameters', {})['direction'] = 'DESCENDING'
                
                # Restore preserved values
                if preserved_max_topo_err is not None:
                    verify_config.setdefault('processing_parameters', {})['max_topo_err'] = preserved_max_topo_err
                if preserved_current_result is not None:
                    verify_config.setdefault('processing_parameters', {})['current_result'] = preserved_current_result
                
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
                verification_success = downloader.verify_and_redownload_missing_products(frame_desc, frame_asc)
                if not verification_success:
                    print("-> WARNING: Some products could not be re-downloaded. Proceeding with available data...")
                time.sleep(2)
            
            # Ensure sub-project configs have correct direction and frame set
            # Reload config first to get latest values
            self.config_parser.reload_config()
            
            desc_config = self.config_parser.get_project_config(f"{self.project_name}_DESC")
            # Preserve existing important values
            preserved_desc_max_topo_err = desc_config.get('processing_parameters', {}).get('max_topo_err')
            preserved_desc_current_result = desc_config.get('processing_parameters', {}).get('current_result')
            # Update search parameters
            desc_config['search_parameters']['direction'] = 'DESCENDING'
            desc_config['search_parameters']['frame_desc'] = frame_desc
            desc_config['search_parameters']['frame_asc'] = frame_asc  # Keep both for reference
            desc_config['search_parameters']['frame'] = frame_desc  # Set main frame for DESC
            # Restore preserved values
            if preserved_desc_max_topo_err is not None:
                desc_config.setdefault('processing_parameters', {})['max_topo_err'] = preserved_desc_max_topo_err
            if preserved_desc_current_result is not None:
                desc_config.setdefault('processing_parameters', {})['current_result'] = preserved_desc_current_result
            self.config_parser.update_project_config(f"{self.project_name}_DESC", desc_config)
            
            asc_config = self.config_parser.get_project_config(f"{self.project_name}_ASC")
            # Preserve existing important values
            preserved_asc_max_topo_err = asc_config.get('processing_parameters', {}).get('max_topo_err')
            preserved_asc_current_result = asc_config.get('processing_parameters', {}).get('current_result')
            # Update search parameters
            asc_config['search_parameters']['direction'] = 'ASCENDING'
            asc_config['search_parameters']['frame_desc'] = frame_desc  # Keep both for reference
            asc_config['search_parameters']['frame_asc'] = frame_asc
            asc_config['search_parameters']['frame'] = frame_asc  # Set main frame for ASC
            # Restore preserved values
            if preserved_asc_max_topo_err is not None:
                asc_config.setdefault('processing_parameters', {})['max_topo_err'] = preserved_asc_max_topo_err
            if preserved_asc_current_result is not None:
                asc_config.setdefault('processing_parameters', {})['current_result'] = preserved_asc_current_result
            self.config_parser.update_project_config(f"{self.project_name}_ASC", asc_config)
            
            # Get control settings
            with open("control.json", "r") as control_file:
                control = json.load(control_file)
            
            # Split master and slaves first (needed for master selection which requires .dim files)
            if control["master_split_run"]:
                print("\n>>> Launching Master Split <<<")
                print(f"\n############## Running: Step 3a: Splitting master products (Both Directions) ##############")
                MasterSplitter(self.project_name).process()
                print("\n")
                time.sleep(2)
            if control["slave_split_run"]:
                print("\n>>> Launching Slave Split <<<")
                print(f"\n############## Running: Step 3b: Splitting slave products (Both Directions) ##############")
                SlavesSplitter(self.project_name).process()
                print("\n")
                time.sleep(2)
            
            # Select master (after splitting, so .dim files are available for baseline computation)
            if control["master_select_run"]:
                print("\n>>> Launching Master Select <<<")
                print(f"\n############## Running: Step 3c: Select MASTER (Both Directions) ##############")
                selected_master = MasterSelect(self.reest_flag, self.identity_master, False, self.project_name).select_master()
                print("\n")
                time.sleep(2)
            
            # Run coreg/ifg once for both directions (after splitting and master selection)
            # This step processes both DESCENDING and ASCENDING in one call
            if control["coreg_ifg_run"]:
                print(f"\n############## Running: Step 4: Coregistration and Interferogram (Both Directions) ##############")
                _coreg = self.config['project_definition'].get('coreg_folder', '')
                _coreg_desc = os.path.join(_coreg, 'DESCENDING') if _coreg else ''
                _coreg_asc  = os.path.join(_coreg, 'ASCENDING')  if _coreg else ''
                _desc_has_data = bool(_coreg_desc and os.path.exists(_coreg_desc)
                                      and any(f.endswith('.dim') for f in os.listdir(_coreg_desc)))
                _asc_has_data  = bool(_coreg_asc  and os.path.exists(_coreg_asc)
                                      and any(f.endswith('.dim') for f in os.listdir(_coreg_asc)))
                _dual_partial  = _desc_has_data or _asc_has_data  # at least one direction already processed

                if bool(self.renew_flag) and not _dual_partial:
                    with open(self.config['cache_files']['baseline_cache'], 'w') as f:
                        f.close()
                if bool(self.reest_flag) and bool(self.renew_flag):
                    if _dual_partial:
                        # One or both directions already have processed data — never wipe in dual-mode.
                        # Run additively so the finished direction is not lost, and skip reestimate.
                        print(f"-> Dual-mode: existing coreg data detected in process/. "
                              f"Skipping reestimate+renew deletion — running additively.")
                    else:
                        _process = os.path.dirname(_coreg.rstrip('/\\'))
                        if _process and os.path.exists(_process):
                            shutil.rmtree(_process)
                            print(f"-> reestimate+renew=1: Cleaned process folder '{_process}'.")

                time.sleep(2)
                # Call CoregIFG once - it will process both DESCENDING and ASCENDING internally
                CoregIFG(self.max_perp, self.process_range, self.project_name).process()
                print('\n')
                time.sleep(2)
            
            # Run StaMPS export once for both directions (after coreg/ifg)
            if control["stamps_export_run"]:
                print(f"\n############## Running: Step 5: StaMPS Export (Both Directions) ##############")
                StaMPSExporter(self.stamps_flag, self.result_folder, self.renew_flag, None, self.project_name).process()
                print('\n')
                time.sleep(2)
            
            # Run StaMPS prep once for both directions (after export)
            if control["stamps_prep_run"]:
                print(f"\n############## Running: Step 6: StaMPS Preparation (Both Directions) ##############")
                StaMPSPrep(self.stamps_flag, self.da_threshold, None, self.project_name).process()
                print('\n')
                time.sleep(2)
            
            # Skip splitting, master selection, coreg_ifg, stamps_export, and stamps_prep for sub-projects since they're already done
            original_initialize_run = control.get("initialize_run", False)
            original_master_split_run = control.get("master_split_run", False)
            original_slave_split_run = control.get("slave_split_run", False)
            original_master_select_run = control.get("master_select_run", False)
            original_coreg_ifg_run = control.get("coreg_ifg_run", False)
            original_stamps_export_run = control.get("stamps_export_run", False)
            original_stamps_prep_run = control.get("stamps_prep_run", False)
            control["initialize_run"] = False  # Skip initialize for sub-projects
            control["master_split_run"] = False  # Skip splitting for sub-projects
            control["slave_split_run"] = False  # Skip splitting for sub-projects
            control["master_select_run"] = False  # Skip master selection for sub-projects
            control["coreg_ifg_run"] = False  # Skip coreg_ifg for sub-projects
            control["stamps_export_run"] = False  # Skip stamps_export for sub-projects
            control["stamps_prep_run"] = False  # Skip stamps_prep for sub-projects
            
            # DESCENDING
            print("\n>>> Launching DESCENDING chain <<<")
            # Use appropriate frame for DESCENDING (already extracted above)
            man_desc = Manager(self.bbox, "DESCENDING", frame_desc, 
                               self.download_on, self.max_date, self.reest_flag, 
                               self.identity_master, self.max_perp, self.da_threshold, 
                               self.result_folder, self.renew_flag, self.process_range, 
                               self.stamps_flag, self.ptype, self.stack_size, 
                               self.uni, project_name=f"{self.project_name}_DESC")
            # Skip download step for sub-projects since products are already downloaded and organized
            original_download_run = control.get("download_run", False)
            control["download_run"] = False  # Skip download for sub-projects
            with open("control.json", "w") as control_file:
                json.dump(control, control_file, indent=2)
            man_desc.run_stages()
            
            # ASCENDING
            print("\n>>> Launching ASCENDING chain <<<")
            # Use appropriate frame for ASCENDING
            frame_asc = self.frame[1] if isinstance(self.frame, list) else self.frame
            man_asc = Manager(self.bbox, "ASCENDING", frame_asc, 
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
            
            # Restore original control settings
            control["download_run"] = original_download_run
            control["master_split_run"] = original_master_split_run
            control["slave_split_run"] = original_slave_split_run
            control["master_select_run"] = original_master_select_run
            control["coreg_ifg_run"] = original_coreg_ifg_run
            control["stamps_export_run"] = original_stamps_export_run
            control["stamps_prep_run"] = original_stamps_prep_run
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
            Initialize(self.bbox, self.direction, self.frame, self.max_perp, self.ptype, 
                    self.stack_size, self.uni, self.project_name)
            print("\n")
            time.sleep(2)

        # Do searching for data
        if control["download_run"]:
            print("\n>>> Launching Download <<<")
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
            verification_success = downloader.verify_and_redownload_missing_products(frame_desc, frame_asc)
            if not verification_success:
                print("-> WARNING: Some products could not be re-downloaded. Proceeding with available data...")
            time.sleep(2)
            
        # Split master and slaves first (needed for master selection which requires .dim files)
        if control["master_split_run"]:
            print("\n>>> Launching Master Split <<<")
            print(f"############## Running: Step 3a: Splitting master products ##############")
            MasterSplitter(self.project_name).process()
            print("\n")
            time.sleep(2)
        if control["slave_split_run"]:
            print("\n>>> Launching Slave Split <<<")
            print(f"############## Running: Step 3b: Splitting slave products ##############")
            SlavesSplitter(self.project_name).process()
            print("\n")
            time.sleep(2)
        
        # Select master (after splitting, so .dim files are available for baseline computation)
        if control["master_select_run"]:
            print("\n>>> Launching Master Select <<<")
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
                _coreg = self.config['project_definition'].get('coreg_folder', '')
                _process = os.path.dirname(_coreg.rstrip('/\\'))
                if _process and os.path.exists(_process):
                    shutil.rmtree(_process)
                    print(f"-> reestimate+renew=1: Cleaned process folder '{_process}'.")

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
            # Check if we're in dual direction mode
            data_folder = self.config["project_definition"]["data_folder"]
            coreg_desc = os.path.join(self.config["project_definition"]["coreg_folder"], "DESCENDING")
            coreg_asc = os.path.join(self.config["project_definition"]["coreg_folder"], "ASCENDING")
            has_desc = os.path.exists(coreg_desc) and any(os.listdir(coreg_desc))
            has_asc = os.path.exists(coreg_asc) and any(os.listdir(coreg_asc))
            
            if has_desc and has_asc and not self.direction:
                # Dual direction mode: process both directions separately
                print("-> Dual direction mode detected. Exporting DESCENDING first, then ASCENDING...")
                
                # Export DESCENDING (will create _v1)
                print("\n-> Exporting DESCENDING direction...")
                desc_project_name = f"{self.project_name}_DESC" if not self.project_name.endswith("_DESC") else self.project_name
                # Reload config first to get latest values
                self.config_parser.reload_config()
                desc_config = self.config_parser.get_project_config(desc_project_name)
                # Preserve existing important values
                preserved_desc_max_topo_err = desc_config.get('processing_parameters', {}).get('max_topo_err')
                preserved_desc_current_result = desc_config.get('processing_parameters', {}).get('current_result')
                # Update direction
                desc_config['search_parameters']['direction'] = 'DESCENDING'
                # Restore preserved values
                if preserved_desc_max_topo_err is not None:
                    desc_config.setdefault('processing_parameters', {})['max_topo_err'] = preserved_desc_max_topo_err
                if preserved_desc_current_result is not None:
                    desc_config.setdefault('processing_parameters', {})['current_result'] = preserved_desc_current_result
                self.config_parser.update_project_config(desc_project_name, desc_config)
                StaMPSExporter(self.stamps_flag, self.result_folder, self.renew_flag, None, desc_project_name).process()
                print('\n')
                time.sleep(2)
                
                # Export ASCENDING (will create _v2)
                print("\n-> Exporting ASCENDING direction...")
                asc_project_name = f"{self.project_name}_ASC" if not self.project_name.endswith("_ASC") else self.project_name
                # Reload config first to get latest values
                self.config_parser.reload_config()
                asc_config = self.config_parser.get_project_config(asc_project_name)
                # Preserve existing important values
                preserved_asc_max_topo_err = asc_config.get('processing_parameters', {}).get('max_topo_err')
                preserved_asc_current_result = asc_config.get('processing_parameters', {}).get('current_result')
                # Update direction
                asc_config['search_parameters']['direction'] = 'ASCENDING'
                # Restore preserved values
                if preserved_asc_max_topo_err is not None:
                    asc_config.setdefault('processing_parameters', {})['max_topo_err'] = preserved_asc_max_topo_err
                if preserved_asc_current_result is not None:
                    asc_config.setdefault('processing_parameters', {})['current_result'] = preserved_asc_current_result
                self.config_parser.update_project_config(asc_project_name, asc_config)
                StaMPSExporter(self.stamps_flag, self.result_folder, self.renew_flag, None, asc_project_name).process()
                print('\n')
                time.sleep(2)
            else:
                # Single direction mode: process normally
                StaMPSExporter(self.stamps_flag, self.result_folder, self.renew_flag, None, self.project_name).process()
                print('\n')
                time.sleep(2)
        
        # StaMPS preparation
        if control["stamps_prep_run"]:
            print(f"############## Running: Step 6: StaMPS Preparation ##############")
            # Check if we're in dual direction mode
            data_folder = self.config["project_definition"]["data_folder"]
            coreg_desc = os.path.join(self.config["project_definition"]["coreg_folder"], "DESCENDING")
            coreg_asc = os.path.join(self.config["project_definition"]["coreg_folder"], "ASCENDING")
            has_desc = os.path.exists(coreg_desc) and any(os.listdir(coreg_desc))
            has_asc = os.path.exists(coreg_asc) and any(os.listdir(coreg_asc))
            
            if has_desc and has_asc and not self.direction:
                # Dual direction mode: process both directions separately
                print("-> Dual direction mode detected. Preparing DESCENDING first, then ASCENDING...")
                
                # Prep DESCENDING (_v1)
                print("\n-> Preparing DESCENDING direction...")
                desc_project_name = f"{self.project_name}_DESC" if not self.project_name.endswith("_DESC") else self.project_name
                StaMPSPrep(self.stamps_flag, self.da_threshold, None, desc_project_name).process()
                print('\n')
                time.sleep(2)
                
                # Prep ASCENDING (_v2)
                print("\n-> Preparing ASCENDING direction...")
                asc_project_name = f"{self.project_name}_ASC" if not self.project_name.endswith("_ASC") else self.project_name
                StaMPSPrep(self.stamps_flag, self.da_threshold, None, asc_project_name).process()
                print('\n')
                time.sleep(2)
            else:
                # Single direction mode: process normally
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