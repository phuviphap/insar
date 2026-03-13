# type: ignore

import json
import os
import shutil
import sys
import time

# project_path points to the root directory
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if project_path not in sys.path:
    sys.path.append(project_path)

from config.parser import ConfigParser, Initialize
from modules.snap2stamps.s1.bin._1_download import Download, SLC_Search
from modules.snap2stamps.s1.bin._2_master_sel import MasterSelect
from modules.snap2stamps.s1.bin._3_find_bursts import Burst
from modules.snap2stamps.s1.bin._4_splitting_master import MasterSplitter
from modules.snap2stamps.s1.bin._5_splitting_slaves import SlavesSplitter
from modules.snap2stamps.s1.bin._6_coreg_ifg_topsar import CoregIFG
from modules.snap2stamps.s1.bin._6b_coreg_ifg_topsar import ImageTiler
from modules.snap2stamps.s1.bin._7_stamps_export import StaMPSExporter

# Lazy import for StaMPSPrep based on ENGINE
def get_stamps_prep():
    with open(os.path.join(project_path, "in.json"), "r") as definition:
        defi = json.load(definition)
        engine = defi.get("ENGINE", "PYTHON")
        if engine == "PYTHON":
            from modules.snap2stamps.s1.bin._9_0_stamps_prep_py import StaMPSPrep
        elif engine == "MATLAB":
            from modules.snap2stamps.s1.bin._9_0_stamps_prep_mat import StaMPSPrep
        else:
            from modules.snap2stamps.s1.bin._9_0_stamps_prep_py import StaMPSPrep
        return StaMPSPrep

class S1Manager:
    _headers_printed = False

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

        # Initialize config parser
        config_path = os.path.join(project_path, 'config', 'config.json')
        self.config_parser = ConfigParser(config_path)
        self.config = self.config_parser.get_project_config(self.project_name)

        # Set attributes from config
        for section, values in self.config.items():
            if isinstance(values, dict):
                for key, value in values.items():
                    setattr(self, key.upper(), value)
        
        self.failed_scripts = {}

    def run_stages(self):
        # Print headers only once for the entire workflow
        if not S1Manager._headers_printed and not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC"):
            print("Running VINSAR (Sentinel-1):\n")
            print("------ Step 1: Download SLC Images ------")
            print("------ Step 2: Select MASTER ------")
            print("------ Step 3: Coregistration and Interferogram ------")
            print("------ Step 4: StaMPS Export ------")
            print("------ Step 5: StaMPS Preparation ------\n")
            print(f"Using configuration for project: {self.project_name}")
            S1Manager._headers_printed = True
        
        # Auto-detect mix mode/split processing if direction is not specified
        if not self.direction:
            # Handle frame: can be a single number or list [desc_frame, asc_frame]
            frame_desc = None
            frame_asc = None
            if isinstance(self.frame, list):
                frame_desc = self.frame[0] if len(self.frame) > 0 else None
                frame_asc = self.frame[1] if len(self.frame) > 1 else None
            else:
                frame_desc = self.frame
                frame_asc = self.frame
            
            # Initialize base project configuration
            with open("control.json", "r") as control_file:
                control = json.load(control_file)
            if control["initialize_run"]:
                print(f"############## Running: Step 1: Gather project structure ##############")
                Initialize(self.bbox, None, self.frame, self.max_perp, self.ptype, 
                        self.stack_size, self.uni, self.project_name)
                print("\n")
                time.sleep(2)
            
            # Download all products
            if control["download_run"]:
                print("\n>>> Launching Download <<<")
                self.config_parser.reload_config()
                verify_config = self.config_parser.get_project_config(self.project_name)
                verify_config['search_parameters']['frame_desc'] = frame_desc
                verify_config['search_parameters']['frame_asc'] = frame_asc
                if 'direction' not in verify_config.get('search_parameters', {}):
                    verify_config.setdefault('search_parameters', {})['direction'] = 'DESCENDING'
                
                self.config_parser.update_project_config(self.project_name, verify_config)
                results = SLC_Search(self.max_date, self.download_on, self.project_name).search()
                downloader = Download(results, self.download_on, self.project_name)
                if results:
                    downloader.download()
                
                downloader.verify_and_redownload_missing_products(frame_desc, frame_asc)
            
            # Update sub-project configs
            self.config_parser.reload_config()
            for suffix, f in [("_DESC", frame_desc), ("_ASC", frame_asc)]:
                p_name = f"{self.project_name}{suffix}"
                p_config = self.config_parser.get_project_config(p_name)
                p_config['search_parameters']['direction'] = 'DESCENDING' if suffix == "_DESC" else 'ASCENDING'
                p_config['search_parameters']['frame'] = f
                self.config_parser.update_project_config(p_name, p_config)
            
            # Split master and slaves
            if control["master_split_run"]:
                MasterSplitter(self.project_name).process()
            if control["slave_split_run"]:
                SlavesSplitter(self.project_name).process()
            
            # Select master
            if control["master_select_run"]:
                MasterSelect(self.reest_flag, self.identity_master, False, self.project_name).select_master()
            
            # Run coreg/ifg
            if control["coreg_ifg_run"]:
                if bool(self.renew_flag):
                    if os.path.exists(self.config['cache_files']['baseline_cache']):
                        with open(self.config['cache_files']['baseline_cache'], 'w') as f: pass
                CoregIFG(self.max_perp, self.process_range, self.project_name).process()
            
            # Run StaMPS export
            if control["stamps_export_run"]:
                StaMPSExporter(self.stamps_flag, self.result_folder, self.renew_flag, None, self.project_name).process()
            
            # Run StaMPS prep
            if control["stamps_prep_run"]:
                get_stamps_prep()(self.stamps_flag, self.da_threshold, None, self.project_name).process()
            
            # Launch sub-project chains (this might be recursive, careful)
            # Actually, we should avoid infinite recursion here by passing flags or checking if it's already a sub-project
            return True

        # Single direction mode
        with open("control.json", "r") as control_file:
            control = json.load(control_file)
        if control["initialize_run"]:
            Initialize(self.bbox, self.direction, self.frame, self.max_perp, self.ptype, 
                    self.stack_size, self.uni, self.project_name)

        if control["download_run"]:
            results = SLC_Search(self.max_date, self.download_on, self.project_name).search()
            downloader = Download(results, self.download_on, self.project_name)
            if results:
                downloader.download()
            
            frame_desc = self.frame[0] if isinstance(self.frame, list) else self.frame
            frame_asc = self.frame[1] if isinstance(self.frame, list) else self.frame
            downloader.verify_and_redownload_missing_products(frame_desc, frame_asc)
            
        if control["master_split_run"]:
            MasterSplitter(self.project_name).process()
        if control["slave_split_run"]:
            SlavesSplitter(self.project_name).process()
        if control["master_select_run"]:
            MasterSelect(self.reest_flag, self.identity_master, False, self.project_name).select_master()
        if control["coreg_ifg_run"]:
            CoregIFG(self.max_perp, self.process_range, self.project_name).process()
        if control["tiling_run"]:
            ImageTiler(self.project_name).process()
        if control["stamps_export_run"]:
            StaMPSExporter(self.stamps_flag, self.result_folder, self.renew_flag, None, self.project_name).process()
        if control["stamps_prep_run"]:
            get_stamps_prep()(self.stamps_flag, self.da_threshold, None, self.project_name).process()
            
        return True
