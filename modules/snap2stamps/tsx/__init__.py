# type: ignore

import os
import time
import sys
import shutil
import json

# project_path points to the root directory
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if project_path not in sys.path:
    sys.path.append(project_path)

from config.parser import ConfigParser, Initialize
from modules.snap2stamps.tsx.bin._1_master_sel import MasterSelect
from modules.snap2stamps.tsx.bin._2_coreg_ifg import CoregIFG
from modules.snap2stamps.tsx.bin._3_stamps_export import StaMPSExporter
from modules.snap2stamps.tsx.bin._4_stamps_prep_mat import StaMPSPrep as StaMPSPrepMat
from modules.snap2stamps.tsx.bin._4_stamps_prep_py import StaMPSPrep as StaMPSPrepPy

class TSXManager:
    def __init__(self, bbox, direction, frame, sub_swath: str = None, download_on: list = [None, None], max_date: int = None, reest_flag=1, identity_master=None, max_perp=150.0, da_threshold=0.45,
                 result_folder="", renew_flag=0, process_range=None,
                 stamps_flag='NORMAL', ptype=None,
                 stack_size=5, uni=0, project_name: str = "default", engine: str = "PYTHON"):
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
        self.engine = engine
        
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

    def run_stages(self):
        # Initialize the project configuration
        with open("control.json", "r") as control_file:
            control = json.load(control_file)
        if control["initialize_run"]:
            print(f"############## Running: Step 1: Gather project structure ##############")
            Initialize(self.bbox, self.direction, self.frame, self.sub_swath, self.max_perp, self.ptype, 
                    self.stack_size, self.uni, self.project_name)
            print("\n")
            time.sleep(2)

        # Select master
        if control.get("master_select_run", True):
            print(f"############## Running: Step 1: Select MASTER and Splitting products ##############")
            MasterSelect(self.reest_flag, self.identity_master, False, self.project_name).select_master()
            print("\n")
            time.sleep(2)

        # Coreg/IFG
        if control.get("coreg_ifg_run", True):
            if bool(self.renew_flag):
                if os.path.exists(self.config['cache_files']['baseline_cache']):
                    with open(self.config['cache_files']['baseline_cache'], 'w') as f: pass
            if bool(self.reest_flag) and bool(self.renew_flag):
                try: shutil.rmtree(self.config['project_definition']['coreg_folder'])
                except FileNotFoundError: pass
                try: shutil.rmtree(self.config['project_definition']['ifg_folder'])
                except FileNotFoundError: pass
            print(f"############## Running: Step 2: Coregistration and Interferogram ##############")
            CoregIFG(self.project_name).process()
            print("\n")
            time.sleep(2)

        # StaMPS export
        if control.get("stamps_export_run", False):
            print(f"############## Running: Step 4: StaMPS Export ##############")
            StaMPSExporter(self.stamps_flag, self.result_folder, self.renew_flag, None, self.project_name).process()
            print('\n')
            time.sleep(2)
        
        # StaMPS preparation
        if control.get("stamps_prep_run", False):
            print(f"############## Running: Step 5: StaMPS Preparation ##############")
            if self.engine == "MATLAB":
                StaMPSPrepMat(self.stamps_flag, self.da_threshold, None, self.project_name).process()
            else:
                StaMPSPrepPy(self.stamps_flag, self.da_threshold, None, self.project_name).process()
            print('\n')
            time.sleep(2)
        return True
