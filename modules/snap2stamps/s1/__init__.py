# type: ignore

import json
import os
import shutil
import stat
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
from modules.snap2stamps.s1.bin._5_splitting_slaves import SlavesSplitter
from modules.snap2stamps.s1.bin._6_coreg_ifg_topsar import CoregIFG
from modules.snap2stamps.s1.bin._6b_coreg_ifg_topsar import ImageTiler
from modules.snap2stamps.s1.bin._7_stamps_export import StaMPSExporter

# Lazy import for StaMPSPrep based on ENGINE
def get_stamps_prep():
    with open(os.path.join(project_path, "in.json"), "r") as definition:
        defi = json.load(definition)
        engine = defi.get("project", {}).get("engine", "PYTHON")
        if engine == "PYTHON":
            from modules.snap2stamps.s1.bin._9_0_stamps_prep_py import StaMPSPrep
        elif engine == "MATLAB":
            from modules.snap2stamps.s1.bin._9_0_stamps_prep_mat import StaMPSPrep
        else:
            from modules.snap2stamps.s1.bin._9_0_stamps_prep_py import StaMPSPrep
        return StaMPSPrep

def _force_rmtree(path):
    """Remove a directory tree, handling Windows read-only/locked files."""
    def _on_error(func, fpath, exc_info):
        try:
            os.chmod(fpath, stat.S_IWRITE)
            func(fpath)
        except Exception:
            pass
    shutil.rmtree(path, onerror=_on_error)


def _dual_coreg_has_existing_output(config):
    """True if DESC or ASC coreg folder already has at least one .dim (dual-mode additive)."""
    _coreg = config.get("project_definition", {}).get("coreg_folder", "")
    if not _coreg:
        return False
    _coreg_desc = os.path.join(_coreg, "DESCENDING")
    _coreg_asc = os.path.join(_coreg, "ASCENDING")
    _desc = bool(
        os.path.exists(_coreg_desc)
        and any(f.endswith(".dim") for f in os.listdir(_coreg_desc))
    )
    _asc = bool(
        os.path.exists(_coreg_asc)
        and any(f.endswith(".dim") for f in os.listdir(_coreg_asc))
    )
    return _desc or _asc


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
            mgr = control["manager_run"]
            if mgr.get("initialize_run", False):
                print(f"############## Running: Step 1: Gather project structure ##############")
                Initialize(self.bbox, None, self.frame, self.max_perp, self.ptype,
                        self.stack_size, self.uni, self.project_name)
                print("\n")
                time.sleep(2)

            # Download all products
            if mgr.get("download_run", False):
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

            # Split all data (no master/slave distinction until master selection)
            if mgr.get("split_run", False):
                SlavesSplitter(self.project_name).process()

            # Select master
            if mgr.get("master_select_run", False):
                MasterSelect(self.reest_flag, self.identity_master, False, self.project_name).select_master()

            # Run coreg/ifg
            if mgr.get("coreg_ifg_run", False):
                self.config_parser.reload_config()
                self.config = self.config_parser.get_project_config(self.project_name)
                _dual_partial = _dual_coreg_has_existing_output(self.config)
                if bool(self.reest_flag):
                    if bool(self.renew_flag) and not _dual_partial:
                        if os.path.exists(self.config['cache_files']['baseline_cache']):
                            with open(self.config['cache_files']['baseline_cache'], 'w') as f:
                                pass
                    broken_cache = self.config['cache_files'].get('broken_cache')
                    if broken_cache and os.path.exists(broken_cache):
                        with open(broken_cache, 'w') as f:
                            pass
                    if bool(self.renew_flag):
                        if _dual_partial:
                            print(
                                "-> Dual-mode: existing coreg data detected in process/. "
                                "Skipping reestimate+renew deletion — running additively."
                            )
                        else:
                            _coreg = self.config['project_definition'].get('coreg_folder', '')
                            _process = os.path.dirname(_coreg.rstrip('/\\'))
                            if _process and os.path.exists(_process):
                                _force_rmtree(_process)
                                print(f"-> reestimate+renew=1: Cleaned process folder '{_process}'.")
                    else:
                        if _dual_partial:
                            print(
                                "-> Dual-mode: existing coreg data detected. "
                                "Skipping reestimate .dim/.data cleanup — running additively."
                            )
                        else:
                            for folder_key in ('coreg_folder', 'ifg_folder'):
                                base = self.config['project_definition'].get(folder_key, '')
                                if not base:
                                    continue
                                for subdir in os.listdir(base) if os.path.exists(base) else []:
                                    subpath = os.path.join(base, subdir)
                                    if not os.path.isdir(subpath):
                                        continue
                                    for item in os.listdir(subpath):
                                        item_path = os.path.join(subpath, item)
                                        if item.endswith('.dim'):
                                            os.remove(item_path)
                                        elif item.endswith('.data') and os.path.isdir(item_path):
                                            _force_rmtree(item_path)
                            print("-> reestimate=1: Cleaned .dim/.data from coreg/ifg folders.")
                CoregIFG(self.max_perp, self.process_range, self.project_name).process()

            # Run StaMPS export
            if mgr.get("export_data", False):
                StaMPSExporter(self.stamps_flag, self.result_folder, self.renew_flag, None, self.project_name).process()

            # Run StaMPS prep
            if mgr.get("prep_run", False):
                get_stamps_prep()(self.stamps_flag, self.da_threshold, None, self.project_name).process()
            
            # Launch sub-project chains (this might be recursive, careful)
            # Actually, we should avoid infinite recursion here by passing flags or checking if it's already a sub-project
            return True

        # Single direction mode
        with open("control.json", "r") as control_file:
            control = json.load(control_file)
        mgr = control["manager_run"]
        if mgr.get("initialize_run", False):
            Initialize(self.bbox, self.direction, self.frame, self.max_perp, self.ptype,
                    self.stack_size, self.uni, self.project_name)

        if mgr.get("download_run", False):
            results = SLC_Search(self.max_date, self.download_on, self.project_name).search()
            downloader = Download(results, self.download_on, self.project_name)
            if results:
                downloader.download()

            frame_desc = self.frame[0] if isinstance(self.frame, list) else self.frame
            frame_asc = self.frame[1] if isinstance(self.frame, list) else self.frame
            downloader.verify_and_redownload_missing_products(frame_desc, frame_asc)

        if mgr.get("split_run", False):
            SlavesSplitter(self.project_name).process()
        if mgr.get("master_select_run", False):
            MasterSelect(self.reest_flag, self.identity_master, False, self.project_name).select_master()
        if mgr.get("coreg_ifg_run", False):
            self.config_parser.reload_config()
            self.config = self.config_parser.get_project_config(self.project_name)
            _dual_partial = _dual_coreg_has_existing_output(self.config)
            if bool(self.reest_flag):
                if bool(self.renew_flag) and not _dual_partial:
                    if os.path.exists(self.config['cache_files']['baseline_cache']):
                        with open(self.config['cache_files']['baseline_cache'], 'w') as f:
                            pass
                broken_cache = self.config['cache_files'].get('broken_cache')
                if broken_cache and os.path.exists(broken_cache):
                    with open(broken_cache, 'w') as f:
                        pass
                if bool(self.renew_flag):
                    if _dual_partial:
                        print(
                            "-> Dual-mode: existing coreg data detected in process/. "
                            "Skipping reestimate+renew deletion — running additively."
                        )
                    else:
                        _coreg = self.config['project_definition'].get('coreg_folder', '')
                        _process = os.path.dirname(_coreg.rstrip('/\\'))
                        if _process and os.path.exists(_process):
                            _force_rmtree(_process)
                            print(f"-> reestimate+renew=1: Cleaned process folder '{_process}'.")
                else:
                    if _dual_partial:
                        print(
                            "-> Dual-mode: existing coreg data detected. "
                            "Skipping reestimate .dim/.data cleanup — running additively."
                        )
                    else:
                        for folder_key in ('coreg_folder', 'ifg_folder'):
                            base = self.config['project_definition'].get(folder_key, '')
                            if not base:
                                continue
                            for subdir in os.listdir(base) if os.path.exists(base) else []:
                                subpath = os.path.join(base, subdir)
                                if not os.path.isdir(subpath):
                                    continue
                                for item in os.listdir(subpath):
                                    item_path = os.path.join(subpath, item)
                                    if item.endswith('.dim'):
                                        os.remove(item_path)
                                    elif item.endswith('.data') and os.path.isdir(item_path):
                                        _force_rmtree(item_path)
                        print("-> reestimate=1: Cleaned .dim/.data from coreg/ifg folders.")
            CoregIFG(self.max_perp, self.process_range, self.project_name).process()
        if mgr.get("tiling_run", False):
            ImageTiler(self.project_name).process()
        if mgr.get("export_data", False):
            StaMPSExporter(self.stamps_flag, self.result_folder, self.renew_flag, None, self.project_name).process()
        if mgr.get("prep_run", False):
            get_stamps_prep()(self.stamps_flag, self.da_threshold, None, self.project_name).process()
            
        return True
