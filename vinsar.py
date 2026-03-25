# type: ignore
__version__ = "1.0.0"

import json
import os
import time
import warnings

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "in.json"), "r") as config_file:
    config = json.load(config_file)
    ENGINE = config.get("project", {}).get("engine", "PYTHON")
    if ENGINE == "PYTHON":
        from stamps_py import StaMPSEXE
    elif ENGINE == "MATLAB":
        from stamps_mat import StaMPSEXE
    else:
        raise ValueError(f"Unsupported ENGINE value in in.json: {ENGINE}")

from modules.utils.crlink import CRLink
from modules.snap2stamps import run as run_snap2stamps

# Suppress pkg_resources deprecation warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API", category=UserWarning)

if __name__ == "__main__":
    with open("in.json", "r") as config_file:
        config = json.load(config_file)

    # Now assign variables from the validated config
    project_name = str(config["project"]["name"])
    bbox = list(config["search"]["bbox"])
    # direction is optional - if not specified or empty, search both directions
    direction = str(config["search"].get("direction", "")) if config["search"].get("direction") else None
    # frame can be a single number or a list [DESCENDING_frame, ASCENDING_frame]
    frame_input = config["search"]["frame"]
    if isinstance(frame_input, list):
        frame_no = frame_input  # [desc_frame, asc_frame]
    else:
        frame_no = int(frame_input)  # Single frame number
    max_date = int(config["search"]["max_date"])
    download_range = list(config["search"]["download_range"])
    reest_flag = int(config["snap"]["reestimate"])
    identity_master = str(config["snap"]["master"]) if isinstance(config["snap"]["master"], str) else None
    max_perp = float(config["snap"]["max_perp"])
    da_threshold = float(config["stamps"]["da_threshold"])
    renew_flag = int(config["snap"]["renew"])
    process_range = list(config["snap"]["process_range"])
    stamps_flag = str(config["stamps"]["mode"])
    ptype = int(config["tomo"]["type"])
    unified_flag = int(config["tomo"]["unified"])
    ministack_size = int(config["tomo"]["ministack_size"])
    oobj = str(config["stamps"]["output_object"])
    n_rovers = int(config["crlink"]["n_rovers"])
    result_folder = str(config["stamps"].get("result_folder", ""))

    #########################################################
    # Running phases
    #########################################################
    with open("control.json", "r") as control_file:
        control = json.load(control_file)

    if any(control["manager_run"].values()):
        # Delegate SNAP2STAMPS phase to unified dispatcher (handles ITYPE from in.json)
        run_snap2stamps()
        time.sleep(1)

    ps_results = None
    if control["stamps_run"]:
        # StaMPSEXE.run() intelligently handles single orbit (if direction is set)
        # or dual orbit combined with 3D decomposition (if direction is None).
        ps_results = StaMPSEXE(oobj, project_name).run()
        time.sleep(2)

    if control.get("water_mask_run") and config.get("water_mask", {}).get("enabled", False):
        from modules.water_mask import WaterMaskProcessor
        from config.parser import ConfigParser
        _cfg_parser = ConfigParser(os.path.join(os.path.dirname(__file__), 'config', 'config.json'))
        _proj_cfg   = _cfg_parser.get_project_config(project_name)
        _result_base = _proj_cfg['processing_parameters']['current_result']
        # Normalize to main INSAR_* folder
        while _result_base and not os.path.basename(_result_base).startswith('INSAR_'):
            _parent = os.path.dirname(_result_base)
            if _parent == _result_base:
                break
            _result_base = _parent

        wm = WaterMaskProcessor(config, _result_base, project_name)
        water_mask_path = wm.run()

        if ps_results:
            csv_list = ps_results if isinstance(ps_results, list) else [ps_results]
            wm.apply_to_results(csv_list, water_mask_path)

    if control["crlink_run"]:
        if direction is None:
            # Handle list of results from dual orbit mode
            if isinstance(ps_results, list):
                for res_path in ps_results:
                    # Determine orbit tag for naming
                    if "_DESC" in res_path or "DESC" in res_path.upper():
                        CRLink(res_path, n_rovers, f"{project_name}_DESC").run()
                    elif "_ASC" in res_path or "ASC" in res_path.upper():
                        CRLink(res_path, n_rovers, f"{project_name}_ASC").run()
                    else:
                        CRLink(res_path, n_rovers, project_name).run()
        else:
            CRLink(ps_results, n_rovers, project_name).run()
