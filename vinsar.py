# type: ignore
__version__ = "1.0.0"

import json
import os
import time
import warnings

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "in.json"), "r") as config_file:
    config = json.load(config_file)
    ENGINE = config.get("ENGINE", "PYTHON")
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
    project_name = str(config["PROJECT_NAME"])
    bbox = list(config["BBOX"])
    # DIRECTION is optional - if not specified or empty, search both directions
    direction = str(config.get("DIRECTION", "")) if config.get("DIRECTION") else None
    # FRAME can be a single number or a list [DESCENDING_frame, ASCENDING_frame]
    frame_input = config["FRAME"]
    if isinstance(frame_input, list):
        frame_no = frame_input  # [desc_frame, asc_frame]
    else:
        frame_no = int(frame_input)  # Single frame number
    max_date = int(config["MAX_DATE"])
    download_range = list(config["DOWNLOAD_RANGE"])
    reest_flag = int(config["REEST"])
    identity_master = str(config["MASTER"]) if isinstance(config["MASTER"], str) else None
    max_perp = float(config["MAX_PERP"])
    da_threshold = float(config["DA"])
    renew_flag = int(config["RENEW"])
    process_range = list(config["PROCESS_RANGE"])
    stamps_flag = str(config["STAMPS"])
    ptype = int(config["TOMO_TYPE"])
    unified_flag = int(config["UNIFIED"])
    ministack_size = int(config["MSIZE"])
    oobj = str(config["OOBJ"])
    n_rovers = int(config["NROVERS"])
    result_folder = str(config.get("RESULT_FOLDER", ""))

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
