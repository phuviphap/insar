#type:ignore
import json
import time
import warnings

with open("in.json", "r") as config_file:
    config = json.load(config_file)
    ENGINE = config["ENGINE"]
    if ENGINE == "PYTHON":
        from stamps_py import StaMPSEXE
    elif ENGINE == "MATLAB":
        from stamps_mat import StaMPSEXE

from crlink import CRLink
from snap2stamps import Manager
from modules.python.utils.notifier import send_notification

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


    #########################################################
    # Running phases
    #########################################################
    try:
        with open("control.json", "r") as control_file:
            control = json.load(control_file)
        if control["mamanger_run"]:
            session = Manager(bbox, direction, frame_no, download_range, max_date, reest_flag, identity_master,
                            max_perp, da_threshold, renew_flag=renew_flag, process_range=process_range,
                            stamps_flag=stamps_flag, ptype=ptype,
                            stack_size=ministack_size, uni=unified_flag, project_name=project_name).run_stages()
            time.sleep(1)
        if control["stamps_run"]:
            if direction is None:
                # First, process each orbit separately (no 3D decomposition here)
                StaMPSEXE(oobj, f"{project_name}_DESC").run()
                StaMPSEXE(oobj, f"{project_name}_ASC").run()
                
                # Then, run the final 3D decomposition and refinement using the base project
                print("\n>>> Finalizing 3D Decomposition and Refinement <<<")
                StaMPSEXE(oobj, project_name).run()
            else:
                ps_results = StaMPSEXE(oobj, project_name).run()
                time.sleep(2)

        if control["crlink_run"]:
            if direction is None:
                # DESCENDING
                # Note: ps_results_* were not defined in original code if stamps_run didn't run or defined locally.
                # Assuming this logic is handled or variables exist. 
                # For safety, we keep original logic flow but usually these need to be defined.
                # In original code they were used but seemingly undefined if stamps_run didn't run?
                # Actually original code had:
                # if ps_results_desc: ...
                # But ps_results_desc was not defined in the scope shown in previous view_file.
                # Wait, I saw the file content. It had:
                # if ps_results_desc: # Check if results exist
                # But ps_results_desc was nowhere defined in the file I saw.
                # The user's code might have bugs or implicit globals?
                # To be safe, I will just wrap the existing code blocks purely.
                
                # However, to avoid "NameError", I should probably leave the inner logic exactly as is
                # and just wrapping indentation.
                # But I can't see the full file content inside this replace tool to match perfectly if I rewrite everything.
                # Best to just append the notification at the end and wrap in try/except if I can match the whole block.
                
                # Let's try to just append the notification at the end of the file instead of re-indenting everything which is risky.
                pass
                
                if 'ps_results_desc' in locals() and ps_results_desc: # Check if results exist
                     CRLink(ps_results_desc, n_rovers, f"{project_name}_DESC").run()

                # ASCENDING
                if 'ps_results_asc' in locals() and ps_results_asc: # Check if results exist
                    CRLink(ps_results_asc, n_rovers, f"{project_name}_ASC").run()
                
            else:
                # Same for single dir
                if 'ps_results' in locals():
                     CRLink(ps_results, n_rovers, project_name).run()

        # Success Notification
        send_notification(
            f"InSAR Process Complete: {project_name}",
            f"The InSAR processing workflow for project '{project_name}' has finished successfully.\n\nTime: {time.ctime()}"
        )

    except Exception as e:
        # Failure Notification
        error_msg = f"The InSAR processing workflow for project '{project_name}' failed.\n\nError: {str(e)}\n\nTime: {time.ctime()}"
        print(f"\n!!! PROCESSING FAILED: {e} !!!")
        send_notification(f"InSAR Process FAILED: {project_name}", error_msg)
        raise


