# type: ignore
import os
import json
import sys
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_path not in sys.path:
    sys.path.append(project_path)

from modules.snap2stamps.s1 import S1Manager
from modules.snap2stamps.tsx import TSXManager
from modules.snap2stamps.capella import CapellaManager


class SNAP2STAMPSManager:
    def __init__(self, bbox, direction, frame, sub_swath=None, download_range=[None, None],
                 max_date=None, reest_flag=1, identity_master=None, max_perp=150.0,
                 da_threshold=0.4, result_folder="", renew_flag=1, process_range=[None, None],
                 stamps_flag='NORMAL', ptype=None, stack_size=5, uni=0,
                 project_name="default", itype=1):

        self.bbox = bbox
        self.direction = direction
        self.frame = frame
        self.sub_swath = sub_swath
        self.download_range = download_range
        self.max_date = max_date
        self.reest_flag = reest_flag
        self.identity_master = identity_master
        self.max_perp = max_perp
        self.da_threshold = da_threshold
        self.result_folder = result_folder
        self.renew_flag = renew_flag
        self.process_range = process_range
        self.stamps_flag = stamps_flag
        self.ptype = ptype
        self.stack_size = stack_size
        self.uni = uni
        self.project_name = project_name
        self.itype = itype

        in_json_path = os.path.join(project_path, "in.json")
        if os.path.exists(in_json_path):
            with open(in_json_path, "r") as f:
                self.in_config = json.load(f)
        else:
            self.in_config = {}

        self.engine = self.in_config.get("ENGINE", "PYTHON")

    def get_manager(self):
        itype = self.itype
        if itype == 1 or str(itype).upper() == "S1":
            return S1Manager(
                self.bbox, self.direction, self.frame, self.download_range, self.max_date,
                self.reest_flag, self.identity_master, self.max_perp, self.da_threshold,
                self.result_folder, self.renew_flag, self.process_range,
                self.stamps_flag, self.ptype, self.stack_size, self.uni, self.project_name
            )
        elif itype == 2 or str(itype).upper() == "TSX":
            return TSXManager(
                self.bbox, self.direction, self.frame, self.sub_swath, self.download_range,
                self.max_date, self.reest_flag, self.identity_master, self.max_perp,
                self.da_threshold, self.result_folder, self.renew_flag, self.process_range,
                self.stamps_flag, self.ptype, self.stack_size, self.uni, self.project_name,
                self.engine
            )
        elif itype == 3 or str(itype).upper() == "CAPELLA":
            return CapellaManager(
                self.bbox, self.direction, self.frame, self.sub_swath, self.download_range,
                self.max_date, self.reest_flag, self.identity_master, self.max_perp,
                self.da_threshold, self.result_folder, self.renew_flag, self.process_range,
                self.stamps_flag, self.ptype, self.stack_size, self.uni, self.project_name
            )
        else:
            print(f"-> Warning: Unknown ITYPE {itype}, defaulting to S1")
            return S1Manager(
                self.bbox, self.direction, self.frame, self.download_range, self.max_date,
                self.reest_flag, self.identity_master, self.max_perp, self.da_threshold,
                self.result_folder, self.renew_flag, self.process_range,
                self.stamps_flag, self.ptype, self.stack_size, self.uni, self.project_name
            )

    def run(self):
        manager = self.get_manager()
        return manager.run_stages()


def run():
    """Main entry point called from vinsar.py — reads all params from in.json."""
    in_json_path = os.path.join(project_path, "in.json")
    if not os.path.exists(in_json_path):
        print(f"Error: {in_json_path} not found.")
        return False

    with open(in_json_path, "r") as f:
        in_config = json.load(f)

    search = in_config.get("search", {})
    snap = in_config.get("snap", {})
    stamps = in_config.get("stamps", {})
    tomo = in_config.get("tomo", {})
    project = in_config.get("project", {})

    bbox = search.get("bbox") or in_config.get("BBOX")
    direction = search.get("direction") or in_config.get("DIRECTION") or None
    frame = search.get("frame") or in_config.get("FRAME")
    sub_swath = snap.get("subswath") or in_config.get("IW1")
    max_date = search.get("max_date") or in_config.get("MAX_DATE")
    download_range = search.get("download_range") or in_config.get("DOWNLOAD_RANGE") or [None, None]
    reest_flag = snap.get("reestimate") if snap.get("reestimate") is not None else in_config.get("REEST", 1)
    identity_master = snap.get("master") or in_config.get("MASTER")
    if isinstance(identity_master, str) and not identity_master:
        identity_master = None
    max_perp = snap.get("max_perp") or in_config.get("MAX_PERP") or 150.0
    da_threshold = stamps.get("da_threshold") or in_config.get("DA") or 0.4
    result_folder = stamps.get("result_folder") or in_config.get("RESULT_FOLDER") or ""
    renew_flag = snap.get("renew") if snap.get("renew") is not None else in_config.get("RENEW", 1)
    process_range = snap.get("process_range") or in_config.get("PROCESS_RANGE") or [None, None]
    stamps_flag = stamps.get("mode") or in_config.get("STAMPS") or "NORMAL"
    ptype = tomo.get("type") if tomo.get("type") is not None else in_config.get("TOMO_TYPE")
    stack_size = snap.get("ministack_size") or in_config.get("MSIZE") or 5
    uni = tomo.get("unified") if tomo.get("unified") is not None else in_config.get("UNIFIED", 0)
    project_name = project.get("name") or in_config.get("PROJECT_NAME") or "default"
    itype = project.get("itype") if project.get("itype") is not None else in_config.get("ITYPE", 1)

    manager = SNAP2STAMPSManager(
        bbox, direction, frame, sub_swath, download_range, max_date,
        reest_flag, identity_master, max_perp, da_threshold,
        result_folder, renew_flag, process_range,
        stamps_flag, ptype, stack_size, uni, project_name, itype
    )
    return manager.run()
