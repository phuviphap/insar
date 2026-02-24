import os
import shutil
from typing import Iterable, List, Literal, Optional

project_path = os.path.abspath(os.path.join(__file__, "../../../..")).replace("/config", "")


def _normalize_zip_list(zips: Iterable[str]) -> List[str]:
    paths: List[str] = []
    for p in zips:
        if not p:
            continue
        abs_p = os.path.abspath(p)
        if os.path.isfile(abs_p) and abs_p.lower().endswith(".zip"):
            paths.append(abs_p)
    return paths


def _extract_date_from_fileid(name: str) -> Optional[str]:
    """
    Extract YYYYMMDD from a Sentinel-1 fileID-like name:
    e.g. S1A_IW_SLC__1SDV_20200912T174931_...
    """
    base = os.path.basename(name)
    try:
        # snap2stamps logic uses [17:25] on fileID
        # keep the same convention here for robustness
        return base[17:25]
    except Exception:
        return None


def stage_zips_for_splitting(
    zip_files: Iterable[str],
    project_name: str,
    direction: Literal["ASCENDING", "DESCENDING"],
    role: Literal["master", "slaves"],
    config_path: Optional[str] = None,
) -> List[str]:
    """
    Copy manually downloaded Sentinel-1 ZIP files into the standard
    snap2stamps folder layout so that existing splitting logic can be reused.

    Resulting layout:
      <project>/data/master/<DIRECTION>/<YYYYMMDD>/<zip>
      <project>/data/slaves/<DIRECTION>/<YYYYMMDD>/<zip>

    Returns list of destination ZIP paths that were staged.
    """
    from config.parser import ConfigParser  # local import to avoid cycles

    if not config_path:
        config_path = os.path.join(project_path, "config", "config.json")

    parser = ConfigParser(config_path)
    cfg = parser.get_project_config(project_name)

    data_folder = cfg["project_definition"]["data_folder"]
    direction = (direction or "DESCENDING").upper()
    if "ASC" in direction:
        dir_name = "ASCENDING"
    else:
        dir_name = "DESCENDING"

    if role == "master":
        base_folder = os.path.join(data_folder, "master", dir_name)
    else:
        base_folder = os.path.join(data_folder, "slaves", dir_name)

    os.makedirs(base_folder, exist_ok=True)

    src_zips = _normalize_zip_list(zip_files)
    staged: List[str] = []

    for src in src_zips:
        date = _extract_date_from_fileid(src)
        if not date:
            continue
        date_folder = os.path.join(base_folder, date)
        os.makedirs(date_folder, exist_ok=True)
        dst = os.path.join(date_folder, os.path.basename(src))
        if os.path.abspath(src) != os.path.abspath(dst):
            # Copy rather than move to preserve original archive location
            shutil.copy2(src, dst)
        staged.append(os.path.abspath(dst))

    return staged


def split_manual_master(
    zip_files: Iterable[str],
    project_name: str,
    direction: Literal["ASCENDING", "DESCENDING"],
    config_path: Optional[str] = None,
) -> None:
    """
    Convenience helper:
    - Stage manual ZIPs into data/master/<DIRECTION>/<DATE>/
    - Run MasterSplitter(project_name).process() to reuse existing SNAP graphs
      and imagery DB registration.
    """
    from modules.snap2stamps.bin._4_splitting_master import MasterSplitter

    staged = stage_zips_for_splitting(zip_files, project_name, direction, role="master", config_path=config_path)
    if not staged:
        print("-> No valid ZIP files staged for master splitting.")
        return

    print(f"-> Staged {len(staged)} master ZIP file(s) for project '{project_name}' ({direction}).")
    splitter = MasterSplitter(project_name=project_name)
    splitter.process()


def split_manual_slaves(
    zip_files: Iterable[str],
    project_name: str,
    direction: Literal["ASCENDING", "DESCENDING"],
    config_path: Optional[str] = None,
) -> None:
    """
    Convenience helper:
    - Stage manual ZIPs into data/slaves/<DIRECTION>/<DATE>/
    - Run SlavesSplitter(project_name).process() to reuse existing SNAP graphs
      and imagery DB registration.
    """
    from modules.snap2stamps.bin._5_splitting_slaves import SlavesSplitter

    staged = stage_zips_for_splitting(zip_files, project_name, direction, role="slaves", config_path=config_path)
    if not staged:
        print("-> No valid ZIP files staged for slaves splitting.")
        return

    print(f"-> Staged {len(staged)} slave ZIP file(s) for project '{project_name}' ({direction}).")
    splitter = SlavesSplitter(project_name=project_name)
    splitter.process()


__all__ = [
    "stage_zips_for_splitting",
    "split_manual_master",
    "split_manual_slaves",
]

