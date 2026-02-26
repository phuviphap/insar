# type: ignore
import os
from pathlib import Path
import shutil
import sys
import glob
import subprocess
import time
import json
import xml.etree.ElementTree as ET
import numpy as np

project_path = os.path.abspath(os.path.join(__file__, '../../../..')).replace("/config", "")
sys.path.append(project_path)
from config.parser import ConfigParser
from modules.utils.imagery_db import ImageryDB

class StaMPSExporter:
    def __init__(self, stamps_flag, project_result, renew_flag, to_remove=None, project_name="default"):
        super().__init__()
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        
        self.bar_message = '\n#####################################################################\n'
        self.renew_flag = bool(int(renew_flag))
        self.stamps_flag = stamps_flag
        self.project_result = project_result
        if not os.path.exists(os.path.join(self.config["project_definition"]["stamp_folder"], self.project_result)):
            os.makedirs(os.path.join(self.config["project_definition"]["stamp_folder"], self.project_result), exist_ok=True)

        # Use detected subswath from config (set by burst detection based on BBOX)
        # No longer depend on IW1 from in.json - it's auto-detected from BBOX
        self.IW = self.config["processing_parameters"].get("iw1", "IW1")  # Fallback to IW1 if not set  
            
        imagery_root = self.config.get("imagery", {}).get("root_folder")
        base_project = self.project_name
        if base_project.endswith("_DESC") or base_project.endswith("_ASC"):
            base_project = base_project.rsplit("_", 1)[0]
        self.imagery_db = ImageryDB(imagery_root, project_name=base_project) if imagery_root else None

        # Remove old runs with provided to_remove
        if to_remove:
            for idx in to_remove:
                folder_to_remove = [os.path.join(self.config["project_definition"]["stamp_folder"], self.project_result, f) for f in os.listdir(os.path.join(self.config["project_definition"]["stamp_folder"], self.project_result)) if f[-1] == str(idx)]
                if folder_to_remove:
                    if os.path.exists(folder_to_remove[0]):
                        shutil.rmtree(folder_to_remove[0])
                        print(f"OLD RUN REMOVE: Removed: {folder_to_remove[0]}")
                else:
                    print(f"OLD RUN REMOVE: Folder not found: INSAR_YYYYMMDD_v{idx}")
        
        self._setup_folders()
        self._setup_logging()
        
    def _setup_folders(self, force_recalculate=False):
        # If folder path is already determined, don't recalculate (unless forced)
        if not force_recalculate and hasattr(self, 'main_result_folder') and self.main_result_folder:
            return
        
        # If force_recalculate=True, clear existing folder paths to ensure fresh calculation
        if force_recalculate:
            if hasattr(self, 'main_result_folder'):
                delattr(self, 'main_result_folder')
            if hasattr(self, 'outputexportfolder'):
                delattr(self, 'outputexportfolder')
        
        # Determine the direction for current processing
        direction = None
        if hasattr(self, 'direction') and self.direction:
            direction = self.direction
        elif self.project_name.endswith("_DESC"):
            direction = "DESCENDING"
        elif self.project_name.endswith("_ASC"):
            direction = "ASCENDING"
        else:
            # Detect if we're in dual direction mode
            # Check if both DESCENDING and ASCENDING coreg/ifg folders exist
            coreg_desc = os.path.join(self.config["project_definition"]["coreg_folder"], "DESCENDING")
            coreg_asc = os.path.join(self.config["project_definition"]["coreg_folder"], "ASCENDING")
            has_desc = os.path.exists(coreg_desc) and any(os.listdir(coreg_desc)) if os.path.exists(coreg_desc) else False
            has_asc = os.path.exists(coreg_asc) and any(os.listdir(coreg_asc)) if os.path.exists(coreg_asc) else False
            
            if has_desc and has_asc:
                # Dual direction mode - determine from config direction setting
                config_direction = self.config.get("search_parameters", {}).get("direction")
                if config_direction and "DESCENDING" in config_direction.upper():
                    direction = "DESCENDING"
                elif config_direction and "ASCENDING" in config_direction.upper():
                    direction = "ASCENDING"
                else:
                    # Default to DESCENDING for base project when called from dual mode
                    direction = "DESCENDING"
            elif has_desc:
                direction = "DESCENDING"
            elif has_asc:
                direction = "ASCENDING"
            else:
                direction = "DESCENDING"  # Default fallback

        # If renew_flag=0, try to use current_result from config first
        if not self.renew_flag:
            # Check if direction is set (means we're in _process_direction, not __init__)
            if not hasattr(self, 'direction') or not self.direction:
                # Direction not set yet - skip folder setup, will be handled in _process_direction
                # This prevents using wrong config when called from __init__
                return
            
            # Direction is set - determine the correct project config to check (sub-project in dual-direction mode)
            config_to_check = self.config
            if not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC"):
                # Base project: use direction-specific sub-project config
                if direction == "DESCENDING":
                    sub_project_name = f"{self.project_name}_DESC"
                elif direction == "ASCENDING":
                    sub_project_name = f"{self.project_name}_ASC"
                else:
                    sub_project_name = None
                
                if sub_project_name:
                    config_to_check = self.config_parser.get_project_config(sub_project_name)
            
            current_result = config_to_check.get("processing_parameters", {}).get("current_result")
            if current_result:
                # Normalize to get the main folder
                normalized_result = self._normalize_to_main_folder(current_result)
                
                # Try different path formats if the normalized path doesn't exist
                paths_to_try = []
                if normalized_result:
                    paths_to_try.append(normalized_result)
                    # Try as absolute path
                    if not os.path.isabs(normalized_result):
                        stamp_folder = config_to_check.get("project_definition", {}).get("stamp_folder", "")
                        if stamp_folder:
                            # Try joining with stamp folder
                            paths_to_try.append(os.path.join(stamp_folder, os.path.basename(normalized_result)))
                            # Try with normalized result as relative to stamp folder
                            if os.path.basename(normalized_result) != normalized_result:
                                paths_to_try.append(os.path.join(stamp_folder, normalized_result))
                    # Try with different path separators
                    paths_to_try.append(normalized_result.replace('\\', '/'))
                    paths_to_try.append(normalized_result.replace('/', '\\'))
                    # Try with absolute path conversion
                    try:
                        paths_to_try.append(os.path.abspath(normalized_result))
                    except:
                        pass
                
                # Try each path format
                found_folder = None
                for path_to_try in paths_to_try:
                    if path_to_try and os.path.exists(path_to_try):
                        found_folder = os.path.abspath(path_to_try)
                        break
                
                if found_folder:
                    # Use existing result folder from config
                    self.main_result_folder = found_folder
                    # Set outputexportfolder
                    if not hasattr(self, 'is_tiled') or not self.is_tiled:
                        self.outputexportfolder = os.path.join(self.main_result_folder, "raw")
                    # Store direction if we can determine it
                    if hasattr(self, 'direction') and self.direction:
                        pass  # Already set
                    elif self.project_name.endswith("_DESC"):
                        self.direction = "DESCENDING"
                    elif self.project_name.endswith("_ASC"):
                        self.direction = "ASCENDING"
                    print(f"-> renew_flag=0: Using existing result folder from config: {os.path.basename(self.main_result_folder)}")
                    return
                else:
                    # Folder from config doesn't exist - try to find correct existing folder
                    print(f"-> Warning: renew_flag=0 but current_result folder not found: {current_result}")
                    print(f"->   Will try to find existing folder with correct master date and core type...")
            else:
                # No current_result in config - try to find existing folder
                print(f"-> Warning: renew_flag=0 but no current_result in config")
                print(f"->   Will try to find existing folder...")
        
        # Get master based on current direction (if set)
        master_path = self.config["project_definition"].get("master")
        
        # Ensure master_path is absolute
        if master_path and not os.path.isabs(master_path):
            master_path = os.path.abspath(os.path.join(project_path, master_path))
        
        if not master_path:
             print("-> Error: Master path not found in configuration.")
             return

        if direction:
            # Check if we can find a better master_path for this direction via ImageryDB
            if self.imagery_db:
                frame = self.config.get("search_parameters", {}).get("frame")
                # We try to find the master that matches the date in config for this direction
                current_master_date = os.path.basename(master_path)[:8] if master_path else None
                
                if current_master_date:
                    prod = self.imagery_db.find_product(
                        project_name=self.imagery_db.project_name,
                        direction=direction,
                        frame=frame,
                        orbit=None,
                        date=current_master_date
                    )
                    if prod:
                        master_path = prod["dim_path"]
            else:
                # Legacy fallback
                data_folder = self.config["project_definition"]["data_folder"]
                master_folder = os.path.join(data_folder, "master", direction)
                found_master = False
                if os.path.exists(master_folder):
                    # Find master .dim file in direction-specific folder
                    # found_master = False # This line is redundant
                    for folder in os.listdir(master_folder):
                        folder_path = os.path.join(master_folder, folder)
                        if os.path.isdir(folder_path):
                            for file in os.listdir(folder_path):
                                if file.endswith('_M.dim'):
                                    master_path = os.path.join(folder_path, file)
                                    found_master = True
                                    break
                            if found_master:
                                break
                if not found_master:
                    print(f"-> Warning: Could not find master .dim file in {master_folder}, using default master")
        
        _, tail = os.path.split(master_path)
        stamp_folder = self.config["project_definition"]["stamp_folder"]
        comsar = bool(int(self.config["api_flags"]["comsar"]))
        if self.stamps_flag == "NORMAL":
            self.core = "NORMAL"
        elif not comsar and self.stamps_flag != "NORMAL":
            self.core = "PSDS"
        elif comsar and self.stamps_flag != "NORMAL":
            self.core = "ComSAR"
        
        # Check both locations: stamp_folder directly and stamp_folder/project_result
        search_paths = [stamp_folder]
        if self.project_result:
            search_paths.append(os.path.join(stamp_folder, self.project_result))
        
        # If processing ASCENDING in dual mode, refresh folder list to see DESCENDING's folder
        if direction == "ASCENDING":
            import time
            time.sleep(0.5)  # Brief delay to ensure filesystem sees DESCENDING's folder
        
        # Get ALL folders from all search paths
        all_folders = []
        for search_path in search_paths:
            if os.path.exists(search_path):
                folders = [f for f in os.listdir(search_path) 
                          if os.path.isdir(os.path.join(search_path, f))]
                all_folders.extend(folders)
        
        # Remove duplicates
        all_folders = list(set(all_folders))
        
        # Determine base path (use stamp_folder as default)
        base_path = stamp_folder
        
        # Check if we're in dual direction mode
        coreg_desc = os.path.join(self.config["project_definition"]["coreg_folder"], "DESCENDING")
        coreg_asc = os.path.join(self.config["project_definition"]["coreg_folder"], "ASCENDING")
        has_desc = os.path.exists(coreg_desc) and any(os.listdir(coreg_desc)) if os.path.exists(coreg_desc) else False
        has_asc = os.path.exists(coreg_asc) and any(os.listdir(coreg_asc)) if os.path.exists(coreg_asc) else False
        is_dual_mode = has_desc and has_asc and direction
        
        if is_dual_mode:
            # In dual mode, check ALL folders with same core type (regardless of date) to find max version
            # This ensures DESCENDING and ASCENDING get sequential versions
            version_numbers = []
            for folder in all_folders:
                # Check if folder matches pattern: INSAR_*_CORE_v* (any date, same core type)
                if folder.startswith("INSAR_") and f"_{self.core}_v" in folder:
                    try:
                        # Extract version number (everything after "_v")
                        version_str = folder.split("_v")[-1]
                        version_num = int(version_str)
                        version_numbers.append(version_num)
                    except (ValueError, IndexError):
                        # Skip folders that don't match the pattern
                        pass
            
            largest_version = max(version_numbers) if version_numbers else 0
            
            # Check renew_flag to decide whether to create new folder or reuse existing
            # renew_flag=True: always create new folder
            # renew_flag=False: reuse existing folder from config, do NOT create new folder
            if self.renew_flag:
                # Create a new version: largest version + 1
                new_version = largest_version + 1
                
                # Enforce odd for DESCENDING, even for ASCENDING for compatibility with ConfigParser.py scan logic
                if direction == "DESCENDING" and new_version % 2 == 0:
                    new_version += 1
                elif direction == "ASCENDING" and new_version % 2 != 0:
                    new_version += 1
                    
                self.main_result_folder = os.path.join(base_path, f"INSAR_{tail[:8]}_{self.core}_v{new_version}")
            else:
                # renew_flag=False: use existing folder
                # If we reach here, config folder wasn't found, so find highest existing folder with our prefix
                if largest_version > 0:
                    # Try to find folder with our prefix (master date) and highest version
                    # Start from largest_version and go down until we find an existing folder
                    found_existing = False
                    for version in range(largest_version, 0, -1):
                        existing_folder = f"INSAR_{tail[:8]}_{self.core}_v{version}"
                        existing_path = os.path.join(base_path, existing_folder)
                        if os.path.exists(existing_path):
                            # Folder exists, use it
                            self.main_result_folder = existing_path
                            print(f"-> renew_flag=0: Using existing folder (found v{version}): {os.path.basename(self.main_result_folder)}")
                            found_existing = True
                            break
                    
                    if not found_existing:
                        # No folder found with our prefix - try to find any folder with matching core type
                        # This handles cases where master date changed but folders exist
                        for folder in sorted(all_folders, reverse=True):
                            if folder.startswith("INSAR_") and f"_{self.core}_v" in folder:
                                folder_path = os.path.join(base_path, folder)
                                if os.path.exists(folder_path):
                                    self.main_result_folder = folder_path
                                    print(f"-> renew_flag=0: Using existing folder (fallback): {os.path.basename(self.main_result_folder)}")
                                    found_existing = True
                                    break
                    
                    if not found_existing:
                        # Fallback to creating a new folder if none found correctly
                        print(f"-> Warning: renew_flag=0 but no matching folders found for {tail[:8]}. Falling back to creating a new version.")
                        self.renew_flag = True
                        force_restep = True
                else:
                    # Fallback to creating a new folder
                    print(f"-> Warning: renew_flag=0 but no result folders exist. Falling back to creating a new version.")
                    self.renew_flag = True
                    force_restep = True

            # If we switched to renew_flag=True, recalculate version
            if self.renew_flag:
                # Create a new version: largest version + 1
                new_version = largest_version + 1
                
                # Enforce odd for DESCENDING, even for ASCENDING for compatibility with ConfigParser.py scan logic
                if direction == "DESCENDING" and new_version % 2 == 0:
                    new_version += 1
                elif direction == "ASCENDING" and new_version % 2 != 0:
                    new_version += 1
                    
                self.main_result_folder = os.path.join(base_path, f"INSAR_{tail[:8]}_{self.core}_v{new_version}")
        else:
            # Single direction mode: find folders matching our specific prefix (date + core)
            version_numbers = []
            for folder in all_folders:
                # Check if folder matches pattern: INSAR_YYYYMMDD_*_v* with our specific date and core
                if folder.startswith(f"INSAR_{tail[:8]}_{self.core}_v"):
                    try:
                        # Extract version number (everything after "_v")
                        version_str = folder.split("_v")[-1]
                        version_num = int(version_str)
                        version_numbers.append(version_num)
                    except (ValueError, IndexError):
                        # Skip folders that don't match the pattern
                        pass
            
            largest_version = max(version_numbers) if version_numbers else 0
            
            # Check renew_flag to decide whether to create new folder or reuse existing
            # renew_flag=True: always create new folder
            # renew_flag=False: reuse existing folder from config, do NOT create new folder
            if self.renew_flag:
                # Create a new version: largest version + 1
                new_version = largest_version + 1
                
                # Enforce odd for DESCENDING, even for ASCENDING for compatibility with ConfigParser.py scan logic
                if direction == "DESCENDING" and new_version % 2 == 0:
                    new_version += 1
                elif direction == "ASCENDING" and new_version % 2 != 0:
                    new_version += 1
                    
                self.main_result_folder = os.path.join(base_path, f"INSAR_{tail[:8]}_{self.core}_v{new_version}")
            else:
                # renew_flag=False: use existing folder from config (already checked above)
                # If we reach here, it means config folder wasn't found, so check for existing folder with our prefix
                if largest_version > 0:
                    # Check if a folder with our prefix and largest version exists
                    existing_folder = f"INSAR_{tail[:8]}_{self.core}_v{largest_version}"
                    existing_path = os.path.join(base_path, existing_folder)
                    if os.path.exists(existing_path):
                        # Folder exists, use it
                        self.main_result_folder = existing_path
                        print(f"-> renew_flag=0: Using existing folder: {os.path.basename(self.main_result_folder)}")
                    else:
                        # Fallback
                        print(f"-> Warning: renew_flag=0 but no existing result folder found for {tail[:8]}. Falling back to creation.")
                        self.renew_flag = True
                else:
                    # Fallback
                    print(f"-> Warning: renew_flag=0 but no result folders exist. Falling back to creation.")
                    self.renew_flag = True

            # If we switched to renew_flag=True, recalculate version
            if self.renew_flag:
                # Create a new version: largest version + 1
                new_version = largest_version + 1
                
                # Enforce odd for DESCENDING, even for ASCENDING for compatibility with ConfigParser.py scan logic
                if direction == "DESCENDING" and new_version % 2 == 0:
                    new_version += 1
                elif direction == "ASCENDING" and new_version % 2 != 0:
                    new_version += 1
                    
                self.main_result_folder = os.path.join(base_path, f"INSAR_{tail[:8]}_{self.core}_v{new_version}")
        
        # Store direction for later use (for reading direction-specific coreg/ifg folders)
        self.direction = direction

        # Don't create folders here - just determine the path
        # Folders will be created when actually exporting
        # For non-tiled exports, set the output folder path
        if not hasattr(self, 'is_tiled') or not self.is_tiled:
            self.outputexportfolder = os.path.join(self.main_result_folder, "raw")
        else:
            # For tiled exports, outputexportfolder will be set in _export_single_part
            pass

    def _setup_logging(self):
        self.outlog = os.path.join(self.config['project_definition']['log_folder'], 'export_proc_stdout.log')
        self.out_file = open(self.outlog, 'a')
        self.err_file = self.out_file

    def _check_dims(self):
        print("-> Statistics for dimension differences\n")
        rslc_folder = os.path.join(self.outputexportfolder, "rslc")
        coreg_par_files = glob.glob(os.path.join(rslc_folder, "*.par"))

        if not coreg_par_files:
            print("No .par files found in:", rslc_folder)
            return
        
        nlines = []
        file_line_map = {}
        for file in coreg_par_files:
            with open(file, 'r') as flines:
                for line in flines:
                    if line.startswith("azimuth_lines"):
                        value = int(line.split(":")[-1].strip())
                        nlines.append(value)
                        file_line_map[file] = value
                        break
                    
        unique_line_num = set(nlines)
        count_dict = {uv: nlines.count(uv) for uv in unique_line_num}
        print("-> Unique azimuth_lines values and counts:", count_dict)
        target_value = max(count_dict, key=count_dict.get)
        print(f"-> Keeping files with azimuth_lines = {target_value}")
        
        current_result = self.config["processing_parameters"]["current_result"]
        # Normalize current_result to get the main folder
        normalized_result = self._normalize_to_main_folder(current_result)
        if normalized_result:
            main_folder = os.path.dirname(normalized_result)
        else:
            # Fallback to original logic if normalization fails
            if "PART" in current_result:
                main_folder = os.path.dirname(os.path.dirname(os.path.dirname(current_result)))
            else:
                if not "raw" in current_result:
                    main_folder = os.path.basename(current_result)
                else:
                    main_folder = os.path.dirname(current_result)
        
        # Extract master date from folder name (format: INSAR_YYYYMMDD_*_v*)
        try:
            parts = main_folder.split("_")
            if len(parts) >= 2:
                master = parts[1]  # YYYYMMDD
            else:
                print(f"Warning: Could not extract master date from folder: {main_folder}")
                return  # Skip dimension checking if we can't extract master date
        except (IndexError, AttributeError) as e:
            print(f"Warning: Error parsing folder name '{main_folder}': {e}")
            return  # Skip dimension checking if parsing fails
        for par_file, value in file_line_map.items():
            if value != target_value:
                # par_file: .../results/.../rslc/20220315.rslc.par
                rslc_dir = os.path.dirname(par_file)                               # .../rslc
                par_basename = os.path.splitext(os.path.basename(par_file))[0]     # 20220315.rslc
                slave = par_basename.replace(".rslc", "")                          # 20220315

                # Correct RSLC and PAR paths
                if not master in slave:
                    rslc_file = os.path.join(rslc_dir, f"{slave}.rslc")
                    if os.path.exists(par_file):
                        os.remove(par_file)
                    if os.path.exists(rslc_file):
                        os.remove(rslc_file)

                # Correct DIFF0 directory: sibling of rslc
                result_dir = os.path.dirname(rslc_dir)                             # .../INSAR_..._vX
                diff_dir = os.path.join(result_dir, "diff0")
                print(diff_dir)

                diff_file = os.path.join(diff_dir, f"{master}_{slave}.diff")
                diff_par  = diff_file + ".par"
                diff_base = os.path.join(diff_dir, f"{master}_{slave}.base")
                for fp in (diff_file, diff_par, diff_base):
                    if os.path.exists(fp):
                        os.remove(fp)
        
    def _check_diff(self):
        bases = glob.glob(self.outputexportfolder + "/diff0" + "/*.base")
        diff = glob.glob(self.outputexportfolder + "/diff0" + "/*.diff")
        par = glob.glob(self.outputexportfolder + "/diff0" + "/*.par")
        if len(bases) == len(diff) == len(par):
            print("-> Correct DIFF0 exports")
        else:
            print("-> EXPORT ERROR: Missing DIFF0 files")

            if len(bases) < len(diff) or len(bases) < len(par):
                print("-> Missing .base files\n")
            if len(diff) < len(bases) or len(diff) < len(par):
                print("-> Missing .diff files\n")
            if len(par) < len(bases) or len(par) < len(diff):
                print("-> Missing .par files\n")
                
    def _check_rslc(self):
        if int(len(glob.glob(self.outputexportfolder + "/diff0" + "/*.base"))) == int(len(glob.glob(self.outputexportfolder + "/rslc" + "/*.rslc")) - 1):
            print("-> Correct RSLC exports\n")
        else:
            print(int(len(glob.glob(self.outputexportfolder + "/rslc" + "/*.rslc")) - 1))
            print("-> EXPORT ERROR: Missing RSLC files. The data is doubted to be removed due to poor baseline\n")

    def _detect_parts(self):
        """Detect if tiled data exists by checking for part folders."""
        # Use direction-specific folders if in dual mode
        if hasattr(self, 'direction') and self.direction:
            coreg_folder = os.path.join(self.config['project_definition']['coreg_folder'], self.direction)
            ifg_folder = os.path.join(self.config['project_definition']['ifg_folder'], self.direction)
        else:
            coreg_folder = self.config['project_definition']['coreg_folder']
            ifg_folder = self.config['project_definition']['ifg_folder']

        # Check for part folders in coreg directory
        if os.path.exists(coreg_folder):
            coreg_contents = os.listdir(coreg_folder)
            part_folders = [f for f in coreg_contents if f.startswith('part') and os.path.isdir(os.path.join(coreg_folder, f))]
            if part_folders:
                return sorted(part_folders)

        # Check for part folders in ifg directory
        if os.path.exists(ifg_folder):
            ifg_contents = os.listdir(ifg_folder)
            part_folders = [f for f in ifg_contents if f.startswith('part') and os.path.isdir(os.path.join(ifg_folder, f))]
            if part_folders:
                return sorted(part_folders)

        return []
    
    def export(self):
        # Ensure burst detection has been performed (auto-detect from BBOX if not set)
        from modules.snap2stamps.s1.bin._3_find_bursts import Burst
        burst_detector = Burst(self.project_name)
        if not burst_detector.ensure_burst_detected():
            print("-> Warning: Could not auto-detect subswath. Attempting to continue with existing config...")
        # Update IW from config (may have been auto-detected)
        self.IW = self.config["processing_parameters"].get("iw1", "IW1")
        
        self.out_file.write(self.bar_message)
        message = '## StaMPS PSI export started:\n'
        print(message)
        self.out_file.write(message)
        self.out_file.write(self.bar_message)

        # Check if tiled data exists
        part_folders = self._detect_parts()

        if part_folders:
            # Handle tiled data - create main result folder first
            print(f"-> Detected {len(part_folders)} tiled parts: {part_folders}")
            self.is_tiled = True
            self._setup_folders()  # Setup main result folder path
            
            # Create the main folder when we're actually ready to export
            if not os.path.exists(self.main_result_folder):
                os.makedirs(self.main_result_folder, exist_ok=True)
                print(f"-> Created new result folder: {os.path.basename(self.main_result_folder)}")
                self._write_orbit_file()
            else:
                print(f"-> Using existing result folder: {os.path.basename(self.main_result_folder)}")
            
            for part_folder in part_folders:
                part_num = part_folder.replace('part', '')
                print(f"\n-> Processing {part_folder}...")
                self._export_single_part(part_folder, part_num)
                # Run checks for each part
                self._check_diff()
                self._check_rslc()
                self._check_dims()
        else:
            # Original logic for non-tiled data
            print("-> No tiled data detected, using original export logic")
            self.is_tiled = False
            self._export_original()
    
    def _export_single_part(self, part_folder, part_num):
        """Export data for a single part/tile."""
        # Create part-specific output folder inside main result folder
        part_output = os.path.join(self.main_result_folder, f"PART{part_num}", "raw")
        self.outputexportfolder = part_output
        os.makedirs(self.outputexportfolder, exist_ok=True)

        # Update config with part-specific output
        self.config["processing_parameters"]["current_result"] = self.outputexportfolder

        # Find .dim files in this part folder
        # Use direction-specific folders if in dual mode
        if hasattr(self, 'direction') and self.direction:
            base_coreg_folder = os.path.join(self.config['project_definition']['coreg_folder'], self.direction)
            base_ifg_folder = os.path.join(self.config['project_definition']['ifg_folder'], self.direction)
        else:
            base_coreg_folder = self.config['project_definition']['coreg_folder']
            base_ifg_folder = self.config['project_definition']['ifg_folder']
        
        coreg_part_path = os.path.join(base_coreg_folder, part_folder)
        ifg_part_path = os.path.join(base_ifg_folder, part_folder)

        sorted_dimfiles = sorted(glob.glob(os.path.join(coreg_part_path, f'*{self.config["processing_parameters"]["iw1"]}.dim')))

        print(f"-> Found {len(sorted_dimfiles)} files in {part_folder}")
        
        # Initialize progress tracking for this part
        total_files = len(sorted_dimfiles)
        if total_files > 0:
            print(f"PROGRESS:stamps_export:0/{total_files}:0")
        
        successful_exports = 0

        # Process baseline cache cleanup for this part
        if os.path.exists(self.config['cache_files']['baseline_cache']):
            with open(self.config['cache_files']['baseline_cache'], "r") as file:
                for line in file.readlines():
                    print(f"-> {line.strip()}: Poor interferogram due to invalid baseline checking...")
                    try:
                        os.remove(os.path.join(self.outputexportfolder, "diff0", tail.replace(f"._{self.IW}.dim", ".base")))
                        os.remove(os.path.join(self.outputexportfolder, "diff0", tail.replace(f"._{self.IW}.dim", ".diff")))
                        os.remove(os.path.join(self.outputexportfolder, "diff0", tail.replace(f"._{self.IW}.dim", ".diff.par")))
                    except:
                        pass
                    try:
                        os.remove(os.path.join(self.outputexportfolder, "rslc", line.strip().split(".")[0].split("_")[1]+'.rslc'))
                        os.remove(os.path.join(self.outputexportfolder, "rslc", line.strip().split(".")[0].split("_")[1]+'.rslc.par'))
                    except:
                        pass
                    print("-> Invalid baseline data detected. Relating files deleted\n")

        # Process each file in this part
        for k, dimfile in enumerate(sorted_dimfiles, start=1):
            _, tail = os.path.split(dimfile)
            message = f'[{part_folder}:{k}] Exporting pair: master-slave pair {tail}'
            
            # Print progress at start of iteration (before processing)
            if total_files > 0:
                percent = ((k - 1) / total_files * 100) if total_files > 0 else 0
                print(f"PROGRESS:stamps_export:{k-1}/{total_files}:{percent:.1f}")
                sys.stdout.flush()  # Ensure immediate output
            
            ifgdim = Path(os.path.join(ifg_part_path, tail))

            if ifgdim.is_file():
                print(message)
                self.out_file.write(message)

                # Skip if already processed
                if os.path.exists(os.path.join(self.outputexportfolder, "diff0")) and os.path.exists(os.path.join(self.outputexportfolder, "rslc")):
                    if tail.replace(f"_{self.IW}.dim", ".base") in os.listdir(os.path.join(self.outputexportfolder, "diff0")) and \
                        tail.replace(f"_{self.IW}.dim", ".diff") in os.listdir(os.path.join(self.outputexportfolder, "diff0")) and \
                        tail.replace(f"_{self.IW}.dim", ".diff.par") in os.listdir(os.path.join(self.outputexportfolder, "diff0")):
                            print(f"-> Result of {tail} exported. Skipping...\n")
                            # Count as processed even if already exported
                            successful_exports += 1
                            percent = (successful_exports / total_files * 100) if total_files > 0 else 100
                            print(f"PROGRESS:stamps_export:{successful_exports}/{total_files}:{percent:.1f}")
                            continue

                graphxml = self.config["project_definition"]["graphs_folder"] + 'export.xml'
                graph2run = self.config["project_definition"]["graphs_folder"] + 'export2run.xml'

                with open(graphxml, 'r') as file:
                    filedata = file.read()

                filedata = filedata.replace('COREGFILE', dimfile)
                filedata = filedata.replace('IFGFILE', str(ifgdim))
                filedata = filedata.replace('OUTPUTFOLDER', self.outputexportfolder)

                with open(graph2run, 'w') as file:
                    file.write(filedata)

                args = [self.config["snap_gpt"]["gptbin_path"], graph2run, '-c', str(self.config["computing_resources"]["cache"]), '-q', str(self.config["computing_resources"]["cpu"])]

                process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                timeStarted = time.time()
                try:
                    result = process.communicate()
                except:
                    print("-> Export fails. Skipping this export...")
                    continue

                print(f'SNAP STDOUT: {result[0]}')
                timeDelta = time.time() - timeStarted
                print(f'[{part_folder}:{k}] Finished process in {timeDelta} seconds.')
                self.out_file.write(f'[{part_folder}:{k}] Finished process in {timeDelta} seconds.\n')

                if process.returncode != 0:
                    message = f'Error exporting {tail}\n'
                    self.err_file.write(message)
                else:
                    message = f'Stamps export of {tail} successfully completed.\n'
                    print(message)
                    self.out_file.write(message)
                    successful_exports += 1
                    
                    # Update progress
                    percent = (successful_exports / total_files * 100) if total_files > 0 else 100
                    print(f"PROGRESS:stamps_export:{successful_exports}/{total_files}:{percent:.1f}")
                    sys.stdout.flush()  # Ensure immediate output

                print(self.bar_message)
                self.out_file.write(self.bar_message)

    def _export_original(self):
        """Original export logic for non-tiled data."""
        # Use the standard folder setup for non-tiled data (only if not already set)
        if not hasattr(self, 'main_result_folder') or not self.main_result_folder:
            self._setup_folders()
        
        # Now create the folders when we're actually ready to export
        if not os.path.exists(self.main_result_folder):
            os.makedirs(self.main_result_folder, exist_ok=True)
            print(f"-> Created new result folder: {os.path.basename(self.main_result_folder)}")
            self._write_orbit_file()
        else:
            print(f"-> Using existing result folder: {os.path.basename(self.main_result_folder)}")
        
        # Create the raw subfolder
        os.makedirs(self.outputexportfolder, exist_ok=True)

        # Use direction-specific folders if in dual mode
        if hasattr(self, 'direction') and self.direction:
            coreg_folder = os.path.join(self.config['project_definition']['coreg_folder'], self.direction)
            ifg_folder = os.path.join(self.config['project_definition']['ifg_folder'], self.direction)
        else:
            coreg_folder = self.config['project_definition']['coreg_folder']
            ifg_folder = self.config['project_definition']['ifg_folder']
        
        sorted_dimfiles = sorted(glob.glob(os.path.join(coreg_folder, '*' + self.config['processing_parameters']['iw1'] + '.dim')))
        
        # Initialize progress tracking
        total_files = len(sorted_dimfiles)
        if total_files > 0:
            print(f"PROGRESS:stamps_export:0/{total_files}:0")
        
        successful_exports = 0
        
        with open(self.config['cache_files']['baseline_cache'], "r") as file:
            for line in file.readlines():
                print(f"-> {line.strip()}: Poor intergerogram due to invalid baseline checking...")
                try:
                    os.remove(os.path.join(self.outputexportfolder, "diff0", tail.replace(f"._{self.IW}.dim", ".base")))
                    os.remove(os.path.join(self.outputexportfolder, "diff0", tail.replace(f"._{self.IW}.dim", ".diff")))
                    os.remove(os.path.join(self.outputexportfolder, "diff0", tail.replace(f"._{self.IW}.dim", ".diff.par")))
                except:
                    pass
                try:
                    os.remove(os.path.join(self.outputexportfolder, "rslc", line.strip().split(".")[0].split("_")[1]+'.rslc'))
                    os.remove(os.path.join(self.outputexportfolder, "rslc", line.strip().split(".")[0].split("_")[1]+'.rslc.par'))
                except:
                    pass
                print("-> Invalid baseline data detected. Relating files deleted\n")

        for k, dimfile in enumerate(sorted_dimfiles, start=1):
            _, tail = os.path.split(dimfile)
            message = f'[{k}] Exporting pair: master-slave pair {tail}'
            ifgdim = Path(os.path.join(ifg_folder, tail))

            if ifgdim.is_file():
                print(message)
                self.out_file.write(message)
                
                # Skip processing file where it's already processed
                if os.path.exists(os.path.join(self.outputexportfolder, "diff0")) and os.path.exists(os.path.join(self.outputexportfolder, "rslc")):
                    if tail.replace(f"_{self.IW}.dim", ".base") in os.listdir(os.path.join(self.outputexportfolder, "diff0")) and \
                        tail.replace(f"_{self.IW}.dim", ".diff") in os.listdir(os.path.join(self.outputexportfolder, "diff0")) and \
                        tail.replace(f"_{self.IW}.dim", ".diff.par") in os.listdir(os.path.join(self.outputexportfolder, "diff0")):
                            print(f"-> Result of {tail} exported. Skipping...\n")
                            # Count as processed even if already exported
                            successful_exports += 1
                            percent = (successful_exports / total_files * 100) if total_files > 0 else 100
                            print(f"PROGRESS:stamps_export:{successful_exports}/{total_files}:{percent:.1f}")
                            continue

                graphxml = self.config["project_definition"]["graphs_folder"] + 'export.xml'
                graph2run = self.config["project_definition"]["graphs_folder"] + 'export2run.xml'

                with open(graphxml, 'r') as file:
                    filedata = file.read()

                filedata = filedata.replace('COREGFILE', dimfile)
                filedata = filedata.replace('IFGFILE', str(ifgdim))
                filedata = filedata.replace('OUTPUTFOLDER', self.outputexportfolder)

                with open(graph2run, 'w') as file:
                    file.write(filedata)

                args = [self.config["snap_gpt"]["gptbin_path"], graph2run, '-c', str(self.config["computing_resources"]["cache"]), '-q', str(self.config["computing_resources"]["cpu"])]

                process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                timeStarted = time.time()
                try:
                    result = process.communicate()
                except:
                    print("-> Export fails. Skipping this export...")
                    if tail.replace(f"_{self.IW}.dim", ".base") in os.listdir(os.path.join(self.outputexportfolder, "diff0")) and \
                        tail.replace(f"_{self.IW}.dim", ".diff") in os.listdir(os.path.join(self.outputexportfolder, "diff0")) and \
                        tail.replace(f"_{self.IW}.dim", ".diff.par") in os.listdir(os.path.join(self.outputexportfolder, "diff0")):
                        
                        try:
                            os.remove(os.path.join(self.outputexportfolder, "diff0", line.strip().replace(f"_{self.IW}.dim", ".base")))
                            os.remove(os.path.join(self.outputexportfolder, "diff0", line.strip().replace(f"_{self.IW}.dim", ".diff")))
                            os.remove(os.path.join(self.outputexportfolder, "diff0", line.strip().replace(f"_{self.IW}.dim", ".diff.par")))
                        except:
                            pass
                        try:
                            os.remove(os.path.join(self.outputexportfolder, "rslc", tail.split(".")[0].split("_")[1]+'.rslc'))
                            os.remove(os.path.join(self.outputexportfolder, "rslc", tail.split(".")[0].split("_")[1]+'.rslc.par'))
                        except:
                            pass
                        
                        continue

                print(f'SNAP STDOUT: {result[0]}')
                timeDelta = time.time() - timeStarted
                print(f'[{k}] Finished process in {timeDelta} seconds.')
                self.out_file.write(f'[{k}] Finished process in {timeDelta} seconds.\n')

                if process.returncode != 0:
                    message = f'Error exporting {tail}\n'
                    self.err_file.write(message)
                else:
                    message = f'Stamps export of {tail} successfully completed.\n'
                    print(message)
                    self.out_file.write(message)
                    successful_exports += 1
                    
                    # Update progress
                    percent = (successful_exports / total_files * 100) if total_files > 0 else 100
                    print(f"PROGRESS:stamps_export:{successful_exports}/{total_files}:{percent:.1f}")
                    sys.stdout.flush()  # Ensure immediate output

                print(self.bar_message)
                self.out_file.write(self.bar_message)

    def cleanup(self):
        time.sleep(1)
        try:
            if "target.data" in os.listdir(self.config["project_definition"]["project_folder"]):
                shutil.rmtree(os.path.join(self.config["project_definition"]["project_folder"], "target.data"))
            if "target.dim" in os.listdir(self.config["project_definition"]["project_folder"]):
                os.remove(os.path.join(self.config["project_definition"]["project_folder"], "target.dim"))
        except:
            pass
        
    def _normalize_to_main_folder(self, path):
        """Normalize a path to the main result folder (removes subdirectories like /raw, /PART1/raw, etc.)."""
        if not path:
            return path
        
        # Convert to absolute path if needed
        abs_path = os.path.abspath(path)
        
        # Check if path is already a main folder (basename starts with INSAR_)
        basename = os.path.basename(abs_path)
        if basename.startswith("INSAR_"):
            return abs_path
        
        # Check if path contains PART subdirectory (e.g., .../INSAR_XXX/PART1/raw)
        # Go up two levels to get the main folder
        if "PART" in abs_path:
            # Find the main folder by going up until we find one starting with INSAR_
            current = abs_path
            for _ in range(5):  # Limit depth to avoid infinite loops
                parent = os.path.dirname(current)
                if os.path.basename(parent).startswith("INSAR_"):
                    return parent
                if parent == current:  # Reached root
                    break
                current = parent
        
        # Check if path ends with common subdirectories (raw, process)
        # Go up one level to get the main folder
        if abs_path.endswith(("/raw", "/process")):
            parent = os.path.dirname(abs_path)
            if os.path.basename(parent).startswith("INSAR_"):
                return parent
        
        # If we can't find the main folder, return the original path
        # (fallback to avoid breaking existing functionality)
        return abs_path
    
    def _write_orbit_file(self):
        """Write orbit.txt to mark folder as DESCENDING or ASCENDING for ConfigParser scan."""
        if not self.main_result_folder or not self.direction:
            return
        input_dir = os.path.join(self.main_result_folder, "input")
        os.makedirs(input_dir, exist_ok=True)
        orbit_file = os.path.join(input_dir, "orbit.txt")
        with open(orbit_file, 'w') as f:
            f.write(self.direction.upper() + "\n")
        print(f"-> Created {self.direction} mark in {orbit_file}")
    
    def _compute_average_hoa(self):
        """
        Compute the least (minimum) average height of ambiguity (HoA) across all .dim files.
        Each .dim file typically contains multiple finite HoA values, and we compute the average
        per file, then return the minimum average.
        
        Returns:
            float: Least average HoA value across all .dim files, or None if no finite values found
        """
        base_coreg_folder = self.config["project_definition"]["coreg_folder"]
        
        # Check if we're in dual direction mode and use direction-specific folder
        if hasattr(self, 'direction') and self.direction:
            # Use direction-specific folder
            coreg_folder = os.path.join(base_coreg_folder, self.direction)
        else:
            # Check if dual direction folders exist (for backward compatibility)
            coreg_desc = os.path.join(base_coreg_folder, "DESCENDING")
            coreg_asc = os.path.join(base_coreg_folder, "ASCENDING")
            has_desc = os.path.exists(coreg_desc) and any(os.listdir(coreg_desc)) if os.path.exists(coreg_desc) else False
            has_asc = os.path.exists(coreg_asc) and any(os.listdir(coreg_asc)) if os.path.exists(coreg_asc) else False
            
            if has_desc and has_asc:
                # Dual direction mode but no direction set - this shouldn't happen in _process_direction
                # but handle it gracefully by defaulting to DESCENDING
                coreg_folder = coreg_desc
            else:
                # Single direction mode: use base folder
                coreg_folder = base_coreg_folder
        
        if not os.path.exists(coreg_folder):
            print(f"-> Warning: Coreg folder not found: {coreg_folder}")
            return None
        
        # Find all .dim files in coreg folder (including subdirectories like part folders)
        dim_files = []
        
        # Check for tiled structure (part folders)
        part_folders = self._detect_parts()
        if part_folders:
            # Search in each part folder
            for part_folder in part_folders:
                part_path = os.path.join(coreg_folder, part_folder)
                if os.path.exists(part_path):
                    dim_files.extend(glob.glob(os.path.join(part_path, "*.dim")))
        else:
            # Search directly in coreg folder
            dim_files = glob.glob(os.path.join(coreg_folder, "*.dim"))
        
        if not dim_files:
            print(f"-> Warning: No .dim files found in coreg folder: {coreg_folder}")
            return None
        
        file_averages = []
        
        for dim_file in dim_files:
            try:
                # Parse XML file
                tree = ET.parse(dim_file)
                root = tree.getroot()
                
                # Collect all finite HoA values for this file
                file_hoa_values = []
                
                # Find all "Height of Ambiguity" attributes
                # They are under: Baselines -> Master: ... -> Slave: ... -> MDATTR name="Height of Ambiguity"
                for mdattr in root.iter('MDATTR'):
                    if mdattr.get('name') == 'Height of Ambiguity':
                        hoa_text = mdattr.text.strip()
                        
                        # Skip "Infinity" and non-numeric values
                        if hoa_text.lower() == 'infinity':
                            continue
                        
                        try:
                            hoa_value = float(hoa_text)
                            # Check if finite (not NaN, not inf)
                            if np.isfinite(hoa_value):
                                # Use absolute value since sign only indicates baseline direction
                                file_hoa_values.append(abs(hoa_value))
                        except (ValueError, TypeError):
                            continue
                
                # Compute average for this file if we have finite values
                if file_hoa_values:
                    file_avg = np.mean(file_hoa_values)
                    file_averages.append(file_avg)
                    print(f"-> {os.path.basename(dim_file)}: {len(file_hoa_values)} finite HoA value(s), average = {file_avg:.2f} m")
                            
            except ET.ParseError as e:
                print(f"-> Warning: Failed to parse XML file {os.path.basename(dim_file)}: {e}")
                continue
            except Exception as e:
                print(f"-> Warning: Error reading {os.path.basename(dim_file)}: {e}")
                continue
        
        if not file_averages:
            print(f"-> Warning: No finite HoA values found in {len(dim_files)} .dim file(s)")
            return None
        
        # Find the least (minimum) average across all files
        least_avg_hoa = np.min(file_averages)
        print(f"-> Least average HoA across {len(file_averages)} .dim file(s): {least_avg_hoa:.2f} m")
        
        return least_avg_hoa
    
    def _update_config(self):
        # Only update config if renew_flag=1 (new folders created)
        # If renew_flag=0, keep current result from config (don't update)
        if not self.renew_flag:
            print(f"-> renew_flag=0: Keeping current result folder, config not updated")
            return
        
        # Normalize to main folder before saving to config
        normalized_result = self._normalize_to_main_folder(self.outputexportfolder)
        self.config["processing_parameters"]["current_result"] = normalized_result
        
        # Determine the correct project name to update
        # In dual-direction mode, update the direction-specific sub-project config
        project_name_to_update = self.project_name
        if hasattr(self, 'direction') and self.direction:
            # Check if we're in dual-direction mode (base project name without _DESC/_ASC suffix)
            if not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC"):
                # Base project name: use direction-specific sub-project name
                if self.direction == "DESCENDING":
                    project_name_to_update = f"{self.project_name}_DESC"
                elif self.direction == "ASCENDING":
                    project_name_to_update = f"{self.project_name}_ASC"
        
        # Get the correct config for the sub-project
        if project_name_to_update != self.project_name:
            # Need to update sub-project config, not base project config
            # Reload config to get the latest max_topo_err value that was just set
            self.config_parser.reload_config()
            sub_project_config = self.config_parser.get_project_config(project_name_to_update)
            # Preserve max_topo_err if it exists in the sub-project config (don't overwrite it)
            preserved_max_topo_err = sub_project_config.get("processing_parameters", {}).get("max_topo_err")
            # Update current_result in sub-project config
            sub_project_config["processing_parameters"]["current_result"] = normalized_result
            # Always restore max_topo_err if it was set (preserve non-null values)
            if preserved_max_topo_err is not None:
                sub_project_config["processing_parameters"]["max_topo_err"] = preserved_max_topo_err
            # Update the sub-project config
            self.config_parser.update_project_config(project_name_to_update, sub_project_config)
            print(f"-> Updated current_result in {project_name_to_update}: {normalized_result}")
        else:
            # Update the current project config (single direction or sub-project already)
            # Preserve max_topo_err if it exists
            preserved_max_topo_err = self.config.get("processing_parameters", {}).get("max_topo_err")
            self.config["processing_parameters"]["current_result"] = normalized_result
            # Always restore max_topo_err if it was set (preserve non-null values)
            if preserved_max_topo_err is not None:
                self.config["processing_parameters"]["max_topo_err"] = preserved_max_topo_err
            self.config_parser.update_project_config(self.project_name, self.config)
            print(f"-> Updated current_result in {self.project_name}: {normalized_result}")

    def process(self):
        # Check if we're in dual direction mode
        coreg_desc = os.path.join(self.config["project_definition"]["coreg_folder"], "DESCENDING")
        coreg_asc = os.path.join(self.config["project_definition"]["coreg_folder"], "ASCENDING")
        has_desc = os.path.exists(coreg_desc) and any(os.listdir(coreg_desc)) if os.path.exists(coreg_desc) else False
        has_asc = os.path.exists(coreg_asc) and any(os.listdir(coreg_asc)) if os.path.exists(coreg_asc) else False
        
        if has_desc and has_asc and not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC"):
            # Dual direction mode: process both directions separately
            print("-> Dual direction mode detected. Exporting DESCENDING and ASCENDING separately...")
            
            # Export DESCENDING
            print("\n-> Exporting DESCENDING direction...")
            self.direction = "DESCENDING"
            self._process_direction()
            
            # Export ASCENDING
            print("\n-> Exporting ASCENDING direction...")
            self.direction = "ASCENDING"
            self._process_direction()
        else:
            # Single direction mode: process normally
            self._process_direction()
    
    def _process_direction(self):
        """Process export for a single direction."""
        # Clear main_result_folder to force recalculation with correct direction
        if hasattr(self, 'main_result_folder'):
            delattr(self, 'main_result_folder')
        
        # Get the correct config for this direction
        # In dual-direction mode, use direction-specific sub-project config
        if hasattr(self, 'direction') and self.direction:
            if not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC"):
                # Base project: get direction-specific sub-project config
                if self.direction == "DESCENDING":
                    direction_project_name = f"{self.project_name}_DESC"
                elif self.direction == "ASCENDING":
                    direction_project_name = f"{self.project_name}_ASC"
                else:
                    direction_project_name = self.project_name
                # Reload config for this specific direction
                self.config = self.config_parser.get_project_config(direction_project_name)
            else:
                # Already a sub-project, use current config
                self.config = self.config_parser.get_project_config(self.project_name)
        else:
            # No direction set, use current config
            self.config = self.config_parser.get_project_config(self.project_name)
        
        # If processing ASCENDING in dual mode, ensure we can see DESCENDING's folder
        # by refreshing the folder list
        if hasattr(self, 'direction') and self.direction == "ASCENDING":
            import time
            time.sleep(0.5)  # Brief delay to ensure DESCENDING's folder is visible
        
        # Re-setup folders for this direction (to get correct result folder)
        # Force recalculation to get direction-specific result folder
        self._setup_folders(force_recalculate=True)
        # Re-setup logging for this direction
        self._setup_logging()
        
        self.export()
        
        # Compute HoA and update max_topo_err in project config (AFTER export folder is created)
        hoa = self._compute_average_hoa()
        max_topo_err = None
        if hoa is not None and hoa > 0:
            max_topo_err = hoa / 4.0
            
            # Update project config processing_parameters
            # Determine the correct project name to update (direction-specific in dual mode)
            project_name_to_update = self.project_name
            if hasattr(self, 'direction') and self.direction:
                if not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC"):
                    # Base project: use direction-specific sub-project name
                    if self.direction == "DESCENDING":
                        project_name_to_update = f"{self.project_name}_DESC"
                    elif self.direction == "ASCENDING":
                        project_name_to_update = f"{self.project_name}_ASC"
            
            try:
                # Get the correct config for the project to update (sub-project if needed)
                if project_name_to_update != self.project_name:
                    # Get sub-project config
                    target_config = self.config_parser.get_project_config(project_name_to_update)
                else:
                    # Use current config
                    target_config = self.config
                
                # Update max_topo_err in the target config
                if 'processing_parameters' not in target_config:
                    target_config['processing_parameters'] = {}
                target_config['processing_parameters']['max_topo_err'] = max_topo_err
                
                # Save the updated config
                self.config_parser.update_project_config(project_name_to_update, target_config)
                
                # Also update self.config if it's the same project (for consistency)
                if project_name_to_update == self.project_name:
                    self.config = target_config
                
                print(f"-> Updated max_topo_err in {project_name_to_update} config (processing_parameters): {max_topo_err:.4f} (calculated from HoA = {hoa:.2f} m)")
                self.out_file.write(f"-> Updated max_topo_err in {project_name_to_update} config (processing_parameters): {max_topo_err:.4f} (calculated from HoA = {hoa:.2f} m)\n")
            except Exception as e:
                print(f"-> Warning: Failed to update project config: {e}")
                self.out_file.write(f"-> Warning: Failed to update project config: {e}\n")
        else:
            print(f"-> Warning: Could not compute HoA, skipping max_topo_err update")
            self.out_file.write(f"-> Warning: Could not compute HoA, skipping max_topo_err update\n")
        
        self._update_config()
        # For non-tiled exports, run checks at the end
        if not hasattr(self, 'is_tiled') or not self.is_tiled:
            self._check_diff()
            self._check_rslc()
            self._check_dims()
        self.cleanup()
        self.out_file.close()
        self.err_file.close()

if __name__ == "__main__":
    try:
        start_time = time.time()
        exporter = StaMPSExporter("DEMOBaSon", 0)
        exporter.process()
        print(f"StaMPS Export executes in {(time.time() - start_time) / 60} minutes.")
    except Exception as e:
        print(f"StaMPS Export fails due to\n{e}")