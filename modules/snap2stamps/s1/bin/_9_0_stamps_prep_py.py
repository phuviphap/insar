# type: ignore
import json
import os
import platform
import sys
import time

from modules.python.prestamps.comsar_prep import ComSAR_Prep
from modules.python.prestamps.psds_prep import PSDS_Prep
from modules.python.prestamps.stamps_prep import StampsPrep
from modules.python.s1.tomo.tomo import TomoSARControl

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)
from config.parser import ConfigParser


class StaMPSPrep:
    def __init__(self, stamps_flag, threshold, patch_info=None, project_name="default"):
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)

        self.plf = platform.system()

        self.threshold = threshold
        self.patch_info = patch_info
        if self.patch_info is None:
            self.patch_info = ["1", "1", "50", "50"]
        self.stamps_flag = stamps_flag

        # Detect if we have tiled PART folders or single folder
        self.result_folders = self._detect_result_folders()
        self.master_date = self._extract_master_date()

    def _detect_result_folders(self):
        """Detect PART folders from new tiled export structure, legacy structure, or single folder.
        In dual direction mode, uses direction-specific result folders (_v1 for DESCENDING, _v2 for ASCENDING)."""
        current_result = self.config["processing_parameters"].get("current_result")
        stamp_folder = self.config["project_definition"]["stamp_folder"]
        
        # Determine direction from project_name (for filtering if needed)
        direction = None
        if self.project_name.endswith("_DESC"):
            direction = "DESCENDING"
        elif self.project_name.endswith("_ASC"):
            direction = "ASCENDING"
        
        # PRIORITY 1: Check contents of the specifically configured current_result
        if current_result and os.path.exists(current_result):
            # Check for PART subfolders inside current_result
            try:
                subfolders = [f for f in os.listdir(current_result) if os.path.isdir(os.path.join(current_result, f)) and f.startswith('PART')]
                if subfolders:
                    subfolders.sort(key=lambda x: int(x.replace('PART', '')))
                    result_paths = [os.path.join(current_result, f, 'raw') for f in subfolders]
                    print(f"-> Found {len(subfolders)} PART folders inside current result {os.path.basename(current_result)}")
                    return result_paths
            except (OSError, PermissionError):
                pass

            # Check for 'raw' folder inside current_result
            raw_path = os.path.join(current_result, 'raw')
            if os.path.exists(raw_path) and os.path.isdir(raw_path):
                print(f"-> Found 'raw' folder in current result: {os.path.basename(current_result)}")
                return [raw_path]
            
            # Check if current_result IS the raw folder (or just a direct folder to use)
            if current_result.endswith('raw') or not os.path.isdir(os.path.join(current_result, 'raw')):
                # Only use if not finding PARTs or raw subdir
                print(f"-> Using current result folder directly: {os.path.basename(current_result)}")
                return [current_result]

        # PRIORITY 2: Scanning (Fallback - only if current_result specific checks failed or no current_result)
        print("-> Scanning for result folders (Fallback)...")
        
        # Look for main result folders with PART subfolders
        if os.path.exists(stamp_folder):
            all_folders = [f for f in os.listdir(stamp_folder) if os.path.isdir(os.path.join(stamp_folder, f))]

            # Use all folders matching the pattern (free version incrementing)
            main_result_folders = [f for f in all_folders if f.startswith('INSAR_') and not 'PART' in f]

            for main_folder in main_result_folders:
                main_path = os.path.join(stamp_folder, main_folder)
                try:
                    subfolders = [f for f in os.listdir(main_path) if os.path.isdir(os.path.join(main_path, f)) and f.startswith('PART')]
                    if subfolders:
                        # Sort by part number
                        subfolders.sort(key=lambda x: int(x.replace('PART', '')))
                        result_paths = [os.path.join(main_path, f, 'raw') for f in subfolders]
                        print(f"-> Found {len(subfolders)} PART folders inside {main_folder} for processing")
                        return result_paths
                except (OSError, PermissionError):
                    continue

            # Second, check for single non-tiled folders: INSAR_YYYYMMDD_CORE_vX/raw
            for main_folder in main_result_folders:
                main_path = os.path.join(stamp_folder, main_folder)
                try:
                    raw_path = os.path.join(main_path, 'raw')
                    if os.path.exists(raw_path) and os.path.isdir(raw_path):
                        print(f"-> Found single non-tiled result folder: {main_folder}")
                        return [raw_path]
                except (OSError, PermissionError):
                    continue

            # Third, fallback: check for old structure PART folders at top level
            part_folders = [f for f in all_folders if 'PART' in f and f.startswith('INSAR_')]
            if part_folders:
                # Sort by part number - handle both old and new formats
                try:
                    part_folders.sort(key=lambda x: int(x.split('_PART')[-1].split('_')[0]))
                except (ValueError, IndexError):
                    part_folders.sort()  # Fallback to alphabetical sort
                result_paths = [os.path.join(stamp_folder, f, 'raw') for f in part_folders]
                print(f"-> Found {len(part_folders)} PART folders (legacy structure) for processing")
                return result_paths

        # No PART folders found, use the current_result fallback
        print("-> No tiled PART folders found, using current result folder default")
        if current_result:
            return [current_result]
        return []

    def _extract_master_date(self):
        """Extract master date from the first result folder."""
        if self.result_folders:
            return self._extract_master_date_from_folder(self.result_folders[0])

        # Fallback to original method
        return os.path.split(self.config["processing_parameters"]["current_result"])[1].split("_")[1]
    
    def _extract_master_date_from_folder(self, result_path):
        """Extract master date from a specific result folder path."""
        # Check if this is a tiled structure (has PART in path) or single structure
        if 'PART' in result_path:
            # Tiled: .../INSAR_20250510_PSDS_v1/PART1/raw -> go up two levels
            folder_name = os.path.basename(os.path.dirname(os.path.dirname(result_path)))
        else:
            # Single: .../INSAR_20250510_PSDS_v1/raw -> go up one level
            folder_name = os.path.basename(os.path.dirname(result_path))

        return folder_name.split("_")[1]

    def process(self):
        timeStarted = time.time()
        
        # Reload config to ensure we have the latest values (especially current_result)
        self.config_parser.reload_config()
        self.config = self.config_parser.get_project_config(self.project_name)
        
        # Check if we're in dual direction mode (base project name without _DESC/_ASC suffix)
        _in_json = os.path.join(project_path, "in.json")
        _in_cfg = json.load(open(_in_json)) if os.path.exists(_in_json) else {}
        _in_direction = _in_cfg.get("search", {}).get("direction") or _in_cfg.get("DIRECTION") or None
        self.is_dual_mode = (
            not self.project_name.endswith("_DESC") and
            not self.project_name.endswith("_ASC") and
            not _in_direction
        )
        
        if self.is_dual_mode:
            # Dual direction mode: collect folders from both DESCENDING and ASCENDING configs
            print("-> Dual direction mode detected. Processing all result folders...")
            all_result_folders = []
            desc_config = None
            asc_config = None
            
            # Helper function to normalize current_result path (same as StaMPS export)
            def _normalize_current_result(current_result):
                """Normalize current_result to get the main folder path"""
                if not current_result:
                    return None
                # Remove /raw suffix if present
                if current_result.endswith("/raw") or current_result.endswith("\\raw"):
                    main_folder = current_result[:-4] if current_result.endswith("/raw") else current_result[:-4]
                elif os.path.basename(current_result) == "raw":
                    main_folder = os.path.dirname(current_result)
                else:
                    main_folder = current_result
                return os.path.abspath(main_folder)
            
            # Get DESCENDING config and folders
            try:
                desc_config = self.config_parser.get_project_config(f"{self.project_name}_DESC")
                desc_current_result = desc_config.get("processing_parameters", {}).get("current_result")
                print(desc_current_result)
                if desc_current_result:
                    # Normalize main folder path
                    desc_main_folder = _normalize_current_result(desc_current_result)
                    # Get raw folder path
                    raw_path = os.path.join(desc_main_folder, "raw") if desc_main_folder else None
                    if not raw_path or not os.path.exists(raw_path):
                        # Try alternative: current_result might already be raw path
                        if desc_current_result.endswith("/raw") or desc_current_result.endswith("\\raw"):
                            raw_path = os.path.abspath(desc_current_result)
                        elif os.path.exists(os.path.join(desc_current_result, "raw")):
                            raw_path = os.path.abspath(os.path.join(desc_current_result, "raw"))
                        else:
                            raw_path = os.path.abspath(desc_current_result)
                    
                    # Only add if folder exists
                    if raw_path and os.path.exists(raw_path):
                        all_result_folders.append(("DESCENDING", raw_path, desc_config, desc_main_folder))
                        print(f"-> Found DESCENDING result folder: {os.path.basename(desc_main_folder) if desc_main_folder else os.path.basename(os.path.dirname(raw_path))}")
                    else:
                        print(f"-> DESCENDING result folder does not exist: {raw_path}")
            except Exception as e:
                print(f"-> Warning: Could not get DESCENDING config: {e}")
            
            # Get ASCENDING config and folders
            try:
                asc_config = self.config_parser.get_project_config(f"{self.project_name}_ASC")
                asc_current_result = asc_config.get("processing_parameters", {}).get("current_result")
                if asc_current_result:
                    # Normalize main folder path
                    asc_main_folder = _normalize_current_result(asc_current_result)
                    # Get raw folder path
                    raw_path = os.path.join(asc_main_folder, "raw") if asc_main_folder else None
                    if not raw_path or not os.path.exists(raw_path):
                        # Try alternative: current_result might already be raw path
                        if asc_current_result.endswith("/raw") or asc_current_result.endswith("\\raw"):
                            raw_path = os.path.abspath(asc_current_result)
                        elif os.path.exists(os.path.join(asc_current_result, "raw")):
                            raw_path = os.path.abspath(os.path.join(asc_current_result, "raw"))
                        else:
                            raw_path = os.path.abspath(asc_current_result)
                    
                    # Only add if folder exists
                    if raw_path and os.path.exists(raw_path):
                        all_result_folders.append(("ASCENDING", raw_path, asc_config, asc_main_folder))
                        print(f"-> Found ASCENDING result folder: {os.path.basename(asc_main_folder) if asc_main_folder else os.path.basename(os.path.dirname(raw_path))}")
                    else:
                        print(f"-> ASCENDING result folder does not exist: {raw_path}")
            except Exception as e:
                print(f"-> Warning: Could not get ASCENDING config: {e}")
            
            # Process folders: only use folders from configs, no scanning
            self.result_folders = []
            self.result_folders_info = []  # Store (direction, folder, config, main_folder) tuples
            seen_normalized = set()
            
            for folder_info in all_result_folders:
                direction, raw_path, config, main_folder = folder_info
                normalized_raw = os.path.abspath(raw_path)
                # Only add each unique folder once (even if both directions point to same folder)
                if normalized_raw not in seen_normalized and os.path.exists(raw_path):
                    seen_normalized.add(normalized_raw)
                    self.result_folders.append(raw_path)
                    self.result_folders_info.append((direction, raw_path, config, main_folder))
                    print(f"-> Added {direction} folder: {os.path.basename(main_folder) if main_folder else os.path.basename(os.path.dirname(raw_path))}")
            
            # If still no folders found, report error
            if len(self.result_folders) == 0:
                print("-> Warning: No result folders found in configs!")
        else:
            # Single direction mode: use normal detection
            self.result_folders = self._detect_result_folders()

        if len(self.result_folders) > 0:
            print(f"-> Detected {len(self.result_folders)} result folder(s) to process")
            for i, result_folder in enumerate(self.result_folders, 1):
                print("########################################################")
                print(f"### Processing folder {i}/{len(self.result_folders)}: {os.path.dirname(result_folder)}")

                # Extract master_date for this specific folder
                folder_master_date = self._extract_master_date_from_folder(result_folder)
                
                # Determine which config to use (DESCENDING or ASCENDING)
                # Use the direction and config info we stored earlier
                if self.is_dual_mode and hasattr(self, 'result_folders_info') and i <= len(self.result_folders_info):
                    direction, _, folder_config, main_folder = self.result_folders_info[i-1]
                    if direction == "DESCENDING":
                        folder_project_name = f"{self.project_name}_DESC"
                        print(f"-> Processing DESCENDING folder: {os.path.basename(main_folder) if main_folder else os.path.basename(os.path.dirname(result_folder))}")
                    elif direction == "ASCENDING":
                        folder_project_name = f"{self.project_name}_ASC"
                        print(f"-> Processing ASCENDING folder: {os.path.basename(main_folder) if main_folder else os.path.basename(os.path.dirname(result_folder))}")
                    else:
                        folder_config = self.config
                        folder_project_name = self.project_name
                        print(f"-> Warning: Unknown direction for folder, using base config")
                else:
                    folder_config = self.config
                    folder_project_name = self.project_name

                # Update project.conf for each folder
                with open(os.path.join(project_path, "config", "project.conf"), "w") as f:
                    f.write(f"COMSAR={folder_config['api_flags']['comsar']}" + "\n")
                    f.write(f"UNIFIED={folder_config['processing_parameters']['unified']}" + "\n")
                    f.write(f"MINISTACK={folder_config['processing_parameters']['ministack']}" + "\n")
                    f.write(f"CURRENT_RESULT={result_folder}" + "\n")
                    f.write(f"MAX_PERP={folder_config['processing_parameters']['max_perp']}")
                    f.close()

                # Run PSDS prep for each PART folder before merging
                # Use direction-specific project_name so Parms reads from correct config
                mask_file = folder_config.get("MASK")
                forced_points = folder_config.get("FORCED_POINTS")
                if self.stamps_flag == 'NORMAL':
                    StampsPrep(folder_master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], mask_file, folder_project_name, forced_points).run()
                else:
                    # Run TomoSARControl for each PART folder in tiling
                    TomoSARControl(project_name=folder_project_name, result_folder=result_folder).run()
                    flag = 'comsar' if folder_config["api_flags"]["comsar"] == "1" else 'psds'
                    print(f"-> Preparing {flag} patches for PART folder...")
                    os.chdir(result_folder)
                    if flag == 'comsar':
                        ComSAR_Prep(folder_master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], mask_file, folder_project_name).run()
                    else:
                        PSDS_Prep(folder_master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], mask_file, folder_project_name).run() 
        else:
            # Update project.conf for each folder
            with open(os.path.join(project_path, "config", "project.conf"), "w") as f:
                f.write(f"COMSAR={self.config['api_flags']['comsar']}" + "\n")
                f.write(f"UNIFIED={self.config['processing_parameters']['unified']}" + "\n")
                f.write(f"MINISTACK={self.config['processing_parameters']['ministack']}" + "\n")
                f.write(f"CURRENT_RESULT={result_folder}" + "\n")
                f.write(f"MAX_PERP={self.config['processing_parameters']['max_perp']}")
                f.close()

            mask_file = self.config.get("MASK")
            forced_points = self.config.get("FORCED_POINTS")
            if self.stamps_flag == 'NORMAL':
                StampsPrep(self.master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], mask_file, self.project_name, forced_points).run()
            else:
                flag = 'comsar' if self.config["api_flags"]["comsar"] == "1" else 'psds'

                # Run TomoSARControl for each PART folder in tiling
                TomoSARControl(project_name=self.project_name).run()

                # Python-based mt_prep_snap_psds.m
                print(f"-> Preparing {flag} patches for {os.path.dirname(self.config['processing_parameters']['current_result'])}...")
                os.chdir(self.config['processing_parameters']['current_result'])
                if flag == 'comsar':
                    ComSAR_Prep(self.master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], mask_file, self.project_name).run()
                else:
                    PSDS_Prep(self.master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], mask_file, self.project_name).run()
            
        timeDelta = time.time() - timeStarted
        print(f'-> Finished processing all folders in {timeDelta} seconds.')
            
if __name__ == "__main__":
    StaMPSPrep('TOMO', 0.3, None, "maychai").process()