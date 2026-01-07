# type: ignore
import os
import platform
import sys
import time

from modules.python.tomo.comsar_prep import ComSAR_Prep
from modules.python.tomo.psds_prep import PSDS_Prep
from modules.python.tomo.stamps_prep import StampsPrep
from modules.python.tomo.tomo import TomoSARControl

project_path = os.path.abspath(os.path.join(__file__, '../../../..')).replace("/config", "")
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
        
        # Check if we're in dual direction mode (base project name without _DESC/_ASC suffix)
        self.is_dual_mode = not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC")
        
        if self.is_dual_mode:
            # Dual direction mode: collect folders from both DESCENDING and ASCENDING configs
            print("-> Dual direction mode detected. Processing all result folders...")
            all_result_folders = []
            
            # Get DESCENDING config and folders
            try:
                desc_config = self.config_parser.get_project_config(f"{self.project_name}_DESC")
                desc_current_result = desc_config.get("processing_parameters", {}).get("current_result")
                if desc_current_result:
                    # Normalize to get raw folder path
                    if desc_current_result.endswith("/raw") or desc_current_result.endswith("\\raw"):
                        all_result_folders.append(desc_current_result)
                    elif os.path.exists(os.path.join(desc_current_result, "raw")):
                        all_result_folders.append(os.path.join(desc_current_result, "raw"))
                    else:
                        all_result_folders.append(desc_current_result)
            except Exception as e:
                print(f"-> Warning: Could not get DESCENDING config: {e}")
            
            # Get ASCENDING config and folders
            try:
                asc_config = self.config_parser.get_project_config(f"{self.project_name}_ASC")
                asc_current_result = asc_config.get("processing_parameters", {}).get("current_result")
                if asc_current_result:
                    # Normalize to get raw folder path
                    if asc_current_result.endswith("/raw") or asc_current_result.endswith("\\raw"):
                        all_result_folders.append(asc_current_result)
                    elif os.path.exists(os.path.join(asc_current_result, "raw")):
                        all_result_folders.append(os.path.join(asc_current_result, "raw"))
                    else:
                        all_result_folders.append(asc_current_result)
            except Exception as e:
                print(f"-> Warning: Could not get ASCENDING config: {e}")
            
            # Remove duplicates and filter to only existing folders
            self.result_folders = []
            seen = set()
            for folder in all_result_folders:
                normalized = os.path.abspath(folder)
                if normalized not in seen and os.path.exists(folder):
                    seen.add(normalized)
                    self.result_folders.append(folder)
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
                # Check if this folder belongs to DESCENDING or ASCENDING by checking configs
                folder_config = self.config
                folder_project_name = self.project_name
                if self.is_dual_mode:
                    # Try to match folder to DESCENDING or ASCENDING config
                    try:
                        desc_config = self.config_parser.get_project_config(f"{self.project_name}_DESC")
                        desc_current_result = desc_config.get("processing_parameters", {}).get("current_result", "")
                        # Normalize paths for comparison
                        desc_normalized = os.path.abspath(desc_current_result) if desc_current_result else ""
                        result_normalized = os.path.abspath(result_folder)
                        if result_normalized in desc_normalized or desc_normalized in result_normalized:
                            folder_config = desc_config
                            folder_project_name = f"{self.project_name}_DESC"
                    except:
                        pass
                    
                    if folder_config == self.config:
                        try:
                            asc_config = self.config_parser.get_project_config(f"{self.project_name}_ASC")
                            asc_current_result = asc_config.get("processing_parameters", {}).get("current_result", "")
                            # Normalize paths for comparison
                            asc_normalized = os.path.abspath(asc_current_result) if asc_current_result else ""
                            result_normalized = os.path.abspath(result_folder)
                            if result_normalized in asc_normalized or asc_normalized in result_normalized:
                                folder_config = asc_config
                                folder_project_name = f"{self.project_name}_ASC"
                        except:
                            pass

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
                if self.stamps_flag == 'NORMAL':
                    StampsPrep(folder_master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], None, folder_project_name).run()
                else:
                    # Run TomoSARControl for each PART folder in tiling
                    TomoSARControl(project_name=folder_project_name, result_folder=result_folder).run()
                    flag = 'comsar' if folder_config["api_flags"]["comsar"] == "1" else 'psds'
                    print(f"-> Preparing {flag} patches for PART folder...")
                    os.chdir(result_folder)
                    if flag == 'comsar':
                        ComSAR_Prep(folder_master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], None, folder_project_name).run()
                    else:
                        PSDS_Prep(folder_master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], None, folder_project_name).run() 
        else:
            # Update project.conf for each folder
            with open(os.path.join(project_path, "config", "project.conf"), "w") as f:
                f.write(f"COMSAR={self.config['api_flags']['comsar']}" + "\n")
                f.write(f"UNIFIED={self.config['processing_parameters']['unified']}" + "\n")
                f.write(f"MINISTACK={self.config['processing_parameters']['ministack']}" + "\n")
                f.write(f"CURRENT_RESULT={result_folder}" + "\n")
                f.write(f"MAX_PERP={self.config['processing_parameters']['max_perp']}")
                f.close()

            if self.stamps_flag == 'NORMAL':
                StampsPrep(self.master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], None, self.project_name).run()
            else:
                flag = 'comsar' if self.config["api_flags"]["comsar"] == "1" else 'psds'

                # Run TomoSARControl for each PART folder in tiling
                TomoSARControl(project_name=self.project_name).run()

                # Python-based mt_prep_snap_psds.m
                print(f"-> Preparing {flag} patches for {os.path.dirname(self.config['processing_parameters']['current_result'])}...")
                os.chdir(self.config['processing_parameters']['current_result'])
                if flag == 'comsar':
                    ComSAR_Prep(self.master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], None, self.project_name).run()
                else:
                    PSDS_Prep(self.master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], None, self.project_name).run()
            
        timeDelta = time.time() - timeStarted
        print(f'-> Finished processing all folders in {timeDelta} seconds.')
            
if __name__ == "__main__":
    StaMPSPrep('TOMO', 0.3, None, "maychai").process()