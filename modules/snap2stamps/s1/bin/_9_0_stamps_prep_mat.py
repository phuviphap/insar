# type: ignore
import os
import platform
import sys
import time

sys.path.append(os.path.join(os.path.abspath(__file__), "../../../.."))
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

    def _detect_tiled_results(self):
        """Detect if tiled results exist by checking for main result folder with PART subfolders.
        In dual direction mode, uses current_result from config to find the correct folder."""
        # Use current_result from config if available (set by export step)
        current_result = self.config["processing_parameters"].get("current_result")
        if current_result:
            # Normalize to main folder
            main_folder = current_result
            if current_result.endswith("/raw") or current_result.endswith("\\raw"):
                main_folder = os.path.dirname(current_result)
            elif not os.path.basename(current_result).startswith("INSAR_"):
                # Try to find parent folder starting with INSAR_
                current = current_result
                for _ in range(3):
                    parent = os.path.dirname(current)
                    if os.path.basename(parent).startswith("INSAR_"):
                        main_folder = parent
                        break
                    if parent == current:
                        break
                    current = parent
            
            # Check if this main folder has PART subfolders
            if os.path.exists(main_folder) and os.path.basename(main_folder).startswith("INSAR_"):
                try:
                    subcontents = os.listdir(main_folder)
                    part_subfolders = [s for s in subcontents if s.startswith("PART") and os.path.isdir(os.path.join(main_folder, s))]
                    if part_subfolders:
                        return {
                            'main_folder': os.path.basename(main_folder),
                            'part_folders': sorted(part_subfolders)
                        }
                except (OSError, PermissionError):
                    pass
        
        # Fallback: scan results directory
        results_dir = self.config["project_definition"]["stamp_folder"]
        if os.path.exists(results_dir):
            contents = os.listdir(results_dir)
            # Look for main result directories (without PART in name)
            main_result_dirs = [d for d in contents if os.path.isdir(os.path.join(results_dir, d)) and "PART" not in d and d.startswith("INSAR_")]

            for main_dir in sorted(main_result_dirs, reverse=True):  # Check newest first
                main_dir_path = os.path.join(results_dir, main_dir)
                subcontents = os.listdir(main_dir_path)
                # Check if this main directory contains PART subfolders
                part_subfolders = [s for s in subcontents if s.startswith("PART") and os.path.isdir(os.path.join(main_dir_path, s))]
                if part_subfolders:
                    return {
                        'main_folder': main_dir,
                        'part_folders': sorted(part_subfolders)
                    }
        return None

    def _prep_single_part(self, part_dir):
        """Prepare StaMPS for a single PART subfolder within main result directory."""
        print(f"-> Preparing StaMPS for {os.path.basename(part_dir)}...")

        # Use part_dir locally without updating config
        # Don't modify current_result in config

        if os.path.exists(os.path.join(part_dir, "PATCH_1")) and len(os.listdir(os.path.join(part_dir, "PATCH_1"))) >= 10:
            print(f"-> {os.path.basename(part_dir)} processed, skipping...")
            return

        # Extract master date from the main result folder name (parent directory)
        # Format: INSAR_YYYYMMDD_PSDS_vX/PART1
        main_dir_path = os.path.dirname(part_dir)
        main_dir_name = os.path.basename(main_dir_path)
        master_date = main_dir_name.split("_")[1]

        self.master_date = master_date

        # Change to the PART directory
        os.chdir(part_dir)

        # Write project configuration (temporary file, not config.json)
        # NOTE: This does NOT update config.json - project.conf is only used during processing
        with open(os.path.join(project_path, "config", "project.conf"), "w") as f:
            f.write(f"COMSAR={self.config['api_flags']['comsar']}" + "\n")
            f.write(f"UNIFIED={self.config['processing_parameters']['unified']}" + "\n")
            f.write(f"MINISTACK={self.config['processing_parameters']['ministack']}" + "\n")
            f.write(f"CURRENT_RESULT={part_dir}" + "\n")
            f.write(f"MAX_PERP={self.config['processing_parameters']['max_perp']}")
            f.close()

        # Run the appropriate preparation command
        if self.stamps_flag == 'NORMAL':
            os.system(f"mt_prep_snap {self.master_date} {part_dir} {self.threshold} {self.patch_info[0]} {self.patch_info[1]} {self.patch_info[2]} {self.patch_info[-1]}")
        else:
            flag = 'comsar' if self.config["api_flags"]["comsar"] == "1" else 'psds'
            os.makedirs(os.path.join(part_dir, "tomo"), exist_ok=True)
            os.system(f"matlab -nojvm -nosplash -nodisplay -r \"parpool('local',{self.config['computing_resources']['cpu']}); run('{self.config['project_definition']['project_folder']}/modules/TomoSAR/Tomography/scripts/PSDS_main.m'); exit;\" > {part_dir}/{flag.upper()}.log")
            print(f"-> Preparing {flag} patches...")
            os.chdir(part_dir)
            if flag == 'comsar':
                os.system(f"mt_prep_snap_comsar {self.master_date} {part_dir} {self.threshold} {self.patch_info[0]} {self.patch_info[1]} {self.patch_info[2]} {self.patch_info[-1]}")
            else:
                os.system(f"mt_prep_snap_psds {self.master_date} {part_dir} {self.threshold} {self.patch_info[0]} {self.patch_info[1]} {self.patch_info[2]} {self.patch_info[-1]}")

    def _prep_original(self):
        """Original StaMPS preparation logic for non-tiled data."""
        timeStarted = time.time()
        # Change to the main result folder (not raw subdirectory)
        # current_result should already be normalized to main folder from export step
        current_result = self.config["processing_parameters"]["current_result"]
        # If it ends with /raw, go up one level to get main folder
        if current_result.endswith("/raw") or current_result.endswith("\\raw"):
            main_folder = os.path.dirname(current_result)
        else:
            main_folder = current_result
        os.chdir(main_folder)

        # Extract master date from current result directory
        # Handle case where current_result might be a subdirectory (e.g., 'raw' or 'process')
        # or the main result folder (e.g., 'INSAR_YYYYMMDD_NORMAL_vX')
        current_result_path = self.config["processing_parameters"]["current_result"]
        dir_name = os.path.basename(current_result_path)
        
        # Check if this is the main result folder (starts with INSAR_)
        if dir_name.startswith("INSAR_"):
            # This is the main result folder
            parts = dir_name.split("_")
            if len(parts) >= 2:
                self.master_date = parts[1]
            else:
                raise ValueError(f"Unexpected directory name format: {dir_name}. Expected format: INSAR_YYYYMMDD_*")
        else:
            # This is a subdirectory, get the parent directory name
            parent_dir = os.path.basename(os.path.dirname(current_result_path))
            if parent_dir.startswith("INSAR_"):
                parts = parent_dir.split("_")
                if len(parts) >= 2:
                    self.master_date = parts[1]
                else:
                    raise ValueError(f"Unexpected parent directory name format: {parent_dir}. Expected format: INSAR_YYYYMMDD_*")
            else:
                raise ValueError(f"Cannot extract master date from path: {current_result_path}. Expected parent directory format: INSAR_YYYYMMDD_*")

        # Determine the data directory for mt_prep_snap (local variable only, don't update config)
        # mt_prep_snap expects the directory containing rslc/, diff0/, etc.
        # Use current_result as-is from config, but if it's the main folder, point to raw subdirectory for the command
        # NOTE: We do NOT update current_result in config.json - only use it locally
        current_result = self.config["processing_parameters"]["current_result"]
        data_dir = current_result
        
        # Check if current_result is the main folder (starts with INSAR_)
        if os.path.basename(current_result).startswith("INSAR_"):
            # This is the main folder, check if it has a raw subdirectory
            raw_dir = os.path.join(current_result, "raw")
            if os.path.exists(raw_dir):
                # Use raw subdirectory for mt_prep_snap command
                data_dir = raw_dir
            else:
                # If raw doesn't exist, use the main folder directly
                # (mt_prep_snap might work with main folder if structure is different)
                print(f"-> Warning: raw subdirectory not found in {current_result}, using main folder for mt_prep_snap")
                data_dir = current_result
        # If current_result already points to raw or another subdirectory, use it as-is
        
        # Write project configuration (temporary file, not config.json)
        # NOTE: This does NOT update config.json - project.conf is only used during processing
        # We write the original current_result (not data_dir) to project.conf
        with open(os.path.join(project_path, "config", "project.conf"), "w") as f:
            f.write(f"COMSAR={self.config['api_flags']['comsar']}" + "\n")
            f.write(f"UNIFIED={self.config['processing_parameters']['unified']}" + "\n")
            f.write(f"MINISTACK={self.config['processing_parameters']['ministack']}" + "\n")
            f.write(f"CURRENT_RESULT={current_result}" + "\n")
            f.write(f"MAX_PERP={self.config['processing_parameters']['max_perp']}")
            f.close()
        if self.stamps_flag == 'NORMAL':
            os.system(f"mt_prep_snap {self.master_date} {data_dir} {self.threshold} {self.patch_info[0]} {self.patch_info[1]} {self.patch_info[2]} {self.patch_info[-1]}")
        else:
            flag = 'comsar' if self.config["api_flags"]["comsar"] == "1" else 'psds'
            os.makedirs(os.path.join(self.config["processing_parameters"]["current_result"], "tomo"), exist_ok=True)
            os.system(f"matlab -nojvm -nosplash -nodisplay -r \"parpool('local',{self.config['computing_resources']['cpu']}); run('{self.config['project_definition']['project_folder']}/modules/TomoSAR/Tomography/scripts/PSDS_main.m'); exit;\" > {self.config['processing_parameters']['current_result']}/{flag.upper()}.log")
            print(f"-> Preparing {flag} patches...")
            os.chdir(self.config["processing_parameters"]["current_result"])
            if flag == 'comsar':
                os.system(f"mt_prep_snap_comsar {self.master_date} {data_dir} {self.threshold} {self.patch_info[0]} {self.patch_info[1]} {self.patch_info[2]} {self.patch_info[-1]}")
            else:
                os.system(f"mt_prep_snap_psds {self.master_date} {data_dir} {self.threshold} {self.patch_info[0]} {self.patch_info[1]} {self.patch_info[2]} {self.patch_info[-1]}")
        timeDelta = time.time() - timeStarted
        print(f'-> Finished process in {timeDelta} seconds.')

    def process(self):
        """Main process method that handles both tiled and non-tiled results."""
        # Use current_result from config instead of auto-detecting
        current_result = self.config["processing_parameters"]["current_result"]
        if not current_result:
            print("-> Error: current_result not set in config")
            return
        
        # Normalize current_result to get the main folder path
        # If current_result points to raw subdirectory, get the parent
        main_result_folder = current_result
        if current_result.endswith("/raw") or current_result.endswith("\\raw"):
            main_result_folder = os.path.dirname(current_result)
        elif os.path.basename(current_result).startswith("INSAR_"):
            # Already the main folder
            main_result_folder = current_result
        else:
            # Try to find the main folder by going up directories
            current = current_result
            for _ in range(3):  # Limit depth
                parent = os.path.dirname(current)
                if os.path.basename(parent).startswith("INSAR_"):
                    main_result_folder = parent
                    break
                if parent == current:  # Reached root
                    break
                current = parent
        
        # Check if this main folder has PART subfolders (tiled results)
        if os.path.exists(main_result_folder):
            try:
                subcontents = os.listdir(main_result_folder)
                part_subfolders = [s for s in subcontents if s.startswith("PART") and os.path.isdir(os.path.join(main_result_folder, s))]
                
                if part_subfolders:
                    # Tiled results detected
                    part_subfolders = sorted(part_subfolders)
                    print(f"-> Detected tiled results in {os.path.basename(main_result_folder)} with {len(part_subfolders)} parts: {part_subfolders}")
                    total_time = 0
                    
                    for part_folder_name in part_subfolders:
                        part_start = time.time()
                        part_dir = os.path.join(main_result_folder, part_folder_name)
                        self._prep_single_part(part_dir)
                        part_time = time.time() - part_start
                        total_time += part_time
                        print(f"-> Finished {part_folder_name} in {part_time:.2f} seconds.\n")
                    print(f'-> Total StaMPS preparation finished in {total_time:.2f} seconds for {len(part_subfolders)} parts.')
                    return
            except (OSError, PermissionError) as e:
                print(f"-> Warning: Could not check for PART folders: {e}")
        
        # No tiled results, use original preparation logic
        print("-> No tiled results detected, using original preparation logic")
        self._prep_original()
            
if __name__ == "__main__":
    StaMPSPrep('TOMO', 0.3, None, "maychai").process()