# type: ignore
import os
import platform
import sys
import time

sys.path.append(os.path.join(os.path.abspath(__file__), "../../../.."))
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

    def _detect_tiled_results(self):
        """Detect if tiled results exist by checking for main result folder with PART subfolders."""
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

        # Update current_result to this specific PART directory
        self.config["processing_parameters"]["current_result"] = part_dir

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

        # Write project configuration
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
        os.chdir(self.config["processing_parameters"]["current_result"])

        # Extract master date from current result directory
        dir_name = os.path.basename(self.config["processing_parameters"]["current_result"])
        self.master_date = dir_name.split("_")[1]

        with open(os.path.join(project_path, "config", "project.conf"), "w") as f:
            f.write(f"COMSAR={self.config['api_flags']['comsar']}" + "\n")
            f.write(f"UNIFIED={self.config['processing_parameters']['unified']}" + "\n")
            f.write(f"MINISTACK={self.config['processing_parameters']['ministack']}" + "\n")
            f.write(f"CURRENT_RESULT={self.config['processing_parameters']['current_result']}" + "\n")
            f.write(f"MAX_PERP={self.config['processing_parameters']['max_perp']}")
            f.close()
        if self.stamps_flag == 'NORMAL':
            os.system(f"mt_prep_snap {self.master_date} {self.config['processing_parameters']['current_result']} {self.threshold} {self.patch_info[0]} {self.patch_info[1]} {self.patch_info[2]} {self.patch_info[-1]}")
        else:
            flag = 'comsar' if self.config["api_flags"]["comsar"] == "1" else 'psds'
            os.makedirs(os.path.join(self.config["processing_parameters"]["current_result"], "tomo"), exist_ok=True)
            os.system(f"matlab -nojvm -nosplash -nodisplay -r \"parpool('local',{self.config['computing_resources']['cpu']}); run('{self.config['project_definition']['project_folder']}/modules/TomoSAR/Tomography/scripts/PSDS_main.m'); exit;\" > {self.config['processing_parameters']['current_result']}/{flag.upper()}.log")
            print(f"-> Preparing {flag} patches...")
            os.chdir(self.config["processing_parameters"]["current_result"])
            if flag == 'comsar':
                os.system(f"mt_prep_snap_comsar {self.master_date} {self.config['processing_parameters']['current_result']} {self.threshold} {self.patch_info[0]} {self.patch_info[1]} {self.patch_info[2]} {self.patch_info[-1]}")
            else:
                os.system(f"mt_prep_snap_psds {self.master_date} {self.config['processing_parameters']['current_result']} {self.threshold} {self.patch_info[0]} {self.patch_info[1]} {self.patch_info[2]} {self.patch_info[-1]}")
        timeDelta = time.time() - timeStarted
        print(f'-> Finished process in {timeDelta} seconds.')

    def process(self):
        """Main process method that handles both tiled and non-tiled results."""
        # Check if tiled results exist
        tiled_info = self._detect_tiled_results()

        if tiled_info:
            print(f"-> Detected tiled results in {tiled_info['main_folder']} with {len(tiled_info['part_folders'])} parts: {tiled_info['part_folders']}")
            total_time = 0
            main_folder_path = os.path.join(self.config["project_definition"]["stamp_folder"], tiled_info['main_folder'])

            for part_folder_name in tiled_info['part_folders']:
                part_start = time.time()
                part_dir = os.path.join(main_folder_path, part_folder_name)
                self._prep_single_part(part_dir)
                part_time = time.time() - part_start
                total_time += part_time
                print(f"-> Finished {part_folder_name} in {part_time:.2f} seconds.\n")
            print(f'-> Total StaMPS preparation finished in {total_time:.2f} seconds for {len(tiled_info["part_folders"])} parts.')
        else:
            print("-> No tiled results detected, using original preparation logic")
            self._prep_original()
            
if __name__ == "__main__":
    StaMPSPrep('TOMO', 0.3, None, "maychai").process()