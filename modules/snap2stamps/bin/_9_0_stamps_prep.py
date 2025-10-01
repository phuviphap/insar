# type: ignore
import os
import platform
import sys
import time

sys.path.append(os.path.join(os.path.abspath(__file__), "../../../.."))

from modules.tomo.tomo import TomoSARControl
from modules.tomo.psds_prep import PSDS_Prep
from modules.tomo.stamps_prep import StampsPrep
from modules.tomo.comsar_prep import ComSAR_Prep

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
        """Detect PART folders from tiled export or use single current_result folder."""
        stamp_folder = self.config["project_definition"]["stamp_folder"]
        project_result = os.path.basename(os.path.dirname(self.config["processing_parameters"]["current_result"]))

        # Look for PART folders
        if os.path.exists(stamp_folder):
            all_folders = [f for f in os.listdir(stamp_folder) if os.path.isdir(os.path.join(stamp_folder, f))]
            part_folders = [f for f in all_folders if 'PART' in f and f.startswith('INSAR_')]

            if part_folders:
                # Sort by part number
                part_folders.sort(key=lambda x: int(x.split('_PART')[-1].split('_')[0]))
                return [os.path.join(stamp_folder, f, 'raw') for f in part_folders]

        # No PART folders found, use the current_result
        return [self.config["processing_parameters"]["current_result"]]

    def _extract_master_date(self):
        """Extract master date from the first result folder."""
        if self.result_folders:
            folder_name = os.path.basename(os.path.dirname(self.result_folders[0]))
            return folder_name.split("_")[1]
        # Fallback to original method
        return os.path.split(self.config["processing_parameters"]["current_result"])[1].split("_")[1]

    def process(self):
        timeStarted = time.time()

        if len(self.result_folders) > 0:
            print(f"-> Detected {len(self.result_folders)} result folder(s) to process")
            for i, result_folder in enumerate(self.result_folders, 1):
                print("########################################################")
                print(f"### Processing folder {i}/{len(self.result_folders)}: {os.path.dirname(result_folder)}")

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
                    TomoSARControl(project_name=self.project_name, result_folder=result_folder).run()

                    # Python-based mt_prep_snap_psds.m
                    print(f"-> Preparing {flag} patches for {os.path.dirname(result_folder)}...")
                    os.chdir(result_folder)
                    if flag == 'comsar':
                        ComSAR_Prep(self.master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], None, self.project_name).run()
                    else:
                        PSDS_Prep(self.master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], None, self.project_name).run()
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