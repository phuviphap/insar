# type: ignore
import json
import os
import platform
import sys
import time
import shutil
import glob
import xml.etree.ElementTree as ET
import numpy as np
import math

sys.path.append(os.path.join(os.path.abspath(__file__), "../../../.."))

from modules.python.tsx.tomo.comsar_prep import ComSAR_Prep
from modules.python.tsx.tomo.psds_prep import PSDS_Prep
from modules.python.tsx.tomo.stamps_prep import StampsPrep
from modules.python.tsx.tomo.tomo import TomoSARControl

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
        """Detect PART folders from new tiled export structure, legacy structure, or single folder."""
        stamp_folder = self.config["project_definition"]["stamp_folder"]

        # Look for main result folders with PART subfolders
        if os.path.exists(stamp_folder):
            all_folders = [f for f in os.listdir(stamp_folder) if os.path.isdir(os.path.join(stamp_folder, f))]

            # First, check for the new structure: INSAR_YYYYMMDD_CORE_vX/PARTX/raw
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

        # No PART folders found, use the current_result
        print("-> No tiled PART folders found, using current result folder")
        return [self.config["processing_parameters"]["current_result"]]

    def _extract_master_date(self):
        """Extract master date from the first result folder."""
        if self.result_folders:
            result_path = self.result_folders[0]  # e.g., .../INSAR_20250510_PSDS_v1/PART1/raw or .../INSAR_20250510_PSDS_v1/raw

            # Check if this is a tiled structure (has PART in path) or single structure
            if 'PART' in result_path:
                # Tiled: .../INSAR_20250510_PSDS_v1/PART1/raw -> go up two levels
                folder_name = os.path.basename(os.path.dirname(os.path.dirname(result_path)))
            else:
                # Single: .../INSAR_20250510_PSDS_v1/raw -> go up one level
                folder_name = os.path.basename(os.path.dirname(result_path))

            return folder_name.split("_")[1]

        # Fallback to original method
        return os.path.split(self.config["processing_parameters"]["current_result"])[1].split("_")[1]

    def _compute_average_hoa(self):
        """
        Compute the least (minimum) average height of ambiguity (HoA) across all .dim files.
        Each .dim file typically contains multiple finite HoA values, and we compute the average
        per file, then return the minimum average.
        
        Returns:
            float: Least average HoA value across all .dim files, or None if no finite values found
        """
        coreg_folder = self.config["project_definition"]["coreg_folder"]
        
        if not os.path.exists(coreg_folder):
            print(f"-> Warning: Coreg folder not found: {coreg_folder}")
            return None
        
        # Find all .dim files in coreg folder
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

    def process(self):
        timeStarted = time.time()

        # Compute HoA and update max_topo_err in in.json
        hoa = self._compute_average_hoa()
        if hoa is not None and hoa > 0:
            max_topo_err = hoa/4.0
            in_json_path = os.path.join(project_path, "in.json")
            if os.path.exists(in_json_path):
                try:
                    with open(in_json_path, "r") as f:
                        in_json = json.load(f)
                    in_json["max_topo_err"] = max_topo_err
                    with open(in_json_path, "w") as f:
                        json.dump(in_json, f, indent=4)
                    print(f"-> Updated max_topo_err in in.json: {max_topo_err:.4f} (calculated from HoA = {hoa:.2f} m)")
                except Exception as e:
                    print(f"-> Warning: Failed to update in.json: {e}")
            else:
                print(f"-> Warning: in.json not found at {in_json_path}")
        else:
            print(f"-> Warning: Could not compute HoA, skipping max_topo_err update")

        # Update project.conf for each folder
        result_folder = self.config['processing_parameters']['current_result']
        with open(os.path.join(project_path, "config", "project.conf"), "w") as f:
            f.write(f"COMSAR={self.config['api_flags']['comsar']}" + "\n")
            f.write(f"UNIFIED={self.config['processing_parameters']['unified']}" + "\n")
            f.write(f"MINISTACK={self.config['processing_parameters']['ministack']}" + "\n")
            f.write(f"CURRENT_RESULT={result_folder}" + "\n")
            f.write(f"MAX_PERP={self.config['processing_parameters']['max_perp']}")
            f.close()

        if self.stamps_flag == 'NORMAL':
            print(f"-> Preparing NORMAL patches for {result_folder}...")
            os.chdir(result_folder)
            StampsPrep(self.master_date, result_folder, self.threshold, self.patch_info[0], self.patch_info[1], self.patch_info[2], self.patch_info[-1], None, self.project_name).run()
            os.chdir(project_path)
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