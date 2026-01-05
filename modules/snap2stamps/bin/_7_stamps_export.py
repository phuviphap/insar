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
        
    def _setup_folders(self):
        # If folder path is already determined, don't recalculate
        if hasattr(self, 'main_result_folder') and self.main_result_folder:
            return
        
        _, tail = os.path.split(self.config["project_definition"]["master"])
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
        
        # Get ALL folders from all search paths
        all_folders = []
        for search_path in search_paths:
            if os.path.exists(search_path):
                folders = [f for f in os.listdir(search_path) 
                          if os.path.isdir(os.path.join(search_path, f))]
                all_folders.extend(folders)
        
        # Remove duplicates
        all_folders = list(set(all_folders))
        
        # Find all folders matching the pattern INSAR_*_*_v* (any date, any core type)
        # Extract version numbers from all matching folders
        version_numbers = []
        for folder in all_folders:
            # Check if folder matches pattern: INSAR_YYYYMMDD_*_v*
            if folder.startswith("INSAR_") and "_v" in folder:
                try:
                    # Extract version number (everything after "_v")
                    version_str = folder.split("_v")[-1]
                    version_num = int(version_str)
                    version_numbers.append(version_num)
                except (ValueError, IndexError):
                    # Skip folders that don't match the pattern
                    pass
        
        # Get the largest version number across ALL folders
        largest_version = max(version_numbers) if version_numbers else 0
        
        # Determine base path (use stamp_folder as default)
        base_path = stamp_folder
        
        if self.renew_flag:
            # Create a new version: largest version + 1
            new_version = largest_version + 1
            self.main_result_folder = os.path.join(base_path, f"INSAR_{tail[:8]}_{self.core}_v{new_version}")
        else:
            # Use the largest existing version with our expected prefix
            if largest_version > 0:
                # Check if a folder with our prefix and largest version exists
                existing_folder = f"INSAR_{tail[:8]}_{self.core}_v{largest_version}"
                existing_path = os.path.join(base_path, existing_folder)
                if os.path.exists(existing_path):
                    self.main_result_folder = existing_path
                else:
                    # Use the largest version but create with our prefix
                    self.main_result_folder = os.path.join(base_path, f"INSAR_{tail[:8]}_{self.core}_v{largest_version}")
            else:
                # No existing folders found, create v1
                self.main_result_folder = os.path.join(base_path, f"INSAR_{tail[:8]}_{self.core}_v1")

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
        from modules.snap2stamps.bin._3_find_bursts import Burst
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
        coreg_part_path = os.path.join(self.config['project_definition']['coreg_folder'], part_folder)
        ifg_part_path = os.path.join(self.config['project_definition']['ifg_folder'], part_folder)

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
        else:
            print(f"-> Using existing result folder: {os.path.basename(self.main_result_folder)}")
        
        # Create the raw subfolder
        os.makedirs(self.outputexportfolder, exist_ok=True)

        sorted_dimfiles = sorted(glob.glob(self.config['project_definition']['coreg_folder'] + '/*' + self.config['processing_parameters']['iw1'] + '.dim'))
        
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
            ifgdim = Path(self.config['project_definition']['ifg_folder'] + tail)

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
        # Normalize to main folder before saving to config
        normalized_result = self._normalize_to_main_folder(self.outputexportfolder)
        self.config["processing_parameters"]["current_result"] = normalized_result
        self.config_parser.update_project_config(self.project_name, self.config)

    def process(self):
        # Compute HoA and update max_topo_err in in.json before export
        hoa = self._compute_average_hoa()
        if hoa is not None and hoa > 0:
            max_topo_err = hoa / 4.0
            in_json_path = os.path.join(project_path, "in.json")
            if os.path.exists(in_json_path):
                try:
                    with open(in_json_path, "r") as f:
                        in_json = json.load(f)
                    in_json["max_topo_err"] = max_topo_err
                    with open(in_json_path, "w") as f:
                        json.dump(in_json, f, indent=4)
                    print(f"-> Updated max_topo_err in in.json: {max_topo_err:.4f} (calculated from HoA = {hoa:.2f} m)")
                    self.out_file.write(f"-> Updated max_topo_err in in.json: {max_topo_err:.4f} (calculated from HoA = {hoa:.2f} m)\n")
                except Exception as e:
                    print(f"-> Warning: Failed to update in.json: {e}")
                    self.out_file.write(f"-> Warning: Failed to update in.json: {e}\n")
            else:
                print(f"-> Warning: in.json not found at {in_json_path}")
                self.out_file.write(f"-> Warning: in.json not found at {in_json_path}\n")
        else:
            print(f"-> Warning: Could not compute HoA, skipping max_topo_err update")
            self.out_file.write(f"-> Warning: Could not compute HoA, skipping max_topo_err update\n")
        
        self._update_config()
        self.export()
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