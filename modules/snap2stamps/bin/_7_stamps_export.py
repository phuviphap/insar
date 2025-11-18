# type: ignore
import os
from pathlib import Path
import shutil
import sys
import glob
import subprocess
import time
import json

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

        with open(os.path.join(project_path, "in.json"), "r") as definition:
            defi = json.load(definition)
            self.IW = defi["IW1"]  
            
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
        _, tail = os.path.split(self.config["project_definition"]["master"])
        project_outputs = os.listdir(os.path.join(self.config["project_definition"]["stamp_folder"], self.project_result))
        comsar = bool(int(self.config["api_flags"]["comsar"]))
        if self.stamps_flag == "NORMAL":
            self.core = "NORMAL"
        elif not comsar and self.stamps_flag != "NORMAL":
            self.core = "PSDS"
        elif comsar and self.stamps_flag != "NORMAL":
            self.core = "ComSAR"
        if project_outputs:
            project_outputs = sorted(project_outputs, key=lambda x: int(x.split("_v")[-1]))
            mark = int(project_outputs[-1].split("_v")[-1])+1
            if self.renew_flag:
                self.main_result_folder = f"{self.config['project_definition']['stamp_folder']}{self.project_result}INSAR_{tail[:8]}_{self.core}_v{mark}"
            else:
                self.main_result_folder = f"{self.config['project_definition']['stamp_folder']}{self.project_result}INSAR_{tail[:8]}_{self.core}_v{mark-1}"
        else:
            self.main_result_folder = f"{self.config['project_definition']['stamp_folder']}{self.project_result}INSAR_{tail[:8]}_{self.core}_v1"

        # For non-tiled exports, create the raw folder directly
        if not hasattr(self, 'is_tiled') or not self.is_tiled:
            self.outputexportfolder = os.path.join(self.main_result_folder, "raw")
            os.makedirs(self.outputexportfolder, exist_ok=True)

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
        if "PART" in current_result:
            # For PART folders: .../INSAR_20250510_PSDS_v1/PART1/raw
            # Go up two levels to get INSAR_20250510_PSDS_v1
            main_folder = os.path.basename(os.path.dirname(os.path.dirname(current_result)))
            master = main_folder.split("_")[1]
        else:
            # For single folders: .../INSAR_20250510_PSDS_v1/raw
            # Go up one level to get INSAR_20250510_PSDS_v1
            main_folder = os.path.basename(os.path.dirname(current_result))
            master = main_folder.split("_")[1]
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
            self._setup_folders()  # Setup main result folder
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
        # Use the standard folder setup for non-tiled data
        self._setup_folders()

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
        
    def _update_config(self):
        self.config["processing_parameters"]["current_result"] = self.outputexportfolder
        self.config_parser.update_project_config(self.project_name, self.config)

    def process(self):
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