# type: ignore
import os
from pathlib import Path
import shutil
import sys
import glob
import subprocess
import time
import json
import re
import numpy as np
from datetime import datetime

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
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
            self.IW = defi.get('snap', {}).get('subswath') or defi.get("IW1")
            self.engine = defi.get('project', {}).get('engine') or defi.get("ENGINE", "PYTHON")  
            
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
        
        # Get max_perp from config
        self.max_perp = self.config.get("processing_parameters", {}).get("max_perp", 150.0)
    
    # Note: _calculate_bperp and _get_json_paths_from_dim methods removed
    # as they were specific to Capella JSON format. For TSX, baseline calculation
    # is handled in _1_master_sel.py using TSX XML metadata.
    
    def _setup_folders(self):
        """
        Setup output folders for StaMPS export.
        Extracts master date from master path (could be TSX XML path or date folder).
        """
        master_path = self.config["project_definition"].get("master", "")
        if not master_path:
            # Fallback: try to get from master folder
            master_folder = self.config["project_definition"]["master_folder"]
            if os.path.exists(master_folder):
                # Look for date folders or TSX XML files
                items = os.listdir(master_folder)
                date_folders = [f for f in items if os.path.isdir(os.path.join(master_folder, f)) and re.match(r'^\d{8}$', f)]
                if date_folders:
                    master_path = sorted(date_folders)[0]
                else:
                    # Try to find TSX XML
                    for item in items:
                        item_path = os.path.join(master_folder, item)
                        if os.path.isfile(item_path) and item.startswith(('TSX1_SAR__', 'TDX1_SAR__')) and item.endswith('.xml'):
                            # Extract date from TSX XML filename
                            date_match = re.search(r'(\d{8})', item)
                            if date_match:
                                master_path = date_match.group(1)
                                break
        
        # Extract date from master path
        if master_path:
            # If it's a file path, extract basename
            _, tail = os.path.split(master_path)
            # Extract 8-digit date from tail
            date_match = re.search(r'(\d{8})', tail)
            if date_match:
                master_date = date_match.group(1)
            else:
                # If tail is already a date (YYYYMMDD), use it
                master_date = tail[:8] if len(tail) >= 8 and tail[:8].isdigit() else "00000000"
        else:
            master_date = "00000000"
        
        project_outputs = []
        stamp_result_path = os.path.join(self.config["project_definition"]["stamp_folder"], self.project_result)
        if os.path.exists(stamp_result_path):
            project_outputs = os.listdir(stamp_result_path)
        
        comsar = bool(int(self.config["api_flags"]["comsar"]))
        if self.stamps_flag == "NORMAL":
            self.core = "NORMAL"
        elif not comsar and self.stamps_flag != "NORMAL":
            self.core = "PSDS"
        elif comsar and self.stamps_flag != "NORMAL":
            self.core = "ComSAR"
        
        if project_outputs:
            project_outputs = sorted(project_outputs, key=lambda x: int(x.split("_v")[-1]) if "_v" in x else 0)
            mark = int(project_outputs[-1].split("_v")[-1])+1 if "_v" in project_outputs[-1] else 1
            if self.renew_flag:
                self.main_result_folder = os.path.join(self.config['project_definition']['stamp_folder'], self.project_result, f"INSAR_{master_date}_{self.core}_v{mark}")
            else:
                self.main_result_folder = os.path.join(self.config['project_definition']['stamp_folder'], self.project_result, f"INSAR_{master_date}_{self.core}_v{mark-1}")
        else:
            self.main_result_folder = os.path.join(self.config['project_definition']['stamp_folder'], self.project_result, f"INSAR_{master_date}_{self.core}_v1")

        # For non-tiled exports, create the raw folder directly
        if not hasattr(self, 'is_tiled') or not self.is_tiled:
            # If ENGINE is MATLAB, export to main result folder; if PYTHON, export to raw subfolder
            if self.engine == "MATLAB":
                self.outputexportfolder = self.main_result_folder
            else:
                self.outputexportfolder = os.path.join(self.main_result_folder, "raw")
            os.makedirs(self.outputexportfolder, exist_ok=True)

    def _setup_logging(self):
        self.outlog = os.path.join(self.config['project_definition']['log_folder'], 'export_proc_stdout.log')
        self.out_file = open(self.outlog, 'a')
        self.err_file = self.out_file
        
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
            print("-> EXPORT ERROR: Missing RSLC files\n")
    
    def export(self):
        """
        Export coregistered and interferogram products to StaMPS format.
        Matches the current format: YYYYMMDD_YYYYMMDD.dim files in coreg_folder and ifg_folder.
        Note: No terrain correction (_TC) suffix - using direct coreg/ifg outputs.
        """
        self.out_file.write(self.bar_message)
        message = '## StaMPS PSI export started:\n'
        print(message)
        self.out_file.write(message)
        self.out_file.write(self.bar_message)
        # Find all .dim files in coreg_folder (format: YYYYMMDD_YYYYMMDD.dim)
        # No _TC suffix since we removed terrain correction step
        coreg_pattern = '*.dim'
        coreg_files = glob.glob(os.path.join(self.config['project_definition']['coreg_folder'], coreg_pattern))
        # Filter to only YYYYMMDD_YYYYMMDD.dim pattern (exclude any other .dim files)
        import re
        date_pattern = re.compile(r'^\d{8}_\d{8}\.dim$')
        coreg_files = [f for f in coreg_files if date_pattern.match(os.path.basename(f))]
        sorted_dimfiles = sorted(coreg_files)
        
        if not sorted_dimfiles:
            print("-> No coregistered files found. Skipping export.")
            return
        
        # Process each coregistered file
        for k, coreg_dimfile in enumerate(sorted_dimfiles, start=1):
            _, tail = os.path.split(coreg_dimfile)
            message = f'[{k}] Exporting pair: {tail}'
            
            # Check if coreg_stack output exists and is complete
            coreg_data_folder = coreg_dimfile.replace('.dim', '.data')
            if not os.path.exists(coreg_dimfile):
                print(f"-> Warning: Coreg .dim file not found for {tail}. Skipping...")
                continue
            if not os.path.exists(coreg_data_folder):
                print(f"-> Warning: Coreg .data folder not found for {tail}. Skipping...")
                continue
            
            # Check if ifg_stack output exists and is complete
            ifg_dimfile = os.path.join(self.config['project_definition']['ifg_folder'], tail)
            ifg_data_folder = ifg_dimfile.replace('.dim', '.data')
            
            if not os.path.exists(ifg_dimfile):
                print(f"-> Warning: IFG .dim file not found for {tail}. Skipping...")
                continue
            if not os.path.exists(ifg_data_folder):
                print(f"-> Warning: IFG .data folder not found for {tail}. Skipping...")
                continue
            
            # Skip if already processed
            # Format: YYYYMMDD_YYYYMMDD.dim -> YYYYMMDD_YYYYMMDD.base
            base_name = tail.replace(".dim", ".base")
            diff_name = base_name.replace(".base", ".diff")
            par_name = base_name.replace(".base", ".diff.par")
            
            diff0_folder = os.path.join(self.outputexportfolder, "diff0")
            if os.path.exists(diff0_folder):
                diff0_files = os.listdir(diff0_folder)
                if base_name in diff0_files and diff_name in diff0_files and par_name in diff0_files:
                    print(f"-> Result of {tail} already exported. Skipping...\n")
                    continue

            # Prepare graph XML
            graphxml = os.path.join(self.config["project_definition"]["graphs_folder"], 'export.xml')
            graph2run = os.path.join(self.config["project_definition"]["graphs_folder"], 'export2run.xml')

            if not os.path.exists(graphxml):
                print(f"-> Error: Graph template not found: {graphxml}")
                continue

            with open(graphxml, 'r') as file:
                filedata = file.read()

            # Replace placeholders (use forward slashes for SNAP compatibility)
            filedata = filedata.replace('COREGFILE', coreg_dimfile.replace("\\", "/"))
            filedata = filedata.replace('IFGFILE', ifg_dimfile.replace("\\", "/"))
            filedata = filedata.replace('OUTPUTFOLDER', self.outputexportfolder.replace("\\", "/"))

            with open(graph2run, 'w') as file:
                file.write(filedata)

            # Run SNAP GPT
            gpt_path = self.config.get("snap_gpt", {}).get("gptbin_path") or self.config.get("snap_gpt_path")
            if not gpt_path:
                print("-> Error: SNAP GPT path not found in config")
                continue
            
            args = [gpt_path, graph2run, '-c', str(self.config["computing_resources"]["cache"]), '-q', str(self.config["computing_resources"]["cpu"])]

            process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            timeStarted = time.time()
            
            try:
                stdout, stderr = process.communicate()
                result_output = stdout if stdout else (stderr if stderr else "")
            except Exception as e:
                print(f"-> Export fails: {e}. Skipping this export...")
                # Clean up partial files if export failed
                if os.path.exists(diff0_folder):
                    try:
                        if base_name in os.listdir(diff0_folder):
                            os.remove(os.path.join(diff0_folder, base_name))
                        if diff_name in os.listdir(diff0_folder):
                            os.remove(os.path.join(diff0_folder, diff_name))
                        if par_name in os.listdir(diff0_folder):
                            os.remove(os.path.join(diff0_folder, par_name))
                    except Exception:
                        pass
                continue

            print(f'SNAP STDOUT: {result_output}')
            timeDelta = time.time() - timeStarted
            print(f'[{k}] Finished process in {timeDelta:.2f} seconds.')
            self.out_file.write(f'[{k}] Finished process in {timeDelta:.2f} seconds.\n')

            if process.returncode != 0:
                message = f'Error exporting {tail}\n'
                print(message)
                self.err_file.write(message)
            else:
                message = f'Stamps export of {tail} successfully completed.\n'
                print(message)
                self.out_file.write(message)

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
        # Set current_result to the main result folder (parent of raw), not the raw subfolder
        # This matches what stamps_py.py expects - it will construct paths like raw/, process/ from this base
        self.config["processing_parameters"]["current_result"] = self.main_result_folder
        self.config_parser.update_project_config(self.project_name, self.config)

    def process(self):
        self._update_config()
        self.export()
        self._check_diff()
        self._check_rslc()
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