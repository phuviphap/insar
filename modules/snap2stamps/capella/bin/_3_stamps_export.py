# type: ignore
import os
from pathlib import Path
import shutil
import sys
import glob
import subprocess
import time
import json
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
    
    def _calculate_bperp(self, master_json_path, slave_json_path):
        """
        Calculate perpendicular baseline (bperp) from master and slave JSON files.
        Uses orbit state vectors to compute baseline at center time.
        
        Args:
            master_json_path: Path to master extended.json
            slave_json_path: Path to slave extended.json
            
        Returns:
            Perpendicular baseline in meters, or None if calculation fails
        """
        try:
            import dateutil.parser
            
            # Load JSON files
            with open(master_json_path, 'r') as f:
                master_json = json.load(f)
            with open(slave_json_path, 'r') as f:
                slave_json = json.load(f)
            
            # Get center times
            master_center_time = dateutil.parser.isoparse(master_json['collect']['image']['center_pixel']['center_time'])
            slave_center_time = dateutil.parser.isoparse(slave_json['collect']['image']['center_pixel']['center_time'])
            
            # Use average time for baseline calculation
            avg_time = master_center_time + (slave_center_time - master_center_time) / 2
            
            # Get state vectors
            master_svs = master_json['collect']['state']['state_vectors']
            slave_svs = slave_json['collect']['state']['state_vectors']
            
            if not master_svs or not slave_svs:
                return None
            
            # Interpolate positions to average time
            def interpolate_position(svs, target_time):
                """Interpolate position from state vectors at target time."""
                times = [dateutil.parser.isoparse(sv['time']) for sv in svs]
                positions = np.array([sv['position'] for sv in svs])
                
                # Find the two state vectors that bracket the target time
                time_diffs = [(t - target_time).total_seconds() for t in times]
                
                # If target is before first or after last, use nearest
                if all(td >= 0 for td in time_diffs):
                    return positions[0]
                if all(td <= 0 for td in time_diffs):
                    return positions[-1]
                
                # Find the two state vectors that bracket target_time
                before_idx = None
                after_idx = None
                for i, td in enumerate(time_diffs):
                    if td <= 0 and (before_idx is None or td > time_diffs[before_idx]):
                        before_idx = i
                    if td >= 0 and (after_idx is None or td < time_diffs[after_idx]):
                        after_idx = i
                
                # If we have both, interpolate
                if before_idx is not None and after_idx is not None:
                    t1, t2 = times[before_idx], times[after_idx]
                    p1, p2 = positions[before_idx], positions[after_idx]
                    if t2 != t1:
                        dt = (target_time - t1).total_seconds() / (t2 - t1).total_seconds()
                        return p1 + dt * (p2 - p1)
                    else:
                        return p1
                
                # Fallback: use nearest
                idx = np.argmin(np.abs(time_diffs))
                return positions[idx]
            
            master_pos = interpolate_position(master_svs, avg_time)
            slave_pos = interpolate_position(slave_svs, avg_time)
            
            # Calculate baseline vector
            baseline = slave_pos - master_pos
            
            # Get look direction (from center pixel target position)
            master_target = np.array(master_json['collect']['image']['center_pixel']['target_position'])
            master_look = master_target - master_pos
            master_look_unit = master_look / np.linalg.norm(master_look)
            
            # Calculate perpendicular baseline
            # bperp = baseline - (baseline · look) * look
            parallel_component = np.dot(baseline, master_look_unit) * master_look_unit
            perpendicular_baseline = baseline - parallel_component
            bperp = np.linalg.norm(perpendicular_baseline)
            
            # Determine sign based on which side of the orbit
            # Positive if slave is further from Earth center in perpendicular direction
            slave_perp_dist = np.dot(slave_pos, perpendicular_baseline / (bperp + 1e-10))
            master_perp_dist = np.dot(master_pos, perpendicular_baseline / (bperp + 1e-10))
            if slave_perp_dist < master_perp_dist:
                bperp = -bperp
            
            return bperp
            
        except Exception as e:
            print(f"-> Warning: Failed to calculate bperp: {e}")
            return None
    
    def _get_json_paths_from_dim(self, dim_path):
        """
        Get master and slave JSON paths from a coregistered .dim file.
        The filename format is YYYYMMDD_YYYYMMDD.dim, so we extract dates and find JSON files.
        
        Args:
            dim_path: Path to coregistered .dim file
            
        Returns:
            tuple: (master_json_path, slave_json_path) or (None, None) if not found
        """
        try:
            _, tail = os.path.split(dim_path)
            # Extract dates from filename (format: YYYYMMDD_YYYYMMDD.dim)
            base_name = tail.replace('.dim', '')
            if '_' in base_name:
                dates = base_name.split('_')
                if len(dates) >= 2:
                    master_date = dates[0]
                    slave_date = dates[1]
                    
                    # Find JSON files in master and slave folders
                    master_folder = os.path.join(self.config['project_definition']['master_folder'], master_date)
                    slave_folder = os.path.join(self.config['project_definition']['slaves_folder'], slave_date)
                    
                    master_json_pattern = os.path.join(master_folder, '*_extended.json')
                    slave_json_pattern = os.path.join(slave_folder, '*_extended.json')
                    
                    master_jsons = glob.glob(master_json_pattern)
                    slave_jsons = glob.glob(slave_json_pattern)
                    
                    if master_jsons and slave_jsons:
                        return master_jsons[0], slave_jsons[0]
        except Exception as e:
            print(f"-> Warning: Failed to get JSON paths from {dim_path}: {e}")
        
        return None, None
    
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
        """
        self.out_file.write(self.bar_message)
        message = '## StaMPS PSI export started:\n'
        print(message)
        self.out_file.write(message)
        self.out_file.write(self.bar_message)
        # Find all .dim files in coreg_folder (format: YYYYMMDD_YYYYMMDD.dim)
        coreg_pattern = '*_TC.dim'
        coreg_files = glob.glob(os.path.join(self.config['project_definition']['coreg_folder'], coreg_pattern))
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
        self.config["processing_parameters"]["current_result"] = self.outputexportfolder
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