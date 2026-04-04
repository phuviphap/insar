#type:ignore
import glob
import json
import os
import subprocess
import sys
import time

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)
s1_graphs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "graphs")) + os.sep
from config.parser import ConfigParser
from modules.snap2stamps.s1.bin._3_find_bursts import Burst

class MasterSplitter:
    def __init__(self, project_name="default"):
        super().__init__()
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        self.bar_message = '\n#####################################################################\n'
        self._create_folders()
        # graph2run and outlog will be set per direction in _process_direction
        self.graph2run = os.path.join(s1_graphs_dir, 'splitgraph2run.xml')
        self.outlog = os.path.join(self.config["project_definition"]["log_folder"], 'split_proc_stdout.log')
    
    def _create_folders(self):
        for folder in [self.config["project_definition"]["log_folder"]]:
            if not os.path.exists(folder):
                os.makedirs(folder)
    
    def process(self):
        # Check if this is a base project name (no _DESC or _ASC suffix)
        # Base projects should process both directions, regardless of folder contents
        is_base_project = not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC")
        
        if is_base_project:
            _in_json = os.path.join(project_path, "in.json")
            _in_cfg = json.load(open(_in_json)) if os.path.exists(_in_json) else {}
            _in_direction = _in_cfg.get("search", {}).get("direction") or _in_cfg.get("DIRECTION") or None
            if _in_direction:
                print(f"-> Single direction from in.json: {_in_direction}")
                self._process_direction(_in_direction)
            else:
                print("-> Base project detected. Processing both DESCENDING and ASCENDING...")
                self._process_direction("DESCENDING")
                self._process_direction("ASCENDING")
        else:
            # Sub-project: process only that direction
            # Determine direction from project name
            if self.project_name.endswith("_DESC"):
                direction = "DESCENDING"
            elif self.project_name.endswith("_ASC"):
                direction = "ASCENDING"
            else:
                direction = None
            self._process_direction(direction)
    
    def _process_direction(self, direction):
        """Process master splitting for a specific direction."""
        if direction:
            print(f"\n-> Processing {direction} direction...")
            # Get direction-specific config
            # Map direction to correct suffix: DESCENDING -> _DESC, ASCENDING -> _ASC
            direction_suffix = "_DESC" if direction.upper() == "DESCENDING" else "_ASC"
            direction_project_name = f"{self.project_name}{direction_suffix}"
            direction_config = self.config_parser.get_project_config(direction_project_name)
            master_folder = direction_config["project_definition"]["master_folder"]
            # Use direction-specific config for updates
            current_config = direction_config
            current_project_name = direction_project_name
            # Update graph2run and outlog for this direction
            graph2run = os.path.join(s1_graphs_dir, 'splitgraph2run.xml')
            outlog = os.path.join(direction_config["project_definition"]["log_folder"], 'split_proc_stdout.log')
        else:
            # Single direction mode: use current config
            master_folder = self.config["project_definition"]["master_folder"]
            current_config = self.config
            current_project_name = self.project_name
            graph2run = self.graph2run
            outlog = self.outlog
        
        with open(outlog, 'a') as out_file:
            out_file.write(self.bar_message)
            out_file.write('## TOPSAR Splitting and Apply Orbit\n')
            out_file.write(self.bar_message)
            
            # Get total number of master folders to process
            if not os.path.exists(master_folder):
                print(f"-> Warning: Master folder {master_folder} does not exist. Skipping...")
                return
            master_folders = sorted(os.listdir(master_folder))
            total_folders = len([f for f in master_folders if os.path.isdir(os.path.join(master_folder, f))])
            
            if total_folders > 0:
                print(f"PROGRESS:master_split:0/{total_folders}:0")
            
            k = 0
            for acdatefolder in sorted(master_folders):
                if not os.path.isdir(os.path.join(master_folder, acdatefolder)):
                    continue
                    
                k += 1
                print(f'[{k}] Folder: {acdatefolder}')
                out_file.write(f'[{k}] Folder: {acdatefolder}\n')
                
                # Print progress at start of iteration (before processing)
                if total_folders > 0:
                    percent = ((k - 1) / total_folders * 100) if total_folders > 0 else 0
                    print(f"PROGRESS:master_split:{k-1}/{total_folders}:{percent:.1f}")
                    sys.stdout.flush()  # Ensure immediate output
                
                folder_path = os.path.join(master_folder, acdatefolder)
                files = glob.glob(folder_path + '/*.zip')
                out_file.write(str(files) + '\n')
                
                # Check if folder already has .dim file and .data folder (already processed)
                dim_files = glob.glob(os.path.join(folder_path, '*.dim'))
                already_processed = False
                if dim_files:
                    # Check if corresponding .data folder exists for each .dim file
                    for dim_file in dim_files:
                        dim_basename = os.path.splitext(os.path.basename(dim_file))[0]
                        data_folder = os.path.join(folder_path, dim_basename + '.data')
                        if os.path.exists(data_folder) and os.path.isdir(data_folder):
                            print(f"-> Master folder {acdatefolder} already has .dim file and .data folder. Skipping...")
                            out_file.write(f"Master folder {acdatefolder} already processed (has .dim and .data). Skipping.\n")
                            already_processed = True
                            break
                
                if already_processed:
                    percent = (k / total_folders * 100) if total_folders > 0 else 100
                    print(f"PROGRESS:master_split:{k}/{total_folders}:{percent:.1f}")
                    continue
                
                if not files:
                    # Still count as processed if folder exists but no zip files (already processed)
                    percent = (k / total_folders * 100) if total_folders > 0 else 100
                    print(f"PROGRESS:master_split:{k}/{total_folders}:{percent:.1f}")
                    continue
                
                _, tail = os.path.split(files[0])
                _iw = (current_config.get('processing_parameters') or {}).get('iw1') or 'IW1'
                if isinstance(_iw, str) and _iw.upper().startswith('IW'):
                    outputname = f"{tail[17:25]}_{_iw}.dim"
                
                # Check if master is already processed
                if tail[17:25] in os.listdir(master_folder) and len(os.listdir(folder_path)) > 1:
                    print("Master image is already processed")
                    # If config doesn't have iw1 set, try to detect it from existing .dim file or detect bursts
                    if not current_config["processing_parameters"].get("iw1") or current_config["processing_parameters"]["iw1"] == "":
                        print("-> Config missing subswath info. Detecting from existing master or bursts...")
                        # Try to find existing .dim file to extract subswath
                        dim_files = glob.glob(os.path.join(folder_path, '*.dim'))
                        if dim_files:
                            # Extract subswath from filename (e.g. *_IW1_* or legacy *_M.dim)
                            import re
                            dim_filename = os.path.basename(dim_files[0])
                            match = re.search(r'_IW([123])_', dim_filename) or re.search(r'IW([123])', dim_filename)
                            if match:
                                detected_subswath = f"IW{match.group(1)}"
                                current_config["processing_parameters"]["iw1"] = detected_subswath
                                self.config_parser.update_project_config(current_project_name, current_config)
                                print(f"-> Extracted subswath {detected_subswath} from existing master file")
                            else:
                                # Fallback: detect bursts from zip file
                                found_burst, subswath, first_burst, last_burst = Burst(current_project_name).find_burst(folder_path, return_burst_info=True)
                                if found_burst:
                                    current_config["processing_parameters"]["iw1"] = subswath
                                    current_config["processing_parameters"]["first_burst"] = first_burst
                                    current_config["processing_parameters"]["last_burst"] = last_burst
                                    self.config_parser.update_project_config(current_project_name, current_config)
                                    print(f"-> Detected subswath {subswath} from burst analysis")
                        else:
                            # No .dim file found, detect bursts from zip
                            found_burst, subswath, first_burst, last_burst = Burst(current_project_name).find_burst(folder_path, return_burst_info=True)
                            if found_burst:
                                current_config["processing_parameters"]["iw1"] = subswath
                                current_config["processing_parameters"]["first_burst"] = first_burst
                                current_config["processing_parameters"]["last_burst"] = last_burst
                                self.config_parser.update_project_config(current_project_name, current_config)
                                print(f"-> Detected subswath {subswath} from burst analysis")
                    if tail in os.listdir(folder_path):
                        print("Raw data detected. Deleting...")
                        os.remove(files[0])
                    # Count as processed even if already done
                    percent = (k / total_folders * 100) if total_folders > 0 else 100
                    print(f"PROGRESS:master_split:{k}/{total_folders}:{percent:.1f}")
                    continue
                
                if len(files) == 1:
                    # Always auto-detect bursts based on BBOX - ignore IW1 from in.json
                    print("-> Auto-detecting subswath from BBOX overlap (ignoring IW1 from config)...")
                    found_burst, subswath, first_burst, last_burst = Burst(current_project_name).find_burst(folder_path, return_burst_info=True)
                    if not found_burst:
                        print("No valid bursts found for master")
                        # Count as processed even if no valid bursts (error case, but still counted)
                        percent = (k / total_folders * 100) if total_folders > 0 else 100
                        print(f"PROGRESS:master_split:{k}/{total_folders}:{percent:.1f}")
                        continue
                    # Update config with detected subswath (auto-detected from BBOX)
                    current_config["processing_parameters"]["iw1"] = subswath
                    current_config["processing_parameters"]["first_burst"] = first_burst
                    current_config["processing_parameters"]["last_burst"] = last_burst
                    self.config_parser.update_project_config(current_project_name, current_config)
                    print(f"-> Auto-detected subswath {subswath} from BBOX overlap (bursts {first_burst}-{last_burst})")
                    outputname = f"{tail[17:25]}_{subswath}.dim"
                    graphxml = os.path.join(s1_graphs_dir, 'slave_split_applyorbit.xml')
                    with open(graphxml, 'r') as file:
                        filedata = file.read()
                        filedata = filedata.replace('INPUTFILE', files[0])
                        # Use auto-detected subswath, not from config
                        filedata = filedata.replace('IWs', subswath)
                        filedata = filedata.replace('FIRST_BURST', str(first_burst))
                        filedata = filedata.replace('LAST_BURST', str(last_burst))
                        filedata = filedata.replace('OUTPUTFILE', os.path.join(folder_path, outputname))
                    
                    with open(graph2run, 'w') as file:
                        file.write(filedata)
                
                args = [current_config["snap_gpt"]["gptbin_path"], graph2run, '-c', str(current_config["computing_resources"]["cache"]), '-q', str(current_config["computing_resources"]["cpu"])]
                print(args)
                out_file.write(str(args) + '\n')
                
                # Print progress right before subprocess starts
                if total_folders > 0:
                    percent = ((k - 1) / total_folders * 100) if total_folders > 0 else 0
                    print(f"PROGRESS:master_split:{k-1}/{total_folders}:{percent:.1f}")
                    sys.stdout.flush()  # Ensure immediate output
                
                process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                timeStarted = time.time()
                stdout, stderr = process.communicate()
                
                print('SNAP STDOUT: ' + stdout.decode())
                out_file.write(stdout.decode() + '\n')
                
                timeDelta = time.time() - timeStarted
                print(f'[{k}] Finished process in {timeDelta} seconds.')
                out_file.write(f'[{k}] Finished process in {timeDelta} seconds.\n')
                
                if process.returncode != 0:
                    message = f'Error splitting master {files[0]}\n{stderr.decode()}'
                    print(message)
                    out_file.write(message + '\n')
                else:
                    message = f'Split master {files[0]} successfully completed.\n'
                    print(message)
                    out_file.write(message)
                    
                    # Update progress
                    percent = (k / total_folders * 100) if total_folders > 0 else 100
                    print(f"PROGRESS:master_split:{k}/{total_folders}:{percent:.1f}")
                    sys.stdout.flush()  # Ensure immediate output
                    
                # Delete raw data
                if files[0]:
                    os.remove(files[0])
                
                out_file.write(self.bar_message)

if __name__ == "__main__":
    try:
        splitter = MasterSplitter()
        splitter.process()
    except Exception as e:
        print(f"Splitting master fails due to\n{e}")