#type:ignore
import json
import os
import glob
import subprocess
import time
import shutil
import sys
from datetime import datetime, timedelta
sys.path.append(os.path.join(os.path.abspath(__file__), "../../../../"))
from modules.utils.single_search_download import Search_Download, Downloader
from modules.snap2stamps.s1.bin._3_find_bursts import Burst
# from pta import PTA
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)
s1_graphs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "graphs")) + os.sep
from config.parser import ConfigParser

class SlavesSplitter:
    def __init__(self, project_name="default"):
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        self.bar_message = '\n#####################################################################\n'
        self._create_folders()
        self.graph2run = os.path.join(s1_graphs_dir, 'splitgraph2run.xml')
        self.outlog = os.path.join(self.config["project_definition"]["log_folder"], 'split_proc_stdout.log')
    
    def _create_folders(self):
        for folder in [self.config["project_definition"]["log_folder"]]:
            if not os.path.exists(folder):
                os.makedirs(folder)
    
    def split_single_slave(self, slave_folder, input_file, output_name):
        """Split a single slave file."""
        if not os.path.exists(input_file):
            raise FileNotFoundError(f"Input file not found: {input_file}")
        
        # Get auto-detected subswath from config (should be set by find_burst call)
        # Use config values which were auto-detected, not from in.json
        # Note: This method is called from _process_direction, so we need to get the correct config
        # For now, use self.config which should be set correctly by the caller
        subswath = self.config['processing_parameters']['iw1']
        first_burst = self.config['processing_parameters']['first_burst']
        last_burst = self.config['processing_parameters']['last_burst']
            
        # Run PTA first
        try:
            # PTA(input_file, None, self.project_name).pta()
            time.sleep(1)
        except Exception as e:
            print(f"Warning: PTA processing failed: {str(e)}")
        # if len(os.listdir(self.config["project_definition"]["master_folder"]) + os.listdir(self.config["project_definition"]["slaves_folder"])) > 2:
        #     graphxml = os.path.join(s1_graphs_dir, 'slaves_assemble_split_applyorbit.xml')
        #     with open(graphxml, 'r') as file:
        #         filedata = file.read()
        #         filedata = filedata.replace('INPUTFILE1', self.config["project_definition"]["master"])
        #         filedata = filedata.replace('INPUTFILE2', input_file)
        #         filedata = filedata.replace('IWs', subswath)
        #         filedata = filedata.replace('FIRST_BURST', str(first_burst))
        #         filedata = filedata.replace('LAST_BURST', str(last_burst))
        #         filedata = filedata.replace('OUTPUTFILE', output_name)
        # else:
        graphxml = os.path.join(s1_graphs_dir, 'slave_split_applyorbit.xml')
        with open(graphxml, 'r') as file:
            filedata = file.read()
            filedata = filedata.replace('INPUTFILE', input_file)
            # Use auto-detected subswath from config (set by find_burst)
            filedata = filedata.replace('IWs', subswath)
            filedata = filedata.replace('FIRST_BURST', str(first_burst))
            filedata = filedata.replace('LAST_BURST', str(last_burst))
            filedata = filedata.replace('OUTPUTFILE', output_name)

        with open(self.graph2run, 'w') as file:
            file.write(filedata)

        args = [self.config["snap_gpt"]["gptbin_path"], self.graph2run, '-c', str(self.config["computing_resources"]["cache"]), '-q', str(self.config["computing_resources"]["cpu"])]
        
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        timeStarted = time.time()
        stdout, stderr = process.communicate()
        process.wait()

        if process.returncode != 0:
            raise RuntimeError(f'Error splitting slave {input_file}\n{stderr.decode()}')
            
        # Delete raw data after successful processing
        if os.path.exists(input_file):
            os.remove(input_file)
            
        return True
    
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
        """Process slave splitting for a specific direction."""
        if direction:
            print(f"\n-> Processing {direction} direction...")
            # Get direction-specific config
            # Map direction to correct suffix: DESCENDING -> _DESC, ASCENDING -> _ASC
            direction_suffix = "_DESC" if direction.upper() == "DESCENDING" else "_ASC"
            direction_project_name = f"{self.project_name}{direction_suffix}"
            direction_config = self.config_parser.get_project_config(direction_project_name)
            slaves_folder = direction_config["project_definition"]["slaves_folder"]
            # Use direction-specific config for updates
            current_config = direction_config
            current_project_name = direction_project_name
            print(f"-> Using slaves folder: {slaves_folder}")
        else:
            # Single direction mode: use current config
            slaves_folder = self.config["project_definition"]["slaves_folder"]
            current_config = self.config
            current_project_name = self.project_name
        
        # Build combined date→folder_path map: standard slaves_folder + imagery_root
        all_date_folders = {}
        if os.path.exists(slaves_folder):
            for _f in os.listdir(slaves_folder):
                _fp = os.path.join(slaves_folder, _f)
                if os.path.isdir(_fp):
                    all_date_folders[_f] = _fp

        # Also include date folders from imagery_root if configured
        _imagery_root = current_config.get('imagery', {}).get('root_folder', '').strip()
        _imagery_root_dates = set()  # Track dates whose folder_path is inside imagery_root (HDD)
        if _imagery_root:
            _base_proj = (current_project_name.rsplit('_', 1)[0]
                          if current_project_name.endswith(('_DESC', '_ASC'))
                          else current_project_name)
            _frame = current_config.get('search_parameters', {}).get('frame')
            _proj_img_dir = os.path.join(_imagery_root, _base_proj)
            if os.path.exists(_proj_img_dir):
                for _year_d in sorted(os.listdir(_proj_img_dir)):
                    _year_p = os.path.join(_proj_img_dir, _year_d)
                    if not os.path.isdir(_year_p) or not _year_d.isdigit():
                        continue
                    _dir_p = os.path.join(_year_p, direction.upper() if direction else 'DESCENDING')
                    if not os.path.exists(_dir_p):
                        continue
                    _scan_dirs = []
                    if _frame is not None:
                        _fp2 = os.path.join(_dir_p, str(int(_frame)))
                        if os.path.exists(_fp2):
                            _scan_dirs.append(_fp2)
                    else:
                        _scan_dirs.append(_dir_p)
                    for _sd in _scan_dirs:
                        for _date_d in sorted(os.listdir(_sd)):
                            _dp = os.path.join(_sd, _date_d)
                            if (os.path.isdir(_dp) and len(_date_d) == 8
                                    and _date_d.isdigit() and _date_d not in all_date_folders):
                                all_date_folders[_date_d] = _dp
                                _imagery_root_dates.add(_date_d)

        with open(self.outlog, 'a') as out_file:
            out_file.write(self.bar_message)
            out_file.write('## TOPSAR Splitting and Apply Orbit\n')
            out_file.write(self.bar_message)

            # Get total number of slave folders to process
            if not all_date_folders:
                print(f"-> Warning: No slave date folders found in {slaves_folder} or imagery_root. Skipping...")
                return
            total_folders = len(all_date_folders)

            k = 0
            successful_splits = 0
            for acdatefolder in sorted(all_date_folders):
                folder_path = all_date_folders[acdatefolder]

                k += 1
                print(f'[{k}] Folder: {acdatefolder}')
                out_file.write(f'[{k}] Folder: {acdatefolder}\n')

                # Print progress at start of iteration (before processing)
                if total_folders > 0:
                    percent = ((k - 1) / total_folders * 100) if total_folders > 0 else 0
                    print(f"PROGRESS:slaves_split:{k-1}/{total_folders}:{percent:.1f}")
                    sys.stdout.flush()  # Ensure immediate output
                
                # Check for .zip files first - if they exist, we need to process them
                zip_files = glob.glob(os.path.join(folder_path, '*.zip'))
                
                # Check if folder already has .dim file and .data folder (already processed)
                # Only skip if .dim/.data exist AND no .zip files need processing
                dim_files = glob.glob(os.path.join(folder_path, '*.dim'))
                already_processed = False
                if dim_files and not zip_files:
                    # Check if corresponding .data folder exists for each .dim file
                    for dim_file in dim_files:
                        dim_basename = os.path.splitext(os.path.basename(dim_file))[0]
                        data_folder = os.path.join(folder_path, dim_basename + '.data')
                        if os.path.exists(data_folder) and (os.path.isdir(data_folder) or os.path.isfile(data_folder)):
                            print(f"-> Slave folder {acdatefolder} already has .dim file and .data folder. Skipping...")
                            out_file.write(f"Slave folder {acdatefolder} already processed (has .dim and .data). Skipping.\n")
                            already_processed = True
                            break
                # For imagery_root dates, also check fast slaves_folder (output may be there but not yet copied back)
                if not already_processed and not zip_files and acdatefolder in _imagery_root_dates:
                    _fast_dir = os.path.join(slaves_folder, acdatefolder)
                    for _dim in glob.glob(os.path.join(_fast_dir, '*.dim')):
                        _dname = os.path.splitext(os.path.basename(_dim))[0]
                        _ddata = os.path.join(_fast_dir, _dname + '.data')
                        if os.path.exists(_ddata):
                            print(f"-> Slave folder {acdatefolder} already processed in slaves_folder. Skipping...")
                            out_file.write(f"Slave folder {acdatefolder} already processed in slaves_folder. Skipping.\n")
                            already_processed = True
                            break
                
                if already_processed:
                    successful_splits += 1
                    percent = (successful_splits / total_folders * 100) if total_folders > 0 else 100
                    print(f"PROGRESS:slaves_split:{successful_splits}/{total_folders}:{percent:.1f}")
                    continue
                
                # Use the zip_files we already found (full paths)
                files = zip_files
                out_file.write(f"Found {len(files)} zip file(s) in {acdatefolder}: {[os.path.basename(f) for f in files]}\n")

                # If we don't have zip files, first check imagery_root canonical path
                if len(files) == 0 and _imagery_root:
                    try:
                        from modules.utils.imagery_db import ImageryDB
                        _idb_s = ImageryDB(_imagery_root, project_name=(
                            current_project_name.rsplit('_', 1)[0]
                            if current_project_name.endswith(('_DESC', '_ASC'))
                            else current_project_name
                        ))
                        _imagery_paths_s = _idb_s.build_paths(
                            _idb_s.project_name,
                            direction if direction else 'DESCENDING',
                            current_config.get('search_parameters', {}).get('frame'),
                            None,
                            acdatefolder,
                        )
                        _imagery_base_s = _imagery_paths_s['base_dir']
                        if os.path.exists(_imagery_base_s):
                            _imagery_zips_s = glob.glob(os.path.join(_imagery_base_s, '*.zip'))
                            if _imagery_zips_s:
                                files = _imagery_zips_s
                                folder_path = _imagery_base_s
                                print(f"-> Found {len(files)} zip(s) in imagery_root for {acdatefolder}: {_imagery_base_s}")
                    except Exception:
                        pass

                # If we don't have zip files, check if we need to download or if folder needs renewal
                if len(files) == 0:
                    print(f"-> No zip files found in {acdatefolder}, checking for download...")
                    try:
                        folder_date = datetime.strptime(acdatefolder, "%Y%m%d")
                        last_modified_date = datetime.fromtimestamp(os.path.getmtime(folder_path))
                        days_diff = int(abs((last_modified_date - folder_date).days))
                        
                        if days_diff <= 21 and datetime.now() >= folder_date + timedelta(days=21):
                            print(f"-> Image {acdatefolder} has new orbit data. Renewing...")
                            if os.path.exists(folder_path):
                                shutil.rmtree(folder_path)
                                os.makedirs(folder_path)
                                for file in os.listdir(current_config["project_definition"]["coreg_folder"]):
                                    if acdatefolder in file:
                                        if os.path.isfile(os.path.join(current_config["project_definition"]["coreg_folder"], file)):
                                            os.remove(os.path.join(current_config["project_definition"]["coreg_folder"], file))
                                        elif os.path.isdir(os.path.join(current_config["project_definition"]["coreg_folder"], file)):
                                            shutil.rmtree(os.path.join(current_config["project_definition"]["coreg_folder"], file))
                    except:
                        print(f"-> Error checking folder date {acdatefolder}")
                        pass
                    
                    # Check if folder is empty or only has incomplete downloads (.tmp files)
                    folder_contents = os.listdir(folder_path) if os.path.exists(folder_path) else []
                    zip_file_names = [f for f in folder_contents if f.endswith('.zip')]
                    tmp_files = [f for f in folder_contents if f.endswith('.tmp')]
                    
                    # If no zip files or only tmp files, need to download
                    if not zip_file_names or (tmp_files and not zip_file_names):
                        if tmp_files:
                            print(f"-> Found incomplete downloads (.tmp files) for {acdatefolder}. Re-downloading...")
                            # Remove .tmp files
                            for tmp_file in tmp_files:
                                try:
                                    os.remove(os.path.join(folder_path, tmp_file))
                                except Exception as e:
                                    print(f"-> Warning: Could not remove .tmp file {tmp_file}: {e}")
                        else:
                            print(f"-> Found no data. Re-downloading data for {acdatefolder}...")
                    
                    # Always download to local slaves_folder — never directly to imagery_root.
                    # Even when folder_path points into imagery_root (date discovered via
                    # imagery_root scan), the raw ZIP must land in the fast local drive first.
                    # folder_path is intentionally NOT changed here so that the copy-back
                    # logic (_from_imagery_root) can still use it as the imagery_root destination.
                    local_download_dir = os.path.join(slaves_folder, acdatefolder)
                    os.makedirs(local_download_dir, exist_ok=True)
                    try:
                        product_date = datetime.strptime(acdatefolder, "%Y%m%d")
                        start = product_date - timedelta(days=2)
                        end = product_date + timedelta(days=2)
                        instance = Search_Download(current_project_name)
                        # Verify config has correct direction and frame
                        config_direction = instance.config['search_parameters'].get('direction')
                        config_frame = instance.config['search_parameters'].get('frame')
                        print(f"-> Config check - direction: {config_direction}, frame: {config_frame}")
                        results = instance.search(start, end, config_direction)
                        if results:
                            print(f"-> Found {len(results)} product(s) for {acdatefolder}. Downloading to local storage...")
                            # Always download to local slaves_folder, not imagery_root
                            instance.download(results, local_download_dir)
                            # Verify download succeeded
                            files_after = glob.glob(local_download_dir + '/*.zip')
                            if files_after:
                                print(f"-> Successfully downloaded {len(files_after)} file(s) for {acdatefolder}")
                            else:
                                print(f"-> WARNING: Download completed but no files found in {local_download_dir}")
                        else:
                            print(f"-> No products found for {acdatefolder} in date range {start.date()} to {end.date()}")
                        time.sleep(1)
                    except Exception as e:
                        print(f"-> Error re-downloading {acdatefolder}: {str(e)}")
                        import traceback
                        traceback.print_exc()

                    # Re-check for files in local download dir.
                    # Update files list only — folder_path stays unchanged so that
                    # _from_imagery_root copy-back logic still writes to imagery_root.
                    files = glob.glob(os.path.join(local_download_dir, '*.zip'))
                
                # Process files if we have any (either from initial check or after download)
                if files:
                    print(f"-> Processing {len(files)} zip file(s) for {acdatefolder}...")
                    head, tail = os.path.split(files[0])
                    # Always auto-detect bursts based on BBOX - ignore IW1 from in.json
                    # Use head (actual dir of the zip) so find_burst works after re-downloads
                    # that redirected the zip to local storage while folder_path may still
                    # point to imagery_root.
                    burst_detector = Burst(current_project_name)
                    found_burst, subswath, first_burst, last_burst = burst_detector.find_burst(head, return_burst_info=True)
                    if not found_burst:
                        print(f"-> Could not detect bursts for slave {tail[17:25]}. Skipping...")
                        successful_splits += 1
                        percent = (successful_splits / total_folders * 100) if total_folders > 0 else 100
                        print(f"PROGRESS:slaves_split:{successful_splits}/{total_folders}:{percent:.1f}")
                        continue
                    # Update config with auto-detected subswath
                    current_config["processing_parameters"]["iw1"] = subswath
                    current_config["processing_parameters"]["first_burst"] = first_burst
                    current_config["processing_parameters"]["last_burst"] = last_burst
                    self.config_parser.update_project_config(current_project_name, current_config)
                    print(f"-> Auto-detected subswath {subswath} from BBOX overlap (bursts {first_burst}-{last_burst})")
                    # Update self.config for use in split_single_slave
                    self.config = current_config
                    # Determine output location:
                    # If folder_path is in imagery_root (HDD), redirect SNAP output to
                    # fast slaves_folder first, then copy back to root_folder after split.
                    _from_imagery_root = acdatefolder in _imagery_root_dates
                    if _from_imagery_root:
                        _fast_output_dir = os.path.join(slaves_folder, acdatefolder)
                        os.makedirs(_fast_output_dir, exist_ok=True)
                        outputname = os.path.join(_fast_output_dir, tail[17:25] + '_' + subswath + '.dim')
                        print(f"-> Redirecting SNAP output to fast storage: {_fast_output_dir}")
                    else:
                        outputname = head + '/' + tail[17:25] + '_' + subswath + '.dim'

                    if os.path.exists(outputname):
                        print(f"-> Slave image {tail[17:25]} is already processed.")
                        out_file.write(f"Slave image {tail[17:25]} is already processed.\n")
                        if files and files[0].endswith(".zip"):
                            os.remove(files[0])
                        # Count as processed even if already done
                        successful_splits += 1
                        percent = (successful_splits / total_folders * 100) if total_folders > 0 else 100
                        print(f"PROGRESS:slaves_split:{successful_splits}/{total_folders}:{percent:.1f}")
                        continue

                    try:
                        self.split_single_slave(folder_path, files[0], outputname)
                        message = f'Split slave {files[0]} successfully completed.\n'
                        print(message)
                        out_file.write(message)
                        successful_splits += 1

                        # Copy results back to root_folder (HDD) for archival, then
                        # delete intermediate files from fast storage (data/slaves/).
                        if _from_imagery_root and os.path.exists(outputname):
                            try:
                                _dim_dest = os.path.join(folder_path, os.path.basename(outputname))
                                shutil.copy2(outputname, _dim_dest)
                                _data_src = outputname.replace('.dim', '.data')
                                if os.path.exists(_data_src):
                                    _data_dest = os.path.join(folder_path, os.path.basename(_data_src))
                                    if os.path.exists(_data_dest):
                                        shutil.rmtree(_data_dest)
                                    shutil.copytree(_data_src, _data_dest)
                                print(f"-> Copied split results back to root_folder: {folder_path}")
                            except Exception as _ce:
                                print(f"-> Warning: Could not copy results back to root_folder: {_ce}")
                            # Remove intermediate files from fast storage
                            try:
                                if os.path.exists(outputname):
                                    os.remove(outputname)
                                _data_src = outputname.replace('.dim', '.data')
                                if os.path.exists(_data_src):
                                    shutil.rmtree(_data_src)
                                if os.path.exists(_fast_output_dir) and not os.listdir(_fast_output_dir):
                                    os.rmdir(_fast_output_dir)
                                print(f"-> Cleaned up intermediate files from fast storage: {_fast_output_dir}")
                            except Exception as _de:
                                print(f"-> Warning: Could not clean up intermediate files: {_de}")

                        # Update progress
                        percent = (successful_splits / total_folders * 100) if total_folders > 0 else 100
                        print(f"PROGRESS:slaves_split:{successful_splits}/{total_folders}:{percent:.1f}")
                        sys.stdout.flush()  # Ensure immediate output
                    except Exception as e:
                        message = f'Error splitting slaves {files[0]}\n{str(e)}'
                        print(message)
                        out_file.write(message + '\n')
                        
                    out_file.write(self.bar_message)
                else:
                    # No files found after attempting download/check - might be already processed or empty
                    # Check if output file already exists (already processed without zip)
                    already_counted = False
                    try:
                        # Try to find if there's already a .dim file for this date
                        date_str = acdatefolder if len(acdatefolder) == 8 else acdatefolder[:8] if len(acdatefolder) >= 8 else ""
                        if date_str:
                            # Check for any .dim file in the folder (already processed)
                            dim_files = glob.glob(os.path.join(folder_path, '*.dim'))
                            if dim_files:
                                # Already processed, count it
                                successful_splits += 1
                                percent = (successful_splits / total_folders * 100) if total_folders > 0 else 100
                                print(f"PROGRESS:slaves_split:{successful_splits}/{total_folders}:{percent:.1f}")
                                already_counted = True
                    except:
                        pass
                    
                    # If not already counted and folder exists (not empty directory means it might have been processed)
                    if not already_counted and os.path.exists(folder_path) and os.listdir(folder_path):
                        # Folder has contents but no zip files - likely already processed
                        successful_splits += 1
                        percent = (successful_splits / total_folders * 100) if total_folders > 0 else 100
                        print(f"PROGRESS:slaves_split:{successful_splits}/{total_folders}:{percent:.1f}")
                    continue

if __name__ == "__main__":
    try:
        splitter = SlavesSplitter()
        splitter.process()
    except Exception as e:
        print(f"Splitting slaves fails due to\n{e}")