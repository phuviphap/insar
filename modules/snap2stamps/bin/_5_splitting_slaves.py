#type:ignore
import os
import glob
import subprocess
import time
import shutil
import sys
from datetime import datetime, timedelta
sys.path.append(os.path.join(os.path.abspath(__file__), "../../../../"))
from modules.utils.single_search_download import Search_Download, Downloader
from modules.snap2stamps.bin._3_find_bursts import Burst
# from pta import PTA
project_path = os.path.abspath(os.path.join(__file__, '../../../..')).replace("/config", "")
sys.path.append(project_path)
from config.parser import ConfigParser

class SlavesSplitter:
    def __init__(self, project_name="default"):
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        self.bar_message = '\n#####################################################################\n'
        self._create_folders()
        self.graph2run = os.path.join(self.config["project_definition"]["graphs_folder"], 'splitgraph2run.xml')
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
        #     graphxml = os.path.join(self.config["project_definition"]["graphs_folder"], 'slaves_assemble_split_applyorbit.xml')
        #     with open(graphxml, 'r') as file:
        #         filedata = file.read()
        #         filedata = filedata.replace('INPUTFILE1', self.config["project_definition"]["master"])
        #         filedata = filedata.replace('INPUTFILE2', input_file)
        #         filedata = filedata.replace('IWs', subswath)
        #         filedata = filedata.replace('FIRST_BURST', str(first_burst))
        #         filedata = filedata.replace('LAST_BURST', str(last_burst))
        #         filedata = filedata.replace('OUTPUTFILE', output_name)
        # else:
        graphxml = os.path.join(self.config["project_definition"]["graphs_folder"], 'slave_split_applyorbit.xml')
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
        with open(self.outlog, 'a') as out_file:
            out_file.write(self.bar_message)
            out_file.write('## TOPSAR Splitting and Apply Orbit\n')
            out_file.write(self.bar_message)
            
            # Get total number of slave folders to process
            slaves_folders = sorted(os.listdir(self.config["project_definition"]["slaves_folder"]))
            total_folders = len([f for f in slaves_folders if os.path.isdir(os.path.join(self.config["project_definition"]["slaves_folder"], f))])
            
            if total_folders > 0:
                print(f"PROGRESS:slaves_split:0/{total_folders}:0")
            
            k = 0
            successful_splits = 0
            for acdatefolder in sorted(slaves_folders):
                folder_path = os.path.join(self.config["project_definition"]["slaves_folder"], acdatefolder)
                if not os.path.isdir(folder_path):
                    continue
                    
                k += 1
                print(f'[{k}] Folder: {acdatefolder}')
                out_file.write(f'[{k}] Folder: {acdatefolder}\n')

                # Print progress at start of iteration (before processing)
                if total_folders > 0:
                    percent = ((k - 1) / total_folders * 100) if total_folders > 0 else 0
                    print(f"PROGRESS:slaves_split:{k-1}/{total_folders}:{percent:.1f}")
                    sys.stdout.flush()  # Ensure immediate output

                folder_path = os.path.join(self.config["project_definition"]["slaves_folder"], acdatefolder)
                
                # Check if folder already has .dim file and .data folder (already processed)
                dim_files = glob.glob(os.path.join(folder_path, '*.dim'))
                already_processed = False
                if dim_files:
                    # Check if corresponding .data folder exists for each .dim file
                    for dim_file in dim_files:
                        dim_basename = os.path.splitext(os.path.basename(dim_file))[0]
                        data_folder = os.path.join(folder_path, dim_basename + '.data')
                        if os.path.exists(data_folder) and os.path.isdir(data_folder):
                            print(f"-> Slave folder {acdatefolder} already has .dim file and .data folder. Skipping...")
                            out_file.write(f"Slave folder {acdatefolder} already processed (has .dim and .data). Skipping.\n")
                            already_processed = True
                            break
                
                if already_processed:
                    successful_splits += 1
                    percent = (successful_splits / total_folders * 100) if total_folders > 0 else 100
                    print(f"PROGRESS:slaves_split:{successful_splits}/{total_folders}:{percent:.1f}")
                    continue
                
                files = glob.glob(folder_path + '/*.zip')
                out_file.write(str(files) + '\n')

                if len(files) >= 1:
                    pass
                else:
                    try:
                        folder_date = datetime.strptime(acdatefolder, "%Y%m%d")
                        last_modified_date = datetime.fromtimestamp(os.path.getmtime(folder_path))
                        days_diff = int(abs((last_modified_date - folder_date).days))
                        
                        if days_diff <= 21 and datetime.now() >= folder_date + timedelta(days=21):
                            print(f"-> Image {acdatefolder} has new orbit data. Renewing...")
                            if os.path.exists(folder_path):
                                shutil.rmtree(folder_path)
                                os.makedirs(folder_path)
                                for file in os.listdir(self.config["project_definition"]["coreg_folder"]):
                                    if acdatefolder in file:
                                        if os.path.isfile(os.path.join(self.config["project_definition"]["coreg_folder"], file)):
                                            os.remove(os.path.join(self.config["project_definition"]["coreg_folder"], file))
                                        elif os.path.isdir(os.path.join(self.config["project_definition"]["coreg_folder"], file)):
                                            shutil.rmtree(os.path.join(self.config["project_definition"]["coreg_folder"], file))
                    except:
                        print(f"-> Error checking folder date {acdatefolder}")
                        pass
                
                # Check if folder is empty or only has incomplete downloads (.tmp files)
                folder_contents = os.listdir(folder_path) if os.path.exists(folder_path) else []
                zip_files = [f for f in folder_contents if f.endswith('.zip')]
                tmp_files = [f for f in folder_contents if f.endswith('.tmp')]
                
                # If no zip files or only tmp files, need to download
                if not zip_files or (tmp_files and not zip_files):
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
                    
                    try:
                        product_date = datetime.strptime(acdatefolder, "%Y%m%d")
                        start = product_date - timedelta(days=2)
                        end = product_date + timedelta(days=2)
                        instance = Search_Download(self.project_name)
                        # Verify config has correct direction and frame
                        config_direction = instance.config['search_parameters'].get('direction')
                        config_frame = instance.config['search_parameters'].get('frame')
                        print(f"-> Config check - direction: {config_direction}, frame: {config_frame}")
                        results = instance.search(start, end, config_direction)
                        if results:
                            print(f"-> Found {len(results)} product(s) for {acdatefolder}. Downloading...")
                            # download() method will auto-detect missing/incomplete files and re-download them
                            instance.download(results, folder_path)
                            # Verify download succeeded
                            files_after = glob.glob(folder_path + '/*.zip')
                            if files_after:
                                print(f"-> Successfully downloaded {len(files_after)} file(s) for {acdatefolder}")
                            else:
                                print(f"-> WARNING: Download completed but no files found in {folder_path}")
                        else:
                            print(f"-> No products found for {acdatefolder} in date range {start.date()} to {end.date()}")
                        time.sleep(1)
                    except Exception as e:
                        print(f"-> Error re-downloading {acdatefolder}: {str(e)}")
                        import traceback
                        traceback.print_exc()
                files = glob.glob(folder_path + '/*.zip')
                if files:
                    head, tail = os.path.split(files[0])
                    # Always auto-detect bursts based on BBOX - ignore IW1 from in.json
                    print(f"-> Auto-detecting subswath from BBOX overlap for {tail[17:25]} (ignoring IW1 from config)...")
                    burst_detector = Burst(self.project_name)
                    found_burst, subswath, first_burst, last_burst = burst_detector.find_burst(folder_path, return_burst_info=True)
                    if not found_burst:
                        print(f"-> Could not detect bursts for slave {tail[17:25]}. Skipping...")
                        successful_splits += 1
                        percent = (successful_splits / total_folders * 100) if total_folders > 0 else 100
                        print(f"PROGRESS:slaves_split:{successful_splits}/{total_folders}:{percent:.1f}")
                        continue
                    # Update config with auto-detected subswath
                    self.config["processing_parameters"]["iw1"] = subswath
                    self.config["processing_parameters"]["first_burst"] = first_burst
                    self.config["processing_parameters"]["last_burst"] = last_burst
                    self.config_parser.update_project_config(self.project_name, self.config)
                    print(f"-> Auto-detected subswath {subswath} from BBOX overlap (bursts {first_burst}-{last_burst})")
                    # Use auto-detected subswath for output filename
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
                
                    if files[0].endswith(".zip"):
                        print(f"-> Raw data detected. Checking products & Finding {tail} bursts...")
                        try:
                            # Always auto-detect bursts - ignore IW1 from config
                            burst_detector = Burst(self.project_name)
                            found_burst, subswath, first_burst, last_burst = burst_detector.find_burst(folder_path, return_burst_info=True)
                            if not found_burst:
                                shutil.rmtree(folder_path)
                                with open(self.config["cache_files"]["download_cache"], "r") as cache:
                                    lines = cache.readlines()
                                    line_to_rm = None
                                    for line in lines:
                                        if acdatefolder in line:
                                            line_to_rm = lines.index(line)
                                    if line_to_rm:
                                        del lines[line_to_rm]
                                with open(self.config["cache_files"]["download_cache"], "w") as write_cache:
                                    write_cache.writelines(lines)
                                cache.close()
                                write_cache.close()
                                # Count as processed even if no valid bursts (error case, but still counted)
                                successful_splits += 1
                                percent = (successful_splits / total_folders * 100) if total_folders > 0 else 100
                                print(f"PROGRESS:slaves_split:{successful_splits}/{total_folders}:{percent:.1f}")
                                continue
                        except:
                            try:
                                print(f"-> Broken {tail[17:25]}. Re-downloading...")
                                os.remove(files[0])
                                time.sleep(1)
                                product_date = datetime.strptime(acdatefolder, "%Y%m%d")
                                start = product_date - timedelta(days=1)
                                end = product_date + timedelta(days=1)
                                instance = Search_Download(self.project_name)
                                # Get direction from config for search
                                config_direction = instance.config['search_parameters'].get('direction')
                                results = instance.search(start, end, config_direction)
                                if results:
                                    print(f"-> Found {len(results)} product(s). Downloading...")
                                    # Use Search_Download's download method which auto-detects missing products
                                    instance.download(results, folder_path)
                                    # Verify download succeeded
                                    files_after = glob.glob(folder_path + '/*.zip')
                                    if files_after:
                                        print(f"-> Successfully re-downloaded {len(files_after)} file(s)")
                                    else:
                                        print(f"-> WARNING: Re-download completed but no files found")
                                else:
                                    print(f"-> No products found for {acdatefolder}. Cannot re-download.")
                                time.sleep(1)
                                # Auto-detect bursts after re-download
                                burst_detector = Burst(self.project_name)
                                found_burst, subswath, first_burst, last_burst = burst_detector.find_burst(folder_path, return_burst_info=True)
                                if found_burst:
                                    self.config["processing_parameters"]["iw1"] = subswath
                                    self.config["processing_parameters"]["first_burst"] = first_burst
                                    self.config["processing_parameters"]["last_burst"] = last_burst
                                    self.config_parser.update_project_config(self.project_name, self.config)
                                    print(f"-> Auto-detected subswath {subswath} after re-download")
                            except Exception as e:
                                print(f"-> Error re-downloading broken file {tail[17:25]}: {str(e)}")
                                import traceback
                                traceback.print_exc()
                                time.sleep(1)
                                shutil.rmtree(folder_path)
                                continue
                    
                    try:
                        self.split_single_slave(folder_path, files[0], outputname)
                        message = f'Split slave {files[0]} successfully completed.\n'
                        print(message)
                        out_file.write(message)
                        successful_splits += 1
                        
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