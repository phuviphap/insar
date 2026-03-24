#type: ignore
import concurrent.futures
import json
import logging
import os
import sys
import threading
import time
from datetime import timedelta

import asf_search as asf

project_path = os.path.join(os.path.dirname(__file__), "../..")
sys.path.append(project_path)
from config.parser import ConfigParser


class Downloader:
    """ This is designed for redownloading when entering splitting phase but finding no data """
    def __init__(self, search_result, project_name):
        super().__init__()
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        with open(os.path.join(project_path, "in.json"), "r") as config_file:
            in_config = json.load(config_file)
            token = in_config.get('search', {}).get('token') or in_config.get('TOKEN')
            if not token:
                self.token = None
                raise ValueError("TOKEN is not set")
            else:
                self.token = token
        self.logger = logging.getLogger()
        self.session = asf.ASFSession()
        self.session.auth_with_token(self.token)
        self.search_result = search_result
            
        self.print_lock = threading.Lock()  # Ensure thread-safe printing
        
        self.processed_files = os.listdir(self.config['project_definition']['master_folder']) + os.listdir(self.config['project_definition']['slaves_folder'])

    def _resume_download(self, result, savepath):
        """Resume an interrupted download using HTTP Range requests, showing progress."""
        file_id = str(result.properties['fileID'])
        file_name = file_id.split("-")[0] + ".zip"
        file_path = os.path.join(savepath, file_name)
        expected_size = result.properties["bytes"]

        if expected_size is None:
            with self.print_lock:
                self.logger.info(f"Skipping {file_name}: Not found in datalake")
            return None

        current_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
        if current_size == expected_size:
            with self.print_lock:
                self.logger.info(f"{file_name} already downloaded.")
            return file_name

        with self.print_lock:
            print(f"-> Starting download: {file_name} ({current_size}/{expected_size} bytes)...")

        url = result.properties["url"]
        headers = {"Range": f"bytes={current_size}-"} if current_size > 0 else {}

        with self.session.get(url, headers=headers, stream=True) as response:
            response.raise_for_status()
            mode = "ab" if "Range" in headers else "wb"
            with open(file_path, mode) as file:
                downloaded = current_size
                start_time = time.time()

                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        file.write(chunk)
                        downloaded += len(chunk)

                        percent = (downloaded / expected_size) * 100
                        elapsed_time = time.time() - start_time
                        speed = downloaded / (elapsed_time + 1e-6)  # Bytes per second

                        with self.print_lock:
                            #sys.stdout.write(f"\r[{file_name}] {percent:.2f}% ({downloaded}/{expected_size} bytes) | {speed / 1e6:.2f} MB/s")
                            sys.stdout.flush()
        print("\n")

        with self.print_lock:
            self.logger.info(f"\nDownloaded: {file_name}")

        # **Save fileID to download_cache.txt**
        if os.path.exists(self.config['cache_files']['download_cache']):
            with open(self.config['cache_files']['download_cache'], "r") as cache:
                lines = cache.readlines()
                file_id = file_id+'\n'
                lines.append(file_id)
                lines = list(sorted(set(lines)))
                with open(self.config['cache_files']['download_cache'], "w") as cache_file:  # Open in append mode
                    cache_file.writelines(lines)
                    cache_file.close()
                cache.close()
        else:
            with open(self.config['cache_files']['download_cache'], "a") as cache:
                cache.write(file_id+"\n")
                cache.close()

        return file_name

    def download(self, savepath):
        """Download files in parallel, resuming if needed."""
        os.makedirs(savepath, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(self._resume_download, result, savepath): result for result in self.search_result}
            for future in concurrent.futures.as_completed(futures):
                file_name = future.result()
                if file_name:
                    self.logger.info(f"Downloaded: {file_name}") 

class Search_Download:
    def __init__(self, project_name):
        with open(os.path.join(project_path, "in.json"), "r") as config_file:
            in_config = json.load(config_file)
            token = in_config.get('search', {}).get('token') or in_config.get('TOKEN')
            if not token:
                self.token = None
                raise ValueError("TOKEN is not set")
            else:
                self.token = token
        self.project_name = project_name
        self.logger = logging.getLogger()
        self.session = asf.ASFSession()
        self.session.auth_with_token(self.token)

        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)

        self.AOI = f"POLYGON (({self.config['aoi_bbox']['lon_min']} {self.config['aoi_bbox']['lat_min']},{self.config['aoi_bbox']['lon_max']} {self.config['aoi_bbox']['lat_min']},{self.config['aoi_bbox']['lon_max']} {self.config['aoi_bbox']['lat_max']},{self.config['aoi_bbox']['lon_min']} {self.config['aoi_bbox']['lat_max']},{self.config['aoi_bbox']['lon_min']} {self.config['aoi_bbox']['lat_min']}))"
    
    def search(self, start=None, end=None, direction=None):
        # Search around the incomplete file's date
        # If direction is None, search both DESCENDING and ASCENDING
        
        # Convert datetime objects to ISO format strings if needed
        start_str = start
        end_str = end
        if start and hasattr(start, 'strftime'):
            # Convert datetime to ISO format: 'YYYY-MM-DDTHH:MM:SSZ'
            start_str = start.strftime('%Y-%m-%dT%H:%M:%SZ')
        if end and hasattr(end, 'strftime'):
            # For end date, set to end of day: 'YYYY-MM-DDTHH:MM:SSZ'
            end_str = end.strftime('%Y-%m-%dT23:59:59Z')
        
        # Determine which directions to search
        directions_to_search = []
        if direction:
            directions_to_search = [direction.upper()]
        else:
            # Search both directions if not specified
            directions_to_search = ["DESCENDING", "ASCENDING"]
        
        all_results = []
        
        for search_direction in directions_to_search:
            # Get the appropriate frame number for this direction
            frame_to_use = None
            if search_direction == "DESCENDING":
                frame_to_use = self.config['search_parameters'].get('frame_desc')
            elif search_direction == "ASCENDING":
                frame_to_use = self.config['search_parameters'].get('frame_asc')
            
            # Fallback to regular frame if direction-specific frames not set
            if frame_to_use is None:
                frame_to_use = self.config['search_parameters'].get('frame')
            
            if frame_to_use is None:
                print(f"-> Warning: No frame number available for {search_direction} search")
                continue
            
            # Log the search parameters being used
            self.logger.info(f"-> Single Search: Using project '{self.project_name}', direction='{search_direction}', frame={frame_to_use}")
            
            search_params = {
                "platform": ["Sentinel-1A", "Sentinel-1C"],
                "processingLevel": "SLC",
                "intersectsWith": self.AOI,
                "frame": int(frame_to_use),
                "start": start_str,
                "end": end_str,
                "flightDirection": search_direction
            }
            
            try:
                results = asf.search(**search_params)
                all_results.extend(results)
            except Exception as e:
                print(f"-> Error during ASF search for {search_direction}: {str(e)}")
                import traceback
                traceback.print_exc()
                # Continue with other direction if one fails
                continue
        
        return all_results

    def download(self, results, savepath):
        """Download products, automatically detecting and re-downloading missing or incomplete files."""
        if not results:
            print("-> No results to download")
            return
        
        if not savepath:
            raise ValueError("savepath must be provided - raw_data_folder is no longer used")
        
        os.makedirs(savepath, exist_ok=True)
        
        downloaded_count = 0
        skipped_count = 0
        failed_count = 0
        
        for result in results:
            try:
                file_id = str(result.properties['fileID'])
                file_name = file_id.split("-")[0] + ".zip"
                file_path = os.path.join(savepath, file_name)
                expected_size = result.properties.get("bytes")
                
                # Check for incomplete downloads (.tmp files)
                temp_file_path = file_path + ".tmp"
                if os.path.exists(temp_file_path):
                    print(f"-> Found incomplete download (.tmp file) for {file_name}. Removing and re-downloading...")
                    try:
                        os.remove(temp_file_path)
                    except Exception as e:
                        print(f"-> Warning: Could not remove .tmp file: {e}")
                
                # Check if file already exists and is complete
                if os.path.exists(file_path):
                    if expected_size:
                        current_size = os.path.getsize(file_path)
                        if current_size == expected_size:
                            print(f"-> Product {file_name} already exists and is complete ({current_size} bytes). Skipping.")
                            skipped_count += 1
                            # Still add to cache if not already there
                            self._update_download_cache(file_id)
                            continue
                        else:
                            print(f"-> Product {file_name} exists but is incomplete ({current_size}/{expected_size} bytes). Re-downloading...")
                            try:
                                os.remove(file_path)
                            except Exception as e:
                                print(f"-> Warning: Could not remove incomplete file {file_name}: {e}")
                    else:
                        # No expected size info, check if file seems reasonable (at least 1GB for Sentinel-1)
                        current_size = os.path.getsize(file_path)
                        if current_size > 4 * 1024 * 1024 * 1024:  # At least 1GB
                            print(f"-> Product {file_name} exists ({current_size} bytes). Skipping (no size info available).")
                            skipped_count += 1
                            self._update_download_cache(file_id)
                            continue
                        else:
                            print(f"-> Product {file_name} exists but seems too small ({current_size} bytes). Re-downloading...")
                            try:
                                os.remove(file_path)
                            except Exception as e:
                                print(f"-> Warning: Could not remove small file {file_name}: {e}")
                
                # Download the product
                print(f"-> Downloading {file_name}...")
                result.download(savepath, session=self.session)
                
                # Verify download completed
                if os.path.exists(file_path):
                    actual_size = os.path.getsize(file_path)
                    if expected_size and actual_size != expected_size:
                        print(f"-> WARNING: Download completed but size mismatch: {actual_size}/{expected_size} bytes")
                        failed_count += 1
                    else:
                        print(f"-> Successfully downloaded {file_name} ({actual_size} bytes)")
                        downloaded_count += 1
                        self._update_download_cache(file_id)
                else:
                    print(f"-> ERROR: Download completed but file not found: {file_path}")
                    failed_count += 1
                    
            except Exception as e:
                print(f"-> Error downloading {result.properties.get('fileID', 'unknown')}: {str(e)}")
                import traceback
                traceback.print_exc()
                failed_count += 1
        
        print(f"-> Download summary: {downloaded_count} downloaded, {skipped_count} skipped, {failed_count} failed")
    
    def _update_download_cache(self, file_id):
        """Update download cache with file ID."""
        try:
            cache_path = self.config['cache_files']['download_cache']
            if os.path.exists(cache_path):
                with open(cache_path, "r") as cache:
                    lines = cache.readlines()
            else:
                lines = []
            
            file_id_line = file_id + "\n"
            if file_id_line not in lines:
                lines.append(file_id_line)
                lines = sorted(set(lines))
                with open(cache_path, "w") as write_cache:
                    write_cache.writelines(lines)
        except Exception as e:
            print(f"-> Warning: Could not update download cache: {e}")
