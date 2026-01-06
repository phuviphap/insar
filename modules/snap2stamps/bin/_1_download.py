#type:ignore
import concurrent.futures
import json
import logging
import os
import sys
import subprocess
import threading
import time
import shutil
from datetime import datetime, timedelta
from shapely.geometry import Point, Polygon
from shapely import from_wkt
import asf_search as asf
from asf_search.exceptions import ASFSearch5xxError
from tenacity import retry, stop_after_attempt, wait_exponential
import platform
from tqdm import tqdm
import geopandas as gpd

# Removed imports for batch processing - now handled by main workflow
from modules.utils.single_search_download import Search_Download, Downloader

project_path = os.path.abspath(os.path.join(__file__, '../../../..')).replace("/config", "")
sys.path.append(project_path)

from config.parser import ConfigParser

class Download:
    def __init__(self, search_result, download_on: list = [None, None], project_name="default"):
        super().__init__()
        
        with open(os.path.join(project_path, "in.json"), "r") as config_file:
            in_config = json.load(config_file)
            if in_config["TOKEN"] is None or in_config["TOKEN"] == "":
                self.token = None
                raise ValueError("TOKEN is not set")
            else:
                self.token = in_config["TOKEN"]
        
        self.logger = logging.getLogger()
        self.session = asf.ASFSession()
        self.session.auth_with_token(self.token)
        self.search_result = search_result
        self.download_on = download_on
        self.progress_lock = threading.Lock()  # Lock for progress bar updates
        self.total_bytes = 0
        self.downloaded_bytes = 0
        self.progress_bar = None
        # Read input file
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)

        # Read max_date from in.json
        if in_config["MAX_DATE"] is None:
            self.max_date = 2
        else:
            self.max_date = in_config["MAX_DATE"]
        
        # Initialize monthly data tracking
        self.monthly_data = {}
        self.download_status = {}  # Track download status for each file
        
        self.print_lock = threading.Lock()  # Ensure thread-safe printing
        
        # Get base data folder path
        data_folder = self.config["project_definition"]["data_folder"]
        
        # Create direction-specific folders following snap2stamps.py structure:
        # data/master/DESCENDING, data/master/ASCENDING, data/slaves/DESCENDING, data/slaves/ASCENDING
        self.master_desc_folder = os.path.join(data_folder, "master", "DESCENDING")
        self.master_asc_folder = os.path.join(data_folder, "master", "ASCENDING")
        self.slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
        self.slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
        
        # Create all direction-specific folders
        os.makedirs(self.config["project_definition"]["data_folder"], exist_ok=True)
        for folder in [self.master_desc_folder, self.master_asc_folder, 
                       self.slaves_desc_folder, self.slaves_asc_folder]:
            os.makedirs(folder, exist_ok=True)
        
        # Initialize monthly data from existing processed data (after folders are set up)
        self._initialize_monthly_data()
        
        # Get processed files from all direction-specific folders
        self.processed_files = []
        for folder in [self.master_desc_folder, self.master_asc_folder, 
                       self.slaves_desc_folder, self.slaves_asc_folder]:
            if os.path.exists(folder):
                self.processed_files.extend(os.listdir(folder))
        
        # Handle date filtering based on download_on parameter
        if self.download_on[0] is not None or self.download_on[1] is not None:
            start_date = self.download_on[0]
            end_date = self.download_on[1]
            
            # Filter by start date if provided
            if start_date is not None:
                start_idx = [self.search_result.index(f) for f in self.search_result if int(f.properties["fileID"][17:25]) >= int(start_date)]
                if start_idx:
                    start_idx = start_idx[0]
                    self.search_result = self.search_result[start_idx:]
            
            # Filter by end date if provided
            if end_date is not None:
                end_idx = [self.search_result.index(f) for f in self.search_result if int(f.properties["fileID"][17:25]) <= int(end_date)]
                if end_idx:
                    end_idx = end_idx[-1] + 1
                    self.search_result = self.search_result[:end_idx]

    def _get_direction_folders(self, direction):
        """Get master and slaves folder paths for a given direction."""
        direction = direction.upper() if direction else ""
        if 'DESCENDING' in direction or 'DESC' in direction:
            return self.master_desc_folder, self.slaves_desc_folder
        elif 'ASCENDING' in direction or 'ASC' in direction:
            return self.master_asc_folder, self.slaves_asc_folder
        else:
            # Default to DESC if direction is unclear
            return self.master_desc_folder, self.slaves_desc_folder
    
    def _initialize_monthly_data(self):
        """Initialize monthly data tracking from existing processed data, organized by direction."""
        # Get list of already processed images from all direction-specific folders
        for master_folder, slaves_folder in [
            (self.master_desc_folder, self.slaves_desc_folder),
            (self.master_asc_folder, self.slaves_asc_folder)
        ]:
            if os.path.exists(master_folder):
                for folder in os.listdir(master_folder):
                    date = self._extract_date_from_name(folder)
                    if date:
                        month_key = date[0:6]  # YYYYMM
                        if month_key not in self.monthly_data:
                            self.monthly_data[month_key] = {'processed': [], 'incomplete': []}
                        if date not in self.monthly_data[month_key]['processed']:
                            self.monthly_data[month_key]['processed'].append(date)
                
            if os.path.exists(slaves_folder):
                for folder in os.listdir(slaves_folder):
                    date = self._extract_date_from_name(folder)
                    if date:
                        month_key = date[0:6]  # YYYYMM
                        if month_key not in self.monthly_data:
                            self.monthly_data[month_key] = {'processed': [], 'incomplete': []}
                        if date not in self.monthly_data[month_key]['processed']:
                            self.monthly_data[month_key]['processed'].append(date)

    def _extract_date_from_name(self, name):
        """Extract date from folder or file name. Returns None if no valid date found."""
        import re
        
        # Try to find 8-digit date pattern (YYYYMMDD)
        date_match = re.search(r'(\d{8})', name)
        if date_match:
            date_str = date_match.group(1)
            # Validate that it's a reasonable date
            try:
                datetime.strptime(date_str, "%Y%m%d")
                return date_str
            except ValueError:
                pass
        
        # Try to find 6-digit month pattern (YYYYMM) and assume first day
        month_match = re.search(r'(\d{6})', name)
        if month_match:
            month_str = month_match.group(1)
            try:
                # Validate month and create first day of month
                datetime.strptime(month_str + "01", "%Y%m%d")
                return month_str + "01"
            except ValueError:
                pass
        
        return None

    def _verify_download_completeness(self, file_path, expected_size):
        """Verify that a downloaded file is complete and not corrupted."""
        try:
            if not os.path.exists(file_path):
                return False, "File does not exist"
            
            actual_size = os.path.getsize(file_path)
            if actual_size != expected_size:
                return False, f"Size mismatch: {actual_size}/{expected_size} bytes"
            
            # Additional checks for zip files
            if file_path.endswith('.zip'):
                try:
                    import zipfile
                    with zipfile.ZipFile(file_path, 'r') as zip_file:
                        # Test if zip file is valid
                        zip_file.testzip()
                    return True, "Valid zip file"
                except zipfile.BadZipFile:
                    return False, "Corrupted zip file"
                except Exception as e:
                    return False, f"Zip verification failed: {str(e)}"
            
            return True, "File verified"
            
        except Exception as e:
            return False, f"Verification error: {str(e)}"

    def _organize_by_months(self, search_results):
        """Organize search results by months and apply monthly limits per direction."""
        # Get direction from config or project name
        direction = self.config["search_parameters"].get("direction")
        direction = direction.upper() if direction else ""
        if not direction:
            # Try to infer from project name
            if self.project_name.endswith("_DESC"):
                direction = "DESCENDING"
            elif self.project_name.endswith("_ASC"):
                direction = "ASCENDING"
        
        # If direction is None, we're downloading all products - organize by month AND direction
        if not direction:
            return self._organize_by_months_and_direction(search_results)
        
        monthly_products = {}
        
        # First, organize all products by month (all products in search_results are for this direction)
        for result in search_results:
            file_id = result.properties['fileID']
            date_str = file_id[17:25]  # Extract date YYYYMMDD
            month_key = date_str[:6]  # Extract YYYYMM
            
            if month_key not in monthly_products:
                monthly_products[month_key] = []
            monthly_products[month_key].append(result)
        
        # Sort each month's products by date
        for month_key in monthly_products:
            monthly_products[month_key] = sorted(monthly_products[month_key], 
                                               key=lambda x: x.properties['fileID'][17:25])
        
        # Apply monthly limits per direction
        # Since each project processes only one direction, existing_count is already direction-specific
        filtered_monthly_products = {}
        total_before = sum(len(products) for products in monthly_products.values())
        total_after = 0
        
        for month_key, products in monthly_products.items():
            # Check existing data for this month (already direction-specific since folders are direction-specific)
            existing_count = 0
            if month_key in self.monthly_data:
                existing_count = len(self.monthly_data[month_key]['processed']) + len(self.monthly_data[month_key]['incomplete'])
            
            # Calculate how many new products we can add for THIS direction
            # MAX_DATE applies per direction, so each direction can have up to MAX_DATE products per month
            available_slots = max(0, self.max_date - existing_count)
            
            if available_slots > 0:
                # Take only the first N products (sorted by date)
                selected_products = products[:available_slots]
                filtered_monthly_products[month_key] = selected_products
                total_after += len(selected_products)
                
                direction_str = direction if direction else "this direction"
                if len(products) > available_slots:
                    self.logger.info(f"Month {month_key} ({direction_str}): Limited to {available_slots} products (had {len(products)}, monthly limit per direction: {self.max_date}, existing: {existing_count})")
                else:
                    self.logger.info(f"Month {month_key} ({direction_str}): {len(products)} products (within limit)")
            else:
                direction_str = direction if direction else "this direction"
                self.logger.info(f"Month {month_key} ({direction_str}): Skipped (monthly limit reached: {existing_count}/{self.max_date} per direction)")
        
        direction_str = direction if direction else "this direction"
        self.logger.info(f"Monthly filtering ({direction_str}): {total_before} → {total_after} products ({len(filtered_monthly_products)} months)")
        self.logger.info(f"Note: MAX_DATE={self.max_date} applies per direction, so both directions combined can have up to {self.max_date * 2} products per month")
        
        return filtered_monthly_products
    
    def _organize_by_months_and_direction(self, search_results):
        """Organize search results by months AND directions, applying MAX_DATE per direction per month."""
        # Load datalake to get direction info for existing products
        import json
        fileid_to_direction = {}
        datalake_path = self.config["search_parameters"].get("datalake")
        if datalake_path and os.path.exists(datalake_path):
            try:
                with open(datalake_path, "r") as f:
                    datalake_data = json.load(f)
                    for entry in datalake_data:
                        if isinstance(entry, dict) and "properties" in entry:
                            props = entry["properties"]
                            file_id = props.get("fileID", "")
                            direction = props.get("flightDirection", "").upper()
                            if file_id and direction:
                                fileid_to_direction[file_id] = direction
            except Exception as e:
                self.logger.warning(f"Could not read datalake for direction info: {e}")
        
        # Track existing products by direction
        existing_by_direction = {}  # {month_key: {'ASCENDING': count, 'DESCENDING': count}}
        for month_key in self.monthly_data:
            existing_by_direction[month_key] = {'ASCENDING': 0, 'DESCENDING': 0}
            # Try to determine direction of existing products from datalake
            for date in self.monthly_data[month_key]['processed'] + self.monthly_data[month_key]['incomplete']:
                # Try to find direction for this date's products
                # We'll check if any fileID in datalake matches this date
                for file_id, direction in fileid_to_direction.items():
                    if date in file_id:  # Date is YYYYMMDD, fileID contains it
                        if direction in ['ASCENDING', 'ASC']:
                            existing_by_direction[month_key]['ASCENDING'] += 1
                        elif direction in ['DESCENDING', 'DESC']:
                            existing_by_direction[month_key]['DESCENDING'] += 1
                        break
        
        # Organize by month and direction
        monthly_directional_products = {}  # {month_key: {'ASCENDING': [], 'DESCENDING': []}}
        
        for result in search_results:
            file_id = result.properties['fileID']
            date_str = file_id[17:25]  # Extract date YYYYMMDD
            month_key = date_str[:6]  # Extract YYYYMM
            product_direction = result.properties.get('flightDirection', '').upper()
            
            if not product_direction:
                # Try to get from datalake
                product_direction = fileid_to_direction.get(file_id, '').upper()
            
            if not product_direction:
                # Skip products without direction info
                self.logger.warning(f"Product {file_id} has no flightDirection, skipping")
                continue
            
            if month_key not in monthly_directional_products:
                monthly_directional_products[month_key] = {'ASCENDING': [], 'DESCENDING': []}
            
            if product_direction in ['ASCENDING', 'ASC']:
                monthly_directional_products[month_key]['ASCENDING'].append(result)
            elif product_direction in ['DESCENDING', 'DESC']:
                monthly_directional_products[month_key]['DESCENDING'].append(result)
        
        # Sort each month's products by date for each direction
        for month_key in monthly_directional_products:
            for direction_key in ['ASCENDING', 'DESCENDING']:
                monthly_directional_products[month_key][direction_key] = sorted(
                    monthly_directional_products[month_key][direction_key],
                    key=lambda x: x.properties['fileID'][17:25]
                )
        
        # Apply monthly limits per direction
        filtered_monthly_products = {}
        total_before = sum(
            len(monthly_directional_products[m]['ASCENDING']) + len(monthly_directional_products[m]['DESCENDING'])
            for m in monthly_directional_products
        )
        total_after = 0
        
        for month_key in monthly_directional_products:
            selected_products = []
            
            for direction_key in ['ASCENDING', 'DESCENDING']:
                products = monthly_directional_products[month_key][direction_key]
                if not products:
                    continue
                
                # Get existing count for this direction
                existing_count = existing_by_direction.get(month_key, {}).get(direction_key, 0)
                
                # Calculate available slots for THIS direction
                available_slots = max(0, self.max_date - existing_count)
                
                if available_slots > 0:
                    selected = products[:available_slots]
                    selected_products.extend(selected)
                    total_after += len(selected)
                    
                    if len(products) > available_slots:
                        self.logger.info(f"Month {month_key} ({direction_key}): Limited to {available_slots} products (had {len(products)}, monthly limit per direction: {self.max_date}, existing: {existing_count})")
                    else:
                        self.logger.info(f"Month {month_key} ({direction_key}): {len(products)} products (within limit, existing: {existing_count})")
                else:
                    self.logger.info(f"Month {month_key} ({direction_key}): Skipped (monthly limit reached: {existing_count}/{self.max_date} per direction)")
            
            if selected_products:
                filtered_monthly_products[month_key] = selected_products
        
        self.logger.info(f"Monthly filtering (all directions): {total_before} → {total_after} products ({len(filtered_monthly_products)} months)")
        self.logger.info(f"Note: MAX_DATE={self.max_date} applies per direction, so both directions combined can have up to {self.max_date * 2} products per month")
        
        return filtered_monthly_products

    def _get_expected_size(self, file_id):
        """Retrieve expected file size from lake.json."""
        try:
            with open(self.config["search_parameters"]["datalake"], "r") as file:
                self.data = json.load(file)
                for entry in self.data:
                    if isinstance(entry, dict) and "properties" in entry:
                        properties = entry["properties"]
                        if isinstance(properties, dict) and properties.get("fileID") == file_id:
                            return properties.get("bytes")
        except (FileNotFoundError, json.JSONDecodeError) as e:
            self.logger.error(f"Error reading datalake: {str(e)}")
        return None

    def _get_total_download_size(self):
        """Calculate total download size for all files."""
        total_size = 0
        for result in self.search_result:
            file_id = str(result.properties['fileID'])
            expected_size = self._get_expected_size(file_id)
            if expected_size:
                total_size += expected_size
        return total_size

    def _remove_from_download_cache(self, date_str):
        """Remove a date from the download cache."""
        try:
            if os.path.exists(self.config["cache_files"]["download_cache"]):
                with open(self.config["cache_files"]["download_cache"], "r") as cache:
                    lines = cache.readlines()
                    line_to_rm = None
                    for line in lines:
                        if date_str in line:
                            line_to_rm = lines.index(line)
                            break
                    if line_to_rm is not None:
                        del lines[line_to_rm]
                with open(self.config["cache_files"]["download_cache"], "w") as write_cache:
                    write_cache.writelines(lines)
        except Exception as e:
            self.logger.error(f"Error removing {date_str} from download cache: {str(e)}")

    def _log_status(self, message):
        """Log status without interfering with progress bar."""
        if self.progress_bar:
            with self.progress_lock:
                self.progress_bar.clear()
                print(message)
                self.progress_bar.refresh()
        else:
            self.logger.info(message)

    def _download_products(self, product_results):
        """Download products to direction-specific slaves folders (master selection handled later by _2_master_sel.py)."""
        if not product_results:
            return []
            
        successful_downloads = []
        
        for result in product_results:
            file_id = str(result.properties['fileID'])
            file_name = file_id.split("-")[0] + ".zip"
            date_str = file_id[17:25]
            
            # Determine direction from search result
            product_direction = result.properties.get('flightDirection', '').upper()
            if not product_direction:
                # Try to infer from fileID or use default
                product_direction = "DESCENDING"  # Default fallback
            
            # Get direction-specific folders
            _, slaves_folder = self._get_direction_folders(product_direction)
            
            # Create slave folder for this date (master will be moved later by _2_master_sel.py)
            slave_folder = os.path.join(slaves_folder, date_str)
            os.makedirs(slave_folder, exist_ok=True)
            
            file_path = os.path.join(slave_folder, file_name)
            temp_file_path = file_path + ".tmp"
            expected_size = self._get_expected_size(file_id)
            
            # Check if already exists and verify it's complete
            if os.path.exists(file_path) and expected_size:
                # Verify file is complete and valid
                is_complete, verification_msg = self._verify_download_completeness(file_path, expected_size)
                if is_complete:
                    self._log_status(f"Product {file_name} already exists and is complete ({verification_msg})")
                    successful_downloads.append(file_name)
                    continue
                else:
                    # File exists but is incomplete or corrupted
                    # Check if there's a .tmp file that might have more progress
                    if os.path.exists(temp_file_path):
                        tmp_size = os.path.getsize(temp_file_path)
                        zip_size = os.path.getsize(file_path)
                        if tmp_size > zip_size:
                            # .tmp file has more progress, remove incomplete .zip and resume from .tmp
                            self._log_status(f"Product {file_name} is incomplete. Found .tmp file with more progress ({tmp_size} > {zip_size} bytes). Resuming from .tmp...")
                            try:
                                os.remove(file_path)
                            except Exception as e:
                                self._log_status(f"Warning: Could not remove incomplete file {file_name}: {e}")
                        else:
                            # .zip file exists but incomplete, resume from it
                            self._log_status(f"Product {file_name} exists but is incomplete ({verification_msg}). Resuming download...")
                    else:
                        # No .tmp file, resume from incomplete .zip
                        self._log_status(f"Product {file_name} exists but is incomplete ({verification_msg}). Resuming download...")
            elif os.path.exists(temp_file_path) and expected_size:
                # .tmp file exists, check if it's complete or needs resuming
                tmp_size = os.path.getsize(temp_file_path)
                if tmp_size == expected_size:
                    # .tmp file is complete, rename it
                    self._log_status(f"Found complete .tmp file for {file_name}. Renaming...")
                    try:
                        if os.path.exists(file_path):
                            os.remove(file_path)
                        os.rename(temp_file_path, file_path)
                        # Verify after rename
                        is_complete, verification_msg = self._verify_download_completeness(file_path, expected_size)
                        if is_complete:
                            successful_downloads.append(file_name)
                            self._log_status(f"Product {file_name} verified complete after rename ({verification_msg})")
                            continue
                        else:
                            self._log_status(f"Product {file_name} renamed but verification failed ({verification_msg}). Re-downloading...")
                            os.remove(file_path)
                    except Exception as e:
                        self._log_status(f"Warning: Could not rename .tmp file {file_name}: {e}")
                else:
                    # .tmp file exists but incomplete, resume from it
                    self._log_status(f"Found incomplete .tmp file for {file_name} ({tmp_size}/{expected_size} bytes). Resuming download...")
            
            # Resume or start download (handles both .tmp and incomplete .zip files)
            downloaded_file = self._resume_download(result, slave_folder)
            
            # Verify the download actually completed successfully
            if downloaded_file:
                # Double-check the file is complete after download
                final_file_path = os.path.join(slave_folder, downloaded_file)
                if os.path.exists(final_file_path) and expected_size:
                    is_complete, verification_msg = self._verify_download_completeness(final_file_path, expected_size)
                    if is_complete:
                        successful_downloads.append(downloaded_file)
                        self._log_status(f"Verified: {downloaded_file} is complete ({verification_msg})")
                    else:
                        self._log_status(f"Warning: {downloaded_file} download completed but verification failed ({verification_msg})")
                else:
                    self._log_status(f"Warning: {downloaded_file} reported as downloaded but file not found or size mismatch")
            else:
                self._log_status(f"Failed to download: {file_name}")
                
        return successful_downloads

    def _resume_download(self, result, savepath):
        """Resume an interrupted download using HTTP Range requests, showing progress with tqdm."""
        file_id = str(result.properties['fileID'])
        file_name = file_id.split("-")[0] + ".zip"
        file_path = os.path.join(savepath, file_name)
        temp_file_path = file_path + ".tmp"
        expected_size = self._get_expected_size(file_id)
        if expected_size is None:
            self._log_status(f"Skipping {file_name}: Not found in datalake")
            with self.progress_lock:
                self.download_status[file_name] = "Skipped (Not in Datalake)"
                if self.progress_bar:
                    self.progress_bar.set_description(f"Downloaded: {len([s for s in self.download_status.values() if s == 'Complete'])}/{len(self.search_result)}")
            return None
        # Check both the main file and temporary file
        # Prefer .tmp file if it has more progress than .zip file
        current_size = 0
        download_path = None
        zip_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
        tmp_size = os.path.getsize(temp_file_path) if os.path.exists(temp_file_path) else 0
        
        # Use the file with more progress (prefer .tmp if sizes are equal or .tmp is larger)
        if tmp_size > 0 and tmp_size >= zip_size:
            current_size = tmp_size
            download_path = temp_file_path
        elif zip_size > 0:
            current_size = zip_size
            download_path = file_path
        # If file is already complete, do not process here (processing is handled in download())
        if current_size == expected_size:
            # If temp file is complete, rename it
            if download_path == temp_file_path:
                os.rename(temp_file_path, file_path)
            with self.progress_lock:
                self.downloaded_bytes += expected_size
                if self.progress_bar:
                    self.progress_bar.update(expected_size)
                    self.download_status[file_name] = "Complete"
                    self.progress_bar.set_description(f"Downloaded: {len([s for s in self.download_status.values() if s == 'Complete'])}/{len(self.search_result)}")
            return file_name
        # Check if file is already processed (only skip if it's actually complete)
        date_str = file_id[17:25]
        # Determine direction from search result
        product_direction = result.properties.get('flightDirection', '').upper()
        if not product_direction:
            product_direction = "DESCENDING"  # Default fallback
        
        # Get direction-specific folders
        master_folder_dir, slave_folder_dir = self._get_direction_folders(product_direction)
        
        # Check if file exists in direction-specific master folder
        master_folder = os.path.join(master_folder_dir, date_str)
        master_file_path = os.path.join(master_folder, file_name)
        if os.path.exists(master_file_path) and os.path.getsize(master_file_path) == expected_size:
            self._log_status("-> Master file already processed. Skipping this product...")
            with self.progress_lock:
                self.downloaded_bytes += expected_size
                if self.progress_bar:
                    self.progress_bar.update(expected_size)
                    self.download_status[file_name] = "Skipped (Already Processed)"
                    self.progress_bar.set_description(f"Downloaded: {len([s for s in self.download_status.values() if s == 'Complete'])}/{len(self.search_result)}")
            return file_name
        
        # Check if file exists in direction-specific slave folder (savepath is already the correct folder)
        if os.path.exists(file_path) and os.path.getsize(file_path) == expected_size:
            self._log_status("-> Slave file already processed. Skipping this product...")
            with self.progress_lock:
                self.downloaded_bytes += expected_size
                if self.progress_bar:
                    self.progress_bar.update(expected_size)
                    self.download_status[file_name] = "Skipped (Already Processed)"
                    self.progress_bar.set_description(f"Downloaded: {len([s for s in self.download_status.values() if s == 'Complete'])}/{len(self.search_result)}")
            return file_name
        url = result.properties["url"]
        headers = {"Range": f"bytes={current_size}-"} if current_size > 0 else {}
            
        try:
            with self.session.get(url, headers=headers, stream=True) as response:
                response.raise_for_status()
                mode = "ab" if current_size > 0 else "wb"
                # Use the file we detected above (download_path), or default to temp_file_path for new downloads
                if download_path:
                    target_path = download_path
                else:
                    target_path = temp_file_path
                with open(target_path, mode) as file:
                    downloaded = current_size
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            file.write(chunk)
                            downloaded += len(chunk)
                            with self.progress_lock:
                                if self.progress_bar:
                                    self.progress_bar.update(len(chunk))
                # Verify download completion
                if downloaded == expected_size:
                    # If we were downloading to temp file, rename it
                    if target_path == temp_file_path:
                        if os.path.exists(file_path):
                            os.remove(file_path)
                        os.rename(temp_file_path, file_path)
                    
                    # Verify download completeness
                    is_complete, verification_msg = self._verify_download_completeness(file_path, expected_size)
                    if is_complete:
                        # Update download cache
                        self._update_download_cache(file_id)
                        with self.progress_lock:
                            self.download_status[file_name] = "Complete"
                            if self.progress_bar:
                                self.progress_bar.set_description(f"Downloaded: {len([s for s in self.download_status.values() if s == 'Complete'])}/{len(self.search_result)}")
                        self._log_status(f"Successfully downloaded and verified: {file_name} ({verification_msg})")
                        return file_name
                    else:
                        self._log_status(f"Download verification failed: {file_name} - {verification_msg}")
                        # Clean up incomplete file
                        try:
                            if os.path.exists(file_path):
                                os.remove(file_path)
                        except:
                            pass
                        return None
                else:
                    self._log_status(f"Incomplete download: {file_name} ({downloaded}/{expected_size} bytes)")
                    return None
        except Exception as e:
            self._log_status(f"Error downloading {file_name}: {str(e)}")
            # Try to clean up any partial download
            try:
                if os.path.exists(temp_file_path):
                    os.remove(temp_file_path)
            except:
                pass
            return None

    def _update_download_cache(self, file_id):
        """Update the download cache with the new file ID."""
        try:
            if os.path.exists(self.config["cache_files"]["download_cache"]):
                with open(self.config["cache_files"]["download_cache"], "r") as cache:
                    lines = cache.readlines()
                    file_id = file_id + '\n'
                    if file_id not in lines:
                        lines.append(file_id)
                        lines = list(sorted(set(lines)))
                        with open(self.config["cache_files"]["download_cache"], "w") as cache_file:
                            cache_file.writelines(lines)
            else:
                with open(self.config["cache_files"]["download_cache"], "w") as cache:
                    cache.write(file_id + "\n")
        except Exception as e:
            self.logger.error(f"Error updating download cache: {str(e)}")

    def _get_disk_space(self, path):
        """Get disk space information for Windows."""
        if platform.system() == "Windows":
            import ctypes
            free_bytes = ctypes.c_ulonglong(0)
            total_bytes = ctypes.c_ulonglong(0)
            ctypes.windll.kernel32.GetDiskFreeSpaceExW(
                ctypes.c_wchar_p(path), None, ctypes.pointer(total_bytes), ctypes.pointer(free_bytes)
            )
            return (free_bytes.value / total_bytes.value) * 100
        else:
            stat = os.statvfs("/")
            total = stat.f_blocks * stat.f_frsize
            free = stat.f_bfree * stat.f_frsize
            percentage = float(free) / float(total) * 100
            return percentage


    def download(self, savepath=None):
        """Download files using monthly scheduling strategy with parallel downloads per month. All products downloaded to direction-specific slaves folders; master selection handled by _2_master_sel.py."""
        # savepath parameter is kept for compatibility but not used anymore
        # Products are downloaded directly to direction-specific folders (slaves_DESC, slaves_ASC)
        
        if not self.search_result:
            self._log_status("No products found to download")
            return False
        
        # Note: Incomplete downloads are now handled in the search phase
        # The search results already include products that need to be resumed
        
        # Now organize only the NEW products by months and apply monthly limits
        monthly_products = self._organize_by_months(self.search_result)
        
        # Get all filtered NEW products for downloading
        all_filtered_products = []
        for month_products in monthly_products.values():
            all_filtered_products.extend(month_products)
        
        if not all_filtered_products:
            self._log_status("No new products available after applying monthly limits")
            return False
        
        # Calculate total items to download
        total_items = len(all_filtered_products)
        
        # Thread-safe counters for parallel downloads (use mutable containers for nested function access)
        successful_downloads_lock = threading.Lock()
        successful_downloads_counter = {'count': 0}  # Use dict to allow modification in nested function
        failed_downloads_lock = threading.Lock()
        failed_downloads_list = []  # Use list that can be modified
        
        try:
            # Calculate total download size for progress tracking
            self.total_bytes = sum(self._get_expected_size(str(r.properties['fileID'])) or 0 for r in all_filtered_products)
            
            # Initialize progress bar
            with tqdm(total=self.total_bytes, unit='B', unit_scale=True, ncols=80,
                     bar_format='{desc}: {percentage:3.1f}%|{bar:20}| {n_fmt}/{total_fmt}',
                     desc="Downloading products by months (parallel)...", position=0, leave=True) as self.progress_bar:
                
                # Process months in parallel using ThreadPoolExecutor
                def download_month(month_key, month_products_list):
                    """Download products for a single month (thread-safe)."""
                    if not month_products_list:
                        with self.print_lock:
                            self._log_status(f"Month {month_key}: No products to download")
                        return month_key, [], []
                    
                    # Download products for this month
                    month_successful = self._download_products(month_products_list)
                    month_successful_count = len(month_successful)
                    
                    # Track failed downloads for this month
                    month_failed_list = []
                    successful_file_names = set(month_successful)
                    for result in month_products_list:
                        file_id = str(result.properties['fileID'])
                        file_name = file_id.split("-")[0] + ".zip"
                        if file_name not in successful_file_names:
                            month_failed_list.append(file_name)
                    
                    # Update counters thread-safely
                    with successful_downloads_lock:
                        successful_downloads_counter['count'] += month_successful_count
                        current_successful = successful_downloads_counter['count']
                    
                    with failed_downloads_lock:
                        failed_downloads_list.extend(month_failed_list)
                    
                    # Update download progress thread-safely
                    with self.print_lock:
                        percent = (current_successful / total_items * 100) if total_items > 0 else 0
                        print(f"PROGRESS:download:{current_successful}/{total_items}:{percent:.1f}")
                        
                        if month_successful_count == len(month_products_list):
                            self._log_status(f"Month {month_key}: All {month_successful_count}/{len(month_products_list)} products downloaded successfully")
                        elif month_successful_count > 0:
                            self._log_status(f"Month {month_key}: {month_successful_count}/{len(month_products_list)} products downloaded successfully ({len(month_failed_list)} failed)")
                        else:
                            self._log_status(f"Month {month_key}: No products downloaded successfully ({len(month_products_list)} failed)")
                    
                    return month_key, month_successful, month_failed_list
                
                # Use ThreadPoolExecutor to download months in parallel
                # Limit to max 4 concurrent months to avoid overwhelming the API/network
                max_workers = min(4, len(monthly_products))
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # Submit all month download tasks
                    future_to_month = {
                        executor.submit(download_month, month_key, month_products): month_key
                        for month_key, month_products in monthly_products.items()
                    }
                    
                    # Wait for all downloads to complete
                    for future in concurrent.futures.as_completed(future_to_month):
                        month_key = future_to_month[future]
                        try:
                            result_month_key, result_successful, result_failed = future.result()
                        except Exception as e:
                            with self.print_lock:
                                self._log_status(f"Month {month_key}: Exception during download: {str(e)}")
                                import traceback
                                traceback.print_exc()
            
            print("\n")  # Add a newline after progress bar completes
            
        finally:
            # Clean up any remaining resources
            pass
        
        # Get final counts after all threads complete
        successful_downloads = successful_downloads_counter['count']
        failed_downloads = failed_downloads_list
        
        # Verify all downloads are actually complete before reporting success
        self._log_status("=== Verifying all downloads are complete ===")
        verified_count = 0
        for result in all_filtered_products:
            file_id = str(result.properties['fileID'])
            file_name = file_id.split("-")[0] + ".zip"
            date_str = file_id[17:25]
            expected_size = self._get_expected_size(file_id)
            
            if expected_size:
                # Determine direction from search result
                product_direction = result.properties.get('flightDirection', '').upper()
                if not product_direction:
                    product_direction = "DESCENDING"  # Default fallback
                
                # Get direction-specific slaves folder
                _, slaves_folder = self._get_direction_folders(product_direction)
                file_path = os.path.join(slaves_folder, date_str, file_name)
                if os.path.exists(file_path):
                    is_complete, verification_msg = self._verify_download_completeness(file_path, expected_size)
                    if is_complete:
                        verified_count += 1
                    else:
                        if file_name not in failed_downloads:
                            failed_downloads.append(file_name)
                            self._log_status(f"Verification failed for {file_name}: {verification_msg}")
                else:
                    if file_name not in failed_downloads:
                        failed_downloads.append(file_name)
                        self._log_status(f"File not found: {file_name}")
        
        # Final status report - only success if ALL downloads completed
        download_success = (verified_count == total_items)
        
        if download_success:
            self._log_status(f"✓ All downloads completed successfully! ({verified_count}/{total_items} products verified)")
            return True
        else:
            failed_count = total_items - verified_count
            self._log_status(f"✗ Download incomplete: {verified_count}/{total_items} products downloaded successfully ({failed_count} failed)")
            if failed_downloads:
                self._log_status(f"Failed products: {', '.join(failed_downloads[:10])}" + 
                               (f" ... and {len(failed_downloads) - 10} more" if len(failed_downloads) > 10 else ""))
            return False

    def _is_file_incomplete(self, file_path):
        """Check if a file is incomplete based on size."""
        return float(os.path.getsize(file_path)) / 1024**3 <= 3.8

# Removed processing completion method - no longer needed

class SLC_Search:
    def __init__(self, max_date=None, download_on: list = [None, None], project_name="default"):
        super().__init__()
        
        # Read input file
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        with open(os.path.join(project_path, "in.json"), "r") as config_file:
            in_config = json.load(config_file)
            if in_config["TOKEN"] is None or in_config["TOKEN"] == "":
                self.token = None
                raise ValueError("TOKEN is not set")
            else:
                self.token = in_config["TOKEN"]

        # Define AOI
        self.AOI = f"POLYGON (({self.config['aoi_bbox']['lon_min']} {self.config['aoi_bbox']['lat_min']},{self.config['aoi_bbox']['lon_max']} {self.config['aoi_bbox']['lat_min']},{self.config['aoi_bbox']['lon_max']} {self.config['aoi_bbox']['lat_max']},{self.config['aoi_bbox']['lon_min']} {self.config['aoi_bbox']['lat_max']},{self.config['aoi_bbox']['lon_min']} {self.config['aoi_bbox']['lat_min']}))"
        
        self.logger = self._setup_logger()
        self.download_on = download_on
        self.start_date, self.end_date = self._determine_date_range()
        self.current_date = self.start_date
        self.final_results = []
        self.session = asf.ASFSession()
        self.session.auth_with_token(self.token)
        self.resume = False
        # Ensure max_date is at least 1
        if max_date is None or max_date < 1:
            self.max_date = 1
        else:
            self.max_date = max_date
        
        # Read MAX_PERP from in.json
        if in_config["MAX_PERP"] is None:
            self.max_perp = 150.0  # Default value
        else:
            self.max_perp = float(in_config["MAX_PERP"])
        
        # Track existing data by month
        self.monthly_data = {}
        
        # Get base data folder path
        data_folder = self.config["project_definition"]["data_folder"]
        
        # Check new folder structure: data/master/DESCENDING, data/master/ASCENDING, data/slaves/DESCENDING, data/slaves/ASCENDING
        master_desc_folder = os.path.join(data_folder, "master", "DESCENDING")
        master_asc_folder = os.path.join(data_folder, "master", "ASCENDING")
        slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
        slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
        
        # Get list of already processed images from direction-specific folders
        for master_folder in [master_desc_folder, master_asc_folder]:
            if os.path.exists(master_folder):
                for folder in os.listdir(master_folder):
                    date = self._extract_date_from_name(folder)
                    if date:
                        month_key = date[0:6]  # YYYYMM
                        if month_key not in self.monthly_data:
                            self.monthly_data[month_key] = {'processed': [], 'incomplete': []}
                        if date not in self.monthly_data[month_key]['processed']:
                            self.monthly_data[month_key]['processed'].append(date)
                
        for slaves_folder in [slaves_desc_folder, slaves_asc_folder]:
            if os.path.exists(slaves_folder):
                for folder in os.listdir(slaves_folder):
                    date = self._extract_date_from_name(folder)
                    if date:
                        month_key = date[0:6]  # YYYYMM
                        if month_key not in self.monthly_data:
                            self.monthly_data[month_key] = {'processed': [], 'incomplete': []}
                        if date not in self.monthly_data[month_key]['processed']:
                            self.monthly_data[month_key]['processed'].append(date)

    def _setup_logger(self):
        """Set up logging."""
        log_file = f"./logs/log_{datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}.txt"
        os.makedirs("./logs", exist_ok=True)
        logging.basicConfig(filename=log_file, format="%(asctime)s %(message)s", filemode="w")
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        return logger

    def _determine_date_range(self):
        """Determine the search date range."""
        time.sleep(1)
        
        # If download_on is specified, use those dates
        if self.download_on[0] is not None or self.download_on[1] is not None:
            start_date = None
            end_date = None
            
            if self.download_on[0] is not None:
                start_date = datetime.strptime(self.download_on[0], "%Y%m%d")
            if self.download_on[1] is not None:
                end_date = datetime.strptime(self.download_on[1], "%Y%m%d")
                
            # If only one date is provided, use appropriate default for the other
            if start_date is None:
                start_date = datetime(2014, 10, 1)  # Default start date
            if end_date is None:
                end_date = datetime.now()  # Default end date
                
            self.logger.info(f"-> Using specified date range: {start_date.strftime('%d/%m/%Y')} to {end_date.strftime('%d/%m/%Y')}")
            return start_date, end_date
            
        # If no download_on specified, always search from beginning
        start_date = datetime(2014, 10, 1)
        end_date = datetime.now()
        self.logger.info(f"-> Searching full date range: {start_date.strftime('%d/%m/%Y')} to {end_date.strftime('%d/%m/%Y')}")
        return start_date, end_date

    def _determine_best_overlap(self, results):
        best = []
        for result in results:
            coordinates = result.geometry["coordinates"][0]
            points = [Point(f[0], f[1]) for f in coordinates]
            polygon = Polygon(points)
            if polygon.intersects(from_wkt(self.AOI)):
                best.append(result)
        self.logger.info(f"-> Found {len(best)} useable products")
        return best

    @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=4, max=60))
    def _safe_search(self, **kwargs):
        """Wrapper for asf.search with retry logic"""
        try:
            return asf.search(**kwargs)
        except ASFSearch5xxError as e:
            self.logger.warning(f"ASF Search API error: {str(e)}. Retrying...")
            raise  # This will trigger the retry
        except Exception as e:
            self.logger.error(f"Unexpected error during ASF search: {str(e)}")
            raise

    def _filter_by_perpendicular_baseline(self, results):
        """
        Filter products by perpendicular baseline using stack_from_id.
        Forms SBAS network by checking each product as reference.
        Returns list of result objects that pass the filter.
        """
        if not results:
            return set()
        
        self.logger.info(f"Filtering {len(results)} products by perpendicular baseline (MAX_PERP={self.max_perp})")
        
        # Collect all products that pass the filter
        valid_products = set()
        failed_products = []
        
        for idx, result in enumerate(results):
            try:
                file_id = result.properties['fileID']
                
                # Get stack for this product
                try:
                    stack_data = asf.stack_from_id(file_id).geojson()
                except Exception as e:
                    self.logger.warning(f"Failed to get stack for {file_id}: {str(e)}")
                    failed_products.append(file_id)
                    continue
                
                # Convert to GeoDataFrame
                try:
                    gdf = gpd.GeoDataFrame.from_features(stack_data["features"], crs="EPSG:4326")
                except Exception as e:
                    self.logger.warning(f"Failed to convert stack to GeoDataFrame for {file_id}: {str(e)}")
                    failed_products.append(file_id)
                    continue
                
                # Filter by perpendicular baseline
                if 'perpendicularBaseline' in gdf.columns:
                    filtered_gdf = gdf.loc[abs(gdf['perpendicularBaseline']) <= self.max_perp]
                    
                    # Collect all fileIDs from filtered stack
                    for _, row in filtered_gdf.iterrows():
                        if 'fileID' in row and row['fileID']:
                            valid_products.add(row['fileID'])
                else:
                    # If no perpendicularBaseline column, include the reference product itself
                    self.logger.warning(f"No perpendicularBaseline column found for {file_id}, including reference product")
                    valid_products.add(file_id)
                
                # Log progress periodically
                if (idx + 1) % 10 == 0:
                    self.logger.info(f"Processed {idx + 1}/{len(results)} products for baseline filtering")
                    
            except Exception as e:
                self.logger.error(f"Error processing {result.properties.get('fileID', 'unknown')} for baseline filtering: {str(e)}")
                failed_products.append(result.properties.get('fileID', 'unknown'))
                continue
        
        # Filter results to only include valid products
        filtered_results = []
        for result in results:
            file_id = result.properties['fileID']
            if file_id in valid_products:
                filtered_results.append(result)
        
        self.logger.info(f"Baseline filtering complete: {len(results)} -> {len(filtered_results)} products (failed: {len(failed_products)})")
        if failed_products:
            self.logger.warning(f"Products that failed baseline filtering: {failed_products[:10]}")  # Log first 10
        
        return filtered_results

    def _get_monthly_count(self, month_key):
        """Get total count of images for a month (processed + incomplete)."""
        if month_key not in self.monthly_data:
            return 0
        return len(self.monthly_data[month_key]['processed']) + len(self.monthly_data[month_key]['incomplete'])

    def _is_file_incomplete(self, file_path):
        """Check if a file is incomplete based on size."""
        return float(os.path.getsize(file_path)) / 1024**3 <= 3.8

    def _filter_monthly_results(self, results):
        """Filter results based on existing data and max_date per month."""
        filtered_results = []
        monthly_counts = {month: self._get_monthly_count(month) for month in self.monthly_data.keys()}
        max_date = self.max_date if self.max_date and self.max_date > 0 and self.max_date != None else 1
        # Handle new downloads, respecting max_date
        for result in results:
            month_key = result.properties['fileID'][17:23]
            if month_key not in monthly_counts:
                monthly_counts[month_key] = 0
            # Skip if we already have max_date images for this month
            if monthly_counts[month_key] >= max_date:
                continue
            # Skip if already processed
            if month_key in self.monthly_data and date in self.monthly_data[month_key]['processed']:
                continue
            # Skip if already in filtered results
            if result in filtered_results:
                continue
            filtered_results.append(result)
            monthly_counts[month_key] += 1
        return filtered_results

    def _get_incomplete_products(self):
        """Get list of incomplete products from master and slaves folders (.tmp files)."""
        incomplete_products = []
        
        # Scan direction-specific master folders for .tmp files
        data_folder = self.config["project_definition"]["data_folder"]
        master_desc_folder = os.path.join(data_folder, "master", "DESCENDING")
        master_asc_folder = os.path.join(data_folder, "master", "ASCENDING")
        
        for master_folder in [master_desc_folder, master_asc_folder]:
            if os.path.exists(master_folder):
                for date_folder in os.listdir(master_folder):
                    date_path = os.path.join(master_folder, date_folder)
                    if os.path.isdir(date_path):
                        for file in os.listdir(date_path):
                            if file.endswith('.tmp'):
                                file_id = file.replace('.tmp', '')
                                date = self._extract_date_from_name(date_folder)
                                incomplete_products.append({
                                    'file_id': file_id,
                                    'date': date,
                                    'path': os.path.join(date_path, file),
                                    'type': 'master'
                                })
        
        # Scan direction-specific slaves folders for .tmp files
        slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
        slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
        
        for slaves_folder in [slaves_desc_folder, slaves_asc_folder]:
            if os.path.exists(slaves_folder):
                for date_folder in os.listdir(slaves_folder):
                    date_path = os.path.join(slaves_folder, date_folder)
                    if os.path.isdir(date_path):
                        for file in os.listdir(date_path):
                            if file.endswith('.tmp'):
                                file_id = file.replace('.tmp', '')
                                date = self._extract_date_from_name(date_folder)
                                incomplete_products.append({
                                    'file_id': file_id,
                                    'date': date,
                                    'path': os.path.join(date_path, file),
                                    'type': 'slave'
                                })
        
        self.logger.info(f"Found {len(incomplete_products)} incomplete products across master and slaves folders")
        return incomplete_products

    def _scan_for_tmp_files(self):
        """Scan master and slaves folders for .tmp files that need to be resumed."""
        tmp_products = []
        
        # Get base data folder path
        data_folder = self.config["project_definition"]["data_folder"]
        
        # Scan direction-specific master folders for .tmp files
        master_desc_folder = os.path.join(data_folder, "master", "DESCENDING")
        master_asc_folder = os.path.join(data_folder, "master", "ASCENDING")
        
        for master_folder in [master_desc_folder, master_asc_folder]:
            if os.path.exists(master_folder):
                for date_folder in os.listdir(master_folder):
                    date_path = os.path.join(master_folder, date_folder)
                    if os.path.isdir(date_path):
                        for file in os.listdir(date_path):
                            if file.endswith('.tmp'):
                                file_id = file.replace('.tmp', '')
                                tmp_products.append({
                                    'file_id': file_id,
                                    'date': date_folder,
                                    'path': os.path.join(date_path, file),
                                    'type': 'master'
                                })
                                self.logger.info(f"Found .tmp file in master folder: {file}")
        
        # Scan direction-specific slaves folders for .tmp files
        slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
        slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
        
        for slaves_folder in [slaves_desc_folder, slaves_asc_folder]:
            if os.path.exists(slaves_folder):
                for date_folder in os.listdir(slaves_folder):
                    date_path = os.path.join(slaves_folder, date_folder)
                    if os.path.isdir(date_path):
                        for file in os.listdir(date_path):
                            if file.endswith('.tmp'):
                                file_id = file.replace('.tmp', '')
                                tmp_products.append({
                                    'file_id': file_id,
                                    'date': date_folder,
                                    'path': os.path.join(date_path, file),
                                    'type': 'slave'
                                })
                                self.logger.info(f"Found .tmp file in slaves folder: {file}")
        
        self.logger.info(f"Found {len(tmp_products)} .tmp files to resume")
        return tmp_products

    def _extract_date_from_name(self, name):
        """Extract date from folder or file name. Returns None if no valid date found."""
        import re
        
        # Try to find 8-digit date pattern (YYYYMMDD)
        date_match = re.search(r'(\d{8})', name)
        if date_match:
            date_str = date_match.group(1)
            # Validate that it's a reasonable date
            try:
                datetime.strptime(date_str, "%Y%m%d")
                return date_str
            except ValueError:
                pass
        
        # Try to find 6-digit month pattern (YYYYMM) and assume first day
        month_match = re.search(r'(\d{6})', name)
        if month_match:
            month_str = month_match.group(1)
            try:
                # Validate month and create first day of month
                datetime.strptime(month_str + "01", "%Y%m%d")
                return month_str + "01"
            except ValueError:
                pass
        
        return None

    def _debug_folder_contents(self):
        """Debug function to show what's in the folders."""
        print(f"-> Debug: Folder contents:")
        
        # Check master folder
        master_folder = self.config["project_definition"]["master_folder"]
        if os.path.exists(master_folder):
            contents = os.listdir(master_folder)
            print(f"  Master folder ({master_folder}): {len(contents)} items")
            for item in contents[:10]:  # Show first 10 items
                date = self._extract_date_from_name(item)
                print(f"    {item} -> date: {date}")
            if len(contents) > 10:
                print(f"    ... and {len(contents) - 10} more items")
        else:
            print(f"  Master folder does not exist: {master_folder}")
        
        # Check slaves folder
        slaves_folder = self.config["project_definition"]["slaves_folder"]
        if os.path.exists(slaves_folder):
            contents = os.listdir(slaves_folder)
            print(f"  Slaves folder ({slaves_folder}): {len(contents)} items")
            for item in contents[:10]:  # Show first 10 items
                date = self._extract_date_from_name(item)
                print(f"    {item} -> date: {date}")
            if len(contents) > 10:
                print(f"    ... and {len(contents) - 10} more items")
        else:
            print(f"  Slaves folder does not exist: {slaves_folder}")

    def _get_processed_products(self):
        """Get list of already processed products from master and slaves folders (excluding .tmp files).
        Returns a dict mapping (date, direction) tuples to True if processed."""
        processed_products = {}  # {(date, direction): True}
        processed_dates_set = set()  # Keep for backward compatibility
        
        # Get base data folder path
        data_folder = self.config["project_definition"]["data_folder"]
        
        # Check direction-specific master folders (only include dates without .tmp files)
        master_desc_folder = os.path.join(data_folder, "master", "DESCENDING")
        master_asc_folder = os.path.join(data_folder, "master", "ASCENDING")
        
        for master_folder, direction in [(master_desc_folder, "DESCENDING"), (master_asc_folder, "ASCENDING")]:
            if os.path.exists(master_folder):
                for folder in os.listdir(master_folder):
                    date = self._extract_date_from_name(folder)
                    if date:
                        # Check if this date folder has any .tmp files
                        date_path = os.path.join(master_folder, folder)
                        if os.path.isdir(date_path):
                            has_tmp_files = any(f.endswith('.tmp') for f in os.listdir(date_path))
                            if not has_tmp_files:
                                processed_products[(date, direction)] = True
                                processed_dates_set.add(date)
            
        # Check direction-specific slaves folders (only include dates without .tmp files)
        slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
        slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
        
        for slaves_folder, direction in [(slaves_desc_folder, "DESCENDING"), (slaves_asc_folder, "ASCENDING")]:
            if os.path.exists(slaves_folder):
                for folder in os.listdir(slaves_folder):
                    date = self._extract_date_from_name(folder)
                    if date:
                        # Check if this date folder has any .tmp files
                        date_path = os.path.join(slaves_folder, folder)
                        if os.path.isdir(date_path):
                            has_tmp_files = any(f.endswith('.tmp') for f in os.listdir(date_path))
                            if not has_tmp_files:
                                processed_products[(date, direction)] = True
                                processed_dates_set.add(date)
        
        self.logger.info(f"Found {len(processed_dates_set)} processed dates across all directions: {sorted(processed_dates_set)}")
        # Return both the direction-specific dict and the date set for backward compatibility
        return processed_products, processed_dates_set

    def _analyze_missing_products(self, search_results, processed_products_dict):
        """Analyze what products are missing and what needs to be downloaded.
        processed_products_dict is a dict mapping (date, direction) tuples to True if processed."""
        print(f"-> Analyzing missing products...")
        
        # Track missing products by (date, direction) combination
        missing_date_direction = set()  # Set of (date, direction) tuples
        
        for result in search_results:
            fileid = result.properties['fileID']
            date = fileid[17:25]
            direction = result.properties.get('flightDirection', '').upper()
            if not direction:
                direction = "DESCENDING"  # Default fallback
            
            # Check if this specific (date, direction) combination is processed
            if (date, direction) not in processed_products_dict:
                missing_date_direction.add((date, direction))
            else:
                # Even if marked as processed, check if it's actually complete
                data_folder = self.config["project_definition"]["data_folder"]
                if direction == "DESCENDING":
                    master_folder = os.path.join(data_folder, "master", "DESCENDING")
                    slaves_folder = os.path.join(data_folder, "slaves", "DESCENDING")
                else:
                    master_folder = os.path.join(data_folder, "master", "ASCENDING")
                    slaves_folder = os.path.join(data_folder, "slaves", "ASCENDING")
                
                master_complete = False
                slave_complete = False
                
                # Check master folder
                if os.path.exists(master_folder):
                    for folder in os.listdir(master_folder):
                        if self._extract_date_from_name(folder) == date:
                            date_path = os.path.join(master_folder, folder)
                            if os.path.isdir(date_path):
                                has_tmp_files = any(f.endswith('.tmp') for f in os.listdir(date_path))
                                if not has_tmp_files:
                                    master_complete = True
                            break
                
                # Check slaves folder
                if os.path.exists(slaves_folder):
                    for folder in os.listdir(slaves_folder):
                        if self._extract_date_from_name(folder) == date:
                            date_path = os.path.join(slaves_folder, folder)
                            if os.path.isdir(date_path):
                                has_tmp_files = any(f.endswith('.tmp') for f in os.listdir(date_path))
                                if not has_tmp_files:
                                    slave_complete = True
                            break
                
                # If not complete, mark as missing
                if not master_complete and not slave_complete:
                    missing_date_direction.add((date, direction))
                    print(f"    Warning: {direction} {date} marked as processed but has .tmp files or is incomplete!")
        
        # Convert to set of dates (for backward compatibility with filtering logic)
        missing_dates = set(date for date, direction in missing_date_direction)
        
        # Debug output
        missing_by_direction = {}
        for date, direction in missing_date_direction:
            if direction not in missing_by_direction:
                missing_by_direction[direction] = []
            missing_by_direction[direction].append(date)
        
        for direction, dates in missing_by_direction.items():
            print(f"   Missing {direction} products: {len(dates)} dates - {sorted(dates)}")
        
        return missing_dates

    def _search_for_product(self, date):
        """Search for a specific product by date. If direction is not specified, searches both DESCENDING and ASCENDING."""
        try:
            search_date = datetime.strptime(date, "%Y%m%d")
            
            # Get direction and determine which directions to search
            direction = self.config["search_parameters"].get("direction")
            directions_to_search = []
            
            if direction and direction.strip():
                # Search only the specified direction
                directions_to_search = [direction.strip().upper()]
            else:
                # Search both directions if not specified
                directions_to_search = ["DESCENDING", "ASCENDING"]
            
            all_results = []
            
            for search_direction in directions_to_search:
                # Get appropriate frame for this direction
                frame_to_use = None
                if search_direction == "DESCENDING":
                    frame_to_use = self.config["search_parameters"].get("frame_desc")
                elif search_direction == "ASCENDING":
                    frame_to_use = self.config["search_parameters"].get("frame_asc")
                
                # Fallback to regular frame if direction-specific frames not set
                if frame_to_use is None:
                    frame_to_use = self.config["search_parameters"].get("frame")
                
                if frame_to_use is None:
                    self.logger.error(f"No frame number available for {search_direction} search")
                    continue
                
                # Build search parameters
                search_params = {
                    "platform": ["Sentinel-1A", "Sentinel-1C"],
                    "processingLevel": "SLC",
                    "intersectsWith": self.AOI,
                    "frame": int(frame_to_use),
                    "start": search_date - timedelta(days=1),
                    "end": search_date + timedelta(days=1),
                    "flightDirection": search_direction
                }
                
                results = self._safe_search(**search_params)
                direction_results = self._determine_best_overlap(results)
                all_results.extend(direction_results)
            
            return all_results
        except Exception as e:
            self.logger.error(f"Error searching for date {date}: {str(e)}")
            return []

    def search(self):
        """
        Perform search in steps:
        1. Scan for .tmp files in master and slaves folders
        2. Search for those .tmp products using single search with date expansion
        3. Search for all products in time range
        4. Analyze what's actually missing by checking both master and slaves folders
        5. Filter results based on actual missing products
        6. Return final download list
        """
        # Debug: Show folder contents
        # self._debug_folder_contents()
        
        # Step 1: Scan for .tmp files in master and slaves folders
        tmp_products = self._scan_for_tmp_files()
        tmp_dates = set(p['date'] for p in tmp_products if p['date'])
        
        # Step 2: Search for .tmp products using single search with date expansion
        tmp_results = []
        for product in tmp_products:
            if not product['date']:
                continue
            # Only include .tmp products within the download_on range if specified
            if self.download_on[0] is not None and product['date'] < self.download_on[0]:
                continue
            if self.download_on[1] is not None and product['date'] > self.download_on[1]:
                continue
            results = self._search_for_product(product['date'])
            for result in results:
                if result.properties['fileID'] == product['file_id']:
                    tmp_results.append(result)
                    break
        
        self.logger.info(f"Found {len(tmp_results)} matching products for .tmp files")
        
        # Step 3: Get incomplete products from master and slaves folders (.tmp files)
        incomplete_products = self._get_incomplete_products()
        incomplete_dates = set(p['date'] for p in incomplete_products if p['date'])
        
        # Step 4: Get already processed products (returns both dict and set for compatibility)
        processed_products_dict, processed_dates = self._get_processed_products()
        
        # Step 5: Search for incomplete products (.tmp files) that need to be resumed
        incomplete_results = []
        for product in incomplete_products:
            if not product['date']:
                continue
            # Only include incomplete products within the download_on range if specified
            if self.download_on[0] is not None and product['date'] < self.download_on[0]:
                continue
            if self.download_on[1] is not None and product['date'] > self.download_on[1]:
                continue
            results = self._search_for_product(product['date'])
            for result in results:
                if result.properties['fileID'].startswith(product['file_id']):
                    incomplete_results.append(result)
                    break
        
        self.logger.info(f"Found {len(incomplete_results)} matching products for incomplete downloads")
        
        # Step 4: Search for all products in time range (search DESCENDING first, then ASCENDING)
        all_results = []
        print(f"-> Searching for products from {self.start_date.strftime('%d/%m/%Y')} to {self.end_date.strftime('%d/%m/%Y')}")
        
        # Check if direction is specified in config
        config_direction = self.config["search_parameters"].get("direction")
        
        # Search directions separately: DESCENDING first, then ASCENDING
        directions_to_search = []
        if config_direction and config_direction.strip():
            # If direction is specified, only search that direction
            directions_to_search = [config_direction.strip().upper()]
            self.logger.info(f"Searching for {config_direction} direction only")
        else:
            # Search both directions separately
            directions_to_search = ["DESCENDING", "ASCENDING"]
            self.logger.info("Searching for both ASCENDING and DESCENDING directions separately")
        
        for direction in directions_to_search:
            try:
                self.logger.info(f"Searching for {direction} products in date range: {self.start_date.strftime('%d/%m/%Y')} to {self.end_date.strftime('%d/%m/%Y')}")
                
                # Get the appropriate frame number for this direction
                # Check if frame_desc and frame_asc are specified (for dual-frame mode)
                frame_to_use = None
                if direction.upper() == "DESCENDING":
                    frame_to_use = self.config["search_parameters"].get("frame_desc")
                elif direction.upper() == "ASCENDING":
                    frame_to_use = self.config["search_parameters"].get("frame_asc")
                
                # Fallback to regular frame if direction-specific frames not set
                if frame_to_use is None:
                    frame_to_use = self.config["search_parameters"].get("frame")
                
                if frame_to_use is None:
                    self.logger.error(f"No frame number specified for {direction} direction")
                    continue
                
                self.logger.info(f"Using frame {frame_to_use} for {direction} direction")
                
                # Build search parameters
                search_params = {
                    "platform": ["Sentinel-1A", "Sentinel-1C"],
                    "processingLevel": "SLC",
                    "intersectsWith": self.AOI,
                    "frame": int(frame_to_use),
                    "start": self.start_date,
                    "end": self.end_date,
                    "flightDirection": direction
                }
                results = self._safe_search(**search_params)
                direction_results = self._determine_best_overlap(results)
                all_results.extend(direction_results)
                self.logger.info(f"Found {len(direction_results)} {direction} products in date range")
            except Exception as e:
                self.logger.error(f"Error during search for {direction}: {str(e)}")
                continue
        
        self.logger.info(f"Found total {len(all_results)} products in date range")
        
        # Step 4.5: Filter by perpendicular baseline (before monthly filtering)
        if all_results:
            print(f"-> Filtering products by perpendicular baseline (MAX_PERP={self.max_perp})")
            all_results = self._filter_by_perpendicular_baseline(all_results)
            self.logger.info(f"After baseline filtering: {len(all_results)} products remain")
        
        # Step 5: Analyze what's actually missing (using direction-specific tracking)
        missing_dates = self._analyze_missing_products(all_results, processed_products_dict)
        
        # Step 6: Filter results
        scheduled_fileids = set()
        final_results = []
        
        # Track monthly counts per direction for limit checking
        # Format: {month_key: {'DESCENDING': count, 'ASCENDING': count}}
        monthly_direction_counts = {}
        
        # First add .tmp file products that need to be resumed
        for result in tmp_results:
            fileid = result.properties['fileID']
            if fileid not in scheduled_fileids:
                date = fileid[17:25]
                month_key = date[0:6]
                product_direction = result.properties.get('flightDirection', '').upper()
                if not product_direction:
                    product_direction = "DESCENDING"
                
                # Count this product for monthly limit
                if month_key not in monthly_direction_counts:
                    monthly_direction_counts[month_key] = {'DESCENDING': 0, 'ASCENDING': 0}
                monthly_direction_counts[month_key][product_direction] += 1
                
                final_results.append(result)
                scheduled_fileids.add(fileid)
        
        # Then add incomplete products (.tmp files) that need to be resumed
        for result in incomplete_results:
            fileid = result.properties['fileID']
            if fileid not in scheduled_fileids:
                date = fileid[17:25]
                month_key = date[0:6]
                product_direction = result.properties.get('flightDirection', '').upper()
                if not product_direction:
                    product_direction = "DESCENDING"
                
                # Count this product for monthly limit
                if month_key not in monthly_direction_counts:
                    monthly_direction_counts[month_key] = {'DESCENDING': 0, 'ASCENDING': 0}
                monthly_direction_counts[month_key][product_direction] += 1
                
                final_results.append(result)
                scheduled_fileids.add(fileid)
        
        # Then add all products that are actually missing
        for result in all_results:
            fileid = result.properties['fileID']
            date = fileid[17:25]
            
            # Skip if already scheduled for download
            if fileid in scheduled_fileids:
                continue
                
            # Only add if the date is actually missing
            if date not in missing_dates:
                continue
            
            # Get direction for this product
            product_direction = result.properties.get('flightDirection', '').upper()
            if not product_direction:
                product_direction = "DESCENDING"  # Default fallback
                
            # Apply monthly limit filter PER DIRECTION
            month_key = date[0:6]
            
            # Initialize monthly direction counts if needed
            if month_key not in monthly_direction_counts:
                monthly_direction_counts[month_key] = {'DESCENDING': 0, 'ASCENDING': 0}
            
            # Count existing processed products for this direction in this month
            existing_count = 0
            if month_key in self.monthly_data:
                for existing_date in self.monthly_data[month_key]['processed']:
                    if (existing_date, product_direction) in processed_products_dict:
                        existing_count += 1
            
            # Count already scheduled products for this direction in this month
            scheduled_count = monthly_direction_counts[month_key][product_direction]
            
            # Total count = existing + already scheduled
            total_count = existing_count + scheduled_count
            
            if total_count >= self.max_date:
                continue
            
            final_results.append(result)
            scheduled_fileids.add(fileid)
            monthly_direction_counts[month_key][product_direction] += 1
            
            if month_key not in self.monthly_data:
                self.monthly_data[month_key] = {'processed': [], 'incomplete': []}
            self.monthly_data[month_key]['incomplete'].append(date)
        
        # Step 7: Update lake data
        try:
            with open(self.config["search_parameters"]["datalake"], "r") as file:
                lake_data = json.load(file)
        except (FileNotFoundError, json.JSONDecodeError):
            lake_data = []
            
        for result in final_results:
            if not result in lake_data:
                lake_data.append(result.geojson())
                
        with open(self.config["search_parameters"]["datalake"], 'w') as file:
            json.dump(lake_data, file, indent=4)
        
        # Final summary
        missing_products = len([r for r in final_results if r not in tmp_results and r not in incomplete_results])
        search_range_str = "full date range" if self.download_on[0] is None and self.download_on[1] is None else f"specified range {self.start_date.strftime('%Y%m%d')} to {self.end_date.strftime('%Y%m%d')}"
        
        # Debug: Show what was filtered out
        # print(f"-> Search filtering debug:")
        # print(f"  - Total search results: {len(all_results)}")
        # print(f"  - Already processed dates: {sorted(processed_dates)}")
        # print(f"  - Actually missing dates: {sorted(missing_dates)}")
        # print(f"  - Monthly data limits: {self.max_date} per month")
        
        summary = f"""
            Search Results Summary ({search_range_str}):
            - .tmp files found: {len(tmp_products)}
            - Matching products for .tmp files: {len(tmp_results)}
            - Incomplete products found: {len(incomplete_products)}
            - Matching products for incomplete: {len(incomplete_results)}
            - Total products in date range: {len(all_results)}
            - Actually missing dates: {len(missing_dates)}
            - Missing products found: {missing_products}
            - Final products to download: {len(final_results)}
            * Resume .tmp files: {len(tmp_results)}
            * Resume incomplete: {len(incomplete_results)}
            * New downloads: {missing_products}
            """
        # print(summary)
        self.logger.info(summary)
        
        return list(sorted(final_results, key=lambda x: int(x.geojson()["properties"]["fileID"][17:25])))

if __name__ == "__main__":
    search = SLC_Search(2, ["20240101", None], "maychai")
    results = search.search()
    print(results)