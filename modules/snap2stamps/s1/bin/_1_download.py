#type:ignore
import concurrent.futures
import glob
import json
import logging
import os
import sys
import subprocess
import threading
import time
import shutil
import stat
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

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)

from config.parser import ConfigParser

class Download:
    def __init__(self, search_result, download_on: list = [None, None], project_name="default"):
        super().__init__()
        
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
        max_date = in_config.get('search', {}).get('max_date') if in_config.get('search') else None
        if max_date is None:
            max_date = in_config.get('MAX_DATE')
        self.max_date = max_date if max_date is not None else 2
        
        # Initialize monthly data tracking
        self.monthly_data = {}
        self.download_status = {}  # Track download status for each file
        
        self.print_lock = threading.Lock()  # Ensure thread-safe printing
        self.download_semaphore = threading.Semaphore(4)  # Limit to 4 concurrent downloads
        self.split_counter = 0
        self.split_lock = threading.Lock()  # Serialize interim splitting
        self.disk_pressure_lock = threading.Lock()  # One thread handles low-disk at a time

        # Build size cache from search results — avoids re-reading datalake.json per file
        self._size_cache = {
            str(r.properties['fileID']): r.properties.get('bytes')
            for r in self.search_result
            if r.properties.get('bytes') is not None
        }
        self._datalake_cache = None  # Lazy-loaded fallback for IDs not in search results
        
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

        # Setup ImageryDB if imagery root_folder is configured in imagery section
        self.imagery_root = (self.config.get('imagery', {}).get('root_folder') or '').strip()
        self.frame = self.config.get('search_parameters', {}).get('frame')
        self.idb = None
        if self.imagery_root:
            from modules.utils.imagery_db import ImageryDB
            self.idb = ImageryDB(self.imagery_root, project_name=project_name)
        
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

    def _get_download_folder(self, direction: str, date_str: str) -> str:
        """Return the local data/slaves folder where a product is downloaded.

        Always returns the local data/slaves/DIRECTION/DATE/ path.
        Downloads always go to data/ first; copying to imagery_root happens
        only after successful splitting.
        """
        _, slaves_folder = self._get_direction_folders(direction)
        return os.path.join(slaves_folder, date_str)

    def _is_local_date_complete(self, subfolder_path):
        """Check if a local date folder has complete data (split output or complete ZIP)."""
        try:
            files = os.listdir(subfolder_path)
        except Exception:
            return False
        # Fully split (.dim + .data) → complete
        has_dim = any(f.endswith('.dim') for f in files)
        has_data = any(f.endswith('.data') for f in files)
        if has_dim and has_data:
            return True
        # Complete ZIP (> 1 GB) → downloaded and awaiting split
        for f in files:
            if f.endswith('.zip'):
                fpath = os.path.join(subfolder_path, f)
                if os.path.isfile(fpath) and os.path.getsize(fpath) > 1 * 1024 * 1024 * 1024:
                    return True
        return False

    def _initialize_monthly_data(self):
        """Initialize monthly data tracking from existing processed data, organized by direction."""
        for master_folder, slaves_folder in [
            (self.master_desc_folder, self.slaves_desc_folder),
            (self.master_asc_folder, self.slaves_asc_folder)
        ]:
            # Master folder: track by existence (master date = already selected)
            if os.path.exists(master_folder):
                for folder in os.listdir(master_folder):
                    date = self._extract_date_from_name(folder)
                    if date:
                        month_key = date[0:6]
                        if month_key not in self.monthly_data:
                            self.monthly_data[month_key] = {'processed': [], 'incomplete': []}
                        if date not in self.monthly_data[month_key]['processed']:
                            self.monthly_data[month_key]['processed'].append(date)

            # Slaves folder: verify actual file completeness regardless of imagery_root setting
            if os.path.exists(slaves_folder):
                for subfolder in os.listdir(slaves_folder):
                    date = self._extract_date_from_name(subfolder)
                    if not date:
                        continue
                    month_key = date[0:6]
                    if month_key not in self.monthly_data:
                        self.monthly_data[month_key] = {'processed': [], 'incomplete': []}

                    # Always verify actual content — empty or partial folders are NOT counted
                    # as processed, even when imagery_root is configured.
                    # (The imagery_root scan below will add dates that are truly archived there.)
                    subfolder_path = os.path.join(slaves_folder, subfolder)
                    if os.path.isdir(subfolder_path) and self._is_local_date_complete(subfolder_path):
                        if date not in self.monthly_data[month_key]['processed']:
                            self.monthly_data[month_key]['processed'].append(date)
                    # else: empty folder / partial ZIP / .tmp only → not counted,
                    # so _organize_by_months will include it in the main download queue

        # Also scan imagery_root so already-archived data is not re-downloaded
        if self.imagery_root and os.path.exists(self.imagery_root):
            for root, dirs, files in os.walk(self.imagery_root):
                for f in files:
                    if f.endswith('.zip') or f.endswith('.dim'):
                        date = self._extract_date_from_name(f) or self._extract_date_from_name(root)
                        if date:
                            month_key = date[0:6]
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
        """Return expected file size. Uses in-memory cache built from search results;
        falls back to datalake.json (loaded once) for IDs not in the search batch."""
        # Fast path: size from initial ASF search results
        if file_id in self._size_cache:
            return self._size_cache[file_id]
        # Slow path: read datalake.json once and cache it
        if self._datalake_cache is None:
            try:
                with open(self.config["search_parameters"]["datalake"], "r") as f:
                    self._datalake_cache = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError) as e:
                self.logger.error(f"Error reading datalake: {str(e)}")
                self._datalake_cache = []
        for entry in self._datalake_cache:
            if isinstance(entry, dict) and "properties" in entry:
                props = entry["properties"]
                if isinstance(props, dict) and props.get("fileID") == file_id:
                    size = props.get("bytes")
                    self._size_cache[file_id] = size  # Cache for next call
                    return size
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

    def _force_remove_file(self, path: str):
        """Remove a single file, chmod-ing it first if PermissionError (Windows)."""
        try:
            os.remove(path)
        except PermissionError:
            try:
                os.chmod(path, stat.S_IWRITE)
                os.remove(path)
            except Exception as e:
                self._log_status(f"Warning: Could not remove file {path}: {e}")
        except FileNotFoundError:
            pass
        except Exception as e:
            self._log_status(f"Warning: Could not remove file {path}: {e}")

    def _force_rmtree(self, path: str):
        """Remove a directory tree, handling Windows read-only/locked files."""
        def _on_error(func, fpath, exc_info):
            try:
                os.chmod(fpath, stat.S_IWRITE)
                func(fpath)
            except Exception:
                pass
        try:
            shutil.rmtree(path, onerror=_on_error)
        except Exception as e:
            self._log_status(f"Warning: Could not remove folder {path}: {e}")

    def _copy_to_imagery_root(self, local_path: str, file_name: str, direction: str, date_str: str):
        """Copy a downloaded file from local data folder to imagery_root canonical path,
        then delete the local copy to free disk space."""
        if not self.idb:
            return
        try:
            imagery_paths = self.idb.build_paths(self.project_name, direction, self.frame, None, date_str)
            dest_dir = imagery_paths['base_dir']
            dest_path = os.path.join(dest_dir, file_name)
            if os.path.exists(dest_path) and os.path.getsize(dest_path) == os.path.getsize(local_path):
                # Already in imagery_root — just remove local copy
                self._force_remove_file(local_path)
                return
            os.makedirs(dest_dir, exist_ok=True)
            self._log_status(f"Copying {file_name} to imagery_root: {dest_dir}")
            shutil.copy2(local_path, dest_path)
            self._log_status(f"Copied {file_name} to imagery_root successfully")
            # Remove local copy after successful copy
            self._force_remove_file(local_path)
        except Exception as e:
            self._log_status(f"Warning: Could not copy {file_name} to imagery_root: {e}")

    def _copy_split_output_to_imagery_root(self, direction: str, date_str: str):
        """Copy split output (.dim + .data) to imagery_root after splitting,
        then delete the local date folder to free disk space."""
        if not self.idb:
            return
        try:
            _, slaves_dir = self._get_direction_folders(direction)
            date_folder = os.path.join(slaves_dir, date_str)
            if not os.path.exists(date_folder):
                return
            imagery_paths = self.idb.build_paths(self.project_name, direction, self.frame, None, date_str)
            dest_dir = imagery_paths['base_dir']
            os.makedirs(dest_dir, exist_ok=True)
            copied_ok = True
            for item in os.listdir(date_folder):
                src = os.path.join(date_folder, item)
                dst = os.path.join(dest_dir, item)
                if item.endswith('.dim') and os.path.isfile(src):
                    if not os.path.exists(dst):
                        self._log_status(f"Copying {item} to imagery_root: {dest_dir}")
                        shutil.copy2(src, dst)
                    if not os.path.exists(dst):
                        copied_ok = False
                elif item.endswith('.data') and os.path.isdir(src):
                    if not os.path.exists(dst):
                        self._log_status(f"Copying {item}/ to imagery_root: {dest_dir}")
                        shutil.copytree(src, dst)
                    if not os.path.exists(dst):
                        copied_ok = False
            # Remove local date folder only after all files are confirmed in imagery_root
            if copied_ok and os.path.exists(date_folder):
                self._log_status(f"Removing local folder after copy: {date_folder}")
                self._force_rmtree(date_folder)
        except Exception as e:
            self._log_status(f"Warning: Could not copy split output to imagery_root for {direction} {date_str}: {e}")

    def _copy_all_split_outputs_to_imagery_root(self):
        """Copy split outputs (.dim + .data) from all direction slaves folders to imagery_root."""
        if not self.idb:
            return
        for direction in ['DESCENDING', 'ASCENDING']:
            try:
                _, slaves_dir = self._get_direction_folders(direction)
                if not os.path.exists(slaves_dir):
                    continue
                for date_str in os.listdir(slaves_dir):
                    date_folder = os.path.join(slaves_dir, date_str)
                    if not os.path.isdir(date_folder):
                        continue
                    if any(f.endswith('.dim') for f in os.listdir(date_folder)):
                        self._copy_split_output_to_imagery_root(direction, date_str)
            except Exception as e:
                self._log_status(f"Warning: Error copying split outputs to imagery_root for {direction}: {e}")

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
            
            # Always download to local data/slaves folder first
            _, slaves_dir = self._get_direction_folders(product_direction)
            slave_folder = os.path.join(slaves_dir, date_str)
            os.makedirs(slave_folder, exist_ok=True)

            # If imagery_root is configured, also check if file already exists there
            if self.idb:
                try:
                    imagery_paths = self.idb.build_paths(self.project_name, product_direction, self.frame, None, date_str)
                    imagery_file_path = os.path.join(imagery_paths['base_dir'], file_name)
                    expected_size = self._get_expected_size(file_id)
                    if os.path.exists(imagery_file_path) and expected_size and os.path.getsize(imagery_file_path) == expected_size:
                        self._log_status(f"Product {file_name} already exists in imagery_root. Skipping...")
                        successful_downloads.append(file_name)
                        continue
                except Exception:
                    pass

            file_path = os.path.join(slave_folder, file_name)
            temp_file_path = file_path + ".tmp"
            expected_size = self._get_expected_size(file_id)

            # Check if already exists locally and verify it's complete
            if os.path.exists(file_path) and expected_size:
                # Verify file is complete and valid
                is_complete, verification_msg = self._verify_download_completeness(file_path, expected_size)
                if is_complete:
                    self._log_status(f"Product {file_name} already exists and is complete ({verification_msg})")
                    successful_downloads.append(file_name)
                    with self.split_lock:
                        self.split_counter += 1
                        if self.split_counter % 4 == 0:
                            self._run_interim_splitting()
                            if self.imagery_root:
                                self._copy_all_split_outputs_to_imagery_root()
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
                            with self.split_lock:
                                self.split_counter += 1
                                if self.split_counter % 4 == 0:
                                    self._run_interim_splitting()
                                    if self.imagery_root:
                                        self._copy_all_split_outputs_to_imagery_root()
                            continue
                        else:
                            self._log_status(f"Product {file_name} renamed but verification failed ({verification_msg}). Re-downloading...")
                            os.remove(file_path)
                    except Exception as e:
                        self._log_status(f"Warning: Could not rename .tmp file {file_name}: {e}")
                else:
                    # .tmp file exists but incomplete, resume from it
                    self._log_status(f"Found incomplete .tmp file for {file_name} ({tmp_size}/{expected_size} bytes). Resuming download...")

            # When imagery_root is not set, check disk space before starting the download.
            # If space is low, block here until splitting frees enough room.
            if not self.imagery_root:
                self._ensure_disk_space(slave_folder, expected_size or 0)

            # Resume or start download — acquire semaphore to limit 4 concurrent downloads
            with self.download_semaphore:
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
                        with self.split_lock:
                            self.split_counter += 1
                            if self.split_counter % 4 == 0:
                                self._run_interim_splitting()
                                if self.imagery_root:
                                    self._copy_all_split_outputs_to_imagery_root()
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
        # Always keep in-progress downloads as .tmp so SlavesSplitter only sees complete .zip files.
        current_size = 0
        download_path = None
        zip_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
        tmp_size = os.path.getsize(temp_file_path) if os.path.exists(temp_file_path) else 0

        if tmp_size > 0 and tmp_size >= zip_size:
            # Already using .tmp — keep it
            current_size = tmp_size
            download_path = temp_file_path
        elif zip_size > 0:
            # Partial .zip exists: rename to .tmp before resuming so the incomplete
            # file is invisible to SlavesSplitter (which only processes .zip files).
            try:
                os.rename(file_path, temp_file_path)
                current_size = zip_size
                download_path = temp_file_path
            except Exception:
                # Fallback: keep writing to .zip if rename fails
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

        # Check if product was already split by interim splitting (zip deleted, .dim/.data present)
        for check_folder in [os.path.join(slave_folder_dir, date_str), os.path.join(master_folder_dir, date_str)]:
            if os.path.exists(check_folder):
                folder_files = os.listdir(check_folder)
                has_dim = any(f.endswith('.dim') for f in folder_files)
                has_data = any(f.endswith('.data') for f in folder_files)
                if has_dim and has_data:
                    self._log_status(f"-> {file_name} already split. Counting as complete.")
                    with self.progress_lock:
                        self.downloaded_bytes += expected_size
                        if self.progress_bar:
                            self.progress_bar.update(expected_size)
                            self.download_status[file_name] = "Skipped (Already Split)"
                            self.progress_bar.set_description(f"Downloaded: {len([s for s in self.download_status.values() if s == 'Complete'])}/{len(self.search_result)}")
                    return file_name
        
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

        # Check if file exists in imagery_root canonical path
        if self.idb:
            try:
                imagery_paths = self.idb.build_paths(self.project_name, product_direction, self.frame, None, date_str)
                imagery_file_path = os.path.join(imagery_paths['base_dir'], file_name)
                if os.path.exists(imagery_file_path) and os.path.getsize(imagery_file_path) == expected_size:
                    self._log_status(f"-> File already exists in imagery_root: {imagery_file_path}. Skipping...")
                    with self.progress_lock:
                        self.downloaded_bytes += expected_size
                        if self.progress_bar:
                            self.progress_bar.update(expected_size)
                            self.download_status[file_name] = "Skipped (Already Processed)"
                            self.progress_bar.set_description(f"Downloaded: {len([s for s in self.download_status.values() if s == 'Complete'])}/{len(self.search_result)}")
                    return file_name
            except Exception:
                pass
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
                    for chunk in response.iter_content(chunk_size=1048576):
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
        """Get free disk space as a percentage for the drive containing path."""
        if platform.system() == "Windows":
            import ctypes
            free_bytes = ctypes.c_ulonglong(0)
            total_bytes = ctypes.c_ulonglong(0)
            ctypes.windll.kernel32.GetDiskFreeSpaceExW(
                ctypes.c_wchar_p(str(path)),
                ctypes.pointer(free_bytes), ctypes.pointer(total_bytes), None
            )
            return (free_bytes.value / total_bytes.value) * 100 if total_bytes.value else 0
        else:
            stat = os.statvfs(path)
            return float(stat.f_bfree) / float(stat.f_blocks) * 100 if stat.f_blocks else 0

    def _get_free_bytes(self, path):
        """Return free disk space in bytes for the drive containing path."""
        if platform.system() == "Windows":
            import ctypes
            free_bytes = ctypes.c_ulonglong(0)
            ctypes.windll.kernel32.GetDiskFreeSpaceExW(
                ctypes.c_wchar_p(str(path)),
                ctypes.pointer(free_bytes), None, None
            )
            return free_bytes.value
        else:
            stat = os.statvfs(path)
            return stat.f_bfree * stat.f_frsize

    def _ensure_disk_space(self, path, required_bytes=0):
        """Block the calling download thread until there is enough free space.

        When space is low, runs SlavesSplitter (which deletes ZIPs after splitting)
        to free space before allowing more downloads to proceed.
        Only one thread runs the split+check loop at a time; others wait.
        """
        BUFFER_BYTES = 2 * 1024 ** 3  # 2 GB headroom above the file being downloaded
        needed = (required_bytes or 0) + BUFFER_BYTES

        if self._get_free_bytes(path) >= needed:
            return  # Fast path — enough space, no action needed

        with self.disk_pressure_lock:
            for attempt in range(1, 6):
                free = self._get_free_bytes(path)
                if free >= needed:
                    return
                self._log_status(
                    f"-> Disk space low ({free / 1024**3:.1f} GB free, "
                    f"need {needed / 1024**3:.1f} GB). "
                    f"Waiting for splitting to free space (attempt {attempt}/5)..."
                )
                with self.split_lock:
                    self._run_interim_splitting()
            # Final check — warn but do not block forever
            free = self._get_free_bytes(path)
            if free < needed:
                self._log_status(
                    f"-> Warning: disk space still low after 5 split attempts "
                    f"({free / 1024**3:.1f} GB free). Proceeding anyway."
                )


    def _run_interim_splitting(self):
        """Run slaves splitting every 4 downloads to free disk space and prepare split outputs."""
        try:
            from modules.snap2stamps.s1.bin._5_splitting_slaves import SlavesSplitter
            self._log_status("-> Running interim splitting (every 4 downloads)...")
            SlavesSplitter(self.project_name).process()
            self._log_status("-> Interim splitting complete.")
        except Exception as e:
            self._log_status(f"-> Warning: Interim splitting failed: {e}")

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
            with tqdm(total=self.total_bytes, unit='B', unit_scale=True,
                     bar_format='{desc}: {percentage:3.1f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]',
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
                
                # Resolve file path: imagery_root canonical path or data/slaves fallback
                file_path = os.path.join(self._get_download_folder(product_direction, date_str), file_name)
                if os.path.exists(file_path):
                    is_complete, verification_msg = self._verify_download_completeness(file_path, expected_size)
                    if is_complete:
                        verified_count += 1
                    else:
                        if file_name not in failed_downloads:
                            failed_downloads.append(file_name)
                            self._log_status(f"Verification failed for {file_name}: {verification_msg}")
                else:
                    # zip may have been deleted by interim splitting — check for .dim/.data
                    # in local dir first, then in imagery_root (where split output is copied)
                    master_dir, slave_dir = self._get_direction_folders(product_direction)
                    split_found = False
                    for check_dir in [os.path.join(slave_dir, date_str), os.path.join(master_dir, date_str)]:
                        if os.path.exists(check_dir):
                            folder_files = os.listdir(check_dir)
                            if any(f.endswith('.dim') for f in folder_files) and any(f.endswith('.data') for f in folder_files):
                                verified_count += 1
                                split_found = True
                                break
                    # Also check imagery_root: after split+copy, .dim/.data live there
                    if not split_found and self.idb:
                        try:
                            base_proj = (self.project_name.rsplit('_', 1)[0]
                                         if self.project_name.endswith(('_DESC', '_ASC'))
                                         else self.project_name)
                            imagery_paths = self.idb.build_paths(
                                base_proj, product_direction, self.frame, None, date_str
                            )
                            imagery_base = imagery_paths['base_dir']
                            if os.path.exists(imagery_base):
                                imagery_files = os.listdir(imagery_base)
                                if any(f.endswith('.dim') for f in imagery_files):
                                    verified_count += 1
                                    split_found = True
                        except Exception:
                            pass
                    if not split_found:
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
    
    def verify_and_redownload_missing_products(self, frame_desc=None, frame_asc=None):
        """
        After downloads complete, verify all products across all direction-specific folders.
        Re-download any missing products before proceeding to splitting and master selection.
        """
        print("\n-> Verifying all downloads are complete...")
        print("-> Checking for missing products across all direction-specific folders...")
        
        # Determine which directions to check
        # If direction is specified in config, only check that direction
        # Otherwise, check both directions
        config_direction = self.config.get("search_parameters", {}).get("direction")
        directions_to_check = []
        if config_direction:
            directions_to_check = [config_direction.upper()]
        else:
            directions_to_check = ['DESCENDING', 'ASCENDING']
        
        # Define all direction-specific folders
        folders_to_check = {}
        for direction in directions_to_check:
            folders_to_check[direction] = {
                'master': os.path.join(self.config["project_definition"]["data_folder"], "master", direction),
                'slaves': os.path.join(self.config["project_definition"]["data_folder"], "slaves", direction)
            }
        
        # Load datalake to get list of expected products
        datalake_path = self.config["search_parameters"].get("datalake")
        expected_products = {}  # {direction: {date: file_id}}
        
        # Also check download_cache to see what was supposed to be downloaded
        download_cache_path = self.config["cache_files"].get("download_cache")
        downloaded_file_ids = set()
        if download_cache_path and os.path.exists(download_cache_path):
            try:
                with open(download_cache_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            downloaded_file_ids.add(line)
            except Exception as e:
                print(f"-> Warning: Could not read download cache: {e}")
        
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
                                date_str = file_id[17:25] if len(file_id) > 25 else ""
                                if date_str and direction in directions_to_check:
                                    if direction not in expected_products:
                                        expected_products[direction] = {}
                                    expected_products[direction][date_str] = file_id
            except Exception as e:
                print(f"-> Warning: Could not read datalake for verification: {e}")
        
        # Also add dates from search results (products that were supposed to be downloaded)
        # This ensures we check all products from the search, even if they're not in the datalake
        if self.search_result:
            for result in self.search_result:
                if isinstance(result, dict) and "properties" in result:
                    props = result["properties"]
                elif hasattr(result, "properties"):
                    props = result.properties
                else:
                    continue
                
                file_id = props.get("fileID", "")
                direction = props.get("flightDirection", "").upper()
                if file_id and direction:
                    date_str = file_id[17:25] if len(file_id) > 25 else ""
                    if date_str and direction in directions_to_check:
                        if direction not in expected_products:
                            expected_products[direction] = {}
                        # Only add if not already present (datalake takes precedence for file_id)
                        if date_str not in expected_products[direction]:
                            expected_products[direction][date_str] = file_id
        
        # Apply max_date: keep only the first N dates per (month, direction)
        for direction in list(expected_products.keys()):
            month_counts = {}  # {YYYYMM: count}
            filtered = {}
            for date_str in sorted(expected_products[direction].keys()):
                month_key = date_str[:6]
                count = month_counts.get(month_key, 0)
                if count < self.max_date:
                    filtered[date_str] = expected_products[direction][date_str]
                    month_counts[month_key] = count + 1
            expected_products[direction] = filtered

        # Check each direction folder for missing products
        missing_products = []  # List of (direction, date, file_id) tuples

        # Only check directions we're interested in
        for direction in directions_to_check:
            if direction not in folders_to_check:
                continue
            folders = folders_to_check[direction]
            direction_upper = direction.upper()
            print(f"\n-> Checking {direction_upper} folders...")
            
            # Get expected dates for this direction
            expected_dates = set()
            if direction_upper in expected_products:
                expected_dates = set(expected_products[direction_upper].keys())
            
            # Also check what dates exist in folders (to catch dates that might be missing from datalake)
            # This ensures we check all existing date folders, even if they're empty or incomplete
            for folder_type, folder_path in folders.items():
                if os.path.exists(folder_path):
                    for item in os.listdir(folder_path):
                        if os.path.isdir(os.path.join(folder_path, item)) and len(item) == 8 and item.isdigit():
                            expected_dates.add(item)
            
            # Filter expected_dates by download_on range if specified
            if self.download_on[0] is not None or self.download_on[1] is not None:
                filtered_expected_dates = set()
                for date_str in expected_dates:
                    # Check if date is within download_on range
                    if self.download_on[0] is not None and date_str < self.download_on[0]:
                        continue
                    if self.download_on[1] is not None and date_str > self.download_on[1]:
                        continue
                    filtered_expected_dates.add(date_str)
                expected_dates = filtered_expected_dates
            
            # Check each expected date
            for date_str in sorted(expected_dates):
                file_id = expected_products.get(direction_upper, {}).get(date_str, "")
                
                # Check if date folder exists in master or slaves
                master_folder = os.path.join(folders['master'], date_str)
                slaves_folder = os.path.join(folders['slaves'], date_str)
                
                # Check if product is already processed (has .dim and .data files)
                # If processed, skip even if .zip is missing
                is_processed = False
                master_exists = os.path.exists(master_folder)
                slaves_exists = os.path.exists(slaves_folder)
                
                if master_exists:
                    try:
                        master_files = os.listdir(master_folder)
                        # If folder is empty, skip processed check
                        if len(master_files) > 0:
                            # Check for processed files (.dim and .data)
                            # Must verify files actually exist (not just names match)
                            dim_files = [f for f in master_files if f.endswith('.dim') and os.path.isfile(os.path.join(master_folder, f))]
                            has_dim = len(dim_files) > 0
                            
                            # .data can be a directory or files ending with .data
                            data_dirs = [f for f in master_files if os.path.isdir(os.path.join(master_folder, f)) and f.endswith('.data')]
                            data_files = [f for f in master_files if f.endswith('.data') and os.path.isfile(os.path.join(master_folder, f))]
                            has_data = len(data_dirs) > 0 or len(data_files) > 0
                            
                            if has_dim and has_data:
                                is_processed = True
                    except Exception as e:
                        pass  # Silently continue if check fails
                
                if not is_processed and slaves_exists:
                    try:
                        slave_files = os.listdir(slaves_folder)
                        # If folder is empty, skip processed check
                        if len(slave_files) > 0:
                            # Check for processed files (.dim and .data)
                            # Must verify files actually exist (not just names match)
                            dim_files = [f for f in slave_files if f.endswith('.dim') and os.path.isfile(os.path.join(slaves_folder, f))]
                            has_dim = len(dim_files) > 0
                            
                            # .data can be a directory or files ending with .data
                            data_dirs = [f for f in slave_files if os.path.isdir(os.path.join(slaves_folder, f)) and f.endswith('.data')]
                            data_files = [f for f in slave_files if f.endswith('.data') and os.path.isfile(os.path.join(slaves_folder, f))]
                            has_data = len(data_dirs) > 0 or len(data_files) > 0
                            
                            if has_dim and has_data:
                                is_processed = True
                    except Exception as e:
                        pass  # Silently continue if check fails
                
                # If already processed, skip this date
                if is_processed:
                    continue
                
                # Check for .zip files (downloaded but not processed)
                found_in_master = False
                found_in_slaves = False
                has_incomplete_file = False
                
                # Check master folder
                if os.path.exists(master_folder):
                    try:
                        master_files_list = os.listdir(master_folder)
                        master_files = [f for f in master_files_list if f.endswith('.zip')]
                        # Check for incomplete files (too small - less than 1GB)
                        for mf in master_files:
                            mf_path = os.path.join(master_folder, mf)
                            if os.path.isfile(mf_path) and os.path.getsize(mf_path) < 1024 * 1024 * 1024:  # Less than 1GB
                                print(f"-> Incomplete file detected: {direction_upper} {date_str} {mf} (too small)")
                                has_incomplete_file = True
                                break
                        if master_files and not has_incomplete_file:
                            found_in_master = True
                    except Exception as e:
                        print(f"-> Warning: Could not check master folder {master_folder}: {e}")
                
                # Check slaves folder
                if not has_incomplete_file and os.path.exists(slaves_folder):
                    try:
                        slave_files_list = os.listdir(slaves_folder)
                        slave_files = [f for f in slave_files_list if f.endswith('.zip')]
                        # Check for incomplete files (too small - less than 1GB)
                        for sf in slave_files:
                            sf_path = os.path.join(slaves_folder, sf)
                            if os.path.isfile(sf_path) and os.path.getsize(sf_path) < 1024 * 1024 * 1024:  # Less than 1GB
                                print(f"-> Incomplete file detected: {direction_upper} {date_str} {sf} (too small)")
                                has_incomplete_file = True
                                break
                        if slave_files and not has_incomplete_file:
                            found_in_slaves = True
                    except Exception as e:
                        print(f"-> Warning: Could not check slaves folder {slaves_folder}: {e}")

                # Also check imagery_root canonical path if configured (files may be downloaded there)
                if not found_in_master and not found_in_slaves and not has_incomplete_file and self.idb:
                    try:
                        base_proj = (self.project_name.rsplit('_', 1)[0]
                                     if self.project_name.endswith(('_DESC', '_ASC'))
                                     else self.project_name)
                        imagery_paths = self.idb.build_paths(
                            base_proj, direction_upper, self.frame, None, date_str
                        )
                        imagery_base = imagery_paths['base_dir']
                        if os.path.exists(imagery_base):
                            imagery_files = os.listdir(imagery_base)
                            imagery_zips = [f for f in imagery_files if f.endswith('.zip')]
                            imagery_dims = [f for f in imagery_files if f.endswith('.dim')]
                            if imagery_zips:
                                found_in_slaves = True
                                print(f"-> Found {date_str} zip file(s) in imagery_root: {imagery_base}")
                            elif imagery_dims:
                                found_in_slaves = True
                                print(f"-> Found {date_str} split output (.dim) in imagery_root: {imagery_base}")
                    except Exception:
                        pass
                
                # Check for .tmp files (incomplete downloads)
                has_tmp = False
                if os.path.exists(master_folder):
                    try:
                        master_files_list = os.listdir(master_folder)
                        has_tmp = any(f.endswith('.tmp') for f in master_files_list)
                    except:
                        pass
                if not has_tmp and os.path.exists(slaves_folder):
                    try:
                        slave_files_list = os.listdir(slaves_folder)
                        has_tmp = any(f.endswith('.tmp') for f in slave_files_list)
                    except:
                        pass
                
                # If not found in either folder, has .tmp files, or has incomplete files, mark as missing
                if has_incomplete_file or has_tmp:
                    if has_tmp:
                        print(f"-> Incomplete download detected: {direction_upper} {date_str} (has .tmp files)")
                    missing_products.append((direction_upper, date_str, file_id))
                elif not found_in_master and not found_in_slaves:
                    # Check if folders exist but are empty (missing product)
                    master_exists = os.path.exists(master_folder)
                    slaves_exists = os.path.exists(slaves_folder)
                    if master_exists or slaves_exists:
                        # Folders exist but no .zip files found - product is missing
                        print(f"-> Missing product: {direction_upper} {date_str} (folder exists but empty or no .zip files)")
                    else:
                        # Folders don't exist - product is missing
                        print(f"-> Missing product: {direction_upper} {date_str}")
                    missing_products.append((direction_upper, date_str, file_id))
        
        # Re-download missing products
        if missing_products:
            print(f"\n-> Found {len(missing_products)} missing/incomplete products. Re-downloading...")
            
            # Group by direction for efficient downloading
            by_direction = {'DESCENDING': [], 'ASCENDING': []}
            for direction, date_str, file_id in missing_products:
                by_direction[direction].append((date_str, file_id))
            
            for direction, products in by_direction.items():
                if not products:
                    continue
                
                print(f"\n-> Re-downloading {len(products)} {direction} products...")
                
                # Get appropriate project name and frame
                # If project_name already has direction suffix, use it; otherwise add it
                if self.project_name.endswith(('_DESC', '_ASC')):
                    project_name = self.project_name
                else:
                    project_name = f"{self.project_name}_{direction[:4]}"  # e.g., hnmetro_DESC or hnmetro_ASC
                
                # Use provided frames or get from config
                # Get frame from direction-specific project config
                frame_to_use = None
                try:
                    dir_config = self.config_parser.get_project_config(project_name)
                    frame_to_use = dir_config['search_parameters'].get('frame')
                except:
                    # Fallback: try to get from base project or use provided frame_desc/frame_asc
                    if frame_desc is not None and direction == 'DESCENDING':
                        frame_to_use = frame_desc
                    elif frame_asc is not None and direction == 'ASCENDING':
                        frame_to_use = frame_asc
                    else:
                        frame_to_use = self.config['search_parameters'].get('frame')
                
                # Ensure config is set up correctly
                try:
                    dir_config = self.config_parser.get_project_config(project_name)
                    dir_config['search_parameters']['direction'] = direction
                    dir_config['search_parameters']['frame'] = frame_to_use
                    self.config_parser.update_project_config(project_name, dir_config)
                except Exception as e:
                    print(f"-> Warning: Could not update config for {project_name}: {e}")
                    # Try to use base project config instead
                    try:
                        base_config = self.config_parser.get_project_config(self.project_name)
                        base_config['search_parameters']['direction'] = direction
                        base_config['search_parameters']['frame'] = frame_to_use
                        self.config_parser.update_project_config(self.project_name, base_config)
                        project_name = self.project_name
                    except:
                        print(f"-> Error: Could not set up config for {direction} direction")
                        continue
                
                # Phase 1: Search all missing dates in parallel
                search_instance = Search_Download(project_name)
                all_found_results = []
                search_result_lock = threading.Lock()

                def _search_one_date(date_fid):
                    d_str, _fid = date_fid
                    try:
                        product_date = datetime.strptime(d_str, "%Y%m%d")
                        results = search_instance.search(
                            product_date - timedelta(days=2),
                            product_date + timedelta(days=2),
                            direction
                        )
                        if results:
                            self.logger.info(f"-> Found {len(results)} product(s) for {d_str}")
                            with search_result_lock:
                                all_found_results.extend(results)
                        else:
                            self.logger.info(f"-> No products found for {d_str}. May not be available.")
                    except Exception as e:
                        self.logger.error(f"-> Error searching {d_str}: {str(e)}")
                        import traceback
                        traceback.print_exc()

                self.logger.info(f"-> Searching {len(products)} dates in parallel...")
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                    list(executor.map(_search_one_date, products))

                if not all_found_results:
                    print(f"-> No products found for re-download in {direction}")
                    continue

                # Deduplicate by fileID
                seen_fids = set()
                unique_results = []
                for r in all_found_results:
                    fid = r.properties.get('fileID', '')
                    if fid and fid not in seen_fids:
                        seen_fids.add(fid)
                        unique_results.append(r)

                # Phase 2: Download 4 at a time with byte-based progress tracking
                total_redownload_bytes = sum(
                    self._get_expected_size(r.properties.get('fileID', '')) or 0
                    for r in unique_results
                )
                print(f"-> Downloading {len(unique_results)} product(s) ({total_redownload_bytes / 1024**3:.1f} GB, 4 at a time)...")
                redownload_ok = 0
                redownload_fail = 0
                redownload_lock = threading.Lock()

                # Prepare progress-bar state so _resume_download updates bytes correctly
                self.search_result = unique_results
                self.download_status = {
                    r.properties['fileID'].split('-')[0] + '.zip': 'Pending'
                    for r in unique_results
                }
                self.downloaded_bytes = 0

                def _redownload_one(r):
                    fid = str(r.properties['fileID'])
                    d_str = fid[17:25]
                    r_dir = r.properties.get('flightDirection', direction).upper()
                    _, slaves_dir = self._get_direction_folders(r_dir)
                    target_folder = os.path.join(slaves_dir, d_str)
                    os.makedirs(target_folder, exist_ok=True)
                    file_name = self._resume_download(r, target_folder)
                    if file_name:
                        # Split first (.zip → .dim/.data, deletes local .zip)
                        with self.split_lock:
                            self.split_counter += 1
                            if self.split_counter % 4 == 0:
                                self._run_interim_splitting()
                        # Then copy split output (.dim/.data) to imagery_root if configured
                        if self.imagery_root:
                            self._copy_split_output_to_imagery_root(r_dir, d_str)
                    return file_name, d_str

                with tqdm(total=total_redownload_bytes or len(unique_results),
                          unit='B' if total_redownload_bytes else 'file',
                          unit_scale=bool(total_redownload_bytes),
                          unit_divisor=1024,
                          desc=f"Re-downloading {direction}",
                          position=0, leave=True) as redownload_bar:
                    self.progress_bar = redownload_bar
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                        future_to_r = {executor.submit(_redownload_one, r): r for r in unique_results}
                        for future in concurrent.futures.as_completed(future_to_r):
                            try:
                                file_name, d_str = future.result()
                                with redownload_lock:
                                    if file_name:
                                        redownload_ok += 1
                                    else:
                                        redownload_fail += 1
                                        print(f"\n-> FAIL: {d_str}")
                                    redownload_bar.set_postfix(ok=redownload_ok, fail=redownload_fail)
                            except Exception as e:
                                with redownload_lock:
                                    redownload_fail += 1
                                    redownload_bar.set_postfix(ok=redownload_ok, fail=redownload_fail)
                                print(f"\n-> Error during re-download: {str(e)}")
                self.progress_bar = None

                print(f"-> Re-download summary for {direction}: {redownload_ok} OK, {redownload_fail} failed")
            
            print(f"\n-> Re-download verification complete.")
        else:
            print("-> All products verified. No missing products found.")
        
        return len(missing_products) == 0

# Removed processing completion method - no longer needed

class SLC_Search:
    def __init__(self, max_date=None, download_on: list = [None, None], project_name="default"):
        super().__init__()
        
        # Read input file
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        
        # Check if this is a base project name (no _DESC or _ASC suffix)
        # Base projects should search both directions, so we don't want to get a sub-project config
        is_base_project = not project_name.endswith("_DESC") and not project_name.endswith("_ASC")
        
        if is_base_project:
            # For base projects, get the DESC config just for initialization, but we'll search both directions
            # Check if base project exists, if not, get DESC sub-project config
            if project_name in self.config_parser.config.get('projects', {}):
                self.config = self.config_parser.config['projects'][project_name]
            else:
                # Base project doesn't exist, get DESC sub-project config
                self.config = self.config_parser.get_project_config(f"{project_name}_DESC")
        else:
            # Sub-project: get its config normally
            self.config = self.config_parser.get_project_config(self.project_name)
        with open(os.path.join(project_path, "in.json"), "r") as config_file:
            in_config = json.load(config_file)
            token = in_config.get('search', {}).get('token') or in_config.get('TOKEN')
            if not token:
                self.token = None
                raise ValueError("TOKEN is not set")
            else:
                self.token = token

        # Define AOI - prioritize BBOX from in.json if available
        bbox = None
        try:
            bbox_from_json = in_config.get('search', {}).get('bbox') or in_config.get('BBOX')
            if bbox_from_json and isinstance(bbox_from_json, list) and len(bbox_from_json) == 4:
                if all(x is not None for x in bbox_from_json):
                    bbox = bbox_from_json
        except (json.JSONDecodeError, KeyError):
            pass
        
        # Fall back to config BBOX if in.json BBOX not available
        if not bbox:
            bbox = [
                self.config['aoi_bbox']['lon_min'],
                self.config['aoi_bbox']['lat_min'],
                self.config['aoi_bbox']['lon_max'],
                self.config['aoi_bbox']['lat_max']
            ]
        
        self.AOI = f"POLYGON (({bbox[0]} {bbox[1]},{bbox[2]} {bbox[1]},{bbox[2]} {bbox[3]},{bbox[0]} {bbox[3]},{bbox[0]} {bbox[1]}))"
        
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
        max_perp = in_config.get('snap', {}).get('max_perp') if in_config.get('snap') else None
        if max_perp is None:
            max_perp = in_config.get('MAX_PERP')
        self.max_perp = float(max_perp) if max_perp is not None else 150.0
        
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
        Filter products by perpendicular baseline using a single stack_from_id API call.

        bperp between any two images A and B can be derived from one stack call:
            bperp(A, B) = bperp(A, ref) - bperp(B, ref)
        So one API call is enough to evaluate all pairwise baselines in-memory.

        A product is kept if it has at least one other product within MAX_PERP
        (i.e., it is connected in the SBAS network).
        """
        if not results:
            return []

        self.logger.info(f"Filtering {len(results)} products by perpendicular baseline (MAX_PERP={self.max_perp})")

        # Single API call — use the first product as reference
        ref_id = results[0].properties['fileID']
        try:
            stack_data = asf.stack_from_id(ref_id).geojson()
        except Exception as e:
            self.logger.warning(f"stack_from_id failed for {ref_id}: {e}. Skipping baseline filter.")
            return results

        try:
            gdf = gpd.GeoDataFrame.from_features(stack_data["features"], crs="EPSG:4326")
        except Exception as e:
            self.logger.warning(f"Failed to parse stack GeoDataFrame: {e}. Skipping baseline filter.")
            return results

        if 'perpendicularBaseline' not in gdf.columns or 'fileID' not in gdf.columns:
            self.logger.warning("Stack data missing required columns. Skipping baseline filter.")
            return results

        # Map fileID -> bperp relative to reference
        bperp_map = dict(zip(gdf['fileID'].dropna(), gdf['perpendicularBaseline'].fillna(0)))
        result_ids = [r.properties['fileID'] for r in results]

        # Keep only IDs present in the stack; others pass through unchanged
        known_ids = [fid for fid in result_ids if fid in bperp_map]
        unknown_ids = set(result_ids) - set(known_ids)

        # Compute pairwise baselines in-memory: bperp(A,B) = bperp(A,ref) - bperp(B,ref)
        # A product is "connected" if at least one other product is within MAX_PERP
        import numpy as np
        bperp_vals = [bperp_map[fid] for fid in known_ids]
        bperp_arr = np.array(bperp_vals)
        # Pairwise differences matrix
        diff_matrix = np.abs(bperp_arr[:, None] - bperp_arr[None, :])
        np.fill_diagonal(diff_matrix, np.inf)  # exclude self-pair
        connected = np.any(diff_matrix <= self.max_perp, axis=1)

        valid_ids = {fid for fid, ok in zip(known_ids, connected) if ok} | unknown_ids

        filtered_results = [r for r in results if r.properties['fileID'] in valid_ids]
        removed = len(results) - len(filtered_results)
        self.logger.info(f"Baseline filtering complete: {len(results)} -> {len(filtered_results)} products ({removed} removed)")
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
                        # Check if this date folder has any .tmp files and actual product files
                        date_path = os.path.join(master_folder, folder)
                        if os.path.isdir(date_path):
                            folder_files = os.listdir(date_path)
                            has_tmp_files = any(f.endswith('.tmp') for f in folder_files)
                            
                            # Check for processed files: .dim and .data (directory or files)
                            has_dim = any(f.endswith('.dim') for f in folder_files)
                            # .data can be a directory or files ending with .data
                            has_data_dir = any(os.path.isdir(os.path.join(date_path, f)) and f.endswith('.data') for f in folder_files)
                            has_data_files = any(f.endswith('.data') for f in folder_files)
                            has_data = has_data_dir or has_data_files
                            
                            # Check for .zip files (downloaded but not necessarily processed)
                            has_zip = any(f.endswith('.zip') for f in folder_files)
                            
                            # Product is considered processed if:
                            # 1. Has .dim and .data (processed), OR
                            # 2. Has .zip and no .tmp files (downloaded)
                            # But skip if has .tmp files (incomplete)
                            if not has_tmp_files:
                                if (has_dim and has_data) or has_zip:
                                    processed_products[(date, direction)] = True
                                    processed_dates_set.add(date)
            
        # Check direction-specific slaves folders (only include dates without .tmp files and with actual files)
        slaves_desc_folder = os.path.join(data_folder, "slaves", "DESCENDING")
        slaves_asc_folder = os.path.join(data_folder, "slaves", "ASCENDING")
        
        for slaves_folder, direction in [(slaves_desc_folder, "DESCENDING"), (slaves_asc_folder, "ASCENDING")]:
            if os.path.exists(slaves_folder):
                for folder in os.listdir(slaves_folder):
                    date = self._extract_date_from_name(folder)
                    if date:
                        # Check if this date folder has any .tmp files and actual product files
                        date_path = os.path.join(slaves_folder, folder)
                        if os.path.isdir(date_path):
                            folder_files = os.listdir(date_path)
                            has_tmp_files = any(f.endswith('.tmp') for f in folder_files)
                            
                            # Check for processed files: .dim and .data (directory or files)
                            has_dim = any(f.endswith('.dim') for f in folder_files)
                            # .data can be a directory or files ending with .data
                            has_data_dir = any(os.path.isdir(os.path.join(date_path, f)) and f.endswith('.data') for f in folder_files)
                            has_data_files = any(f.endswith('.data') for f in folder_files)
                            has_data = has_data_dir or has_data_files
                            
                            # Check for .zip files (downloaded but not necessarily processed)
                            has_zip = any(f.endswith('.zip') for f in folder_files)
                            
                            # Product is considered processed if:
                            # 1. Has .dim and .data (processed), OR
                            # 2. Has .zip and no .tmp files (downloaded)
                            # But skip if has .tmp files (incomplete)
                            if not has_tmp_files:
                                if (has_dim and has_data) or has_zip:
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
        
        data_folder = self.config["project_definition"]["data_folder"]

        def _is_date_complete_on_disk(date, direction):
            """Return True if the date folder has a complete .zip, .dim/.data, or is in processed dict."""
            if (date, direction) in processed_products_dict:
                # Already in dict — trust it (was verified during _get_processed_products scan)
                pass  # fall through to filesystem re-check below to catch stale entries
            dir_name = "DESCENDING" if direction == "DESCENDING" else "ASCENDING"
            for base in ["master", "slaves"]:
                folder = os.path.join(data_folder, base, dir_name)
                if not os.path.exists(folder):
                    continue
                for subfolder in os.listdir(folder):
                    if self._extract_date_from_name(subfolder) != date:
                        continue
                    date_path = os.path.join(folder, subfolder)
                    if not os.path.isdir(date_path):
                        continue
                    files = os.listdir(date_path)
                    has_tmp = any(f.endswith('.tmp') for f in files)
                    if has_tmp:
                        continue
                    has_zip = any(f.endswith('.zip') for f in files)
                    has_dim = any(f.endswith('.dim') for f in files)
                    has_data = any(f.endswith('.data') for f in files)
                    if has_zip or (has_dim and has_data):
                        return True
            return False

        for result in search_results:
            fileid = result.properties['fileID']
            date = fileid[17:25]
            direction = result.properties.get('flightDirection', '').upper()
            if not direction:
                direction = "DESCENDING"

            if not _is_date_complete_on_disk(date, direction):
                missing_date_direction.add((date, direction))
        
        # Convert to set of dates (for backward compatibility with filtering logic)
        missing_dates = set(date for date, direction in missing_date_direction)
        
        return missing_dates, missing_date_direction

    def _search_for_product(self, date):
        """Search for a specific product by date. If direction is not specified, searches both DESCENDING and ASCENDING."""
        try:
            search_date = datetime.strptime(date, "%Y%m%d")
            
            # Check if this is a base project name (no _DESC or _ASC suffix)
            # Base projects should search both directions, regardless of config direction
            is_base_project = not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC")
            
            # Determine which directions to search
            directions_to_search = []
            if is_base_project:
                # Base project: always search both directions
                directions_to_search = ["DESCENDING", "ASCENDING"]
            else:
                # Sub-project: check config direction
                direction = self.config["search_parameters"].get("direction")
                if direction and direction.strip():
                    # Search only the specified direction
                    directions_to_search = [direction.strip().upper()]
                else:
                    # Fallback: search both directions if not specified
                    directions_to_search = ["DESCENDING", "ASCENDING"]
            
            all_results = []
            
            for search_direction in directions_to_search:
                # Get appropriate frame for this direction
                # Get direction-specific project config to get the correct frame
                frame_to_use = None
                try:
                    # Determine project name based on direction
                    if search_direction.upper() == "DESCENDING":
                        dir_project_name = f"{self.project_name}_DESC" if not self.project_name.endswith("_DESC") else self.project_name
                    elif search_direction.upper() == "ASCENDING":
                        dir_project_name = f"{self.project_name}_ASC" if not self.project_name.endswith("_ASC") else self.project_name
                    else:
                        dir_project_name = self.project_name
                    
                    # Get config for direction-specific project
                    dir_config = self.config_parser.get_project_config(dir_project_name)
                    frame_to_use = dir_config["search_parameters"].get("frame")
                except Exception:
                    # Fallback to current config frame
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
        
        # Check if this is a base project name (no _DESC or _ASC suffix)
        # Since all projects are split into _DESC and _ASC sub-projects,
        # if a base project name is provided, we should search both directions
        is_base_project = not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC")
        
        # Debug logging
        self.logger.info(f"SLC_Search initialized with project_name='{self.project_name}', is_base_project={is_base_project}")
        
        # Search directions separately: DESCENDING first, then ASCENDING
        directions_to_search = []
        if is_base_project:
            # Base project name provided: always search both directions
            # Even though get_project_config returns DESC config, we search both
            directions_to_search = ["DESCENDING", "ASCENDING"]
            self.logger.info(f"Base project '{self.project_name}' detected. Searching for both ASCENDING and DESCENDING directions separately")
        else:
            # Sub-project name provided: only search that direction
            config_direction = self.config["search_parameters"].get("direction")
            if config_direction and config_direction.strip():
                directions_to_search = [config_direction.strip().upper()]
                self.logger.info(f"Sub-project '{self.project_name}' detected. Searching for {config_direction} direction only")
            else:
                # Fallback: search both directions if direction not set
                directions_to_search = ["DESCENDING", "ASCENDING"]
                self.logger.info(f"Sub-project '{self.project_name}' but direction not specified. Searching for both ASCENDING and DESCENDING directions separately")
        
        for direction in directions_to_search:
            try:
                self.logger.info(f"Searching for {direction} products in date range: {self.start_date.strftime('%d/%m/%Y')} to {self.end_date.strftime('%d/%m/%Y')}")
                
                # Get the appropriate frame number for this direction
                # Get direction-specific project config to get the correct frame
                frame_to_use = None
                try:
                    # Determine project name based on direction
                    if direction.upper() == "DESCENDING":
                        dir_project_name = f"{self.project_name}_DESC" if not self.project_name.endswith("_DESC") else self.project_name
                    elif direction.upper() == "ASCENDING":
                        dir_project_name = f"{self.project_name}_ASC" if not self.project_name.endswith("_ASC") else self.project_name
                    else:
                        dir_project_name = self.project_name
                    
                    # Get config for direction-specific project
                    dir_config = self.config_parser.get_project_config(dir_project_name)
                    frame_to_use = dir_config["search_parameters"].get("frame")
                except Exception:
                    # Fallback to current config frame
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
        missing_dates, missing_date_direction = self._analyze_missing_products(all_results, processed_products_dict)
        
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

        # Print accurate download count per direction (after monthly filter applied)
        scheduled_by_direction = {}
        for result in final_results:
            if result not in tmp_results and result not in incomplete_results:
                d = result.properties.get('flightDirection', 'DESCENDING').upper()
                scheduled_by_direction[d] = scheduled_by_direction.get(d, 0) + 1
        for direction, count in scheduled_by_direction.items():
            print(f"   Missing {direction} products: {count} dates")

        # Step 7: Update lake data
        try:
            with open(self.config["search_parameters"]["datalake"], "r") as file:
                lake_data = json.load(file)
        except (FileNotFoundError, json.JSONDecodeError):
            lake_data = []
            
        for result in final_results:
            if not result in lake_data:
                lake_data.append(result.geojson())
        
        # Ensure datalake directory exists before writing
        datalake_path = self.config["search_parameters"]["datalake"]
        datalake_dir = os.path.dirname(datalake_path)
        if datalake_dir and not os.path.exists(datalake_dir):
            os.makedirs(datalake_dir, exist_ok=True)
                
        with open(datalake_path, 'w') as file:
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