# type: ignore
import os
import subprocess
import sys
import shutil
import platform
import time
import re
from datetime import datetime, timedelta

import numpy as np
import xml.etree.ElementTree as ET

project_path = os.path.abspath(os.path.join(__file__, '../../../..')).replace("/config", "")
sys.path.append(project_path)
from config.parser import ConfigParser
from modules.utils.single_search_download import Search_Download, Downloader

class MasterSelect:
    def __init__(self, reest_flag, identity_master, subprocess=False, project_name="default"):
        super().__init__()
        
        self.reset_master = bool(int(reest_flag))  # 0 or 1 (reselect)
        self.subprocess = subprocess
        self.identity_master = identity_master

        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
                    
        self.graph2runms = os.path.join(self.config["project_definition"]["graphs_folder"], "toslaves2run.xml")
        self.graph2runsm = os.path.join(self.config["project_definition"]["graphs_folder"], "tomaster2run.xml")
        self.plf = platform.system()
        
        self.completed = open(self.config["cache_files"]["download_cache"], "r").readlines()

        self.raw_files = self.get_files_in_directory(self.config["project_definition"]["raw_data_folder"], ".zip")
        if subprocess:
            self.raw_files = [f for f in self.raw_files if f.replace(".zip", "-SLC")+"\n" in self.completed]
        self.master_files = self.get_files_in_directory(self.config["project_definition"]["master_folder"])
        self.slave_files = self.get_files_in_directory(self.config["project_definition"]["slaves_folder"])
        
        self.all_files = sorted(set(self.raw_files + self.master_files + self.slave_files))
        duplicates = []
        if self.raw_files:
            for file in self.raw_files:
                if (not file[17:25] in self.master_files or not file[17:25] in self.slave_files):
                    duplicates.append(file)
        self.raw_files = duplicates
        
        self.no_initial_master = False

    # ------------------------------------------------------------------
    # Sentinel-1 baseline and optimal-master utilities
    # ------------------------------------------------------------------
    def _read_s1_metadata(self, dim_file):
        """
        Read Sentinel-1 SNAP .dim file and extract:
        - satellite ECEF position from orbit state vectors (same logic as TSX)
        - scene center geolocation (lat/lon) and average scene height
        
        Orbit state vectors are stored in Orbit_State_Vectors section with orbit_vector1, orbit_vector2, etc.
        Each contains x_pos, y_pos, z_pos attributes.
        """
        tree = ET.parse(dim_file)
        root = tree.getroot()

        # Find orbit state vectors - SNAP stores them in Orbit_State_Vectors section
        # Look for orbit state vector position (X, Y, Z) at scene center time
        pos_x = None
        pos_y = None
        pos_z = None
        
        # Get scene center time to find closest orbit vector
        scene_start_time = None
        scene_stop_time = None
        try:
            scene_start_elem = root.find(".//PRODUCT_SCENE_RASTER_START_TIME")
            scene_stop_elem = root.find(".//PRODUCT_SCENE_RASTER_STOP_TIME")
            if scene_start_elem is not None:
                scene_start_time = scene_start_elem.text
            if scene_stop_elem is not None:
                scene_stop_time = scene_stop_elem.text
        except:
            pass
        
        # Find Orbit_State_Vectors section
        orbit_vectors_elem = root.find(".//MDElem[@name='Orbit_State_Vectors']")
        if orbit_vectors_elem is not None:
            # Get all orbit_vector elements
            orbit_vectors = orbit_vectors_elem.findall(".//MDElem[starts-with(@name, 'orbit_vector')]")
            
            if orbit_vectors:
                # If we have scene time, find closest vector; otherwise use middle one
                if scene_start_time and scene_stop_time:
                    # Parse times and find closest to scene center
                    from datetime import datetime
                    try:
                        # Parse scene center time (midpoint)
                        start_dt = datetime.strptime(scene_start_time, "%d-%b-%Y %H:%M:%S.%f")
                        stop_dt = datetime.strptime(scene_stop_time, "%d-%b-%Y %H:%M:%S.%f")
                        scene_center_dt = start_dt + (stop_dt - start_dt) / 2
                        
                        # Find closest orbit vector
                        min_diff = float('inf')
                        closest_vector = None
                        for vec in orbit_vectors:
                            time_elem = vec.find(".//MDATTR[@name='time']")
                            if time_elem is not None:
                                vec_time = datetime.strptime(time_elem.text, "%d-%b-%Y %H:%M:%S.%f")
                                diff = abs((vec_time - scene_center_dt).total_seconds())
                                if diff < min_diff:
                                    min_diff = diff
                                    closest_vector = vec
                        
                        if closest_vector is not None:
                            orbit_vector = closest_vector
                        else:
                            # Fallback to middle vector
                            orbit_vector = orbit_vectors[len(orbit_vectors) // 2]
                    except:
                        # Fallback to middle vector if time parsing fails
                        orbit_vector = orbit_vectors[len(orbit_vectors) // 2]
                else:
                    # Use middle vector if no scene time available
                    orbit_vector = orbit_vectors[len(orbit_vectors) // 2]
                
                # Extract position from selected orbit vector
                x_pos_elem = orbit_vector.find(".//MDATTR[@name='x_pos']")
                y_pos_elem = orbit_vector.find(".//MDATTR[@name='y_pos']")
                z_pos_elem = orbit_vector.find(".//MDATTR[@name='z_pos']")
                
                if x_pos_elem is not None and y_pos_elem is not None and z_pos_elem is not None:
                    pos_x = float(x_pos_elem.text)
                    pos_y = float(y_pos_elem.text)
                    pos_z = float(z_pos_elem.text)
        
        # Alternative: try orbitList section (another format SNAP uses)
        if pos_x is None or pos_y is None or pos_z is None:
            orbit_list = root.find(".//MDElem[@name='orbitList']")
            if orbit_list is not None:
                orbits = orbit_list.findall(".//MDElem[@name='orbit']")
                if orbits:
                    # Use middle orbit
                    orbit = orbits[len(orbits) // 2]
                    position_elem = orbit.find(".//MDElem[@name='position']")
                    if position_elem is not None:
                        x_elem = position_elem.find(".//MDATTR[@name='x']")
                        y_elem = position_elem.find(".//MDATTR[@name='y']")
                        z_elem = position_elem.find(".//MDATTR[@name='z']")
                        if x_elem is not None and y_elem is not None and z_elem is not None:
                            pos_x = float(x_elem.text)
                            pos_y = float(y_elem.text)
                            pos_z = float(z_elem.text)
        
        if pos_x is None or pos_y is None or pos_z is None:
            raise RuntimeError(f"Could not find orbit state vector position in {dim_file}. Make sure Apply-Orbit-File has been run.")
        
        pos = np.array([pos_x, pos_y, pos_z], dtype=float)

        # Scene center geolocation from bounding box
        lat = None
        lon = None
        h = 0.0
        
        try:
            first_near_lat = root.find(".//MDATTR[@name='first_near_lat']")
            first_near_long = root.find(".//MDATTR[@name='first_near_long']")
            last_far_lat = root.find(".//MDATTR[@name='last_far_lat']")
            last_far_long = root.find(".//MDATTR[@name='last_far_long']")
            
            if all([first_near_lat, first_near_long, last_far_lat, last_far_long]):
                # Use center of bounding box as scene center
                lat = (float(first_near_lat.text) + float(last_far_lat.text)) / 2.0
                lon = (float(first_near_long.text) + float(last_far_long.text)) / 2.0
                
                # Try to get average height if available
                scene_avg_height = root.find(".//MDATTR[@name='scene_average_height']")
                if scene_avg_height is not None:
                    h = float(scene_avg_height.text)
        except:
            pass

        if lat is None or lon is None:
            raise RuntimeError(f"Could not find scene center coordinates in {dim_file}")

        return pos, lat, lon, h

    def _geodetic_to_ecef(self, lat, lon, h):
        """Convert WGS84 geodetic coordinates (deg, deg, m) to ECEF (m)."""
        a = 6378137.0
        e2 = 6.69437999014e-3
        lat_rad = np.deg2rad(lat)
        lon_rad = np.deg2rad(lon)
        N = a / np.sqrt(1 - e2 * np.sin(lat_rad) ** 2)
        X = (N + h) * np.cos(lat_rad) * np.cos(lon_rad)
        Y = (N + h) * np.cos(lat_rad) * np.sin(lon_rad)
        Z = (N * (1 - e2) + h) * np.sin(lat_rad)
        return np.array([X, Y, Z], dtype=float)

    def _compute_bperp_s1(self, master_dim, slave_dim):
        """
        Compute perpendicular baseline between two Sentinel-1 images
        using orbit state vectors in the SNAP .dim file.
        """
        # Read metadata
        Pm, latm, lonm, hm = self._read_s1_metadata(master_dim)
        Ps, lats, lons, hs = self._read_s1_metadata(slave_dim)

        # Scene center (from master) in ECEF
        target = self._geodetic_to_ecef(latm, lonm, hm)

        # LOS unit vector from master to target
        rm = target - Pm
        r_hat = rm / np.linalg.norm(rm)

        # Baseline vector (slave - master)
        B = Ps - Pm

        # Perpendicular component of baseline
        B_perp = np.linalg.norm(B - np.dot(B, r_hat) * r_hat)
        return float(B_perp)

    def _find_s1_dim_in_folder(self, root_folder):
        """Recursively find the first Sentinel-1 .dim file in a folder."""
        if not os.path.exists(root_folder):
            return None
        for dirpath, _, filenames in os.walk(root_folder):
            for fname in filenames:
                if not fname.lower().endswith('.dim'):
                    continue
                dim_path = os.path.join(dirpath, fname)
                try:
                    tree = ET.parse(dim_path)
                    root = tree.getroot()
                    # Check for S1 sensor type
                    sensor_elem = root.find(".//MDATTR[@name='sensor']")
                    has_s1_sensor = sensor_elem is not None and ('S1' in sensor_elem.text or 'Sentinel-1' in sensor_elem.text)
                    
                    # Check for Orbit_State_Vectors section (main indicator)
                    orbit_vectors = root.find(".//MDElem[@name='Orbit_State_Vectors']")
                    has_orbit_vectors = orbit_vectors is not None
                    
                    # Check for orbitList section (alternative format)
                    orbit_list = root.find(".//MDElem[@name='orbitList']")
                    has_orbit_list = orbit_list is not None
                    
                    if has_s1_sensor or has_orbit_vectors or has_orbit_list:
                        return dim_path
                except:
                    continue
        return None

    def _has_s1_data(self):
        """Check if slaves folder contains Sentinel-1 .dim products."""
        slaves_root = self.config["project_definition"]["slaves_folder"]
        if not os.path.exists(slaves_root):
            return False
        for dirpath, _, filenames in os.walk(slaves_root):
            for fname in filenames:
                if fname.lower().endswith('.dim'):
                    dim_path = os.path.join(dirpath, fname)
                    try:
                        tree = ET.parse(dim_path)
                        root = tree.getroot()
                        # Check for S1 sensor type
                        sensor_elem = root.find(".//MDATTR[@name='sensor']")
                        has_s1_sensor = sensor_elem is not None and ('S1' in sensor_elem.text or 'Sentinel-1' in sensor_elem.text)
                        
                        # Check for Orbit_State_Vectors section (main indicator)
                        orbit_vectors = root.find(".//MDElem[@name='Orbit_State_Vectors']")
                        has_orbit_vectors = orbit_vectors is not None
                        
                        # Check for orbitList section (alternative format)
                        orbit_list = root.find(".//MDElem[@name='orbitList']")
                        has_orbit_list = orbit_list is not None
                        
                        if has_s1_sensor or has_orbit_vectors or has_orbit_list:
                            return True
                    except:
                        continue
        return False

    def _read_bperp_from_dim(self, dim_file, master_dim_file=None):
        """
        Read perpendicular baseline from SNAP .dim file.
        If master_dim_file is provided, compute relative baseline (slave - master).
        Otherwise, return absolute baseline if available.
        """
        try:
            tree = ET.parse(dim_file)
            root = tree.getroot()
            
            # Extract Perp Baseline from MDATTR
            perp_baseline_elems = root.findall(".//MDATTR[@name='Perp Baseline']")
            if perp_baseline_elems:
                # Usually the second element is the perpendicular baseline
                if len(perp_baseline_elems) > 1:
                    slave_bperp = float(perp_baseline_elems[1].text)
                else:
                    slave_bperp = float(perp_baseline_elems[0].text)
                
                # If master is provided, compute relative baseline
                if master_dim_file and os.path.exists(master_dim_file):
                    try:
                        master_tree = ET.parse(master_dim_file)
                        master_root = master_tree.getroot()
                        master_perp = master_root.findall(".//MDATTR[@name='Perp Baseline']")
                        if master_perp:
                            if len(master_perp) > 1:
                                master_bperp = float(master_perp[1].text)
                            else:
                                master_bperp = float(master_perp[0].text)
                            # Return relative baseline (slave - master)
                            return slave_bperp - master_bperp
                    except:
                        pass
                
                # Return absolute baseline if no master or master parsing failed
                return slave_bperp
            
            return 0.0
        except Exception as e:
            print(f"-> Warning: Failed to read baseline from {dim_file}: {e}")
            return 0.0

    def _select_optimal_reference(self, dates, bperp, wt=1.0, wb=1.0):
        """
        SNAP-style optimal reference selection based on temporal and
        perpendicular baseline spreads.

        dates : list of datetime.date
        bperp : list/array of perpendicular baselines (meters)
        """
        import datetime as _dt

        # Convert to datetime if needed
        dates = [
            _dt.datetime.strptime(d, "%Y-%m-%d") if isinstance(d, str) else d
            for d in dates
        ]

        dates = np.array(dates)
        bperp = np.array(bperp, dtype=float)

        N = len(dates)
        if N == 0:
            raise ValueError("No dates provided to _select_optimal_reference")

        # Temporal baselines in days
        t = np.array([(d - dates[0]).days for d in dates], dtype=float)
        temp_baseline_matrix = np.abs(t[:, None] - t[None, :])

        # Perpendicular baseline matrix
        perp_baseline_matrix = np.abs(bperp[:, None] - bperp[None, :])

        # Score for each candidate reference
        scores = np.zeros(N, dtype=float)
        for i in range(N):
            sigma_temp = np.std(temp_baseline_matrix[i, :])
            sigma_perp = np.std(perp_baseline_matrix[i, :])
            scores[i] = wt * sigma_temp + wb * sigma_perp

        ref_index = int(np.argmin(scores))
        return ref_index, float(scores[ref_index]), scores

    def _select_optimal_master_s1(self, wt=1.0, wb=1.0):
        """
        Select optimal master date for Sentinel-1 stack using
        temporal + perpendicular baseline spread.

        Returns selected master folder name (YYYYMMDD).
        """
        slaves_root = self.config["project_definition"]["slaves_folder"]
        if not os.path.exists(slaves_root):
            raise RuntimeError("Slaves folder does not exist for S1 master selection")

        # Date folders (YYYYMMDD)
        date_folders = sorted(
            f for f in os.listdir(slaves_root)
            if os.path.isdir(os.path.join(slaves_root, f)) and re.match(r'^\d{8}$', f)
        )
        if not date_folders:
            raise RuntimeError("No date folders found in slaves folder for S1 master selection")

        # Use first date as temporary reference for bperp computation
        ref_date = date_folders[0]
        ref_folder = os.path.join(slaves_root, ref_date)
        ref_dim = self._find_s1_dim_in_folder(ref_folder)
        if not ref_dim:
            raise RuntimeError(f"No S1 .dim file found in reference folder {ref_folder}")

        dates = []
        bperp_list = []

        for date_str in date_folders:
            folder = os.path.join(slaves_root, date_str)
            dim_path = self._find_s1_dim_in_folder(folder)
            if not dim_path:
                print(f"-> Warning: No S1 .dim file found in {folder}, skipping from optimal master search")
                continue

            # Date as datetime.date
            date_obj = datetime.strptime(date_str, "%Y%m%d").date()

            if date_str == ref_date:
                bperp = 0.0
            else:
                try:
                    bperp = self._compute_bperp_s1(ref_dim, dim_path)
                except Exception as e:
                    print(f"-> Warning: Failed to compute bperp for {date_str}: {e}")
                    continue

            dates.append(date_obj)
            bperp_list.append(bperp)

        if not dates:
            raise RuntimeError("No valid S1 dates with computed baselines for master selection")

        ref_index, ref_score, scores = self._select_optimal_reference(dates, bperp_list, wt=wt, wb=wb)
        selected_date = date_folders[ref_index]
        print(f"-> S1 optimal reference index: {ref_index}, date: {selected_date}, score: {ref_score:.3f}")
        return selected_date

    def check_master_data_completeness(self, date_str):
        """
        Check if master data exists and is complete for a given date in either master or slaves folder.
        Returns True if data exists and is complete, False otherwise.
        """
        # Check master folder first
        master_folder = os.path.join(self.config["project_definition"]["master_folder"], date_str)
        if os.path.exists(master_folder):
            folder_contents = os.listdir(master_folder)
            if folder_contents:
                # Check for .zip files first - if found, raw data is present
                has_zip = any(f.endswith('.zip') for f in folder_contents)
                if has_zip:
                    print(f"-> Raw data (.zip) detected in master folder for {date_str}. Skipping download.")
                    return True
                
                # Check for .dim and .data files
                has_dim = any(f.endswith('.dim') for f in folder_contents)
                has_data = any(f.endswith('.data') for f in folder_contents)
                
                if has_dim and has_data:
                    # Check if .dim file is not empty
                    dim_files = [f for f in folder_contents if f.endswith('.dim')]
                    if dim_files:
                        dim_path = os.path.join(master_folder, dim_files[0])
                        if os.path.getsize(dim_path) > 0:
                            print(f"-> Complete processed data found in master folder for {date_str}. Skipping download.")
                            return True
                        else:
                            print(f"-> Master .dim file for {date_str} is empty")
                    else:
                        print(f"-> Master folder for {date_str} missing .dim file")
                else:
                    print(f"-> Master folder for {date_str} missing .dim or .data files")
            else:
                print(f"-> Master folder for {date_str} is empty")
        else:
            print(f"-> Master folder for {date_str} does not exist")
        
        # Check slaves folder
        slaves_folder = os.path.join(self.config["project_definition"]["slaves_folder"], date_str)
        if os.path.exists(slaves_folder):
            folder_contents = os.listdir(slaves_folder)
            if folder_contents:
                # Check for .zip files first - if found, raw data is present
                has_zip = any(f.endswith('.zip') for f in folder_contents)
                if has_zip:
                    print(f"-> Raw data (.zip) detected in slaves folder for {date_str}. Skipping download.")
                    return True
                
                # Check for .dim and .data files
                has_dim = any(f.endswith('.dim') for f in folder_contents)
                has_data = any(f.endswith('.data') for f in folder_contents)
                
                if has_dim and has_data:
                    # Check if .dim file is not empty
                    dim_files = [f for f in folder_contents if f.endswith('.dim')]
                    if dim_files:
                        dim_path = os.path.join(slaves_folder, dim_files[0])
                        if os.path.getsize(dim_path) > 0:
                            print(f"-> Complete processed data found in slaves folder for {date_str}. Skipping download.")
                            return True
                        else:
                            print(f"-> Slaves .dim file for {date_str} is empty")
                    else:
                        print(f"-> Slaves folder for {date_str} missing .dim file")
                else:
                    print(f"-> Slaves folder for {date_str} missing .dim or .data files")
            else:
                print(f"-> Slaves folder for {date_str} is empty")
        else:
            print(f"-> Slaves folder for {date_str} does not exist")
        
        print(f"-> No complete data found for {date_str} in master or slaves folders")
        return False

    def trigger_single_date_download(self, date_str):
        """
        Trigger download for a specific date when master data is missing or incomplete.
        """
        try:
            print(f"-> Triggering download for missing master date: {date_str}")
            
            # Convert date string to datetime for search
            search_date = datetime.strptime(date_str, "%Y%m%d")
            start_date = search_date - timedelta(days=1)
            end_date = search_date + timedelta(days=1)
            
            # Search for the specific date
            searcher = Search_Download(self.project_name)
            results = searcher.search(start=start_date, end=end_date)
            
            if not results:
                print(f"-> No data found for date {date_str}")
                return False
            
            # Filter results to find exact date match
            matching_results = []
            for result in results:
                result_date = result.properties['fileID'][17:25]
                if result_date == date_str:
                    matching_results.append(result)
            
            if not matching_results:
                print(f"-> No exact date match found for {date_str}")
                return False
            
            # Create master folder for this date first
            master_folder = os.path.join(self.config["project_definition"]["master_folder"], date_str)
            os.makedirs(master_folder, exist_ok=True)
            
            # Download directly to master folder
            print(f"-> Found {len(matching_results)} matching products for {date_str}")
            print(f"-> Downloading directly to master folder: {master_folder}")
            searcher.download(matching_results, master_folder)
            
            # Verify the download was successful
            downloaded_file = None
            for file in os.listdir(master_folder):
                if file.endswith('.zip') and date_str in file:
                    downloaded_file = file
                    break
            
            if downloaded_file:
                print(f"-> Successfully downloaded {downloaded_file} directly to master folder")
                return True
            else:
                print(f"-> Downloaded file not found in master folder for {date_str}")
                return False
                
        except Exception as e:
            print(f"-> Error downloading data for {date_str}: {str(e)}")
            return False

    def modify_master(self, master_info):
        """Modify the project.conf file with the new MASTER and OLD_MASTER values."""
        self.config['project_definition']['master'] = str(master_info[0]).replace('\\', '/').replace('//', '/')
        self.config['processing_parameters']['old_master'] = master_info[1][0:8]
        self.config_parser.update_project_config(self.project_name, self.config)
        self.config_parser._load_config()
        self.config = self.config_parser.get_project_config(self.project_name)

    def get_files_in_directory(self, directory, extension=None):
        """Returns a sorted list of unique filenames (or specific extensions) from a directory."""
        if not os.path.exists(directory):
            return []
        return sorted(set(
            f for f in os.listdir(directory) if (not extension or f.endswith(extension))
        ))

    def move_slaves(self, exclude=None):
        if len(self.raw_files) > 0:
            self.raw_files = os.listdir(self.config["project_definition"]["raw_data_folder"])
            for item in self.raw_files:
                src_path = os.path.join(self.config["project_definition"]["raw_data_folder"], item)
                dest_path = os.path.join(self.config["project_definition"]["slaves_folder"], item[17:25])
                if not os.path.exists(dest_path):
                    os.makedirs(dest_path, exist_ok=True)
                shutil.move(src_path, dest_path)
        if len(os.listdir(self.config["project_definition"]["master_folder"])) >= 2:
            exclude = os.path.split(exclude)[1][17:25] if ".zip" in exclude else exclude.replace("\\", "/").split("/")[-1]
            for item in os.listdir(self.config["project_definition"]["master_folder"]):
                if item != exclude:
                    src_path = os.path.join(self.config["project_definition"]["master_folder"], item)
                    try:
                        shutil.move(src_path, self.config["project_definition"]["slaves_folder"])
                    except:
                        pass

    def move_master(self, src_dir):
        if not os.path.isdir(src_dir):
            date = os.path.split(src_dir)[1][17:25]
            dest = os.path.join(self.config["project_definition"]["master_folder"], date)
            if not date in os.listdir(self.config["project_definition"]["master_folder"]):
                os.makedirs(dest, exist_ok=True)
            shutil.move(src_dir, dest)
        else:
            shutil.move(src_dir, self.config["project_definition"]["master_folder"])
        
    def master_to_slave(self, om, cm):
        print(f"Master to slave: {om} -> {cm}")
        if not os.path.exists(os.path.join(self.config["project_definition"]["slaves_folder"], om)):
            return
        
        # Extract original subswath from the old master filename
        old_master = os.path.join(self.config["project_definition"]["slaves_folder"], om, om+"_M.dim")
        original_subswath = None
        
        # Try to find the original subswath from the filename pattern
        import re
        if "_IW1" in om:
            original_subswath = "IW1"
        elif "_IW2" in om:
            original_subswath = "IW2"
        elif "_IW3" in om:
            original_subswath = "IW3"
        else:
            # Fallback to current config if no pattern found
            original_subswath = self.config['processing_parameters']['iw1']
            print(f"-> Warning: Could not detect original subswath from filename, using config value: {original_subswath}")
        
        print(f"-> Preserving original subswath: {original_subswath}")
        new_slave = os.path.join(self.config["project_definition"]["slaves_folder"], om, om+"_M").replace("_M", f"_{original_subswath}.dim")
        
        graphxml = os.path.join(self.config["project_definition"]["graphs_folder"], 'toslaves.xml')
        
        with open(graphxml, 'r') as file:
            filedata = file.read()
            filedata = filedata.replace('SOURCE', old_master)
            filedata = filedata.replace('OUTPUT', new_slave)
        
        with open(self.graph2runms, 'w') as file:
            file.write(filedata)
        
        if (om in cm) or (new_slave in os.listdir(os.path.join(self.config["project_definition"]["slaves_folder"], om))):
            print("-> Converted M-S data detected. Skipping...")
        else:
            print("-> Converting M-S...")
            args = [self.config["snap_gpt"]["gptbin_path"], self.graph2runms, '-c', str(self.config["computing_resources"]["cache"]), '-q', str(self.config["computing_resources"]["cpu"])]
            process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            process.communicate()
            time.sleep(2)
            # Only remove the old master files after successful conversion to slave format
            # Check if the new slave file was created successfully before removing old master
            if os.path.exists(new_slave):
                try:
                    os.remove(old_master)
                    shutil.rmtree(old_master.replace(".dim", ".data"))
                except:
                    pass
            print("-> Converting DONE")
        
    def slave_to_master(self, om, cm, master_folder):
        current_master = os.path.join(self.config["project_definition"]["master_folder"], os.listdir(self.config["project_definition"]["master_folder"])[0])
        current_master = [os.path.join(current_master, f) for f in os.listdir(current_master) if '.dim' in f]
        if current_master:
            current_master = current_master[0]
            
            # Extract original subswath from the current master filename
            current_master_filename = os.path.split(current_master)[1]
            original_subswath = None
            
            # Try to find the original subswath from the filename pattern
            if "_IW1" in current_master_filename:
                original_subswath = "IW1"
            elif "_IW2" in current_master_filename:
                original_subswath = "IW2"
            elif "_IW3" in current_master_filename:
                original_subswath = "IW3"
            else:
                # Fallback to current config if no pattern found
                original_subswath = self.config['processing_parameters']['iw1']
                print(f"-> Warning: Could not detect original subswath from filename, using config value: {original_subswath}")
            
            print(f"-> Preserving original subswath: {original_subswath}")
            new_master_output = current_master.replace(f"_{original_subswath}", "_M")
        
            graphxml = os.path.join(self.config["project_definition"]["graphs_folder"], 'tomaster.xml')
            with open(graphxml, 'r') as file:
                filedata = file.read()
                filedata = filedata.replace('SOURCE', current_master)
                filedata = filedata.replace('OUTPUT', new_master_output)
            
            with open(self.graph2runsm, 'w') as file:
                file.write(filedata)
                
            expected_master_filename = os.path.split(new_master_output)[1]
            if (om in cm) and (expected_master_filename in os.listdir(os.path.split(current_master)[0])):
                print("-> Converted S-M data detected. Skipping...")
            else:
                print("-> Converting S-M...")
                args = [self.config["snap_gpt"]["gptbin_path"], self.graph2runsm, '-c', str(self.config["computing_resources"]["cache"]), '-q', str(self.config["computing_resources"]["cpu"])]
                process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                process.communicate()
                time.sleep(2)
                os.remove(current_master)
                shutil.rmtree(current_master.replace(".dim", ".data"))
                print("-> Converting DONE")
        else:
            if any(['.zip' in f for f in os.listdir(os.path.join(self.config["project_definition"]["master_folder"], os.listdir(self.config["project_definition"]["master_folder"])[0]))]):
                print(f"-> Raw data with ZIP detected. Skipping...\n")
            else:
                print(f"-> No data found. Skipping...\n")

    def select_master(self):
        if self.identity_master:
            selected_master = [f for f in self.all_files if str(self.identity_master) in f][0]
            print(f"Selected MASTER = {selected_master}\n")
            
            # Extract date from selected master
            master_date = selected_master[17:25] if len(selected_master) > 25 else selected_master
            
            # Check if master data exists and is complete
            if not self.check_master_data_completeness(master_date):
                print(f"-> Master data for {master_date} is missing or incomplete")
                print(f"-> Attempting to download missing data...")
                
                # Try to download the missing data
                download_success = self.trigger_single_date_download(master_date)
                if not download_success:
                    print(f"-> Failed to download data for {master_date}")
                    print(f"-> Please check manually or try a different master date")
                    sys.exit(1)
                else:
                    print(f"-> Successfully downloaded data for {master_date}")
                    # Refresh the file lists after download
                    self.master_files = self.get_files_in_directory(self.config["project_definition"]["master_folder"])
                    self.slave_files = self.get_files_in_directory(self.config["project_definition"]["slaves_folder"])
                    self.all_files = sorted(set(self.raw_files + self.master_files + self.slave_files))
            
            if self.reset_master:
                # Handle both filename and date string
                if len(selected_master) == 8 and selected_master.isdigit():
                    master_in = "s"  # Date string means it's from slaves folder
                else:
                    master_in = "r" if selected_master in self.raw_files else "s" if selected_master in self.slave_files else "m"
            else:
                master_in = "m"
            old_master = self.master_files[0] if self.master_files else self.config["project_definition"]["master"].split("/")[-1] if "/" in self.config["project_definition"]["master"] else self.config["project_definition"]["master"].split("\\")[-1]
                
            # Determine master folder - use date if it's a date string, otherwise extract from filename
            if len(selected_master) == 8 and selected_master.isdigit():
                master_folder = os.path.join(self.config["project_definition"]["master_folder"], selected_master)
            else:
                master_folder = os.path.join(self.config["project_definition"]["master_folder"], selected_master[17:25] if master_in=="r" else selected_master)
            # Determine output name based on whether selected_master is a date string or filename
            if len(selected_master) == 8 and selected_master.isdigit():
                # It's a date string, look for existing .dim file or construct path
                output_name = os.path.join(master_folder, f"{selected_master}_M.dim")
            else:
                output_name = f"{master_folder}/{selected_master}_M.dim" if not '.zip' in selected_master else \
                            master_folder + f"/{selected_master[17:25] if master_in=='r' else selected_master}_M.dim"

            # Move master file
            if master_folder == os.path.split(self.config["project_definition"]["master"])[0].split("/")[-1]:
                print("-> No MASTER date changes. Skipping reselecting...\n")
                sys.exit(0)
            if master_in == "s":
                print("-> New MASTER found in /slaves/")
                if len(selected_master) == 8 and selected_master.isdigit():
                    self.move_master(os.path.join(self.config["project_definition"]["slaves_folder"], selected_master))
                else:
                    self.move_master(os.path.join(self.config["project_definition"]["slaves_folder"], selected_master))
            elif master_in == "r":
                print("-> New MASTER found in /raw/")
                self.move_master(os.path.join(self.config["project_definition"]["raw_data_folder"], selected_master))
            time.sleep(1)
            
            # Move slaves
            self.move_slaves(selected_master)

            print(f"Moved {selected_master} to {master_folder}")
            self.modify_master([output_name, old_master])
            print("New MASTER updated to configuration\n")
            
            # Convert master-slave
            cm = self.config["project_definition"]["master"]
            om = self.config["processing_parameters"]["old_master"]
                        
            print("Converting old-new MASTER...")
            if '.zip' in selected_master:
                print("Raw data detected. Skipping reformatting MASTER file...") 
            else:
                self.slave_to_master(om, cm, self.config["project_definition"]["master_folder"])
                time.sleep(1)
                self.master_to_slave(om, cm)
                time.sleep(1)
            print("\n")
        else:
            # If S1 data are present, use optimal-reference selection
            selected_master_date = None
            if self._has_s1_data():
                try:
                    selected_master_date = self._select_optimal_master_s1()
                    print("-> Using Sentinel-1 optimal-reference master selection (temporal + perpendicular baseline).")
                except Exception as e:
                    print(f"-> Warning: S1 optimal master selection failed ({e}), falling back to default selection.")
            
            if selected_master_date:
                # Find the file matching this date
                matching_files = [f for f in self.all_files if selected_master_date in f]
                if matching_files:
                    selected_master = matching_files[0]
                else:
                    # If no matching file found, use the date string directly
                    selected_master = selected_master_date
            else:
                selected_master = self.all_files[int(len(self.all_files) // 2)] if len(self.all_files) > 2 else self.all_files[0]
            if self.reset_master:
                print(f"Selected MASTER = {selected_master}\n")
                # Handle both filename and date string
                if len(selected_master) == 8 and selected_master.isdigit():
                    master_in = "s"  # Date string means it's from slaves folder
                else:
                    master_in = "r" if selected_master in self.raw_files else "s" if selected_master in self.slave_files else "m"
            else:
                master_in = "m"
            old_master = self.master_files[0] if self.master_files else self.config["project_definition"]["master"].split("/")[-1] if "/" in self.config["project_definition"]["master"] else self.config["project_definition"]["master"].split("\\")[-1]
            
            # Check current master data completeness if not resetting
            if not self.reset_master and self.master_files:
                current_master_date = self.master_files[0]
                if not self.check_master_data_completeness(current_master_date):
                    print(f"-> Current master data for {current_master_date} is missing or incomplete")
                    print(f"-> Attempting to download missing data...")
                    
                    # Try to download the missing data
                    download_success = self.trigger_single_date_download(current_master_date)
                    if not download_success:
                        print(f"-> Failed to download data for {current_master_date}")
                        print(f"-> Forcing master re-selection...")
                        self.no_initial_master = True
                        self.reset_master = True
                    else:
                        print(f"-> Successfully downloaded data for {current_master_date}")
                        # Refresh the file lists after download
                        self.master_files = self.get_files_in_directory(self.config["project_definition"]["master_folder"])
                        self.slave_files = self.get_files_in_directory(self.config["project_definition"]["slaves_folder"])
                        self.all_files = sorted(set(self.raw_files + self.master_files + self.slave_files))
            
            if not self.master_files:
                print("No current master, forcing re-selection.")
                self.no_initial_master = True
                self.reset_master = True

            if self.reset_master:
                print("Reselecting MASTER...") 
                
                # Determine master folder - use date if it's a date string, otherwise extract from filename
                if len(selected_master) == 8 and selected_master.isdigit():
                    master_folder = os.path.join(self.config["project_definition"]["master_folder"], selected_master)
                else:
                    master_folder = os.path.join(self.config["project_definition"]["master_folder"], selected_master[17:25] if master_in=="r" else selected_master)
                
                # Determine output name based on whether selected_master is a date string or filename
                if len(selected_master) == 8 and selected_master.isdigit():
                    output_name = os.path.join(master_folder, f"{selected_master}_M.dim")
                else:
                    output_name = f"{master_folder}/{selected_master}_M.dim" if not ".zip" in selected_master else \
                                master_folder + f"/{selected_master[17:25]}_M.dim"

                # Move master file
                if master_folder == os.path.split(self.config["project_definition"]["master"])[0].split("/")[-1]:
                    print("-> No MASTER date changes. Skipping reselecting...\n")
                    sys.exit(0)
                if master_in == "s":
                    print("-> New MASTER found in /slaves/")
                    if len(selected_master) == 8 and selected_master.isdigit():
                        self.move_master(os.path.join(self.config["project_definition"]["slaves_folder"], selected_master))
                    else:
                        self.move_master(os.path.join(self.config["project_definition"]["slaves_folder"], selected_master))
                elif master_in == "r":
                    print("-> New MASTER found in /raw/")
                    self.move_master(os.path.join(self.config["project_definition"]["raw_data_folder"], selected_master))
                time.sleep(1)
                
                # Move slaves
                self.move_slaves(selected_master)

                print(f"Moved {selected_master} to {master_folder}")
                self.modify_master([output_name, old_master])
                print("New MASTER updated to configuration\n")
                
                # Convert master-slave
                cm = self.config["project_definition"]["master"]
                om = self.config["processing_parameters"]["old_master"]
                            
                print("Converting old-new MASTER...")
                if '.zip' in selected_master:
                    print("Raw data detected. Skipping reformatting MASTER file...") 
                else:
                    self.slave_to_master(om, cm, master_folder)
                    time.sleep(1)
                    self.master_to_slave(om, cm)
                    time.sleep(1)
                print("\n")

            else:
                master_subfolders = [folder for folder in os.listdir(self.config["project_definition"]["master_folder"]) if os.path.isdir(os.path.join(self.config["project_definition"]["master_folder"], folder))]
                empty_master_subfolder = next((sub for sub in master_subfolders if not os.listdir(os.path.join(self.config["project_definition"]["master_folder"], sub))), None)

                if empty_master_subfolder:
                    try:
                        print(f"Detected empty master folder: {empty_master_subfolder}, searching for {selected_master}...")
                        possible_locations = [self.config["project_definition"]["slaves_folder"], self.config["project_definition"]["raw_data_folder"]]
                        for loc in possible_locations:
                            if selected_master in os.listdir(loc):
                                print(f"Moving {selected_master} from {loc} to master folder {empty_master_subfolder}")
                                shutil.move(os.path.join(loc, selected_master), os.path.join(self.config["project_definition"]["master_folder"], empty_master_subfolder))
                                break
                    except:
                        print("Selected master data is missing. Check manually")

                self.move_slaves(selected_master)
                self.modify_master([None, old_master])
                print("Keeping current MASTER.")

        return selected_master

if __name__ == "__main__":
    try:
        MasterSelect(1).select_master()
    except Exception as e:
        print(f"Select master fails due to\n{e}")
        