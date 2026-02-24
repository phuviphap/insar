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
import bisect

project_path = os.path.abspath(os.path.join(__file__, '../../../..')).replace("/config", "")
sys.path.append(project_path)
from config.parser import ConfigParser
from modules.utils.single_search_download import Search_Download, Downloader
from modules.utils.imagery_db import ImageryDB

class MasterSelect:
    def __init__(self, reest_flag, identity_master, subprocess=False, project_name="default"):
        super().__init__()
        
        self.reset_master = bool(int(reest_flag))  # 0 or 1 (reselect)
        self.subprocess = subprocess
        self.identity_master = identity_master

        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
                    
        imagery_root = self.config.get("imagery", {}).get("root_folder")
        # Base project name for imagery DB
        base_project = self.project_name
        if base_project.endswith("_DESC") or base_project.endswith("_ASC"):
            base_project = base_project.rsplit("_", 1)[0]
        self.imagery_db = ImageryDB(imagery_root, project_name=base_project) if imagery_root else None

        self.graph2runms = os.path.join(self.config["project_definition"]["graphs_folder"], "toslaves2run.xml")
        self.graph2runsm = os.path.join(self.config["project_definition"]["graphs_folder"], "tomaster2run.xml")
        self.plf = platform.system()
        
        self.completed = open(self.config["cache_files"]["download_cache"], "r").readlines()

        # Discovery of available scenes via ImageryDB or filesystem fallback
        self.raw_files = []
        self.master_files = []
        self.slave_files = []
        
        # Get frame and direction from config to filter imagery
        direction = "DESCENDING"
        if self.project_name.endswith("_DESC"): direction = "DESCENDING"
        elif self.project_name.endswith("_ASC"): direction = "ASCENDING"
        else: direction = self.config.get("search_parameters", {}).get("direction", "DESCENDING")

        frame = self.config.get("search_parameters", {}).get("frame")
        start_date = self.config.get("search_parameters", {}).get("start_date")
        end_date = self.config.get("search_parameters", {}).get("end_date")

        if self.imagery_db:
            products = self.imagery_db.list_ready_products(direction=direction, frame=frame, start_date=start_date, end_date=end_date)
            # Find current master from config
            current_master_path = self.config["project_definition"].get("master")
            current_master_date = None
            if current_master_path:
                current_master_date = os.path.basename(current_master_path)[:8]

            for p in products:
                if p["date"] == current_master_date:
                    self.master_files.append(p["date"])
                else:
                    self.slave_files.append(p["date"])
        else:
            # Fallback to old structure if imagery DB is not configured
            self.master_files = self.get_files_in_directory(self.config["project_definition"]["master_folder"])
            self.slave_files = self.get_files_in_directory(self.config["project_definition"]["slaves_folder"])
        
        self.all_files = sorted(set(self.raw_files + self.master_files + self.slave_files))
        
        self.no_initial_master = False

    # ------------------------------------------------------------------
    # Sentinel-1 baseline and optimal-master utilities
    # ------------------------------------------------------------------
    def _lagrange_val(self, x_list, y_list, x_target):
        """Lagrange polynomial evaluation."""
        x_list = np.array(x_list)
        y_list = np.array(y_list)
        n = len(x_list)
        val = 0.0
        for i in range(n):
            li = 1.0
            for j in range(n):
                if i != j:
                    li *= (x_target - x_list[j]) / (x_list[i] - x_list[j])
            val += y_list[i] * li
        return val

    def _interpolate_orbit(self, orbit_data, target_dt):
        """Interpolate orbit position and velocity at target_dt using 8-point Lagrange."""
        if not orbit_data:
            return None, None
            
        orbit_data = sorted(orbit_data, key=lambda x: x['time'])
        times = [d['time'] for d in orbit_data]
        
        idx = bisect.bisect_left(times, target_dt)
        
        n_points = 8
        half = n_points // 2
        start = max(0, idx - half)
        end = min(len(orbit_data), start + n_points)
        if end == len(orbit_data):
            start = max(0, end - n_points)
        elif start == 0:
            end = min(len(orbit_data), n_points)
            
        points = orbit_data[start:end]
        if not points:
            return None, None
            
        t0 = points[0]['time']
        x = [(p['time'] - t0).total_seconds() for p in points]
        target_x = (target_dt - t0).total_seconds()
        
        pos = np.zeros(3)
        vel = np.zeros(3)
        for i in range(3):
            pos[i] = self._lagrange_val(x, [p['pos'][i] for p in points], target_x)
            vel[i] = self._lagrange_val(x, [p['vel'][i] for p in points], target_x)
            
        return pos, vel

    def _read_s1_metadata(self, dim_file):
        """
        Read Sentinel-1 SNAP .dim file and extract:
        - satellite ECEF position and velocity via Lagrange interpolation
        - scene center geolocation (lat/lon) and average scene height
        """
        tree = ET.parse(dim_file)
        root = tree.getroot()

        # 1. Extract Scene Time
        scene_center_dt = None
        try:
            scene_start_elem = root.find(".//PRODUCT_SCENE_RASTER_START_TIME")
            scene_stop_elem = root.find(".//PRODUCT_SCENE_RASTER_STOP_TIME")
            if scene_start_elem is not None and scene_stop_elem is not None:
                start_dt = datetime.strptime(scene_start_elem.text, "%d-%b-%Y %H:%M:%S.%f")
                stop_dt = datetime.strptime(scene_stop_elem.text, "%d-%b-%Y %H:%M:%S.%f")
                scene_center_dt = start_dt + (stop_dt - start_dt) / 2
        except:
            pass
        
        # 2. Extract Orbit State Vectors
        orbit_data = []
        orbit_vectors_elem = root.find(".//MDElem[@name='Orbit_State_Vectors']")
        if orbit_vectors_elem is not None:
            for vec in orbit_vectors_elem.iter():
                if vec.tag == 'MDElem' and vec.get('name', '').startswith('orbit_vector'):
                    t_elem = vec.find(".//MDATTR[@name='time']")
                    x_p = vec.find(".//MDATTR[@name='x_pos']")
                    y_p = vec.find(".//MDATTR[@name='y_pos']")
                    z_p = vec.find(".//MDATTR[@name='z_pos']")
                    x_v = vec.find(".//MDATTR[@name='x_vel']")
                    y_v = vec.find(".//MDATTR[@name='y_vel']")
                    z_v = vec.find(".//MDATTR[@name='z_vel']")
                    if all(e is not None for e in [t_elem, x_p, y_p, z_p]):
                        dt = datetime.strptime(t_elem.text, "%d-%b-%Y %H:%M:%S.%f")
                        pos = np.array([float(x_p.text), float(y_p.text), float(z_p.text)])
                        vel = np.array([float(x_v.text) if x_v is not None else 0.0,
                                      float(y_v.text) if y_v is not None else 0.0,
                                      float(z_v.text) if z_v is not None else 0.0])
                        orbit_data.append({'time': dt, 'pos': pos, 'vel': vel})
        
        # Fallback to orbitList
        if not orbit_data:
            orbit_list = root.find(".//MDElem[@name='orbitList']")
            if orbit_list is not None:
                for orbit in orbit_list.findall(".//MDElem[@name='orbit']"):
                    t_elem = orbit.find(".//MDATTR[@name='time']")
                    pos_elem = orbit.find(".//MDElem[@name='position']")
                    vel_elem = orbit.find(".//MDElem[@name='velocity']")
                    if t_elem is not None and pos_elem is not None:
                        dt = datetime.strptime(t_elem.text, "%d-%b-%Y %H:%M:%S.%f")
                        x = pos_elem.find(".//MDATTR[@name='x']")
                        y = pos_elem.find(".//MDATTR[@name='y']")
                        z = pos_elem.find(".//MDATTR[@name='z']")
                        vx = vel_elem.find(".//MDATTR[@name='x']") if vel_elem is not None else None
                        vy = vel_elem.find(".//MDATTR[@name='y']") if vel_elem is not None else None
                        vz = vel_elem.find(".//MDATTR[@name='z']") if vel_elem is not None else None
                        pos = np.array([float(x.text), float(y.text), float(z.text)])
                        vel = np.array([float(vx.text) if vx is not None else 0.0,
                                      float(vy.text) if vy is not None else 0.0,
                                      float(vz.text) if vz is not None else 0.0])
                        orbit_data.append({'time': dt, 'pos': pos, 'vel': vel})

        if not orbit_data:
            raise RuntimeError(f"Could not find orbit state vectors in {dim_file}")

        # 3. Get Position and Velocity at scene center
        if scene_center_dt:
            pos, vel = self._interpolate_orbit(orbit_data, scene_center_dt)
        else:
            mid = orbit_data[len(orbit_data)//2]
            pos, vel = mid['pos'], mid['vel']

        # 4. Scene center geolocation
        lat, lon = None, None
        h = 0.0
        incident_angle = None
        
        try:
            centre_lat = root.find(".//MDATTR[@name='centre_lat']")
            centre_lon = root.find(".//MDATTR[@name='centre_lon']")
            incident_near = root.find(".//MDATTR[@name='incidence_near']")
            incident_far = root.find(".//MDATTR[@name='incidence_far']")
            if all(e is not None for e in [centre_lat, centre_lon, incident_near, incident_far]):
                lat = float(centre_lat.text)
                lon = float(centre_lon.text)
                incident_angle = (float(incident_near.text) + float(incident_far.text)) / 2
        except:
            pass
        
        if lat is None or lon is None:
            # Fallback to bounding box logic
            try:
                lat_attrs = ['first_near_lat', 'first_far_lat', 'last_near_lat', 'last_far_lat']
                lon_attrs = ['first_near_long', 'first_far_long', 'last_near_long', 'last_far_long']
                lats = [float(root.find(f".//MDATTR[@name='{a}']").text) for a in lat_attrs if root.find(f".//MDATTR[@name='{a}']") is not None]
                lons = [float(root.find(f".//MDATTR[@name='{a}']").text) for a in lon_attrs if root.find(f".//MDATTR[@name='{a}']") is not None]
                if lats and lons:
                    lat, lon = sum(lats)/len(lats), sum(lons)/len(lons)
                    incident_near = root.find(".//MDATTR[@name='incident_near']")
                    incident_far = root.find(".//MDATTR[@name='incident_far']")
                    if incident_near is not None and incident_far is not None:
                        incident_angle = (float(incident_near.text) + float(incident_far.text)) / 2
            except:
                pass
        
        if lat is not None and lon is not None:
            try:
                scene_avg_height = root.find(".//MDATTR[@name='scene_average_height']")
                if scene_avg_height is not None:
                    h = float(scene_avg_height.text)
            except:
                pass

        if lat is None or lon is None:
            raise RuntimeError(f"Could not find geolocation metadata in {dim_file}")

        return pos, vel, lat, lon, h, incident_angle

    def _read_doppler_centroid(self, dim_file):
        """
        Read Doppler centroid frequency from SNAP .dim file.
        Returns Doppler centroid frequency in Hz, or None if not found.
        """
        try:
            tree = ET.parse(dim_file)
            root = tree.getroot()
            
            # Find Doppler_Centroid_Coefficients section
            dop_coef_elem = root.find(".//MDElem[@name='Doppler_Centroid_Coefficients']")
            if dop_coef_elem is not None:
                dop_coef_list = None
                for elem in dop_coef_elem.iter():
                    if elem.tag == 'MDElem' and elem.get('name', '').startswith('dop_coef_list'):
                        dop_coef_list = elem
                        break
                
                if dop_coef_list is not None:
                    coeff1 = dop_coef_list.find(".//MDElem[@name='coefficient.1']")
                    if coeff1 is not None:
                        dop_coef_attr = coeff1.find(".//MDATTR[@name='dop_coef']")
                        if dop_coef_attr is not None:
                            prf_elem = root.find(".//MDATTR[@name='pulse_repetition_frequency']")
                            if prf_elem is not None:
                                prf = float(prf_elem.text)
                                return float(dop_coef_attr.text) * prf
                            return float(dop_coef_attr.text)
            
            fdc_elem = root.find(".//MDATTR[@name='doppler_centroid_frequency']")
            if fdc_elem is not None:
                return float(fdc_elem.text)
            return None
        except:
            return None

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
    
    def parse_doppler_from_dim(dim_path):
        """
        Parse Doppler Centroid estimates (dcEstimateList) from a BEAM-DIMAP .dim file.
        Returns a list of dicts with polynomial coefficients and fine DCE samples.
        """
        dim_path = Path(dim_path)
        tree = ET.parse(dim_path)
        root = tree.getroot()

        results = []

        for dc_est in root.findall(".//MDElem[@name='dcEstimate']"):
            az_time = dc_est.find("./MDATTR[@name='azimuthTime']")
            geom_poly = dc_est.find(".//MDElem[@name='geometryDcPolynomial']/MDATTR[@name='geometryDcPolynomial']")
            data_poly = dc_est.find(".//MDElem[@name='dataDcPolynomial']/MDATTR[@name='dataDcPolynomial']")
            t0 = dc_est.find("./MDATTR[@name='t0']")

            azimuth_time = az_time.text if az_time is not None else None
            t0_val = float(t0.text) if t0 is not None else None
            geom_coeffs = [float(x) for x in geom_poly.text.split()] if geom_poly is not None else []
            data_coeffs = [float(x) for x in data_poly.text.split()] if data_poly is not None else []

            # Fine DCE samples
            fine_dce = []
            for fine in dc_est.findall(".//MDElem[@name='fineDce']"):
                slant_time_attr = fine.find("./MDATTR[@name='slantRangeTime']")
                freq_attr = fine.find("./MDATTR[@name='frequency']")
                if slant_time_attr is not None and freq_attr is not None:
                    fine_dce.append((
                        float(slant_time_attr.text),
                        float(freq_attr.text)
                    ))

            results.append({
                "azimuthTime": azimuth_time,
                "t0": t0_val,
                "geometryDcPolynomial": geom_coeffs,
                "dataDcPolynomial": data_coeffs,
                "fineDce": fine_dce
            })

        return results


    def compute_fDC(coeffs, slant_range_time):
        """
        Compute Doppler centroid frequency from polynomial coefficients.
        
        fDC(t) = c0 + c1*t + c2*t^2  (for 3rd order poly)
        """
        if len(coeffs) == 0:
            return None
        return sum(c * (slant_range_time ** i) for i, c in enumerate(coeffs))

    def _compute_bperp_s1(self, master_dim, slave_dim):
        """
        Compute perpendicular baseline between two Sentinel-1 images
        using interpolated orbit state vectors from SNAP .dim files.
        Follows the geometric definition: B_perp = || B - (B.r_hat) * r_hat ||
        Also computes the signed baseline for height ambiguity etc.
        """
        # Read metadata with interpolated position and velocity
        Pm, Vm, latm, lonm, hm, inc_m = self._read_s1_metadata(master_dim)
        Ps, Vs, lats, lons, hs, inc_s = self._read_s1_metadata(slave_dim)

        # Scene center (from master) in ECEF
        target = self._geodetic_to_ecef(latm, lonm, hm)

        # 1. Look vector (from master satellite to ground target)
        r = target - Pm
        r_hat = r / np.linalg.norm(r)

        # 2. Baseline vector (slave - master positions)
        B = Ps - Pm

        # 3. Parallel component
        B_parallel = np.dot(B, r_hat)

        # 4. Perpendicular baseline vector
        B_perp_vec = B - B_parallel * r_hat
        B_perp_mag = np.linalg.norm(B_perp_vec)

        # 5. Sign the baseline
        # Normal to the range-azimuth plane: n = (v x r) / ||v x r||
        # with v = unit velocity vector of the master
        Vm_hat = Vm / np.linalg.norm(Vm)
        n_hat = np.cross(Vm_hat, r_hat)
        n_hat /= np.linalg.norm(n_hat)
        
        sign = np.sign(np.dot(B_perp_vec, n_hat))
        if sign == 0: sign = 1.0 # Default positive if zero
        
        B_perp = sign * B_perp_mag
        
        return float(B_perp), inc_s, inc_m

    def _find_s1_dim_in_folder(self, root_folder):
        """Recursively find the first Sentinel-1 .dim file in a folder."""
        if not os.path.exists(root_folder):
            return None
        
        # Normalize the root folder path to ensure we don't traverse outside it
        root_folder = os.path.abspath(root_folder)
        
        for dirpath, _, filenames in os.walk(root_folder):
            # Ensure we're still within the root folder (safety check)
            if not os.path.abspath(dirpath).startswith(root_folder):
                continue
                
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
        """Check if Sentinel-1 .dim products are available (via ImageryDB or local filesystem)."""
        # If using ImageryDB, check if it has any products first
        if self.imagery_db:
            direction = "DESCENDING"
            if self.project_name.endswith("_DESC"): direction = "DESCENDING"
            elif self.project_name.endswith("_ASC"): direction = "ASCENDING"
            else: direction = self.config.get("search_parameters", {}).get("direction", "DESCENDING")
            frame = self.config.get("search_parameters", {}).get("frame")
            
            # Use list_ready_products to see if any DIM products exist in DB/Archive
            products = self.imagery_db.list_ready_products(direction=direction, frame=frame)
            if products:
                # Assume if products were found by ImageryDB, they are relevant Sentinel-1 products
                return True

        # Fallback to legacy filesystem walk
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
                        # Check for S1 sensor type or orbit vectors
                        sensor_elem = root.find(".//MDATTR[@name='sensor']")
                        has_s1_sensor = sensor_elem is not None and sensor_elem.text and ('S1' in sensor_elem.text or 'Sentinel-1' in sensor_elem.text)
                        
                        has_orbit_vectors = root.find(".//MDElem[@name='Orbit_State_Vectors']") is not None
                        has_orbit_list = root.find(".//MDElem[@name='orbitList']") is not None
                        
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

    def _select_optimal_reference(self, dates, bperp, fdc=None, wt=1.0, wb=1.0, wf=0.1, wh=0.1, date_strings=None, incident_angle=None):
        """
        SNAP-style optimal reference selection based on temporal,
        perpendicular baseline spreads, Doppler centroid differences, and
        height of ambiguity stability.

        dates : list of datetime.date
        bperp : list/array of perpendicular baselines (meters)
        fdc : list/array of Doppler centroid frequencies (Hz), optional
        wt : weight for temporal baseline term (default 1.0)
        wb : weight for perpendicular baseline term (default 1.0)
        wf : weight for Doppler centroid term (default 0.1, lower priority)
        date_strings : optional list of date strings for printing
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

        # Temporal baselines in days (reference-invariant)
        t = np.array([d.toordinal() for d in dates], dtype=float)

        # Normalization factors to keep terms scale-free
        max_dt = np.max(np.abs(t[:, None] - t[None, :])) if N > 1 else 1.0
        max_db = np.max(np.abs(bperp)) if np.max(np.abs(bperp)) > 0 else 1.0

        # Height of ambiguity constants (user provided)
        lambda_const = 0.055465  # meters
        R_const = 830000.0       # meters
        eps = 1e-6

        # SNAP-like scoring:
        #   1) Temporal centrality: mean absolute temporal baseline to all others
        #   2) Perp closeness: mean absolute Bperp to all others
        #   3) Perp symmetry: penalize non-zero mean offset of Bperp
        #   4) Doppler centroid neutrality: mean absolute delta fDC to all others
        scores = np.zeros(N, dtype=float)
        score_breakdown = []  # Store breakdown for each candidate
        
        for i in range(N):
            mean_abs_dt = np.mean(np.abs(t - t[i])) / max_dt
            mean_abs_b = np.mean(np.abs(bperp - bperp[i])) / max_db
            sym_b = np.abs(np.mean(bperp - bperp[i])) / max_db  # skew penalty
            
            score = wt * mean_abs_dt + wb * (mean_abs_b + sym_b)
            temp_term = wt * mean_abs_dt
            bperp_term = wb * (mean_abs_b + sym_b)
            dfdc_term = 0.0
            
            # Add Doppler centroid term if available
            if fdc is not None and len(fdc) == N:
                fdc_arr = np.array(fdc, dtype=float)
                max_df = np.max(np.abs(fdc_arr)) if np.max(np.abs(fdc_arr)) > 0 else 1.0
                mean_abs_dfdc = np.mean(np.abs(fdc_arr - fdc_arr[i])) / max_df
                dfdc_term = wf * mean_abs_dfdc
                score += dfdc_term

            scores[i] = score
            score_breakdown.append({
                'temp': temp_term,
                'bperp': bperp_term,
                'dfdc': dfdc_term,
                'total': score
            })
        
        # Print scoring breakdown
        if date_strings and len(date_strings) == N:
            print(f"{'Date':<12} {'Temp':<10} {'Bperp':<10} {'ΔfDC':<10} {'Total Score':<12}")
            print("-"*70)
            for i in range(N):
                breakdown = score_breakdown[i]
                marker = " <-- SELECTED" if i == np.argmin(scores) else ""
                print(f"{date_strings[i]:<12} {breakdown['temp']:>9.4f} {breakdown['bperp']:>9.4f} "
                      f"{breakdown['dfdc']:>9.4f} {breakdown['total']:>11.4f}{marker}")
        else:
            # Fallback if date_strings not provided
            print(f"{'Index':<8} {'Temp':<10} {'Bperp':<10} {'ΔfDC':<10} {'Total Score':<12}")
            print("-"*70)
            for i in range(N):
                breakdown = score_breakdown[i]
                marker = " <-- SELECTED" if i == np.argmin(scores) else ""
                print(f"{i:<8} {breakdown['temp']:>9.4f} {breakdown['bperp']:>9.4f} "
                      f"{breakdown['dfdc']:>9.4f} {breakdown['total']:>11.4f}{marker}")

        ref_index = int(np.argmin(scores))
        return ref_index, float(scores[ref_index]), scores
    
    def _print_s1_reference_relative_table(self, ref_date_str):
        """
        Print a SNAP-style Sentinel-1 stack table with all parameters
        computed relative to the selected reference image, including:
        - Temporal baseline (days)
        - Perpendicular baseline (m)
        - Doppler centroid difference ΔfDC (Hz)
        """

        import os, re
        import numpy as np
        from datetime import datetime

        slaves_root = self.config["project_definition"]["slaves_folder"]
        master_root = self.config["project_definition"]["master_folder"]

        date_info = []  # (date_str, date_obj, dim_path)
        for root in (slaves_root, master_root):
            if not os.path.exists(root):
                continue
            for d in os.listdir(root):
                if re.match(r"^\d{8}$", d):
                    dim = self._find_s1_dim_in_folder(os.path.join(root, d))
                    if dim:
                        date_info.append((d, datetime.strptime(d, "%Y%m%d").date(), dim))

        date_info = sorted(set(date_info), key=lambda x: x[1])
        if not any(x[0] == ref_date_str for x in date_info):
            raise RuntimeError(f"Reference {ref_date_str} not found among acquisitions.")

        ref_entry = next(x for x in date_info if x[0] == ref_date_str)
        ref_str, ref_date, ref_dim = ref_entry

        lambda_c = 0.055465
        R = 830000.0

        print("\n" + "=" * 140)
        print(f"Sentinel-1 stack parameters relative to reference: {ref_str}")
        print("=" * 140)

        header = (
            f"{'Date':<10} {'Role':<10} "
            f"{'Bperp [m]':>12} {'Btemp [days]':>14} "
            f"{'Modelled Coherence':>18} "
            f"{'ΔfDC [Hz]':>14}"
        )
        print(header)
        print("-" * 140)

        # Reference fDC
        try:
            fdc_ref = self._compute_center_fDC_from_dim(ref_dim)
        except Exception:
            fdc_ref = None
            
        # Coherence constants
        C_temp = 5.0 * 365.25
        C_perp = 1200.0
        def g(x, c): return max(0.0, 1.0 - abs(x) / c)

        for date_str, date_obj, dim_path in date_info:

            if date_str == ref_str:
                print(
                    f"{date_str:<10} {'Reference':<10} "
                    f"{0.0:>12.2f} {0:>14} {1.0:>18.2f} {'-':>14}"
                )
                continue

            # Temporal baseline
            btemp_days = abs((date_obj - ref_date).days) # Absolute value for coherence
            btemp_signed = (date_obj - ref_date).days    # Signed for table

            # Perpendicular baseline and incidence
            try:
                bperp, inc_s, _ = self._compute_bperp_s1(ref_dim, dim_path)
            except:
                bperp = C_perp + 1.0
                inc_s = 0.0

            # Modelled coherence (Pairwise)
            coh_b = g(bperp, C_perp)
            coh_t = g(btemp_days, C_temp)
            coh = coh_b * coh_t
            coh_str = f"{coh:>18.2f}"

            # ΔfDC (Hz)

            # ΔfDC (Hz)
            try:
                fdc_slv = self._compute_center_fDC_from_dim(dim_path)
                if fdc_ref is not None and fdc_slv is not None:
                    delta_fdc = fdc_slv - fdc_ref
                    fdc_str = f"{delta_fdc:>14.2f}"
                else:
                    fdc_str = f"{'n/a':>14}"
            except Exception as e:
                fdc_str = f"{'error':>14}"

            print(
                f"{date_str:<10} {'Secondary':<10} "
                f"{bperp:>12.2f} {btemp_signed:>14} {coh_str} {fdc_str}"
            )

        print("=" * 140)
        
    def _compute_center_fDC_from_dim(self, dim_path):
        """
        Compute Doppler centroid frequency (Hz) at scene center
        from a Sentinel-1 BEAM-DIMAP .dim file (using dataDcPolynomial).
        Specifically finds the estimate closest to the burst mid-time.
        """
        try:
            tree = ET.parse(dim_path)
            root = tree.getroot()

            # 1. Get scene center time
            scene_center_dt = None
            try:
                scene_start_elem = root.find(".//PRODUCT_SCENE_RASTER_START_TIME")
                scene_stop_elem = root.find(".//PRODUCT_SCENE_RASTER_STOP_TIME")
                if scene_start_elem is not None and scene_stop_elem is not None:
                    from datetime import datetime
                    start_dt = datetime.strptime(scene_start_elem.text, "%d-%b-%Y %H:%M:%S.%f")
                    stop_dt = datetime.strptime(scene_stop_elem.text, "%d-%b-%Y %H:%M:%S.%f")
                    scene_center_dt = start_dt + (stop_dt - start_dt) / 2
            except:
                pass

            # 2. Get Doppler Centroid Estimates
            estimates = root.findall(".//MDElem[@name='dopplerCentroid']/MDElem[@name='dcEstimateList']/MDElem[@name='dcEstimate']")
            if not estimates:
                # Try alternative location
                estimates = root.findall(".//MDElem[@name='Doppler_Centroid_Coefficients']/MDElem")
            
            if not estimates:
                return None

            # 3. Find estimate closest to scene_center_dt
            best_dce = None
            if scene_center_dt:
                min_diff = float('inf')
                for dce in estimates:
                    t_elem = dce.find("MDATTR[@name='azimuthTime']")
                    if t_elem is not None:
                        from datetime import datetime
                        try:
                            t_dt = datetime.strptime(t_elem.text, "%d-%b-%Y %H:%M:%S.%f")
                            diff = abs((t_dt - scene_center_dt).total_seconds())
                            if diff < min_diff:
                                min_diff = diff
                                best_dce = dce
                        except:
                            continue
            
            if best_dce is None:
                best_dce = estimates[len(estimates) // 2]

            # 4. Get coefficients (evaluate at center range)
            # For S1 TOPS, steering is removed so fDC is very flat. 
            # The constant term of the polynomial (c0) is the representative Doppler.
            poly_elem = best_dce.find("MDElem[@name='dataDcPolynomial']/MDATTR[@name='dataDcPolynomial']")
            if poly_elem is not None and poly_elem.text.strip():
                coeffs = [float(x) for x in poly_elem.text.split()]
                if coeffs:
                    return coeffs[0]
            
            return None
        except:
            return None

    def _calculate_modelled_coherence(self, ref_date, date_info, fdc_cache=None):
        """
        Calculate the modelled stack coherence for a given reference date.
        Formula: gamma = g(Bperp, 1200) * g(Btemp, 1825) * g(dfDC, 300)
        """
        def g(x, c): return max(0.0, 1.0 - abs(x) / c)

        C_temp = 5.0 * 365.25 # 5 years
        C_perp = 1200.0       # 1200 m
        C_dop = 300.0        # 300 Hz typical azimuth bandwidth
        
        try:
            ref_entry = next(x for x in date_info if x[0] == ref_date)
            _, ref_date_obj, ref_dim = ref_entry
            fdc_ref = fdc_cache.get(ref_date) if fdc_cache else self._compute_center_fDC_from_dim(ref_dim)
        except: return 0.0

        coherences = []
        for slv_str, slv_date_obj, slv_dim in date_info:
            btemp = abs((slv_date_obj - ref_date_obj).days)
            try:
                bperp, _, _ = self._compute_bperp_s1(ref_dim, slv_dim)
                bperp = abs(bperp)
            except: bperp = C_perp + 1.0
            
            fdc_slv = fdc_cache.get(slv_str) if fdc_cache else self._compute_center_fDC_from_dim(slv_dim)
            dfdc = abs(fdc_slv - fdc_ref) if (fdc_ref is not None and fdc_slv is not None) else 0.0

            gamma_b = g(bperp, C_perp)
            gamma_t = g(btemp, C_temp)
            gamma_d = g(dfdc, C_dop)
            
            coherences.append(gamma_b * gamma_t * gamma_d)
            
        return sum(coherences) / len(coherences) if coherences else 0.0

    def _select_optimal_master_s1(self):
        """
        Select optimal master based on modelled stack coherence (Bperp, Temp, Doppler).
        Higher coherence indicates better compatibility across the stack.
        """
        import os, re
        import numpy as np
        from datetime import datetime

        slaves_root = self.config["project_definition"]["slaves_folder"]
        master_root = self.config["project_definition"]["master_folder"]

        date_info = []

        if self.imagery_db:
            # Use ImageryDB for discovery
            direction = "DESCENDING"
            if self.project_name.endswith("_DESC"): direction = "DESCENDING"
            elif self.project_name.endswith("_ASC"): direction = "ASCENDING"
            else: direction = self.config.get("search_parameters", {}).get("direction", "DESCENDING")
            frame = self.config.get("search_parameters", {}).get("frame")
            start_date = self.config.get("search_parameters", {}).get("start_date")
            end_date = self.config.get("search_parameters", {}).get("end_date")

            products = self.imagery_db.list_ready_products(direction=direction, frame=frame, start_date=start_date, end_date=end_date)
            for p in products:
                d_str = p["date"]
                dim_path = p["dim_path"]
                date_info.append((d_str, datetime.strptime(d_str, "%Y%m%d").date(), dim_path))
        else:
            # Legacy fallback
            for root in (slaves_root, master_root):
                if not os.path.exists(root): continue
                for d in os.listdir(root):
                    if re.match(r"^\d{8}$", d):
                        dim = self._find_s1_dim_in_folder(os.path.join(root, d))
                        if dim:
                            date_info.append((d, datetime.strptime(d, "%Y%m%d").date(), dim))

        date_info = sorted(set(date_info), key=lambda x: x[1])
        if len(date_info) < 2:
            return date_info[0][0] if date_info else None

        # Pre-cache Doppler for all images
        fdc_cache = {}
        for d_str, _, dim in date_info:
            fdc_cache[d_str] = self._compute_center_fDC_from_dim(dim)

        print("\n" + "=" * 100)
        print(f"Evaluating Sentinel-1 optimal master candidates (Analytical Coherence: Perp + Temp + Doppler)")
        print("=" * 100)
        print(f"{'Date':<12} | {'RMS_Bperp [m]':>15} | {'Avg_Temp [d]':>15} | {'RMS_ΔfDC [Hz]':>15} | {'Score (Coh)':>18}")
        print("-" * 100)
        
        def get_stats(ref_date, date_info, fdc_cache):
            def g(x, c): return max(0.0, 1.0 - abs(x) / c)
            C_temp = 1825.0; C_perp = 1200.0; C_dop = 300.0
            
            try:
                f_ref = fdc_cache[ref_date]
                ref_entry = next(x for x in date_info if x[0] == ref_date)
                _, ref_date_obj, ref_dim = ref_entry
            except: return 0.0, 0.0, 0.0, 0.0

            bperps, btemps, dfdcs, cohs = [], [], [], []
            for slv_str, slv_dt_obj, slv_dim in date_info:
                if slv_str == ref_date: continue
                
                btemp = abs((slv_dt_obj - ref_date_obj).days)
                try:
                    bp, _s, _m = self._compute_bperp_s1(ref_dim, slv_dim)
                except: bp = C_perp + 1.1 # Force 0 coherence
                
                f_slv = fdc_cache[slv_str]
                df = abs(f_slv - f_ref) if (f_ref is not None and f_slv is not None) else 0.0
                
                coh = g(bp, C_perp) * g(btemp, C_temp) * g(df, C_dop)
                
                bperps.append(bp)
                btemps.append(btemp)
                dfdcs.append(df)
                cohs.append(coh)
            
            avg_coh = np.mean(cohs) if cohs else 1.0
            return np.sqrt(np.mean(np.square(bperps))), np.mean(btemps), np.sqrt(np.mean(np.square(dfdcs))), avg_coh

        scores = []
        for ref_str, _, _ in date_info:
            rms_b, avg_t, rms_f, coh = get_stats(ref_str, date_info, fdc_cache)
            scores.append((ref_str, coh))
            print(f"{ref_str:<12} | {rms_b:>15.2f} | {avg_t:>15.2f} | {rms_f:>15.2f} | {coh:>18.4f}")

        print("=" * 100)
        best = max(scores, key=lambda x: x[1])
        print(f"\n-> Selected optimal master: {best[0]} (Coherence={best[1]:.4f})")
        return best[0]

    def check_master_data_completeness(self, date_str):
        """
        Check if master data exists and is complete for a given date in either master or slaves folder.
        Returns True if data exists and is complete, False otherwise.
        """
        # If using ImageryDB, check if product is ready and file exists
        if self.imagery_db:
            direction = "DESCENDING"
            if self.project_name.endswith("_DESC"): direction = "DESCENDING"
            elif self.project_name.endswith("_ASC"): direction = "ASCENDING"
            else: direction = self.config.get("search_parameters", {}).get("direction", "DESCENDING")
            frame = self.config.get("search_parameters", {}).get("frame")
            
            prod = self.imagery_db.find_product(
                project_name=self.imagery_db.project_name, 
                direction=direction, 
                date=date_str,
                frame=frame, 
                orbit=None
            )
            if prod and os.path.exists(prod["dim_path"]):
                print(f"-> Data found in ImageryDB for {date_str} at {prod['dim_path']}")
                return True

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
        # Reload config first to get latest values
        self.config_parser.reload_config()
        current_config = self.config_parser.get_project_config(self.project_name)
        
        # Preserve existing important values
        preserved_max_topo_err = current_config.get('processing_parameters', {}).get('max_topo_err')
        preserved_current_result = current_config.get('processing_parameters', {}).get('current_result')
        
        # Update master information
        if master_info[0] is not None:
            current_config['project_definition']['master'] = str(master_info[0]).replace('\\', '/').replace('//', '/')
        if master_info[1] is not None:
            current_config['processing_parameters']['old_master'] = master_info[1][0:8]
        
        # Restore preserved values
        if preserved_max_topo_err is not None:
            current_config.setdefault('processing_parameters', {})['max_topo_err'] = preserved_max_topo_err
        if preserved_current_result is not None:
            current_config.setdefault('processing_parameters', {})['current_result'] = preserved_current_result
        
        self.config_parser.update_project_config(self.project_name, current_config)
        self.config_parser.reload_config()
        self.config = self.config_parser.get_project_config(self.project_name)

    def get_files_in_directory(self, directory, extension=None):
        """Returns a sorted list of unique filenames (or specific extensions) from a directory."""
        if not os.path.exists(directory):
            return []
        return sorted(set(
            f for f in os.listdir(directory) if (not extension or f.endswith(extension))
        ))

    def move_slaves(self, exclude=None):
        # raw_data_folder is no longer used - files are already in slaves_folder
        # No need to move files from raw_data_folder
        master_folder = self.config["project_definition"]["master_folder"]
        if not os.path.exists(master_folder):
            return
            
        master_list = os.listdir(master_folder)
        if len(master_list) >= 2:
            exclude = os.path.split(exclude)[1][17:25] if ".zip" in str(exclude) else str(exclude).replace("\\", "/").split("/")[-1]
            for item in master_list:
                if item != exclude:
                    src_path = os.path.join(master_folder, item)
                    try:
                        slaves_folder = self.config["project_definition"]["slaves_folder"]
                        os.makedirs(slaves_folder, exist_ok=True)
                        shutil.move(src_path, slaves_folder)
                    except:
                        pass

    def move_master(self, src_dir):
        master_root = self.config["project_definition"]["master_folder"]
        os.makedirs(master_root, exist_ok=True)
        
        if not os.path.isdir(src_dir):
            date = os.path.split(src_dir)[1][17:25]
            dest = os.path.join(master_root, date)
            if not date in os.listdir(master_root):
                os.makedirs(dest, exist_ok=True)
            # Check if destination already exists
            if os.path.exists(dest):
                print(f"-> Warning: Destination {dest} already exists. Skipping move.")
                return
            shutil.move(src_dir, dest)
        else:
            # For directory moves, check if destination already exists
            dest = os.path.join(master_root, os.path.basename(src_dir))
            if os.path.exists(dest):
                print(f"-> Warning: Destination {dest} already exists. Skipping move.")
                return
            shutil.move(src_dir, master_root)
        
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
        master_root = self.config["project_definition"]["master_folder"]
        if not os.path.exists(master_root) or not os.listdir(master_root):
            print("-> No data in master folder. Skipping conversion.")
            return

        current_master_dir = os.path.join(master_root, os.listdir(master_root)[0])
        if not os.path.isdir(current_master_dir):
             print(f"-> {current_master_dir} is not a directory. Skipping.")
             return
             
        current_master = [os.path.join(current_master_dir, f) for f in os.listdir(current_master_dir) if '.dim' in f]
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
            master_root = self.config["project_definition"]["master_folder"]
            # Safe listdir check
            if os.path.exists(master_root) and os.listdir(master_root):
                first_sub = os.path.join(master_root, os.listdir(master_root)[0])
                if os.path.isdir(first_sub) and any(['.zip' in f for f in os.listdir(first_sub)]):
                    print(f"-> Raw data with ZIP detected. Skipping...\n")
                else:
                    print(f"-> No data found in {first_sub}. Skipping...\n")
            else:
                 print(f"-> Master folder {master_root} is empty or missing. Skipping...\n")

    def select_master(self):
        # Check if this is a base project name (no _DESC or _ASC suffix)
        # Base projects should process both directions, regardless of folder contents
        is_base_project = not self.project_name.endswith("_DESC") and not self.project_name.endswith("_ASC")
        
        if is_base_project:
            # Base project: always process both directions
            print("-> Base project detected. Processing both DESCENDING and ASCENDING...")
            desc_result = self._select_master_direction("DESCENDING")
            asc_result = self._select_master_direction("ASCENDING")
            # Return DESCENDING result for compatibility (or could return both)
            return desc_result
        else:
            # Sub-project: process only that direction
            # Determine direction from project name
            if self.project_name.endswith("_DESC"):
                direction = "DESCENDING"
            elif self.project_name.endswith("_ASC"):
                direction = "ASCENDING"
            else:
                direction = None
            return self._select_master_direction(direction)
    
    def _select_master_direction(self, direction):
        """Select master for a specific direction."""
        original_config = None
        original_project_name = None
        
        if direction:
            print(f"\n-> Processing {direction} direction...")
            # Get direction-specific config
            # Map direction to correct suffix: DESCENDING -> _DESC, ASCENDING -> _ASC
            direction_suffix = "_DESC" if direction.upper() == "DESCENDING" else "_ASC"
            direction_project_name = f"{self.project_name}{direction_suffix}"
            direction_config = self.config_parser.get_project_config(direction_project_name)
            # Temporarily replace config for this direction
            original_config = self.config
            original_project_name = self.project_name
            self.config = direction_config
            self.project_name = direction_project_name
            self.graph2runms = os.path.join(direction_config["project_definition"]["graphs_folder"], "toslaves2run.xml")
            self.graph2runsm = os.path.join(direction_config["project_definition"]["graphs_folder"], "tomaster2run.xml")
            
            # Update file lists for this direction using ImageryDB if available
            self.master_files = []
            self.slave_files = []
            if self.imagery_db:
                frame = direction_config.get("search_parameters", {}).get("frame")
                start_date = direction_config.get("search_parameters", {}).get("start_date")
                end_date = direction_config.get("search_parameters", {}).get("end_date")
                products = self.imagery_db.list_ready_products(direction=direction, frame=frame, start_date=start_date, end_date=end_date)
                current_master_path = direction_config["project_definition"].get("master")
                current_master_date = None
                if current_master_path:
                    current_master_date = os.path.basename(current_master_path)[:8]

                for p in products:
                    if p["date"] == current_master_date:
                        self.master_files.append(p["date"])
                    else:
                        self.slave_files.append(p["date"])
            else:
                self.master_files = self.get_files_in_directory(direction_config["project_definition"]["master_folder"])
                self.slave_files = self.get_files_in_directory(direction_config["project_definition"]["slaves_folder"])
            
            self.all_files = sorted(set(self.raw_files + self.master_files + self.slave_files))
        
        if self.identity_master:
            # Find the full path for the identity_master
            selected_master_path = None
            if self.imagery_db:
                direction = "DESCENDING"
                if self.project_name.endswith("_DESC"): direction = "DESCENDING"
                elif self.project_name.endswith("_ASC"): direction = "ASCENDING"
                else: direction = self.config.get("search_parameters", {}).get("direction", "DESCENDING")
                frame = self.config.get("search_parameters", {}).get("frame")
                
                # identify_master could be a date string or a filename
                date_str = str(self.identity_master)[:8]
                prod = self.imagery_db.find_product(
                    project_name=self.imagery_db.project_name, 
                    direction=direction, 
                    date=date_str,
                    frame=frame, 
                    orbit=None
                )
                if prod:
                    selected_master_path = prod["dim_path"]
                    selected_master = prod["date"] # Use date as label
                else:
                    # Fallback if not in DB but we have it as a string
                    selected_master = str(self.identity_master)
            else:
                matches = [f for f in self.all_files if str(self.identity_master) in f]
                if not matches:
                    print(f"-> Error: Identity master {self.identity_master} not found in file list.")
                    return None
                selected_master = matches[0]
                selected_master_path = None # Will be determined below in legacy logic
            
            print(f"Selected MASTER = {selected_master}\n")
            
            # Extract date from selected master
            master_date = selected_master[17:25] if len(selected_master) > 25 else selected_master
            
            # Check if master data exists and is complete (only for legacy or if we need to download)
            if not self.imagery_db and not self.check_master_data_completeness(master_date):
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
            
            if self.imagery_db and selected_master_path:
                print(f"-> Using ImageryDB location: {selected_master_path}")
                output_name = selected_master_path
                master_in = "db"
            else:
                if self.reset_master:
                    # Handle both filename and date string
                    if len(selected_master) == 8 and selected_master.isdigit():
                        master_in = "s"  # Date string means it's from slaves folder
                    else:
                        master_in = "r" if selected_master in self.raw_files else "s" if selected_master in self.slave_files else "m"
                else:
                    master_in = "m"
                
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
            # Check if master is already in master folder
            if master_in == "m":
                print("-> Selected MASTER is already in /master/ folder. No move needed.")
            elif master_in == "s":
                print("-> New MASTER found in /slaves/")
                if len(selected_master) == 8 and selected_master.isdigit():
                    # Check if already exists in master folder before moving
                    master_dest = os.path.join(self.config["project_definition"]["master_folder"], selected_master)
                    if not os.path.exists(master_dest):
                        self.move_master(os.path.join(self.config["project_definition"]["slaves_folder"], selected_master))
                    else:
                        print(f"-> Master folder {selected_master} already exists. Skipping move.")
                else:
                    self.move_master(os.path.join(self.config["project_definition"]["slaves_folder"], selected_master))
            elif master_in == "r":
                # raw_data_folder is no longer used - masters should be in slaves_folder
                print("-> New MASTER found in slaves folder")
                self.move_master(os.path.join(self.config["project_definition"]["slaves_folder"], selected_master))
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
            selected_master_path = None
            if self._has_s1_data():
                try:
                    selected_master_date = self._select_optimal_master_s1()
                    self._print_s1_reference_relative_table(selected_master_date)
                    print("-> Using Sentinel-1 optimal-reference master selection (temporal + perpendicular baseline).")
                    
                    # If using ImageryDB, we need the full path for later
                    if self.imagery_db and selected_master_date:
                        direction = "DESCENDING"
                        if self.project_name.endswith("_DESC"): direction = "DESCENDING"
                        elif self.project_name.endswith("_ASC"): direction = "ASCENDING"
                        else: direction = self.config.get("search_parameters", {}).get("direction", "DESCENDING")
                        frame = self.config.get("search_parameters", {}).get("frame")
                         
                        prod = self.imagery_db.find_product(
                            project_name=self.imagery_db.project_name, 
                            direction=direction, 
                            date=selected_master_date,
                            frame=frame, 
                            orbit=None
                        )
                        if prod:
                            selected_master_path = prod["dim_path"]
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
                if not self.all_files:
                    print(f"-> Warning: No scenes found for {direction} direction. Skipping master selection.")
                    return None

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
            
            if self.reset_master or not self.master_files:
                if not self.master_files:
                    print("No current master, forcing re-selection.")
                else:
                    print("Resetting master as requested.")
                self.no_initial_master = True
                self.reset_master = True

                if self.imagery_db and selected_master_path:
                    # In DB mode, we don't move or convert. We just update the path.
                    output_name = selected_master_path
                    print(f"-> Updating config master to ImageryDB path: {output_name}")
                    self.modify_master([output_name, old_master])
                else:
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
                    
                    # Check if master is already in master folder
                    if master_in == "m":
                        print("-> Selected MASTER is already in /master/ folder. No move needed.")
                    elif master_in == "s":
                        print("-> New MASTER found in /slaves/")
                        if len(selected_master) == 8 and selected_master.isdigit():
                            # Check if already exists in master folder before moving
                            master_dest = os.path.join(self.config["project_definition"]["master_folder"], selected_master)
                            if not os.path.exists(master_dest):
                                self.move_master(os.path.join(self.config["project_definition"]["slaves_folder"], selected_master))
                            else:
                                print(f"-> Master folder {selected_master} already exists. Skipping move.")
                        else:
                            self.move_master(os.path.join(self.config["project_definition"]["slaves_folder"], selected_master))
                    elif master_in == "r":
                        # raw_data_folder is no longer used - masters should be in slaves_folder
                        print("-> New MASTER found in slaves folder")
                        self.move_master(os.path.join(self.config["project_definition"]["slaves_folder"], selected_master))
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
                # self.master_files is NOT empty: we already have a master
                if self.imagery_db:
                    print("-> Master already set in ImageryDB. Skipping legacy filesystem checks.")
                else:
                    master_folder = self.config["project_definition"]["master_folder"]
                    if os.path.exists(master_folder):
                        master_subfolders = [folder for folder in os.listdir(master_folder) if os.path.isdir(os.path.join(master_folder, folder))]
                        empty_master_subfolder = next((sub for sub in master_subfolders if not os.listdir(os.path.join(master_folder, sub))), None)

                        if empty_master_subfolder:
                            try:
                                print(f"Detected empty master folder: {empty_master_subfolder}, searching for {selected_master}...")
                                possible_locations = [self.config["project_definition"]["slaves_folder"]]
                                for loc in possible_locations:
                                    if os.path.exists(loc) and selected_master in os.listdir(loc):
                                        print(f"Moving {selected_master} from {loc} to master folder {empty_master_subfolder}")
                                        shutil.move(os.path.join(loc, selected_master), os.path.join(master_folder, empty_master_subfolder))
                                        break
                            except:
                                print("Selected master data is missing. Check manually")

                    # Legacy move slopes logic if folder exists
                    if os.path.exists(self.config["project_definition"]["slaves_folder"]):
                        self.move_slaves(selected_master)
                    
                print("Keeping current MASTER.")

        result = selected_master
        
        # Restore original config if in dual mode
        if direction:
            self.config = original_config
            self.project_name = original_project_name
        
        return result

if __name__ == "__main__":
    try:
        MasterSelect(1).select_master()
    except Exception as e:
        print(f"Select master fails due to\n{e}")
        