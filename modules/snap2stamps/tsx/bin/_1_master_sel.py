# type: ignore
import os
import subprocess
import sys
import shutil
import platform
import time
import re
import math
from datetime import datetime, timedelta

import numpy as np
import xml.etree.ElementTree as ET

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')).replace("/config", "")
sys.path.append(project_path)
from config.parser import ConfigParser
from modules.utils._data_detector import *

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
        
        # First, ingest raw TSX/TDX SAR folders into slaves/master structure (date-organized)
        # Example raw path (TerraSAR-X):
        #   data/raw/SO_xxx/dims_op.../TSX-1.SAR.L1B/TSX1_SAR__SSC______SM_S_SRA_20200911T061825_20200911T061833
        # We want in slaves:
        #   slaves/20200911/<all contents of TSX1_SAR__...>
        try:
            self.ingest_tsx_raw_to_slaves()
        except Exception as e:
            print(f"-> Warning: Could not ingest TSX raw data into slaves: {e}")
        
        # Ensure slaves folder has proper date-nested structure (move flat files into YYYYMMDD folders)
        try:
            self.organize_slaves_structure()
        except Exception as e:
            print(f"-> Warning: Could not organize slaves structure: {e}")
        
        # After organizing, refresh file lists to reflect new structure
        self.master_files = self.get_files_in_directory(self.config["project_definition"]["master_folder"])
        self.slave_files = self.get_files_in_directory(self.config["project_definition"]["slaves_folder"])
        
        # Extract dates for comparison (Capella only)
        def get_date_from_file(f):
            if is_capella_file(f):
                return extract_date_from_capella(f)
            return f[:8] if len(f) >= 8 else f
        
        self.all_files = sorted(set(self.master_files + self.slave_files))
        
        self.no_initial_master = False

    # ------------------------------------------------------------------
    # TerraSAR-X baseline and optimal-master utilities
    # ------------------------------------------------------------------

    def _interpolate_orbit(self, vectors, target_time):
        vectors.sort(key=lambda x: x['time'])
        t_target = target_time.timestamp()
        
        for i in range(len(vectors)-1):
            t1 = vectors[i]['time'].timestamp()
            t2 = vectors[i+1]['time'].timestamp()
            
            if t1 <= t_target <= t2:
                dt = t2 - t1
                tau = (t_target - t1) / dt
                
                P0 = vectors[i]['pos']
                P1 = vectors[i+1]['pos']
                V0 = vectors[i]['vel']
                V1 = vectors[i+1]['vel']
                
                h00 = 2*tau**3 - 3*tau**2 + 1
                h10 = tau**3 - 2*tau**2 + tau
                h01 = -2*tau**3 + 3*tau**2
                h11 = tau**3 - tau**2
                
                pos = h00*P0 + h10*V0*dt + h01*P1 + h11*V1*dt
                
                h00_d = 6*tau**2 - 6*tau
                h10_d = 3*tau**2 - 4*tau + 1
                h01_d = -6*tau**2 + 6*tau
                h11_d = 3*tau**2 - 2*tau
                
                vel = (h00_d*P0 + h10_d*V0*dt + h01_d*P1 + h11_d*V1*dt) / dt
                return pos, vel
                
        return vectors[0]['pos'], vectors[0]['vel']

    def _g_func(self, x, c):
        return max(0.0, 1.0 - abs(x) / c)

    def _get_doppler_poly(self, root):
        estimates = []
        def parse_dt(t_str):
            try:
                t = datetime.strptime(t_str.split('.')[0], "%Y-%m-%dT%H:%M:%S")
                if '.' in t_str:
                    micro = float("0." + t_str.split('.')[1].replace('Z',''))
                    t = t.replace(microsecond=int(micro*1e6))
                return t
            except: return None

        t_center_node = root.find(".//sceneCenterCoord/azimuthTimeUTC")
        t_center = parse_dt(t_center_node.text) if t_center_node is not None else None
        
        tau_0_node = root.find(".//sceneCenterCoord/rangeTime")
        tau_0 = float(tau_0_node.text) if tau_0_node is not None else 0.0
        
        for elem in root.iter():
            if 'dopplerEstimate' in elem.tag:
                t_est = None
                for child in elem:
                    if 'timeUTC' in child.tag:
                        t_est = parse_dt(child.text)
                        break
                
                poly_node = None
                for child in elem:
                    if 'combinedDoppler' in child.tag:
                        poly_node = child
                        break
                
                if t_est and poly_node:
                    coeffs = []
                    coeff_dict = {}
                    for child in poly_node:
                        if 'coefficient' in child.tag:
                            exp = int(child.attrib.get('exponent', '0'))
                            coeff_dict[exp] = float(child.text)
                    if coeff_dict:
                        max_exp = max(coeff_dict.keys())
                        coeffs = [coeff_dict.get(i, 0.0) for i in range(max_exp + 1)]
                        
                    ref_point = 0.0
                    for child in poly_node:
                        if 'referencePoint' in child.tag:
                            ref_point = float(child.text)
                            
                    val = 0
                    t_diff = tau_0 - ref_point
                    for i, c in enumerate(coeffs):
                        val += c * (t_diff ** i)
                    estimates.append({'time': t_est, 'val': val})
                    
        if not estimates or not t_center: return 0.0
        
        times = []
        vals = []
        for est in estimates:
            dt = (est['time'] - t_center).total_seconds()
            times.append(dt)
            vals.append(est['val'])
            
        if len(times) > 2:
            z = np.polyfit(times, vals, 2)
            p = np.poly1d(z)
            return p(0)
        elif len(times) > 1:
            z = np.polyfit(times, vals, 1)
            p = np.poly1d(z)
            return p(0)
        return vals[0]

    def _extract_metadata_robust(self, xml_path):
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except: return None
        
        meta = {}
        meta['path'] = xml_path
        meta['filename'] = os.path.basename(xml_path)
        
        def parse_dt(t_str):
            try:
                t = datetime.strptime(t_str.split('.')[0], "%Y-%m-%dT%H:%M:%S")
                if '.' in t_str:
                    micro = float("0." + t_str.split('.')[1].replace('Z',''))
                    t = t.replace(microsecond=int(micro*1e6))
                return t
            except: return None

        t_node = root.find(".//sceneCenterCoord/azimuthTimeUTC")
        if t_node is None: t_node = root.find(".//start/timeUTC")
        meta['time'] = parse_dt(t_node.text) if t_node is not None else None

        orbit_node = root.find(".//platform/orbit")
        if orbit_node is None: orbit_node = root.find(".//orbit")
        vectors = []
        if orbit_node is not None:
            for sv in orbit_node.findall(".//stateVec"):
                t = parse_dt(sv.find("timeUTC").text)
                pos = [float(sv.find(f"pos{axis}").text) for axis in "XYZ"]
                vel = [float(sv.find(f"vel{axis}").text) for axis in "XYZ"]
                vectors.append({'time': t, 'pos': np.array(pos), 'vel': np.array(vel)})
        meta['vectors'] = vectors

        meta['fdc'] = self._get_doppler_poly(root)

        inc_node = root.find(".//sceneCenterCoord/incidenceAngle")
        meta['inc_angle'] = float(inc_node.text) if inc_node is not None else 0.0

        freq_node = root.find(".//productInfo/sceneInfo/rangeTime/centerFrequency")
        freq = float(freq_node.text) if freq_node is not None else 9.65e9
        meta['wavelength'] = 299792458.0 / freq

        rr_node = root.find(".//imageDataInfo/imageRaster/groundRangeResolution")
        meta['range_res'] = float(rr_node.text) if rr_node is not None else 0.0
        rt_node = root.find(".//sceneCenterCoord/rangeTime")
        meta['range_time'] = float(rt_node.text) if rt_node is not None else 0.0

        return meta

    def _compute_pair_metrics(self, master, slave):
        # Btemp
        btemp = (master['time'] - slave['time']).days + (master['time'] - slave['time']).seconds / 86400.0
        
        # Bperp
        sv_m = master['vectors']
        sv_s = slave['vectors']
        t_m = master['time']
        t_s = slave['time']
        
        pos_m, vel_m = self._interpolate_orbit(sv_m, t_m)
        
        # Sync
        t_current = t_s
        for i in range(5):
            pos_s, vel_s = self._interpolate_orbit(sv_s, t_current)
            B = pos_s - pos_m
            b_par = np.dot(B, vel_m / np.linalg.norm(vel_m))
            dt = -b_par / np.linalg.norm(vel_s)
            t_current = t_current +  timedelta(microseconds=int(dt*1e6))
            if abs(dt) < 1e-6: break
        
        pos_s, vel_s = self._interpolate_orbit(sv_s, t_current)
        B = pos_s - pos_m
        
        theta = math.radians(master['inc_angle'])
        P = pos_m
        V = vel_m
        U = P / np.linalg.norm(P)
        V_unit = V / np.linalg.norm(V)
        C = np.cross(V_unit, U)
        C = C / np.linalg.norm(C)
        
        B_c = np.dot(B, C)
        B_n = np.dot(B, U)
        
        bperp = B_c * math.cos(theta) + B_n * math.sin(theta)
        
        # Delta fDC
        delta_fdc = master['fdc'] - slave['fdc']
        
        # ESA SNAP Coherence Formula
        t_years = btemp / 365.25
        
        coh_bperp = self._g_func(bperp, 1200.0)
        coh_btemp = self._g_func(t_years, 5.0)
        coh_fdc = self._g_func(delta_fdc, 1380.0)
        
        gamma_snap = coh_bperp * coh_btemp * coh_fdc

        # Height of Ambiguity
        height_ambiguity = float('inf')
        if master['range_res'] and master['range_time']:
            R = 299792458.0 * master['range_time'] / 2.0
            if abs(bperp) > 1e-6:
                height_ambiguity = (master['wavelength'] * R * math.sin(theta)) / (2 * bperp)
                
        return {
            'slave_filename': slave['filename'],
            'btemp': btemp,
            'bperp': bperp,
            'delta_fdc': delta_fdc,
            'height_ambiguity': height_ambiguity,
            'coherence': gamma_snap
        }

    def _read_tsx_metadata(self, xml_file):
        """
        Read TerraSAR-X Level-1 product XML and extract:
        - satellite ECEF position from first state vector (posX, posY, posZ)
        - scene center geolocation (lat/lon) and average scene height
        """
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # First state vector
        state_vec = root.find('.//stateVec')
        if state_vec is None:
            raise RuntimeError(f"No <stateVec> found in {xml_file}")

        pos_x = float(state_vec.find('posX').text)
        pos_y = float(state_vec.find('posY').text)
        pos_z = float(state_vec.find('posZ').text)
        pos = np.array([pos_x, pos_y, pos_z], dtype=float)

        # Scene center geolocation
        scene_center = root.find('.//sceneCenterCoord')
        if scene_center is None:
            raise RuntimeError(f"No <sceneCenterCoord> found in {xml_file}")

        lat = float(scene_center.find('lat').text)
        lon = float(scene_center.find('lon').text)

        # Use sceneAverageHeight if available, otherwise fall back to 0
        scene_info = root.find('.//sceneInfo')
        if scene_info is not None and scene_info.find('sceneAverageHeight') is not None:
            h = float(scene_info.find('sceneAverageHeight').text)
        else:
            h = 0.0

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

    def _compute_bperp_tsx(self, master_xml, slave_xml):
        """
        Compute perpendicular baseline between two TerraSAR-X images
        using orbit state vectors in the Level-1 product XML.
        """
        # Read metadata
        Pm, latm, lonm, hm = self._read_tsx_metadata(master_xml)
        Ps, lats, lons, hs = self._read_tsx_metadata(slave_xml)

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

    def _find_tsx_xml_in_folder(self, root_folder):
        """Recursively find the first TSX/TDX Level-1 product XML in a folder."""
        if not os.path.exists(root_folder):
            return None
        for dirpath, _, filenames in os.walk(root_folder):
            for fname in filenames:
                if not fname.lower().endswith('.xml'):
                    continue
                if fname.startswith('TSX1_SAR__') or fname.startswith('TDX1_SAR__'):
                    return os.path.join(dirpath, fname)
        return None

    def _has_tsx_data(self):
        """Check if slaves folder contains TerraSAR-X / TanDEM-X XML products."""
        slaves_root = self.config["project_definition"]["slaves_folder"]
        if not os.path.exists(slaves_root):
            return False
        for dirpath, _, filenames in os.walk(slaves_root):
            for fname in filenames:
                if fname.lower().endswith('.xml') and (
                    fname.startswith('TSX1_SAR__') or fname.startswith('TDX1_SAR__')
                ):
                    return True
        return False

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

    def _select_optimal_master_tsx(self):
        """
        Select optimal master date for TerraSAR-X / TanDEM-X stack using
        ESA SNAP Coherence Formula.
        """
        slaves_root = self.config["project_definition"]["slaves_folder"]
        if not os.path.exists(slaves_root):
            raise RuntimeError("Slaves folder does not exist for TSX master selection")

        # Date folders (YYYYMMDD)
        date_folders = sorted(
            f for f in os.listdir(slaves_root)
            if os.path.isdir(os.path.join(slaves_root, f)) and re.match(r'^\d{8}$', f)
        )
        if not date_folders:
            raise RuntimeError("No date folders found in slaves folder for TSX master selection")

        # Collect metadata for all scenes
        scenes = []
        for date_str in date_folders:
            folder = os.path.join(slaves_root, date_str)
            xml_path = self._find_tsx_xml_in_folder(folder)
            if not xml_path:
                print(f"-> Warning: No TSX XML found in {folder}, skipping")
                continue
            
            try:
                meta = self._extract_metadata_robust(xml_path)
                if meta:
                    meta['date_str'] = date_str
                    scenes.append(meta)
            except Exception as e:
                print(f"-> Warning: Failed to read metadata for {date_str}: {e}")

        if not scenes:
            raise RuntimeError("No valid TSX scenes found for master selection")

        # Compute pairwise metrics and stack coherence
        results = []
        all_pairs = {}

        print(f"-> Computing stack coherence for {len(scenes)} scenes...")
        
        for m in scenes:
            scores = []
            m_pairs = []
            for s in scenes:
                if m['path'] == s['path']: continue
                metrics = self._compute_pair_metrics(m, s)
                scores.append(metrics)
                m_pairs.append(metrics)
                
            sum_coh = np.sum([x['coherence'] for x in scores]) if scores else 0
            avg_coh = np.mean([x['coherence'] for x in scores]) if scores else 0
            max_bperp = np.max([abs(x['bperp']) for x in scores]) if scores else 0
            
            results.append({
                'date': m['date_str'],
                'filename': m['filename'],
                'sum_coh': sum_coh,
                'avg_coh': avg_coh,
                'max_bperp': max_bperp
            })
            all_pairs[m['filename']] = m_pairs

        # Sort by Stack Coherence
        results.sort(key=lambda x: x['sum_coh'], reverse=True)
        
        optimal_master = results[0]
        selected_date = optimal_master['date']
        opt_filename = optimal_master['filename']
        
        print(f"-> TSX optimal reference: {selected_date} ({opt_filename})")
        print(f"-> Stack Coherence: {optimal_master['sum_coh']:.4f}")

        # Write Report
        report_path = os.path.join(slaves_root, "optimal_reference_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n--- Optimal Reference Selection ---\n")
            f.write(f"{'Rank':<5} {'Date':<12} {'Filename':<60} {'Avg Coh':<10} {'Stack Coh':<10} {'Max Bperp':<10}\n")
            f.write("-" * 110 + "\n")
            
            for i, r in enumerate(results):
                f.write(f"{i+1:<5} {r['date']:<12} {r['filename']:<60} {r['avg_coh']:.4f}     {r['sum_coh']:.4f}      {r['max_bperp']:.2f}\n")
                
            f.write("\nRecommendation:\n")
            f.write(f"The optimal master image is: {opt_filename} ({selected_date})\n")
            
            f.write(f"\n--- Detailed Parameters for Optimal Master: {opt_filename} ---\n")
            f.write(f"{'Slave Filename':<60} {'Btemp (d)':<10} {'Bperp (m)':<10} {'d_fDC (Hz)':<12} {'HoA (m)':<10} {'Coh':<6}\n")
            f.write("-" * 115 + "\n")
            
            pairs = all_pairs.get(opt_filename, [])
            pairs.sort(key=lambda x: abs(x['btemp']))
            
            for p in pairs:
                hoa_str = f"{p['height_ambiguity']:.2f}" if p['height_ambiguity'] != float('inf') else "Inf"
                f.write(f"{p['slave_filename']:<60} {p['btemp']:<10.2f} {p['bperp']:<10.2f} {p['delta_fdc']:<12.2f} {hoa_str:<10} {p['coherence']:.3f}\n")
        
        print(f"-> Report written to {report_path}")

        return selected_date

    def ingest_tsx_raw_to_slaves(self):
        """
        Scan raw data tree for TerraSAR-X / TanDEM-X SAR folders (TSX1_SAR__/TDX1_SAR__),
        and mirror them into the slaves folder using date-only folder names (YYYYMMDD).

        Example:
            raw/.../TSX-1.SAR.L1B/TSX1_SAR__SSC______SM_S_SRA_20200911T061825_20200911T061833
        becomes:
            slaves/20200911/<contents of TSX1_SAR__...>

        This keeps the internal product structure intact while making the outer layout
        consistent with other data types (date-organized).
        """
        raw_root = self.config["project_definition"].get("raw_data_folder")
        slaves_root = self.config["project_definition"]["slaves_folder"]

        if not raw_root or not os.path.exists(raw_root):
            return

        os.makedirs(slaves_root, exist_ok=True)

        tsx_prefixes = ("TSX1_SAR__", "TDX1_SAR__")

        for root, dirs, files in os.walk(raw_root):
            for d in dirs:
                if not d.startswith(tsx_prefixes):
                    continue

                # Only ingest the actual SAR product under TSX-1.SAR.L1B,
                # not the auxiliary "iif" branch.
                parent_name = os.path.basename(root)
                if parent_name != "TSX-1.SAR.L1B":
                    continue

                src_folder = os.path.join(root, d)

                # Extract date from folder name, e.g. ..._20200911T061825_...
                date_match = re.search(r"(\d{8})T", d)
                if not date_match:
                    # Fallback: first 8-digit token in name
                    date_match = re.search(r"(\d{8})", d)
                if not date_match:
                    continue

                date_str = date_match.group(1)
                dest_folder = os.path.join(slaves_root, date_str)

                # If destination already exists and is non-empty, assume it's already ingested
                if os.path.exists(dest_folder) and os.listdir(dest_folder):
                    continue

                try:
                    # We want slaves/YYYYMMDD/<product_contents>
                    # i.e. drop the TSX1_SAR__* folder level and copy its contents.
                    os.makedirs(dest_folder, exist_ok=True)
                    for item in os.listdir(src_folder):
                        s = os.path.join(src_folder, item)
                        d_path = os.path.join(dest_folder, item)
                        if os.path.isdir(s):
                            if os.path.exists(d_path):
                                continue
                            shutil.copytree(s, d_path)
                        else:
                            shutil.copy2(s, d_path)
                    print(f"-> Ingested TSX/TDX raw folder {d} -> {date_str} in slaves (flattened contents)")
                except Exception as e:
                    print(f"-> Warning: Failed to ingest TSX folder {src_folder} to {dest_folder}: {e}")

    def organize_slaves_structure(self):
        """
        Move all non-folder raw items (.tif, .json, *_extended.json) in the slaves root
        into date-named subfolders (YYYYMMDD).
        - For Capella or Sentinel-1, extract date via detector; else fallback to first 8-digit token.
        """
        slaves_root = self.config["project_definition"]["slaves_folder"]
        if not os.path.exists(slaves_root):
            return
        for item in os.listdir(slaves_root):
            src_path = os.path.join(slaves_root, item)
            if os.path.isdir(src_path):
                continue
            # Only organize known raw items
            lower = item.lower()
            if not (lower.endswith('.tif') or lower.endswith('.json')):
                continue
            # Determine date from filename using detector registry
            detector = detect_data_type(item)
            date_str = detector.extract_date(item) if detector else None
            if not date_str:
                # Fallback: find first 8-digit sequence
                m = re.search(r"(\d{8})", item)
                date_str = m.group(1) if m else None
            if not date_str:
                # Skip files without recognizable date
                continue
            dest_folder = os.path.join(slaves_root, date_str)
            os.makedirs(dest_folder, exist_ok=True)
            try:
                shutil.move(src_path, os.path.join(dest_folder, item))
            except Exception:
                pass

    def check_master_data_completeness(self) -> bool:
        """Check if master folder contains a usable Capella .dim and its .data folder at root."""
        master_root = self.config["project_definition"]["master_folder"]
        if not os.path.exists(master_root):
            print("-> Master folder does not exist")
            return False
        capella_dim = get_capella_dim_file(master_root)
        if capella_dim and os.path.getsize(capella_dim) > 0:
            capella_data = capella_dim.replace('.dim', '.data')
            if os.path.exists(capella_data):
                return True
            print("-> Master folder missing .data folder alongside .dim")
        else:
            print("-> No Capella .dim found in master folder root or file is empty")
        return False

    def trigger_single_date_download(self, date_str):
        """
        Trigger download for a specific date when master data is missing or incomplete.
        NOTE: Capella data does not support downloads - this will always fail for Capella.
        """
        # Capella data must be pre-processed, no downloads supported
        print(f"-> Capella data does not support downloads. Data for {date_str} must be pre-processed.")
        return False

    def modify_master(self, master_info):
        """Modify the project.conf file with the new MASTER and OLD_MASTER values."""
        master_path = str(master_info[0]).replace('\\', '/').replace('//', '/') if master_info[0] else None
        
        # Validate that master path exists before updating config
        if master_path and not os.path.exists(master_path):
            # Try to find the actual master location
            master_root = self.config["project_definition"]["master_folder"]
            if os.path.exists(master_root):
                # Look for .dim file in master root or date subfolders
                capella_dim = get_capella_dim_file(master_root)
                if capella_dim:
                    master_path = capella_dim
                    print(f"-> Warning: Original master path not found, using: {master_path}")
                else:
                    # Check date subfolders
                    for item in os.listdir(master_root):
                        date_folder = os.path.join(master_root, item)
                        if os.path.isdir(date_folder):
                            capella_dim = get_capella_dim_file(date_folder)
                            if capella_dim:
                                master_path = capella_dim
                                print(f"-> Warning: Original master path not found, using: {master_path}")
                                break
                    else:
                        print(f"-> Error: Master path does not exist: {master_info[0]}")
                        print(f"-> Master folder contents: {os.listdir(master_root) if os.path.exists(master_root) else 'does not exist'}")
                        return False
        
        if master_path:
            self.config['project_definition']['master'] = master_path
        if master_info[1]:
            self.config['processing_parameters']['old_master'] = master_info[1][0:8] if len(master_info[1]) >= 8 else master_info[1]
        self.config_parser.update_project_config(self.project_name, self.config)
        self.config_parser._load_config()
        self.config = self.config_parser.get_project_config(self.project_name)
        return True

    def get_files_in_directory(self, directory, extension=None):
        """Returns a sorted list of unique filenames (or specific extensions) from a directory."""
        if not os.path.exists(directory):
            return []
        files = []
        for f in os.listdir(directory):
            # For Capella data, treat folders with CAPELLA_*.dim files as the "file"
            if os.path.isdir(os.path.join(directory, f)):
                dim_file = get_capella_dim_file(os.path.join(directory, f))
                if dim_file:
                    files.append(f)  # Use folder name for Capella
                elif not extension or f.endswith(extension):
                    files.append(f)
            elif not extension or f.endswith(extension):
                files.append(f)
        return sorted(set(files))

    def move_slaves(self, exclude: str = None):
        """Move/copy any extra items from master root back to slaves root, excluding the current master item."""
        master_root = self.config["project_definition"]["master_folder"]
        slaves_root = self.config["project_definition"]["slaves_folder"]
        if not os.path.exists(master_root):
            return
        exclude_name = exclude.replace("\\", "/").split("/")[-1] if exclude else None
        for item in os.listdir(master_root):
            if item == exclude_name:
                continue
            src_path = os.path.join(master_root, item)
            dst_path = os.path.join(slaves_root, item)
            try:
                if os.path.isdir(src_path):
                    shutil.move(src_path, dst_path)
                else:
                    shutil.move(src_path, dst_path)
            except Exception:
                pass

    def move_master(self, src_item_path: str):
        """Move selected item (file or folder) from slaves into master root without renaming."""
        master_root = self.config["project_definition"]["master_folder"]
        os.makedirs(master_root, exist_ok=True)
        
        # Ensure source path exists
        if not os.path.exists(src_item_path):
            print(f"-> Error: Source path does not exist: {src_item_path}")
            return False
        
        dst_path = os.path.join(master_root, os.path.basename(src_item_path))
        
        # If destination already exists, remove it first
        if os.path.exists(dst_path):
            try:
                if os.path.isdir(dst_path):
                    shutil.rmtree(dst_path)
                else:
                    os.remove(dst_path)
            except Exception as e:
                print(f"-> Warning: Could not remove existing destination: {e}")
                return False
        
        try:
            if os.path.isdir(src_item_path):
                shutil.move(src_item_path, dst_path)
                print(f"-> Successfully moved folder: {os.path.basename(src_item_path)} to master")
            else:
                shutil.move(src_item_path, dst_path)
                print(f"-> Successfully moved file: {os.path.basename(src_item_path)} to master")
            return True
        except Exception as e:
            print(f"-> Error moving {src_item_path} to {dst_path}: {e}")
            return False
    
    def master_to_slave(self, item_name: str):
        """Copy item from master root to slaves root (simple format sync)."""
        master_root = self.config["project_definition"]["master_folder"]
        slaves_root = self.config["project_definition"]["slaves_folder"]
        src = os.path.join(master_root, item_name)
        dst = os.path.join(slaves_root, item_name)
        if os.path.isdir(src):
            if not os.path.exists(dst):
                shutil.copytree(src, dst)
        elif os.path.exists(src):
            shutil.copy2(src, dst)
        
    def slave_to_master(self, item_name: str):
        """Copy item from slaves root to master root (simple format sync)."""
        master_root = self.config["project_definition"]["master_folder"]
        slaves_root = self.config["project_definition"]["slaves_folder"]
        src = os.path.join(slaves_root, item_name)
        dst = os.path.join(master_root, item_name)
        os.makedirs(master_root, exist_ok=True)
        if os.path.isdir(src):
            if not os.path.exists(dst):
                shutil.copytree(src, dst)
        elif os.path.exists(src):
            shutil.copy2(src, dst)

    def _get_master_path(self, master_date_folder):
        """Helper to determine master .dim path or fallback to date folder."""
        capella_dim = get_capella_dim_file(master_date_folder)
        if not capella_dim:
            capella_dim = get_capella_dim_file(self.config["project_definition"]["master_folder"])
        return capella_dim if capella_dim else master_date_folder
    
    def _process_master_selection(self, selected_master, old_master, master_in):
        """Common logic for processing master selection and moving files."""
        master_root = self.config["project_definition"]["master_folder"]
        
        # Skip if master already exists (unless forcing reset)
        if not self.no_initial_master:
            master_date_folder = os.path.join(master_root, selected_master)
            if os.path.exists(master_date_folder):
                print("-> Selected master already exists in master folder. Skipping reselecting...\n")
                return selected_master
        
        # Move master from slaves if needed
        if master_in == "s":
            print("-> New MASTER found in /slaves/")
            src_path = os.path.join(self.config["project_definition"]["slaves_folder"], selected_master)
            print(f"-> Moving from: {src_path}")
            if not self.move_master(src_path):
                print(f"-> Failed to move master. Check paths and permissions.")
                sys.exit(1)
        
        time.sleep(1)
        self.move_slaves(selected_master)
        
        # Verify move succeeded
        master_date_folder = os.path.join(master_root, selected_master)
        if not os.path.exists(master_date_folder):
            print(f"-> Error: Master folder was not moved successfully. Expected: {master_date_folder}")
            sys.exit(1)
        
        print(f"Moved {selected_master} to {master_root}")
        
        # Update config with master path
        output_name = self._get_master_path(master_date_folder)
        if not self.modify_master([output_name, old_master]):
            print("-> Failed to update master in configuration")
            sys.exit(1)
        print("New MASTER updated to configuration\n")

    def _get_sorted_files_by_date(self):
        """
        Sort all files by their extracted dates (chronologically).
        Returns a list of files sorted by date (earliest first).
        """
        def get_date_from_file(f):
            """Extract date from file using detector, fallback to first 8 digits."""
            detector = detect_data_type(f)
            if detector:
                date_str = detector.extract_date(f)
                if date_str:
                    return date_str
            # Fallback: try to find 8-digit date pattern
            match = re.search(r'(\d{8})', f)
            if match:
                return match.group(1)
            # If no date found, return a far future date to push to end
            return "99999999"
        
        # Create list of (date, file) tuples and sort by date
        files_with_dates = [(get_date_from_file(f), f) for f in self.all_files]
        # Sort by date (YYYYMMDD format sorts correctly as string)
        files_with_dates.sort(key=lambda x: x[0])
        # Return just the file names in sorted order
        return [f for _, f in files_with_dates]
    
    def select_master(self):
        # Check if master folder is empty after organization
        master_root = self.config["project_definition"]["master_folder"]
        master_is_empty = not os.path.exists(master_root) or not os.listdir(master_root)
        
        if master_is_empty:
            print("-> Master folder is empty. Triggering automatic master selection...")
            self.reset_master = True
            self.no_initial_master = True
        
        # Select master
        if self.identity_master:
            selected_master = [f for f in self.all_files if str(self.identity_master) in f][0]
        else:
            # If TSX/TDX data are present, use optimal-reference selection
            if self._has_tsx_data():
                try:
                    selected_master = self._select_optimal_master_tsx()
                except Exception as e:
                    print(f"-> Warning: TSX optimal master selection failed ({e}), falling back to earliest date.")
                    sorted_files = self._get_sorted_files_by_date()
                    selected_master = sorted_files[0] if sorted_files else (self.all_files[0] if self.all_files else None)
            else:
                # Sort files by date and select the first (earliest) date
                sorted_files = self._get_sorted_files_by_date()
                if sorted_files:
                    selected_master = sorted_files[0]
                    print(f"-> Files sorted by date. Selecting earliest date as master.")
                else:
                    # Fallback to original logic if no dates found
                    selected_master = self.all_files[0] if self.all_files else None
        
        print(f"Selected MASTER = {selected_master}\n")
        
        # Determine if master is in slaves or master folder
        if self.reset_master:
            master_in = "s" if selected_master in self.slave_files else "m"
        else:
            master_in = "m"
        
        # Get old master for config update
        old_master = self.master_files[0] if self.master_files else (
            self.config["project_definition"]["master"].split("/")[-1] if "/" in self.config["project_definition"]["master"] 
            else self.config["project_definition"]["master"].split("\\")[-1] if "\\" in self.config["project_definition"]["master"]
            else ""
        )
        
        # Validate existing master if not resetting
        if not self.reset_master and self.master_files:
            if not self.check_master_data_completeness():
                print("-> Warning: Master folder exists but data may be incomplete")
        
        # Process master selection
        if self.reset_master:
            if not self.identity_master:
                print("Reselecting MASTER...")
            self._process_master_selection(selected_master, old_master, master_in)
        else:
            # Keep current master, just update config
            self.move_slaves(selected_master)
            master_path = self._get_master_path(master_root)
            if not self.modify_master([master_path, old_master]):
                print("-> Failed to update master in configuration")
            print("Keeping current MASTER.")

        return selected_master

if __name__ == "__main__":
    try:
        MasterSelect(1).select_master()
    except Exception as e:
        print(f"Select master fails due to\n{e}")