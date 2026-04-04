import glob
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.append(project_path)

from modules.python.prestamps.extract_pixels import MTExtractCands
from modules.python.prestamps.ps_parms import Parms
from config.parser import ConfigParser

try:
    import pandas as pd
    from scipy.spatial import cKDTree
except ImportError:
    pd = None
    cKDTree = None


class StampsPrep:
    def __init__(self, master_date, data_dir, da_thresh=None, rg_patches=1, az_patches=1, 
                 rg_overlap=50, az_overlap=50, maskfile=None, project_name="default", forced_points_file=None):
        """
        Initialize Stamps preparation class
        
        Args:
            master_date (str): Master date in YYYYMMDD format
            data_dir (str): Data directory path
            da_thresh (float): Amplitude dispersion threshold (default: 0.4 for PS, 0.6 for SB)
            rg_patches (int): Number of patches in range (default: 1)
            az_patches (int): Number of patches in azimuth (default: 1)
            rg_overlap (int): Overlapping pixels between patches in range (default: 50)
            az_overlap (int): Overlapping pixels between patches in azimuth (default: 50)
            maskfile (str): Optional mask file path
        """
        self.project_name = project_name
        self.config_parser = ConfigParser(os.path.join(project_path, "config", "config.json"))
        self.config = self.config_parser.get_project_config(self.project_name)
        if platform.system() == "Linux":
            self.calamp_path = Path(os.path.join(project_path, "modules/python/prestamps/calamp"))
        else:
            self.calamp_path = Path(os.path.join(project_path, "modules/python/prestamps/calamp.exe"))

        self.master_date = master_date
        self.data_dir = Path(data_dir.replace('\\', '/'))
        self.rg_patches = int(rg_patches)
        self.az_patches = int(az_patches)
        self.rg_overlap = int(rg_overlap)
        self.az_overlap = int(az_overlap)
        self.maskfile = maskfile
        self.forced_points_file = forced_points_file
        
        # Set work_dir: if data_dir is 'raw', work_dir should be parent
        if self.data_dir.name == 'raw':
             self.work_dir = self.data_dir.parent
        else:
             self.work_dir = self.data_dir
        
        # Set up log file
        log_dir = self.work_dir / "logs"
        log_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = log_dir / f"stamps_prep_{timestamp}.log"
        
        # Check if small baseline processing
        self.sb_flag = (self.data_dir / "raw/SMALL_BASELINES").exists()
        
        # Set default da_thresh based on processing type
        if da_thresh is None:
            self.da_thresh = 0.6 if self.sb_flag else 0.4
        else:
            self.da_thresh = da_thresh
            
        # Initialize other attributes
        self.width = None
        self.length = None
        self.rsc_file = None

        os.makedirs(self.work_dir / "input", exist_ok=True)
        
        # Determine direction from project_name and write orbit.txt
        direction = None
        if project_name.endswith("_DESC"):
            direction = "DESCENDING"
        elif project_name.endswith("_ASC"):
            direction = "ASCENDING"
        else:
            # Try to get from config
            try:
                direction = self.config.get('search_parameters', {}).get('direction', 'DESCENDING')
            except:
                direction = "DESCENDING"  # Default fallback
        
        # Write orbit.txt to mark DESCENDING or ASCENDING
        orbit_file = self.work_dir / "input" / "orbit.txt"
        with open(orbit_file, 'w') as f:
            f.write(direction.upper() + "\n")

    def find_rsc_file(self):
        """Find the RSC file based on processing type"""
        # Determine base path for file searches
        str_data_dir = str(self.data_dir).replace('\\', '/')
        if str_data_dir.endswith('/raw') or "/raw/" in str_data_dir or "PART" in str_data_dir:
            base_path = self.data_dir
            raw_prefix = ""
        else:
            base_path = self.data_dir
            raw_prefix = "raw/"

        if self.sb_flag:
            rsc_files = list(base_path.glob(f"{raw_prefix}SMALL_BASELINES/*/{self.master_date}.*slc.par"))
            if rsc_files:
                self.rsc_file = str(rsc_files[-1]).replace('\\', '/')
        else:
            rsc_files = list(base_path.glob(f"{raw_prefix}*slc/{self.master_date}.*slc.par"))
            if rsc_files:
                self.rsc_file = str(rsc_files[0]).replace('\\', '/')
                
        if not self.rsc_file:
            raise FileNotFoundError(f"Could not find RSC file in {base_path} with prefix '{raw_prefix}'")
            
    def get_dimensions(self):
        """Get width and length from RSC file"""
        with open(self.rsc_file, 'r') as f:
            for line in f:
                if 'range_samples' in line:
                    self.width = int(line.split()[1])
                elif 'azimuth_lines' in line:
                    self.length = int(line.split()[1])
                    
        if not self.width or not self.length:
            raise ValueError("Could not determine image dimensions from RSC file")
            
    def create_patches(self):
        """Create patch directories and configuration files"""
        os.makedirs(self.work_dir / "process", exist_ok=True)
        width_p = self.width // self.rg_patches
        length_p = self.length // self.az_patches
        
        # Remove existing patch directories
        for patch_dir in self.work_dir.glob("process/PATCH_*"):
            if patch_dir.is_dir():
                import shutil
                shutil.rmtree(patch_dir)
                
        # Create patch list file
        with open(self.work_dir / "input/patch.list", 'w') as f:
            pass
            
        patch_num = 0
        for irg in range(self.rg_patches):
            for iaz in range(self.az_patches):
                patch_num += 1
                
                # Calculate patch boundaries
                start_rg1 = width_p * irg + 1
                start_rg = max(1, start_rg1 - self.rg_overlap)
                end_rg1 = width_p * (irg + 1)
                end_rg = min(self.width, end_rg1 + self.rg_overlap)
                
                start_az1 = length_p * iaz + 1
                start_az = max(1, start_az1 - self.az_overlap)
                end_az1 = length_p * (iaz + 1)
                end_az = min(self.length, end_az1 + self.az_overlap)
                
                # Create patch directory
                patch_dir = self.work_dir / f"process/PATCH_{patch_num}"
                patch_dir.mkdir(exist_ok=True)
                
                # Write patch configuration files
                with open(self.work_dir / "input/patch.in", 'w') as f:
                    f.write(f"{start_rg}\n{end_rg}\n{start_az}\n{end_az}\n")
                    
                with open(self.work_dir / "input/patch_noover.in", 'w') as f:
                    f.write(f"{start_rg1}\n{end_rg1}\n{start_az1}\n{end_az1}\n")
                    
                with open(self.work_dir / "input/patch.list", 'a') as f:
                    f.write(f"PATCH_{patch_num}\n")

    def _get_patch_for_pixel(self, y, x):
        """Find which patch(es) a pixel belongs to, including overlaps."""
        width_p = self.width // self.rg_patches
        length_p = self.length // self.az_patches
        
        patches = []
        patch_num = 0
        for irg in range(self.rg_patches):
            for iaz in range(self.az_patches):
                patch_num += 1
                
                # Boundaries (1-based)
                start_rg1 = width_p * irg + 1
                start_rg = max(1, start_rg1 - self.rg_overlap)
                end_rg1 = width_p * (irg + 1)
                end_rg = min(self.width, end_rg1 + self.rg_overlap)
                
                start_az1 = length_p * iaz + 1
                start_az = max(1, start_az1 - self.az_overlap)
                end_az1 = length_p * (iaz + 1)
                end_az = min(self.length, end_az1 + self.az_overlap)
                
                # Check if pixel (y, x) is inside (1-based)
                if start_az <= y <= end_az and start_rg <= x <= end_rg:
                    patches.append(f"PATCH_{patch_num}")
        return patches

    def _map_forced_points(self):
        """Map Lon/Lat points from file to pixel coordinates and patches."""
        if not self.forced_points_file or not os.path.exists(self.forced_points_file):
            return {}
            
        try:
            if pd is None or cKDTree is None:
                print("-> Error: pandas and scipy are required for forced points extraction. Skipping.")
                return {}
            
            df = pd.read_csv(self.forced_points_file)
            if df.empty or 'lon' not in df.columns or 'lat' not in df.columns:
                print(f"-> Forced points file {self.forced_points_file} is empty or invalid (header: lon,lat required). Skipping.")
                return {}
            
            print(f"-> Mapping {len(df)} forced points to pixel coordinates...")
            
            # Load Lon/Lat grids
            str_data_dir = str(self.data_dir).replace('\\', '/')
            if str_data_dir.endswith('/raw') or "/raw/" in str_data_dir or "PART" in str_data_dir:
                base_path = self.data_dir
                raw_prefix = ""
            else:
                base_path = self.data_dir
                raw_prefix = "raw/"
                
            lon_files = list(base_path.glob(f"{raw_prefix}geo/*.lon"))
            lat_files = list(base_path.glob(f"{raw_prefix}geo/*.lat"))
            
            if not lon_files or not lat_files:
                print("-> Error: Could not find lon/lat files in geo/ for coordinate mapping.")
                return {}
                
            lon_grid = np.fromfile(lon_files[0], dtype=">f4").reshape(-1, self.width)
            lat_grid = np.fromfile(lat_files[0], dtype=">f4").reshape(-1, self.width)
            
            # Subsample for faster tree building if image is huge? 
            # For now, build on full grid.
            # To be efficient, only use valid pixels (non-zero)
            mask = (lon_grid != 0) & (lat_grid != 0) & np.isfinite(lon_grid) & np.isfinite(lat_grid)
            y_coords, x_coords = np.where(mask)
            grid_points = np.column_stack([lon_grid[mask], lat_grid[mask]])
            
            tree = cKDTree(grid_points)
            
            query_points = df[['lon', 'lat']].values
            dist, indices = tree.query(query_points, k=1)
            
            # Resulting y, x (0-based)
            res_y = y_coords[indices]
            res_x = x_coords[indices]
            
            # Filter by distance (if point is way outside, discard)
            # 0.01 degree is ~1km, reasonable threshold?
            valid = dist < 0.1 
            
            patch_points = {}  # patch_name -> list of (y, x, survey_lon, survey_lat)
            for i in range(len(df)):
                if not valid[i]: continue
                
                # Convert to 1-based for Stamps/mt_extract_cands compatibility
                y1, x1 = res_y[i] + 1, res_x[i] + 1
                slon = float(df['lon'].iloc[i])
                slat = float(df['lat'].iloc[i])
                
                target_patches = self._get_patch_for_pixel(y1, x1)
                for p_name in target_patches:
                    if p_name not in patch_points:
                        patch_points[p_name] = []
                    patch_points[p_name].append((y1, x1, slon, slat))
            
            print(f"   -> Successfully mapped {len(patch_points)} patches with forced points.")
            return patch_points
        except Exception as e:
            print(f"-> Error in forced points mapping: {e}")
            import traceback
            traceback.print_exc()
            return {}
                    
    def prepare_files(self):
        """Prepare PSDs files for processing"""
        # Determine base path for file searches
        str_data_dir = str(self.data_dir).replace('\\', '/')
        if str_data_dir.endswith('/raw') or "/raw/" in str_data_dir or "PART" in str_data_dir:
            base_path = self.data_dir
            raw_prefix = ""
        else:
            base_path = self.data_dir
            raw_prefix = "raw/"

        # Write width to pscphase.in
        with open(self.work_dir / "input/pscphase.in", 'w') as f:
            f.write(f"{self.width}\n")
            if self.sb_flag:
                diff_files = list(base_path.glob(f"{raw_prefix}SMALL_BASELINES/*/*.diff"))
            else:
                diff_files = list(base_path.glob(f"{raw_prefix}diff0/*.diff"))
            diff_files = list(sorted(diff_files, key = lambda x: int(x.stem.split('_')[-1])))
            for diff_file in diff_files:
                diff_file = str(diff_file).replace('\\', '/')
                if platform.system() == "Linux":
                    f.write(f"{diff_file}\n")
                else:
                    f.write("    "+diff_file+"\n")
                
        # Write width to pscdem.in
        with open(self.work_dir / "input/pscdem.in", 'w') as f:
            f.write(f"{self.width}\n")
            dem_files = list(base_path.glob(f"{raw_prefix}geo/*dem.rdc"))
            for dem_file in dem_files:
                dem_file = str(dem_file).replace('\\', '/')
                f.write(f"{dem_file}\n")

        # Write width to psclonlat.in
        with open(self.work_dir / "input/psclonlat.in", 'w') as f:
            f.write(f"{self.width}\n")
            lon_files = list(base_path.glob(f"{raw_prefix}geo/*.lon"))
            lat_files = list(base_path.glob(f"{raw_prefix}geo/*.lat"))
            for lon_file in lon_files:
                lon_file = str(lon_file).replace('\\', '/')
                f.write(f"{lon_file}\n")
            for lat_file in lat_files:
                lat_file = str(lat_file).replace('\\', '/')
                f.write(f"{lat_file}\n")
        
                
    def _generate_water_mask(self):
        """
        Predict a water mask using either:
          • SNAP ENVI coreg (``water_mask.snap_coreg_dir`` in project config), or
          • GAMMA ``.slc`` stack via ``predict_prestamps`` (legacy).

        Returns:
            np.ndarray: Binary mask (length × width), uint8 — 1 = water, 0 = land.
                        A copy is also saved to <work_dir>/input/water_mask.bin
                        for inspection / debugging.
            None: when no checkpoint or inputs are found, or on any error,
                  so the pipeline continues unchanged.
        """
        try:
            from modules.masking.processor import find_latest_checkpoint, predict_prestamps
            from modules.masking.snap_coreg import (
                is_snap_coreg_directory,
                predict_water_mask_from_snap_coreg,
            )
        except ImportError as exc:
            print(f"-> Water mask: module not available ({exc}), skipping.")
            return None

        ckpt_dir = Path(project_path) / 'modules' / 'masking' / 'checkpoint'
        try:
            find_latest_checkpoint(ckpt_dir)
        except FileNotFoundError:
            print("-> Water mask: no checkpoint found, skipping.")
            return None

        wm_cfg = self.config.get('water_mask', {}) if isinstance(self.config, dict) else {}
        snap_raw = str(wm_cfg.get('snap_coreg_dir', '') or '').strip()
        snap_dir = Path(snap_raw) if snap_raw else None
        if snap_dir and not snap_dir.is_absolute():
            snap_dir = Path(project_path) / snap_dir

        if snap_dir and snap_dir.is_dir() and is_snap_coreg_directory(snap_dir):
            print("-> Generating water mask from SNAP ENVI coreg (modules.masking.snap_coreg)...")
            model_path = str(wm_cfg.get('model_path', '') or '').strip()
            ckpt_path = model_path if model_path and os.path.isfile(model_path) else None
            try:
                water_mask = predict_water_mask_from_snap_coreg(
                    snap_dir,
                    checkpoint_path=ckpt_path,
                    checkpoint_dir=ckpt_dir,
                    threshold=float(wm_cfg.get('threshold', 0.5)),
                    flip_range_axis=bool(wm_cfg.get('flip_range_axis', True)),
                    combine='and',
                    verify_shape=(self.length, self.width),
                )
            except Exception as exc:
                print(f"-> Warning: SNAP coreg water mask failed: {exc}")
                return None
            mask_path = str(self.work_dir / 'input' / 'water_mask.bin')
            water_mask.tofile(mask_path)
            print(f"   Water mask saved: {mask_path}")
            return water_mask

        # Legacy: SLC amplitude stack
        str_data_dir = str(self.data_dir).replace('\\', '/')
        if str_data_dir.endswith('/raw') or "/raw/" in str_data_dir or "PART" in str_data_dir:
            base_path  = self.data_dir
            raw_prefix = ""
        else:
            base_path  = self.data_dir
            raw_prefix = "raw/"

        if self.sb_flag:
            slc_pattern = f"{base_path}/{raw_prefix}SMALL_BASELINES/*/*.slc"
        else:
            slc_pattern = f"{base_path}/{raw_prefix}*slc/*.*slc"

        slc_files = sorted(glob.glob(slc_pattern))
        if not slc_files:
            print("-> Water mask: no SLC files found and no snap_coreg_dir set; skipping.")
            return None

        print("-> Generating water mask from SLC stack (predict_prestamps)...")
        try:
            water_mask = predict_prestamps(
                slc_files=slc_files,
                width=self.width,
                length=self.length,
                checkpoint_dir=ckpt_dir,
            )
        except Exception as exc:
            print(f"-> Warning: water mask prediction failed: {exc}")
            return None

        mask_path = str(self.work_dir / 'input' / 'water_mask.bin')
        water_mask.tofile(mask_path)
        print(f"   Water mask saved: {mask_path}")
        return water_mask

    def _apply_water_mask_subset(self, water_mask):
        """
        Subset PS candidates in every PATCH_* directory by removing points that
        fall on water (water_mask == 1).

        Files updated per patch (when present):
          pscands.1.ij     – text  ID az rg  (re-numbered sequentially)
          pscands.1.da     – text  one DA value per line
          pscands.1.ll     – text  lon lat per line
          pscands.1.hgt    – binary float32 per candidate
          pscands.1.ph     – binary (N_ifg × N_cands) × 8 bytes
          pscands.1.forced – text  flag per candidate (0/1)

        Pixel coordinates in pscands.1.ij are looked up directly as 0-based
        array indices into water_mask (matches the same convention used by
        PSLonLat / PSCDEM).

        Args:
            water_mask (np.ndarray): shape (length, width), uint8.
        """
        patch_list_file = self.work_dir / 'input' / 'patch.list'
        try:
            with open(patch_list_file) as f:
                patch_names = [l.strip() for l in f if l.strip()]
        except FileNotFoundError:
            print("-> Water mask subset: patch.list not found, skipping.")
            return

        total_before = 0
        total_after  = 0

        for patch_name in patch_names:
            patch_dir = self.work_dir / 'process' / patch_name
            ij_path   = patch_dir / 'pscands.1.ij'

            if not ij_path.exists():
                continue

            # ── Read pscands.1.ij ─────────────────────────────────────────────
            try:
                ij_data = np.loadtxt(str(ij_path), dtype=int)
                if ij_data.size == 0:
                    continue
                ij_data = np.atleast_2d(ij_data)
            except Exception as exc:
                print(f"   Warning: cannot read {ij_path}: {exc}")
                continue

            n_before    = len(ij_data)
            total_before += n_before

            # ── Build keep mask ───────────────────────────────────────────────
            ys   = np.clip(ij_data[:, 1], 0, water_mask.shape[0] - 1)
            xs   = np.clip(ij_data[:, 2], 0, water_mask.shape[1] - 1)
            keep = water_mask[ys, xs] == 0      # True → land, keep it

            n_after     = int(keep.sum())
            total_after += n_after

            if n_after == n_before:
                continue   # no water candidates in this patch

            # ── pscands.1.ij (re-number IDs) ─────────────────────────────────
            filtered_ij          = ij_data[keep].copy()
            filtered_ij[:, 0]    = np.arange(1, n_after + 1)
            np.savetxt(str(ij_path), filtered_ij, fmt='%d %d %d')

            # ── pscands.1.da (text, one float per line) ───────────────────────
            da_path = patch_dir / 'pscands.1.da'
            if da_path.exists():
                try:
                    da = np.atleast_1d(np.loadtxt(str(da_path)))
                    if len(da) == n_before:
                        np.savetxt(str(da_path), da[keep], fmt='%f')
                except Exception:
                    pass

            # ── pscands.1.ll (text, "lon lat" per line) ───────────────────────
            ll_path = patch_dir / 'pscands.1.ll'
            if ll_path.exists():
                try:
                    ll = np.atleast_2d(np.loadtxt(str(ll_path)))
                    if len(ll) == n_before:
                        np.savetxt(str(ll_path), ll[keep], fmt='%g %g')
                except Exception:
                    pass

            # ── pscands.1.hgt (binary float32, one value per candidate) ───────
            hgt_path = patch_dir / 'pscands.1.hgt'
            if hgt_path.exists():
                try:
                    hgt = np.fromfile(str(hgt_path), dtype=np.float32)
                    if len(hgt) == n_before:
                        hgt[keep].tofile(str(hgt_path))
                except Exception:
                    pass

            # ── pscands.1.ph (binary, layout: N_ifg blocks × N_cands × 8 B) ──
            ph_path = patch_dir / 'pscands.1.ph'
            if ph_path.exists() and n_before > 0:
                try:
                    file_size = ph_path.stat().st_size
                    bytes_per_block = n_before * 8
                    if file_size > 0 and file_size % bytes_per_block == 0:
                        n_ifg = file_size // bytes_per_block
                        # Read as raw bytes to stay byte-order agnostic
                        ph_bytes = np.fromfile(str(ph_path), dtype=np.uint8)
                        ph_bytes = ph_bytes.reshape(n_ifg, n_before, 8)
                        ph_bytes[:, keep, :].tofile(str(ph_path))
                except Exception:
                    pass

            # ── pscands.1.forced (text, int flag per candidate) ───────────────
            forced_path = patch_dir / 'pscands.1.forced'
            if forced_path.exists():
                try:
                    forced = np.atleast_1d(np.loadtxt(str(forced_path), dtype=int))
                    if len(forced) == n_before:
                        np.savetxt(str(forced_path), forced[keep], fmt='%d')
                except Exception:
                    pass

            print(f"   {patch_name}: {n_before} → {n_after} PS candidates "
                  f"({n_before - n_after} water points removed)")

        print(f"-> Water mask subset: {total_before} → {total_after} total PS candidates "
              f"({total_before - total_after} water points removed)")

    def run(self):
        """Main execution method"""
        # try:
        start_time = time.time()
        self.find_rsc_file()
        self.get_dimensions()

        # Predict water mask early so it is ready for subsetting after extraction
        water_mask = self._generate_water_mask()

        # Write processor type
        with open(self.work_dir / "input/processor.txt", 'w') as f:
            f.write("snap\n")

        # Write initial parameters
        # Pass data_dir to Parms so it uses the correct result folder (not from config)
        # This is important in dual-direction mode where each direction has its own result folder
        parms = Parms(self.project_name, data_dir=str(self.work_dir))
        parms.initialize()

        # Calibrate amplitudes
        selfile = self.work_dir / "input/selsbc.in" if self.sb_flag else self.work_dir / "input/selpsc.in"
        if os.path.exists(selfile):
            os.remove(selfile)
        
        # Determine base path for file searches
        str_data_dir = str(self.data_dir).replace('\\', '/')
        if str_data_dir.endswith('/raw') or "/raw/" in str_data_dir or "PART" in str_data_dir:
            base_path = self.data_dir
            raw_prefix = ""
        else:
            base_path = self.data_dir
            raw_prefix = "raw/"

        with open(self.work_dir / "input/calamp.in", 'w') as f:
            for file in glob.glob(f"{base_path}/{raw_prefix}*slc/*.*slc"):
                file = file.replace('\\', '/')
                f.write(f"{file}\n")
        # Construct calamp command string
        mask_arg = self.maskfile if self.maskfile else ""
        command = f"{self.calamp_path} {self.work_dir}/input/calamp.in {self.width} {self.work_dir}/input/calamp.out f 1 {mask_arg}"
        
        # Run calamp and log its output
        with open(self.log_file, 'w') as log:
            log.write(f"=== Running calamp command ===\n")
            log.write(f"Command: {command}\n\n")
            log.write("Output:\n")
            try:
                # Use subprocess.run instead of Popen for better control
                process = subprocess.run(
                    command,
                    shell=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                    check=False,  # Don't raise exception on non-zero return code
                    creationflags=subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
                )
                
                if process.stdout:
                    log.write(process.stdout)
                if process.stderr:
                    log.write(f"\nErrors/Warnings:\n{process.stderr}")
                log.write(f"\nReturn code: {process.returncode}\n")
                
                if process.returncode != 0:
                    print(f"Error: calamp failed with return code {process.returncode}")
                    print(f"Check log file for details: {self.log_file}")
                    sys.exit(1)
                    
            except Exception as e:
                error_msg = f"Error executing calamp command: {str(e)}"
                print(error_msg)
                log.write(f"\n{error_msg}\n")
                sys.exit(1)
            
        # Write dimensions to files
        with open(self.work_dir / "input/width.txt", 'w') as f:
            f.write(f"{self.width}\n")
        with open(self.work_dir / "input/len.txt", 'w') as f:
            f.write(f"{self.length}\n")
        with open(self.work_dir / "input/rsc.txt", 'w') as f:
            f.write(f"{self.rsc_file}\n")
        with open(self.work_dir / selfile, 'w') as f:
            f.write(f"{self.da_thresh}\n")
            f.write(f"{self.width}\n")
            with open(self.work_dir / "input/calamp.out", 'r') as f2:
                for line in f2.readlines():
                    if platform.system() == "Linux":
                        f.write(line)
                    else:
                        f.write("     "+line)
            
        self.create_patches()
        self.prepare_files()
        
        print(f"-> Processing {self.rg_patches} patch(es) in range and {self.az_patches} in azimuth")
        print(f"-> Amplitude Dispersion Threshold: {self.da_thresh}")

        # Map forced points (if any)
        forced_points_dict = self._map_forced_points()

        # Run mt_extract_cands
        print("-> Extracting candidate PS pixels...")
        mt_extract_cands = MTExtractCands(self.project_name, str(self.work_dir), forced_points_dict=forced_points_dict)
        mt_extract_cands.maskfile = self.maskfile
        mt_extract_cands.run()

        # Subset PS candidates: remove water points based on DL water mask
        if water_mask is not None:
            self._apply_water_mask_subset(water_mask)

        end_time = time.time()
        print(f"-> Total preparation time: {(end_time - start_time)/60:.2f} minutes")
            
        # except Exception as e:
        #     print(f"Error: {str(e)}")
        #     sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: stamps_prep.py project_name yyyymmdd datadir da_thresh [rg_patches az_patches rg_overlap az_overlap maskfile]")
        print("    project_name             = project name")
        print("    yyyymmdd                 = master date")
        print("    datadir                  = data directory (with expected structure)")
        print("    da_thresh                = (delta) amplitude dispersion threshold")
        print("                                typical values: 0.4 for PS, 0.6 for SB")
        print("    rg_patches (default 1)   = number of patches in range")
        print("    az_patches (default 1)   = number of patches in azimuth")
        print("    rg_overlap (default 50)  = overlapping pixels between patches in range")
        print("    az_overlap (default 50) = overlapping pixels between patches in azimuth")
        print("    maskfile (optional) char file, same dimensions as slcs, 0 to include, 1 otherwise")
        sys.exit(4)
        
    project_name = sys.argv[1]
    master_date = sys.argv[2]
    data_dir = sys.argv[3]
    da_thresh = float(sys.argv[4]) if len(sys.argv) > 4 else None
    rg_patches = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    az_patches = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    rg_overlap = int(sys.argv[7]) if len(sys.argv) > 7 else 50
    az_overlap = int(sys.argv[8]) if len(sys.argv) > 8 else 50
    maskfile = sys.argv[9] if len(sys.argv) > 9 else None
    
    prep = StampsPrep(master_date, data_dir, da_thresh, rg_patches, az_patches, 
                     rg_overlap, az_overlap, maskfile, project_name)
    prep.run()