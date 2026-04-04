# type: ignore
import json
import os
import shutil
import sys
import re
import warnings

from scipy import linalg
from scipy.interpolate import CubicSpline, LinearNDInterpolator, NearestNDInterpolator
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

# Suppress pkg_resources deprecation warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API", category=UserWarning)

import geopandas as gpd
import jenkspy
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
from affine import Affine
from shapely.geometry import Point

project_folder = os.path.split(os.path.abspath(__file__))[0].replace("\\", "/")
sys.path.append(project_folder)
project_path = project_folder

from config.parser import ConfigParser
from modules.utils.metadata_writer import write_metadata

# Select StaMPS backend (S1 / TSX / Capella) based on ITYPE in in.json
_in_json_path = os.path.join(project_path, "in.json")
if os.path.exists(_in_json_path):
    try:
        with open(_in_json_path, "r") as _f:
            _cfg = json.load(_f)
        ITYPE = _cfg.get("ITYPE", _cfg.get("itype", 1))
    except Exception:
        ITYPE = 1
else:
    ITYPE = 1

_ITYPE_VAL = str(ITYPE).upper()
if _ITYPE_VAL in ["2", "TSX"]:
    from modules.python.tsx.stamps.flow import run_normal
elif _ITYPE_VAL in ["3", "CAPELLA"]:
    from modules.python.capella.stamps.flow import run_normal
else:
    # Default: Sentinel-1 (ITYPE=1 or "S1")
    from modules.python.s1.stamps.flow import run_normal

from modules.python.prestamps.ps_parms import Parms


# Default search grid for ts_smooth_mode=auto (spatial std of VLOS mm/yr vs target)
_TS_SMOOTH_AUTO_CANDIDATES = [("off", None, None)]
for _sr in (40, 55, 70, 90, 110, 130, 150, 180, 220, 280, 360):
    _TS_SMOOTH_AUTO_CANDIDATES.append(("trend_preserving", None, float(_sr)))
for _sg in (100, 140, 180, 240, 300, 400, 520):
    _TS_SMOOTH_AUTO_CANDIDATES.append(("gaussian", float(_sg), None))


def _read_export_shp_as_dataframe(shp_path):
    """Load scalar GIS export shapefile; restore LON/LAT from geometry when omitted from DBF."""
    gdf = gpd.read_file(shp_path)
    df = pd.DataFrame(gdf.drop(columns=["geometry"], errors="ignore"))
    if "LON" not in df.columns and gdf.geometry is not None and len(gdf):
        df["LON"] = gdf.geometry.x
        df["LAT"] = gdf.geometry.y
    return df


# Try optional modules
try:
    from statsmodels.tsa.seasonal import STL, seasonal_decompose
    HAVE_STL = True
except Exception:
    HAVE_STL = False

try:
    from pykalman import KalmanFilter
    HAVE_PYKALMAN = True
except Exception:
    HAVE_PYKALMAN = False

class StaMPSEXE:
    def __init__(self, oobj="normal", project_name="default"):
        super().__init__()
        self.oobj = oobj
        self.project_name = project_name
        
        # Initialize config parser
        config_path = os.path.join(os.path.dirname(__file__), 'config', 'config.json')
        self.config_parser = ConfigParser(config_path)
        self.config = self.config_parser.get_project_config(self.project_name)

        # current_result is already an absolute path to the main result folder
        # The process folders are inside PART folders, not at the main level
        # Normalize to ensure it's always the main folder, not a subdirectory
        self.current_result_base = self._normalize_to_main_folder(self.config['processing_parameters']['current_result'])
        
        # Set attributes from config
        for section, values in self.config.items():
            if isinstance(values, dict):
                for key, value in values.items():
                    setattr(self, key.upper(), value)

        print(f"############## Running: Step 10: StaMPS ##############")

        # Detect result folders for processing
        self.result_folders = self._detect_result_folders()

        # Load rslc parameters from the first detected result folder
        if self.result_folders:
            self._load_rslcpar(self.result_folders[0])
        else:
            # Fallback to original behavior if no PART folders found
            self._load_rslcpar()

    def _normalize_to_main_folder(self, path):
        """Normalize a path to the main result folder (removes subdirectories like /raw, /PART1/raw, etc.)."""
        if not path:
            return path
        
        # Convert to absolute path if needed
        abs_path = os.path.abspath(path)
        
        # Check if path is already a main folder (basename starts with INSAR_)
        basename = os.path.basename(abs_path)
        if basename.startswith("INSAR_"):
            return abs_path
        
        # Check if path contains PART subdirectory (e.g., .../INSAR_XXX/PART1/raw)
        # Go up two levels to get the main folder
        if "PART" in abs_path:
            # Find the main folder by going up until we find one starting with INSAR_
            current = abs_path
            for _ in range(5):  # Limit depth to avoid infinite loops
                parent = os.path.dirname(current)
                if os.path.basename(parent).startswith("INSAR_"):
                    return parent
                if parent == current:  # Reached root
                    break
                current = parent
        
        # Check if path ends with common subdirectories (raw, process)
        # Use basename check to handle both / and \ separators (Windows/Linux)
        if os.path.basename(abs_path) in ("raw", "process"):
            parent = os.path.dirname(abs_path)
            if os.path.basename(parent).startswith("INSAR_"):
                return parent

        # If we can't find the main folder, return the original path
        # (fallback to avoid breaking existing functionality)
        return abs_path

    def _detect_result_folders(self):
        """Detect PART folders from new tiled export structure, legacy structure, or single folder."""
        # current_result_base is already the absolute path to the main result folder
        main_result_path = self.current_result_base

        if main_result_path and os.path.exists(main_result_path):
            try:
                # Check for PART subfolders
                subfolders = [f for f in os.listdir(main_result_path) if os.path.isdir(os.path.join(main_result_path, f)) and f.startswith('PART')]
                if subfolders:
                    # Sort by part number
                    subfolders.sort(key=lambda x: int(x.replace('PART', '')))
                    result_paths = [os.path.join(main_result_path, f, 'raw') for f in subfolders]
                    print(f"-> Found {len(subfolders)} PART folders inside {os.path.basename(main_result_path)} for StaMPS processing")
                    return result_paths

                # Check for single non-tiled raw folder
                raw_path = os.path.join(main_result_path, 'raw')
                if os.path.exists(raw_path) and os.path.isdir(raw_path):
                    print(f"-> Found single non-tiled result folder: {os.path.basename(main_result_path)}")
                    return [raw_path]

            except (OSError, PermissionError):
                pass

        # No PART folders found, use the main result folder structure
        print("-> No tiled PART folders found, using main result folder")
        # Set current_result to the main process folder for compatibility
        self.config["processing_parameters"]["current_result"] = os.path.join(self.current_result_base, 'process')
        main_raw_path = os.path.join(self.current_result_base, 'raw')
        if os.path.exists(main_raw_path):
            return [main_raw_path]
        else:
            # Fallback - return empty list to indicate no valid folders found
            return []

    def _csvtoshp(self):
        for patch in [os.path.join(self.config['processing_parameters']['current_result'], f) for f in os.listdir(self.config['processing_parameters']['current_result']) if f.startswith('PATCH_')]:
            csv_file = [f for f in os.listdir(patch) if f.endswith('.csv')]
            folder = patch.split('/')[-2]
            if csv_file:
                data = gpd.read_file(csv_file[0])
                data.geometry = [Point(x, y) for x, y in zip(data.LON, data.LAT)]
                data.to_file(os.path.join(self.config['project_definition']['data_folder'], f"geom/{self.config['processing_parameters']['current_result'].split('/')[-1]}_{folder}.shp"))

    def _load_rslcpar(self, result_folder_path=None):
        parms = Parms(self.project_name)
        parms.load()

        # Determine which raw folder to use
        if result_folder_path is not None:
            # Use the raw folder from the specified result folder (PART folder)
            raw_folder = result_folder_path
        else:
            # Fallback to original logic
            raw_folder = os.path.join(self.current_result_base, 'raw')

        master_date = os.path.basename(self.current_result_base).split('_')[1]
        with open(os.path.join(raw_folder, f'rslc/{master_date}.rslc.par'), 'r') as file:
            for line in file.readlines():
                line = line.strip().split('\t')
                if line[0].startswith('range_pixel_spacing'):
                    parms.set('range_pixel_spacing', float(line[1]))
                elif line[0].startswith('near_range_slc'):
                    parms.set('near_range_slc', float(line[1]))
                elif line[0].startswith('sar_to_earth_center'):
                    parms.set('sar_to_earth_center', float(line[1]))
                elif line[0].startswith('earth_radius_below_sensor'):
                    parms.set('earth_radius_below_sensor', float(line[1]))
                elif line[0].startswith('center_range_slc'):
                    parms.set('center_range_slc', float(line[1]))
                elif line[0].startswith('azimuth_lines'):
                    parms.set('azimuth_lines', float(line[1]))
                elif line[0].startswith('prf'):
                    parms.set('prf', float(line[1]))
                elif line[0].startswith('heading'):
                    parms.set('heading', float(line[1]))
                elif line[0].startswith('radar_frequency'):
                    parms.set('lambda', 299792458 / float(line[1]))
                elif line[0].startswith('sensor'):
                    if 'ASAR' in line[1]:
                        parms.set('platform', 'ENVISAT')
                    else:
                        parms.set('platform', line[1])
        parms.save()

    def rasterize_preserve_and_stack(self, points_gdf, 
                                    columns, 
                                    pixel_size=10, 
                                    window_radius=15, 
                                    bounds=None):
        """
        Rasterize and stack multiple columns from point GeoDataFrame:
        - Preserve original values at point locations.
        - Only assign values to pixels containing points; do not interpolate or fill other pixels.
        Returns:
            stacked_raster: (bands, height, width) array
            transform: affine transform
        """
        # Ensure projected CRS
        if points_gdf.crs.is_geographic:
            raise ValueError("GeoDataFrame must use a projected CRS in meters.")
        
        # Compute bounds
        if bounds is None:
            minx, miny, maxx, maxy = points_gdf.total_bounds
            buffer = window_radius
            minx = np.floor((minx - buffer) / pixel_size) * pixel_size
            miny = np.floor((miny - buffer) / pixel_size) * pixel_size
            maxx = np.ceil((maxx + buffer) / pixel_size) * pixel_size
            maxy = np.ceil((maxy + buffer) / pixel_size) * pixel_size
            bounds = (minx, miny, maxx, maxy)
        else:
            minx, miny, maxx, maxy = bounds

        width = int(np.ceil((maxx - minx) / pixel_size))
        height = int(np.ceil((maxy - miny) / pixel_size))
        
        transform = Affine(pixel_size, 0, minx, 0, -pixel_size, maxy)

        stacked_bands = []

        point_coords = np.column_stack([
            np.round(points_gdf.geometry.x.to_numpy(dtype=np.float64), 6),
            np.round(points_gdf.geometry.y.to_numpy(dtype=np.float64), 6)
        ])

        for col in columns:
            values = points_gdf[col].values
            band = np.full((height, width), np.nan)

            # Assign known point values only
            for i, (x, y) in enumerate(point_coords):
                col_idx = int((x - minx) // pixel_size)
                row_idx = int((maxy - y) // pixel_size)
                if 0 <= row_idx < height and 0 <= col_idx < width:
                    band[row_idx, col_idx] = values[i]
            stacked_bands.append(band)

        stacked_array = np.stack(stacked_bands, axis=0)  # shape: (bands, height, width)
        return stacked_array, transform
    
    def snap_points_to_grid(self, points_gdf, pixel_size=10, aggregate_overlaps=True):
        """
        Snap original points to a regular grid while preserving the original point count.
        Points are moved to the nearest grid cell center.
        
        Parameters:
            points_gdf: GeoDataFrame with point geometries
            pixel_size: Grid cell size in meters (default 10m)
            aggregate_overlaps: If True, average values for points that snap to same grid cell
            
        Returns:
            GeoDataFrame with points snapped to grid centers
        """
        # Ensure projected CRS
        if points_gdf.crs.is_geographic:
            raise ValueError("GeoDataFrame must use a projected CRS in meters.")
        
        # Get point coordinates
        point_coords = np.column_stack([points_gdf.geometry.x.to_numpy(dtype=np.float64),
                                        points_gdf.geometry.y.to_numpy(dtype=np.float64)])
        
        # Calculate grid bounds
        minx, miny = np.min(point_coords, axis=0)
        maxx, maxy = np.max(point_coords, axis=0)
        
        # Align bounds to grid
        grid_minx = np.floor(minx / pixel_size) * pixel_size
        grid_miny = np.floor(miny / pixel_size) * pixel_size
        
        # Snap each point to nearest grid center
        snapped_coords = []
        for x, y in point_coords:
            # Find grid cell indices
            grid_x = np.round((x - grid_minx) / pixel_size) * pixel_size + grid_minx + pixel_size/2
            grid_y = np.round((y - grid_miny) / pixel_size) * pixel_size + grid_miny + pixel_size/2
            snapped_coords.append([grid_x, grid_y])
        
        snapped_coords = np.array(snapped_coords)
        
        # Create new GeoDataFrame with snapped coordinates
        snapped_gdf = points_gdf.copy()
        snapped_gdf.geometry = [Point(x, y) for x, y in snapped_coords]
        
        if aggregate_overlaps:
            # Group by coordinates and aggregate overlapping points
            snapped_gdf['grid_x'] = [geom.x for geom in snapped_gdf.geometry]
            snapped_gdf['grid_y'] = [geom.y for geom in snapped_gdf.geometry]
            
            # Get numeric columns for aggregation
            numeric_cols = snapped_gdf.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols = [col for col in numeric_cols if col not in ['grid_x', 'grid_y']]
            
            # Aggregate overlapping points by averaging
            agg_dict = {col: 'mean' for col in numeric_cols}
            if 'CODE' in snapped_gdf.columns:
                agg_dict['CODE'] = 'first'  # Keep first CODE for each group
                
            grouped = snapped_gdf.groupby(['grid_x', 'grid_y']).agg(agg_dict).reset_index()
            
            # Recreate geometry
            grouped['geometry'] = [Point(x, y) for x, y in zip(grouped['grid_x'], grouped['grid_y'])]
            grouped = grouped.drop(columns=['grid_x', 'grid_y'])
            
            # Create final GeoDataFrame
            snapped_gdf = gpd.GeoDataFrame(grouped, geometry='geometry', crs=snapped_gdf.crs)
        
        return snapped_gdf

    def raster_to_points(self, stacked_array, transform, columns):
        """
        Convert raster array back to point GeoDataFrame with center coords.
        
        Parameters:
            stacked_array: (bands, height, width) numpy array
            transform: Affine transform used for the raster
            columns: list of band names corresponding to array layers

        Returns:
            GeoDataFrame with columns from stacked_array and geometry as point centers
        """
        bands, height, width = stacked_array.shape
        assert bands == len(columns), "Mismatch between number of bands and columns"

        # Compute coordinates of pixel centers
        xs = np.arange(width)
        ys = np.arange(height)
        xv, yv = np.meshgrid(xs, ys)

        x_coords, y_coords = transform * (xv + 0.5, yv + 0.5)  # center of pixel
        x_coords = x_coords.ravel()
        y_coords = y_coords.ravel()

        # Extract values from each band
        data = {}
        for i, col in enumerate(columns):
            band_values = stacked_array[i].ravel()
            data[col] = band_values

        # Only keep pixels with at least one non-NaN value
        valid_mask = ~np.all(np.isnan(stacked_array), axis=0).ravel()
        
        # Build GeoDataFrame
        geometries = [Point(x, y) for x, y in zip(x_coords[valid_mask], y_coords[valid_mask])]
        data = {col: np.array(vals)[valid_mask] for col, vals in data.items()}
        gdf = gpd.GeoDataFrame(data, geometry=geometries, crs="EPSG:32648")  # Change to match original CRS
        
        return gdf
    
    def ps_dem_err(self, identity):
        parms = Parms(self.project_name)
        parms.load()
        slant_range = parms.get('range_pixel_spacing')
        near_range = parms.get('near_range_slc')
        re = parms.get('earth_radius_below_sensor')
        rs = parms.get('sar_to_earth_center')
        lambda_val = parms.get('lambda')
        
        ij = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step4/ps2.mat'))['ij']
        K_ps_uw = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step7/scla2.mat'))['K_ps_uw']
        
        range_pixel = ij[:, 2].reshape(-1, 1)
        del ij
        rg = near_range + range_pixel * slant_range
        alpha = np.pi - np.arccos((rg**2 + re**2 - rs**2) / (2 * rg * re))
        self.dem_err = -K_ps_uw.T * lambda_val * rg * np.sin(alpha) / (4 * np.pi)
        self.dem_err = self.dem_err.reshape(-1, 1)
        
        # Save result
        sio.savemat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step8/dem_err.mat'), {"dem_err": self.dem_err})
        
    def ps_lonlat_err(self, identity):
        parms = Parms(self.project_name)
        parms.load()
        la = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step4/la2.mat'))['la']
        heading = parms.get('heading')
        re = parms.get('earth_radius_below_sensor')
        theta = (180 - heading) * np.pi / 180
        Dx = self.dem_err * (1 / np.tan(la)) * np.cos(theta)
        Dy = self.dem_err * (1 / np.tan(la)) * np.sin(theta)
        Dlon = np.arccos(1 - (Dx**2) / (2 * re**2)) * 180 / np.pi
        Dlat = np.arccos(1 - (Dy**2) / (2 * re**2)) * 180 / np.pi
        self.lonlat_err = np.array([Dlon, Dlat])
        sio.savemat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step8/lonlat_err.mat'), {"lonlat_err": self.lonlat_err})

    def _hampel_filter(self, ts, window_size=12, n_sigma=3):
        """
        Detect outliers in a 1D time series using a Hampel filter,
        then replace outliers with linearly interpolated values.
        """
        ts = np.array(ts, dtype=float)
        ts_clean = ts.copy()
        n = len(ts)

        # --- Identify outliers ---
        is_outlier = np.zeros(n, dtype=bool)
        for i in range(n):
            start = max(i - window_size, 0)
            end = min(i + window_size + 1, n)
            window = ts[start:end]
            median = np.nanmedian(window)
            mad = np.nanmedian(np.abs(window - median))
            threshold = n_sigma * 1.4826 * mad if mad > 0 else np.nan
            if np.isnan(ts[i]):
                continue
            if np.abs(ts[i] - median) > threshold:
                is_outlier[i] = True

        # --- Interpolate over outliers ---
        ts_clean[is_outlier] = np.nan

        # Try to interpolate across NaNs
        valid_idx = np.where(~np.isnan(ts_clean))[0]
        if len(valid_idx) >= 2:
            interp_values = np.interp(
                np.arange(n),
                valid_idx,
                ts_clean[valid_idx]
            )
            ts_clean[np.isnan(ts_clean)] = interp_values[np.isnan(ts_clean)]
        else:
            # fallback: fill all with median
            ts_clean[:] = np.nanmedian(ts)

        return ts_clean, is_outlier

    def _adaptive_savgol(self, y, window_length=12, polyorder=2):
        """Adaptive Savitzky - Golay smoothing with segment handling."""
        y = np.asarray(y, dtype=float)
        n = len(y)
        if n == 0:
            return y

        # Use provided window_length and polyorder, but ensure they're valid
        # Ensure window_length is odd and not larger than n
        if window_length > n:
            window_length = n if n % 2 == 1 else n - 1
        elif window_length < 3:
            window_length = 3
        # Ensure window_length is odd
        if window_length % 2 == 0:
            window_length = window_length - 1
        
        # Ensure polyorder is valid
        if polyorder >= window_length:
            polyorder = max(1, window_length - 1)

        out = np.full_like(y, np.nan)
        isnan = np.isnan(y)

        # find segments of valid data
        valid_idx = np.where(~isnan)[0]
        if len(valid_idx) == 0:
            return out

        seg_start = valid_idx[0]
        for i in range(1, len(valid_idx)):
            if valid_idx[i] != valid_idx[i-1] + 1:
                seg_end = valid_idx[i-1] + 1
                seg = y[seg_start:seg_end]
                if len(seg) >= window_length:
                    try:
                        out[seg_start:seg_end] = savgol_filter(seg, window_length, polyorder)
                    except Exception:
                        out[seg_start:seg_end] = seg
                else:
                    out[seg_start:seg_end] = seg
                seg_start = valid_idx[i]
        # last segment
        seg_end = valid_idx[-1] + 1
        seg = y[seg_start:seg_end]
        if len(seg) >= window_length:
            try:
                out[seg_start:seg_end] = savgol_filter(seg, window_length, polyorder)
            except Exception:
                out[seg_start:seg_end] = seg
        else:
            out[seg_start:seg_end] = seg

        return out


    @staticmethod
    def _smooth_timeseries_yearly_gaussian(ph_mm, day_columns, sigma_days=365.25):
        """Low-pass each displacement row along irregular dates (Gaussian kernel in time).

        sigma_days controls smoothing width; use ts_smooth_sigma_days in parms to tune.
        day_columns: list of DYYYYMMDD strings, same length as ph_mm.shape[1].

        Amplitude guard: if the smoothed amplitude (max−min) per point drops below
        _GAUSS_AMP_FLOOR (30 %) of the original, the output is linearly blended back
        toward the original data.  This prevents a large-sigma kernel from erasing
        real displacement events (e.g. rapid subsidence) that are shorter than sigma.
        """
        _GAUSS_AMP_FLOOR = 0.30   # keep at least 30 % of original amplitude per point
        ph_mm = np.asarray(ph_mm, dtype=np.float64)
        if ph_mm.ndim != 2 or ph_mm.shape[1] < 2:
            return ph_mm.astype(np.float32)
        n_t = ph_mm.shape[1]
        if len(day_columns) != n_t:
            return ph_mm.astype(np.float32)
        t_days = np.empty(n_t, dtype=np.float64)
        for j, d in enumerate(day_columns):
            s = d[1:] if str(d).startswith('D') else str(d)
            t_days[j] = np.datetime64(f'{s[:4]}-{s[4:6]}-{s[6:8]}', 'D').astype(np.int64)
        dt = t_days[:, None] - t_days[None, :]
        W = np.exp(-0.5 * (dt / float(sigma_days)) ** 2)
        rs = W.sum(axis=1, keepdims=True)
        rs[rs <= 0] = 1.0
        W = W / rs
        out = ph_mm @ W.T   # (n_ps, n_t)

        # --- Amplitude guard ---
        # ratio = smoothed_amplitude / original_amplitude  (per PS point)
        orig_range = np.nanmax(ph_mm, axis=1) - np.nanmin(ph_mm, axis=1)   # (n_ps,)
        smth_range = np.nanmax(out,   axis=1) - np.nanmin(out,   axis=1)
        ratio = np.where(orig_range > 1.0, smth_range / orig_range, 1.0)
        # alpha = 1 → fully smoothed (amplitude OK)
        # alpha → 0 → blend back toward original (amplitude over-attenuated)
        alpha = np.clip(ratio / _GAUSS_AMP_FLOOR, 0.0, 1.0)[:, np.newaxis]
        out = alpha * out + (1.0 - alpha) * ph_mm

        return out.astype(np.float32)

    @staticmethod
    def _smooth_timeseries_trend_preserving(
        ph_mm,
        day_columns,
        sigma_res_days=120.0,
        min_images=15,
        min_span_years=0.8,
    ):
        """Smooth displacement while keeping long-term linear + annual seasonal fit.

        Per row: fit y ~ a*t + b + c*cos(2πt) + d*sin(2πt) when enough epochs/span (same idea as
        step7 _ps_plot_v_dao), then Gaussian-smooth only the residual r = y - y_hat in time.
        This damps short spikes without bending the fitted trend/seasonality.

        Rows containing NaNs are left unchanged (caller may pre-fill if desired).
        """
        ph_mm = np.asarray(ph_mm, dtype=np.float64)
        if ph_mm.ndim != 2 or ph_mm.shape[1] < 2:
            return ph_mm.astype(np.float32)
        n_ps, n_t = ph_mm.shape
        if len(day_columns) != n_t:
            return ph_mm.astype(np.float32)

        t_days = np.empty(n_t, dtype=np.float64)
        for j, d in enumerate(day_columns):
            s = d[1:] if str(d).startswith("D") else str(d)
            t_days[j] = np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:8]}", "D").astype(np.int64)
        t_years = (t_days - t_days[0]) / 365.25
        t_span = float(t_years[-1] - t_years[0])
        use_seasonal = n_t >= min_images and t_span >= min_span_years
        if use_seasonal:
            f = 1.0
            G = np.column_stack(
                [
                    t_years,
                    np.cos(2 * np.pi * f * t_years),
                    np.sin(2 * np.pi * f * t_years),
                    np.ones(n_t),
                ]
            )
        else:
            G = np.column_stack([t_years, np.ones(n_t)])

        out = ph_mm.copy()
        has_nan = np.any(np.isnan(ph_mm), axis=1)
        ok = ~has_nan
        if np.any(ok):
            Y = ph_mm[ok]                          # (n_ok, n_t)
            coefs, _, _, _ = np.linalg.lstsq(G, Y.T, rcond=None)
            y_hat = (G @ coefs).T                  # (n_ok, n_t) — full model fit

            if use_seasonal:
                # F-test: is the seasonal component statistically significant?
                # Reduced model (linear only): G_lin = [t_years, 1]
                G_lin = np.column_stack([t_years, np.ones(n_t)])
                coefs_lin, _, _, _ = np.linalg.lstsq(G_lin, Y.T, rcond=None)
                y_hat_lin = (G_lin @ coefs_lin).T  # (n_ok, n_t)

                RSS_full = np.sum((Y - y_hat) ** 2, axis=1)       # (n_ok,)
                RSS_lin  = np.sum((Y - y_hat_lin) ** 2, axis=1)   # (n_ok,)
                df_full  = max(n_t - 4, 1)   # 4 params: v, cos, sin, intercept
                df_extra = 2                 # 2 extra params: cos + sin

                # Avoid divide-by-zero for near-zero RSS_full
                with np.errstate(divide='ignore', invalid='ignore'):
                    F = ((RSS_lin - RSS_full) / df_extra) / (RSS_full / df_full)
                F = np.where(np.isfinite(F), F, 0.0)

                from scipy.stats import f as _f_dist
                p_val = 1.0 - _f_dist.cdf(F, df_extra, df_full)   # (n_ok,)

                # Where seasonal is NOT significant (p >= 0.05), fall back to linear-only fit
                not_sig = p_val >= 0.05
                y_hat[not_sig] = y_hat_lin[not_sig]

            R = Y - y_hat
            R_s = StaMPSEXE._smooth_timeseries_yearly_gaussian(
                np.ascontiguousarray(R), day_columns, sigma_days=float(sigma_res_days)
            )
            out[ok] = y_hat + R_s

        return out.astype(np.float32)

    @staticmethod
    def _apply_ts_smooth_candidate(ph_mm, day_cols, mode, sigma_days, sigma_res_days):
        """Return smoothed ph_mm (float32) for one candidate; mode is off|gaussian|trend_preserving."""
        x = np.ascontiguousarray(ph_mm, dtype=np.float64)
        if mode == "off":
            return x.astype(np.float32)
        if mode == "gaussian":
            return StaMPSEXE._smooth_timeseries_yearly_gaussian(x, day_cols, sigma_days=float(sigma_days))
        if mode == "trend_preserving":
            return StaMPSEXE._smooth_timeseries_trend_preserving(x, day_cols, sigma_res_days=float(sigma_res_days))
        return x.astype(np.float32)

    @staticmethod
    def _fit_annual_seasonal(d_mat: np.ndarray, day_col_labels: list) -> dict:
        """Fit linear + annual sinusoidal model per PS point (vectorized).

        Model: d(t) = v*(t/365.25) + A*sin(2π*t/365.25) + B*cos(2π*t/365.25)

        Parameters
        ----------
        d_mat : (n_pts, n_t) float64 — displacement matrix referenced to first epoch (mm)
        day_col_labels : list of 'DYYYYMMDD' strings, length n_t

        Returns
        -------
        dict with:
          v_lin         : (n_pts,) linear LOS velocity (mm/yr)
          seas_amp      : (n_pts,) annual seasonal amplitude = sqrt(A²+B²) (mm)
          seas_phase_doy: (n_pts,) day-of-year of seasonal peak (0–365)
          seasonal_mat  : (n_pts, n_t) seasonal component time-series (mm)
        """
        d_mat = np.asarray(d_mat, dtype=np.float64)
        n_pts, n_t = d_mat.shape
        empty = {
            'v_lin': np.full(n_pts, np.nan),
            'seas_amp': np.zeros(n_pts),
            'seas_phase_doy': np.zeros(n_pts),
            'seasonal_mat': np.zeros_like(d_mat),
        }
        if n_t < 3 or len(day_col_labels) != n_t:
            return empty
        try:
            dates = pd.to_datetime([c[1:] for c in day_col_labels], format='%Y%m%d')
        except Exception:
            return empty
        t_days = (dates - dates[0]).days.to_numpy(dtype=np.float64)
        omega = 2.0 * np.pi / 365.25
        X = np.column_stack([t_days / 365.25, np.sin(omega * t_days), np.cos(omega * t_days)])
        coef, _, _, _ = np.linalg.lstsq(X, d_mat.T, rcond=None)  # (3, n_pts)
        v_lin = coef[0]
        A, B = coef[1], coef[2]
        seas_amp = np.sqrt(A ** 2 + B ** 2)
        seas_phase_doy = (np.arctan2(A, B) / (2.0 * np.pi) * 365.25) % 365.25
        seasonal_mat = (A[:, None] * np.sin(omega * t_days)[None, :]
                        + B[:, None] * np.cos(omega * t_days)[None, :])
        return {
            'v_lin': v_lin,
            'seas_amp': seas_amp,
            'seas_phase_doy': seas_phase_doy,
            'seasonal_mat': seasonal_mat,
        }

    @staticmethod
    def _save_gnss_calib_shp(gdf, r_cols: list, out_path: str) -> None:
        """Save raw (unsmoothed) displacement time-series shapefile for GNSS/total-station calibration.

        Column mapping: '_R_DYYYYMMDD' → 'DYYYYMMDD' (9 chars, within DBF 10-char limit).
        """
        meta = [c for c in ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'VLOS', 'FORCED'] if c in gdf.columns]
        rename = {c: c[3:] for c in r_cols}   # '_R_DYYYYMMDD' → 'DYYYYMMDD'
        df = gdf[meta + r_cols].copy()
        df = df.rename(columns=rename)
        lon_col = df['LON'] if 'LON' in df.columns else gdf.geometry.x
        lat_col = df['LAT'] if 'LAT' in df.columns else gdf.geometry.y
        out_gdf = gpd.GeoDataFrame(
            df.drop(columns=['LON', 'LAT'], errors='ignore'),
            geometry=gpd.points_from_xy(lon_col, lat_col),
            crs='EPSG:4326',
        )
        out_gdf.to_file(out_path, driver='ESRI Shapefile')
        print(f"   -> GNSS calib shapefile (raw ts) saved to {out_path} ({len(out_gdf)} pts)")

    @staticmethod
    def _save_seasonal_shp(gdf, r_cols: list, out_path: str) -> None:
        """Fit annual seasonal model on raw time-series and save per-point + per-epoch shapefile.

        Column mapping (DBF 10-char limit):
          V_LIN (5), SEAS_AMP (8), SEAS_DOY (8), S_YYYYMMDD (10).
        """
        r_sorted = sorted(r_cols, key=lambda x: x[4:])   # sort by 'YYYYMMDD' part after '_R_D'
        d_labels = [c[3:] for c in r_sorted]              # 'DYYYYMMDD'
        raw_mat = gdf[r_sorted].to_numpy(dtype=float)     # (n_pts, n_t)
        nan_rows = np.all(~np.isfinite(raw_mat), axis=1)
        raw_mat = np.nan_to_num(raw_mat, nan=0.0)
        fit = StaMPSEXE._fit_annual_seasonal(raw_mat, d_labels)
        fit['v_lin'][nan_rows] = np.nan
        fit['seas_amp'][nan_rows] = np.nan
        fit['seas_phase_doy'][nan_rows] = np.nan

        meta = [c for c in ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'FORCED'] if c in gdf.columns]
        df = gdf[meta].copy()
        df['V_LIN'] = np.round(fit['v_lin'], 4)
        df['SEAS_AMP'] = np.round(fit['seas_amp'], 4)
        df['SEAS_DOY'] = np.round(fit['seas_phase_doy'], 1)   # day-of-year of annual peak
        seas_mat = fit['seasonal_mat']                         # (n_pts, n_t)
        for k, dc in enumerate(d_labels):
            # 'DYYYYMMDD' (9) → 'S_YYYYMMDD' (10) — strips the leading 'D' to stay within 10-char limit
            df[f'S_{dc[1:]}'] = np.round(seas_mat[:, k], 4)
        lon_col = df['LON'] if 'LON' in df.columns else gdf.geometry.x
        lat_col = df['LAT'] if 'LAT' in df.columns else gdf.geometry.y
        out_gdf = gpd.GeoDataFrame(
            df.drop(columns=['LON', 'LAT'], errors='ignore'),
            geometry=gpd.points_from_xy(lon_col, lat_col),
            crs='EPSG:4326',
        )
        out_gdf.to_file(out_path, driver='ESRI Shapefile')
        v_mean = np.nanmean(fit['v_lin'])
        amp_mean = np.nanmean(fit['seas_amp'])
        print(f"   -> Seasonal shapefile saved to {out_path} ({len(out_gdf)} pts, {len(d_labels)} epochs)")
        print(f"      V_LIN mean={v_mean:.2f} mm/yr  |  SEAS_AMP mean={amp_mean:.2f} mm")

    @staticmethod
    def _terrain_slope_aspect_knn(
        x_m: np.ndarray,
        y_m: np.ndarray,
        z_m: np.ndarray,
        k: int = 12,
    ) -> tuple:
        """Terrain slope and aspect from scattered heights (local k-NN plane fit in metres).

        x_m, y_m: easting / northing (projected CRS, metres). z_m: HEIGHT (m).

        slope_deg: angle from horizontal (0=flat, 90=vertical).
        aspect_deg: downslope azimuth, clockwise from north, 0–360; NaN if flat / invalid.

        Gradient (gx, gy) = ∂z/∂east, ∂z/∂north (m/m). Slope = atan(|∇z|). Aspect from (-gx,-gy).
        """
        x_m = np.asarray(x_m, dtype=np.float64).reshape(-1)
        y_m = np.asarray(y_m, dtype=np.float64).reshape(-1)
        z_m = np.asarray(z_m, dtype=np.float64).reshape(-1)
        n = x_m.size
        slope_deg = np.full(n, np.nan, dtype=np.float64)
        aspect_deg = np.full(n, np.nan, dtype=np.float64)
        if n < 3:
            return slope_deg, aspect_deg
        fin = np.isfinite(x_m) & np.isfinite(y_m) & np.isfinite(z_m)
        if int(np.sum(fin)) < 3:
            return slope_deg, aspect_deg
        idx_fin = np.flatnonzero(fin)
        xy = np.column_stack((x_m[fin], y_m[fin]))
        zv = z_m[fin]
        n_good = xy.shape[0]
        kk = min(max(4, int(k)), n_good - 1)
        if kk < 2:
            return slope_deg, aspect_deg
        tree = cKDTree(xy)
        try:
            _, ind = tree.query(xy, k=kk + 1, workers=-1)
        except TypeError:
            _, ind = tree.query(xy, k=kk + 1)
        for j in range(n_good):
            g_row = idx_fin[j]
            neigh = ind[j, 1:]
            dx = xy[neigh, 0] - xy[j, 0]
            dy = xy[neigh, 1] - xy[j, 1]
            dz = zv[neigh] - zv[j]
            A = np.column_stack((dx, dy))
            coef, _, rank, _ = np.linalg.lstsq(A, dz, rcond=None)
            if rank < 1:
                continue
            gx = float(coef[0])
            gy = float(coef[1])
            hyp = float(np.hypot(gx, gy))
            slope_deg[g_row] = np.degrees(np.arctan(hyp))
            if hyp < 1e-14:
                aspect_deg[g_row] = np.nan
            else:
                aspect_deg[g_row] = float(np.mod(np.degrees(np.arctan2(-gx, -gy)), 360.0))
        return slope_deg, aspect_deg

    def extract_seasonal(self, ts_df, min_points=6, season_period_months=3, hampel_window=12, hampel_n_sigma=3, savgol_window=12, savgol_polyorder=2):
        """
        Hyper-fast vectorized seasonal extraction. 
        Processes all points simultaneously using matrix operations.
        """
        # --- Prepare date/time basis ---
        date_cols = [c for c in ts_df.columns if len(c) == 9 and c[0] in ['D', 'E', 'U'] and c[1:].isdigit()]
        if not date_cols:
            return pd.DataFrame()
            
        dates = pd.to_datetime([c[1:] for c in date_cols], format='%Y%m%d')
        t_months = (dates - dates.min()).days / 30.437
        n_dates = len(dates)
        n_rows = len(ts_df)

        sin_basis = np.sin(2 * np.pi * t_months / season_period_months)
        cos_basis = np.cos(2 * np.pi * t_months / season_period_months)
        A = np.vstack((sin_basis, cos_basis)).T  # (n_dates, 2)

        # Raw data matrix
        disp_raw = ts_df[date_cols].to_numpy(dtype=float)
        valid_mask = ~np.isnan(disp_raw)
        
        # 1. Vectorized Hampel Filter
        from scipy.ndimage import median_filter
        # median_filter size is (rows, cols). We want rolling window along cols (dates).
        win_size = 2 * hampel_window + 1
        medians = median_filter(disp_raw, size=(1, win_size), mode='reflect')
        mads = median_filter(np.abs(disp_raw - medians), size=(1, win_size), mode='reflect')
        thresholds = hampel_n_sigma * 1.4826 * mads
        outlier_mask = np.abs(disp_raw - medians) > thresholds
        
        disp_hampel = disp_raw.copy()
        disp_hampel[outlier_mask] = medians[outlier_mask]
        # Fill remaining NaNs with row medians for SavGol/Regression
        row_medians = np.nanmedian(disp_hampel, axis=1, keepdims=True)
        # If a row is all NaNs, use 0
        row_medians = np.nan_to_num(row_medians, nan=0.0)
        disp_filled = np.where(np.isnan(disp_hampel), row_medians, disp_hampel)

        # 2. Vectorized Trend (Savitzky-Golay)
        # savgol_filter supports 2D arrays directly
        if n_dates >= savgol_window:
            trend_arr = savgol_filter(disp_filled, savgol_window, savgol_polyorder, axis=1)
        else:
            trend_arr = disp_filled # Fallback
            
        # 3. Detrend
        detrended = disp_filled - trend_arr

        # 4. Vectorized Harmonic Regression
        # If masks are different, we can't do a single simple matrix mult easily for all.
        # However, for most cases, harmonic regression is very fast.
        # We can optimize by solving C = (A^T A)^-1 A^T Y
        # For simplicity and robustness with NaNs, we'll use a very fast loop for lsq
        # but we can vectorize the case where all dates are valid.
        seasonal_arr = np.zeros((n_rows, n_dates))
        
        # Check if we can do full vectorized regression (no NaNs in detrended)
        row_valid_count = np.sum(valid_mask, axis=1)
        full_valid_rows = (row_valid_count == n_dates)
        
        if np.any(full_valid_rows):
            Y_full = detrended[full_valid_rows].T # (n_dates, n_full)
            # A is (n_dates, 2)
            # coef: (2, n_full)
            coef_full, _, _, _ = np.linalg.lstsq(A, Y_full, rcond=None)
            seasonal_arr[full_valid_rows] = (A @ coef_full).T

        # Process remaining rows (those with NaNs or not enough points)
        remaining_indices = np.where(~full_valid_rows & (row_valid_count >= min_points))[0]
        if remaining_indices.size > 0:
            # We can still vectorize here by grouping by NaN mask if many points share the same mask,
            # but usually the remaining count is small or regression is fast enough.
            at_a_inv_at = np.linalg.pinv(A) # pseudo-inverse for general case
            for idx in remaining_indices:
                mask = valid_mask[idx]
                A_v = A[mask]
                y_v = detrended[idx, mask]
                # Solve lsq for this row
                c, _, _, _ = np.linalg.lstsq(A_v, y_v, rcond=None)
                seasonal_arr[idx] = A @ c

        # 5. Residuals
        residual_arr = disp_raw - trend_arr - seasonal_arr

        return pd.DataFrame({
            'CODE': ts_df['CODE'].values if 'CODE' in ts_df.columns else [None]*n_rows,
            'TREND': list(trend_arr),
            'SEASONAL': list(seasonal_arr),
            'RESIDUAL': list(residual_arr)
        })

    def update_ts_auto(self, ts_df, result_df, min_improvement=0.05, residual_threshold=0.4, master_date_str="20240515"):
        """Vectorized auto-update for time-series and VLOS."""
        ts_df = ts_df.copy()
        date_cols = [c for c in ts_df.columns if len(c) == 9 and c[0] in ['D', 'E', 'U'] and c[1:].isdigit()]
        if not date_cols: return ts_df
            
        data = ts_df[date_cols].to_numpy(dtype=float)
        trends = np.vstack(result_df['TREND'].values)
        seasonals = np.vstack(result_df['SEASONAL'].values)
        residuals = np.vstack(result_df['RESIDUAL'].values)
        n_rows, n_dates = data.shape

        # Zero-referencing models
        dates_dt = pd.to_datetime([c[1:] for c in date_cols], format='%Y%m%d')
        m_idx = np.argmin(dates_dt)
        
        yt_z = trends - trends[:, [m_idx]]
        ys_z = seasonals - seasonals[:, [m_idx]]
        
        # --- Fast Vectorized RMSE ---
        # Instead of looping, compute RMSE for all rows at once
        # Handle NaNs: use np.nanmean
        def row_rmse(arr):
            return np.sqrt(np.nanmean(arr**2, axis=1))

        # RMSE RAW (centered at 0 for comparison)
        y_centered = data - np.nanmean(data, axis=1, keepdims=True)
        rmse_raw = row_rmse(y_centered)
        
        # RMSE TREND
        rmse_trend = row_rmse(data - yt_z)
        
        # RMSE TREND+SEASONAL
        rmse_ts = row_rmse(data - (yt_z + ys_z))
        
        # RMSE RESIDUAL
        resid_centered = residuals - np.nanmean(residuals, axis=1, keepdims=True)
        rmse_resid = row_rmse(resid_centered)
        
        # Ratios and Improvements
        resid_ratio = np.where(rmse_raw > 0, rmse_resid / rmse_raw, np.nan)
        imp_trend = np.where(rmse_raw > 0, (rmse_raw - rmse_trend) / rmse_raw, 0)
        imp_ts = np.where(rmse_raw > 0, (rmse_raw - rmse_ts) / rmse_raw, 0)

        # Decision Logic (Vectorized)
        model_used = np.full(n_rows, "original", dtype=object)
        
        # Successively apply conditions
        # Default is original. 
        # If imp_trend > min and ratio <= threshold
        mask_trend = (imp_trend > min_improvement) & (resid_ratio <= residual_threshold)
        model_used[mask_trend] = "trend"
        
        # If imp_ts > imp_trend AND imp_ts > min AND ratio <= threshold
        mask_ts = (imp_ts > imp_trend) & (imp_ts > min_improvement) & (resid_ratio <= residual_threshold)
        model_used[mask_ts] = "trend+seasonal"
        
        # Update data array based on decisions
        data_updated = data.copy()
        data_updated[model_used == "trend"] = yt_z[model_used == "trend"]
        data_updated[model_used == "trend+seasonal"] = (yt_z + ys_z)[model_used == "trend+seasonal"]
        
        ts_df[date_cols] = data_updated
        ts_df["MODEL_USED"] = model_used
        ts_df["RMSE_RAW"] = rmse_raw
        ts_df["RMSE_TREND"] = rmse_trend
        ts_df["RMSE_TREND_SEASONAL"] = rmse_ts
        ts_df["IMP_TREND"] = imp_trend
        ts_df["IMP_TREND_SEASONAL"] = imp_ts
        ts_df["RESIDUAL_RATIO"] = resid_ratio

        # Phase 2: VLOS Re-estimation (Vectorized)
        master_date = pd.to_datetime(master_date_str)
        delta_years = (dates_dt - master_date).days / 365.25
        G = np.column_stack([delta_years, np.ones_like(delta_years)]) # (T, 2)
        
        vlos_est = np.full(n_rows, np.nan)
        intercept_est = np.full(n_rows, np.nan)
        
        # Points where we use the model
        refined_mask = (model_used != "original")
        if np.any(refined_mask):
            Y_ref = data_updated[refined_mask].T # (T, N_ref)
            # Solve G * C = Y -> C = (G^T G)^-1 G^T Y
            # Since G is the same for all points, we can solve all at once
            coefs, _, _, _ = np.linalg.lstsq(G, Y_ref, rcond=None)
            vlos_est[refined_mask] = coefs[0]
            intercept_est[refined_mask] = coefs[1]
            
        # For 'original' points, keep existing if available
        if "vlos_lsq" in ts_df.columns:
            vlos_est[~refined_mask] = ts_df.loc[~refined_mask, "vlos_lsq"]
            
        ts_df["vlos_lsq"] = vlos_est
        ts_df["vlos_lsq_intercept"] = intercept_est
        if "VLOS" in ts_df.columns: ts_df["VLOS_RAW"] = ts_df["VLOS"]
        
        # Update primary VLOS
        ts_df["VLOS"] = np.where(refined_mask, vlos_est, ts_df.get("VLOS_RAW", vlos_est))
        
        return ts_df

    def compute_trend_from_result(self, df, result_df):
        """
        Reconstruct trend from the original df and extract_seasonal() results.
        Ensures consistent alignment and starts all trends at zero.
        
        Parameters
        ----------
        df : pd.DataFrame
            Original TS DataFrame with columns like 'DYYYYMMDD'
        result_df : pd.DataFrame
            Output from extract_seasonal(), containing TREND, SEASONAL, RESIDUAL
        
        Returns
        -------
        pd.DataFrame
            Trend DataFrame aligned with df date columns
        """
        # --- Identify date columns
        dcols = [c for c in df.columns if c.startswith('D')]
        dates = [pd.to_datetime(c[1:], format='%Y%m%d') for c in dcols]

        # --- Extract arrays
        seasonal = np.vstack(result_df['SEASONAL'].values)
        residual = np.vstack(result_df['RESIDUAL'].values)
        original = df[dcols].to_numpy(dtype=float)

        # --- Compute trend
        seasonal = np.nan_to_num(seasonal, nan=0.0)
        residual = np.nan_to_num(residual, nan=0.0)
        trend = original - seasonal - residual

        # --- Normalize to zero start
        trend -= trend[:, [0]]

        # --- Build output DataFrame
        trend_df = pd.DataFrame(trend, columns=dcols, index=df.index)
        return trend_df


    import matplotlib.pyplot as plt
    from scipy.interpolate import CubicSpline

    def plot_decomposition(self, df, trend_df, seasonal_series, residual_series, ts_updated, code):
        """
        Plot original, trend, seasonal, residual, and updated (ts_updated) time-series for a given CODE.
        Smoothed and visually continuous, while still respecting NaN gaps.
        """
        # --- Match index ---
        idx = df[df['CODE'] == code].index
        if len(idx) == 0:
            print(f"❌ No matching point found for CODE = {code}")
            return
        idx = idx[0]

        # --- Prepare data ---
        dcols = [c for c in df.columns if c.startswith('D')]
        dates = pd.to_datetime([c[1:] for c in dcols], format='%Y%m%d')
        x = np.arange(len(dates))

        original = df.loc[idx, dcols].values.astype(float)
        trend = trend_df.loc[idx].values.astype(float)
        seasonal = np.array(seasonal_series.loc[idx], dtype=float)
        residual = np.array(residual_series.loc[idx], dtype=float)
        updated = ts_updated.loc[idx, dcols].values.astype(float)

        # --- Helper: smooth entire series with cubic spline ignoring NaNs ---
        def smooth_series(y, n_points=400):
            valid = ~np.isnan(y)
            if valid.sum() < 2:
                return dates, y
            x_valid = x[valid]
            y_valid = y[valid]
            cs = CubicSpline(x_valid, y_valid)
            x_smooth = np.linspace(x_valid[0], x_valid[-1], n_points)
            y_smooth = cs(x_smooth)
            date_smooth = pd.to_datetime(np.interp(x_smooth, x, dates.view(np.int64))).to_pydatetime()
            return date_smooth, y_smooth

        # --- Helper: RMSE ---
        def rmse(a, b=None):
            valid = ~np.isnan(a) if b is None else (~np.isnan(a) & ~np.isnan(b))
            if valid.sum() == 0:
                return np.nan
            if b is None:
                return np.sqrt(np.nanmean(a[valid]**2))
            return np.sqrt(np.nanmean((a[valid] - b[valid])**2))

        # --- Compute RMSEs ---
        rmse_original = rmse(original)
        rmse_trend = rmse(trend, original)
        rmse_seasonal = rmse(seasonal)
        rmse_residual = rmse(residual)
        rmse_updated = rmse(updated, original)

        # --- Create plot ---
        plt.figure(figsize=(14, 6))
        plt.scatter(dates, original, color='black', s=25, alpha=0.6, label=f'Original (RMSE={rmse_original:.2f})')

        # Smooth continuous curves
        for y, label, color, style in [
            (trend, f'Trend (RMSE={rmse_trend:.2f})', 'red', '-'),
            (seasonal, f'Seasonal (RMSE={rmse_seasonal:.2f})', 'blue', '--'),
            (residual, f'Residual (RMSE={rmse_residual:.2f})', 'green', ':'),
            (updated, f'Updated TS (RMSE={rmse_updated:.2f})', 'orange', '-.')
        ]:
            d_smooth, y_smooth = smooth_series(y)
            plt.plot(d_smooth, y_smooth, style, color=color, lw=2.2, label=label)

        # Smooth original black line
        d_smooth, y_smooth = smooth_series(original)
        plt.plot(d_smooth, y_smooth, '-', color='black', lw=1.8, alpha=0.7)

        plt.xlabel('Date')
        plt.ylabel('Displacement (mm)')
        plt.title(f'Time-series decomposition for CODE = {code}')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def ps_lonlat_err(self, identity):
        with open(os.path.join(self.config["processing_parameters"]["current_result"], "process", 'parms.json'), 'r') as f:
            parms = json.load(f)
        la=sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step4/la2.mat'))['la']
        heading=parms.get('heading')
        re=parms.get('earth_radius_below_sensor')
        theta=(180-heading)*np.pi/180
        Dx=self.dem_err*1/np.tan(la.T)*np.cos(theta)
        Dy=self.dem_err*1/np.tan(la.T)*np.sin(theta)
        Dlon=np.arccos(1-(Dx**2)/(2*re**2))*180/np.pi
        Dlat=np.arccos(1-(Dy**2)/(2*re**2))*180/np.pi
        self.lonlat_err=np.array([Dlon, Dlat])[:, :, 0].T

    def ps_dem_err(self, identity):
        with open(os.path.join(self.config["processing_parameters"]["current_result"], "process", 'parms.json'), 'r') as f:
            parms = json.load(f)
        slant_range=parms.get('range_pixel_spacing')
        near_range=parms.get('near_range_slc')
        re=parms.get('earth_radius_below_sensor')
        rs=parms.get('sar_to_earth_center')
        lambda_=parms.get('lambda')
        ps2_data = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step4/ps2.mat'))
        scla2_data = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step7/scla2.mat'))
        range_pixel=ps2_data['ij'][:,2]
        K=scla2_data['K_ps_uw']
        rg=near_range+range_pixel*slant_range
        alpha=np.pi-np.arccos((rg**2+re**2-rs**2)/2./rg/re)
        self.dem_err=(-K*lambda_*rg*np.sin(alpha)/4/np.pi).reshape(-1, 1)

    def ps_export_gis(self, shapefile_name, lon_rg=None, lat_rg=None, ortho=None, identity=None):
        output_dir = os.path.dirname(shapefile_name)
        temp_geom_dir = os.path.join(output_dir, "temp_geom")
        if not os.path.exists(temp_geom_dir):
            os.makedirs(temp_geom_dir)
        # Load necessary data
        ph_disp = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step7/ps_plot_v-dao.mat'))['ph_disp'].flatten()
        ts_data = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step7/ps_plot_ts_v-dao.mat'))
        ph_mm = ts_data['ph_mm']
        ph_mm_raw = np.asarray(ph_mm, dtype=np.float64).copy()  # preserve before any smoothing
        ps2_data = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step4/ps2.mat'))
        lonlat = np.asarray(ps2_data['lonlat'], dtype=float)
        n_pts = lonlat.shape[0]
        forced_tag = np.zeros(n_pts, dtype=bool)
        if 'forced_tag' in ps2_data:
            _ft = np.asarray(ps2_data['forced_tag'], dtype=np.float64).reshape(-1)
            if _ft.size == n_pts:
                forced_tag = np.isfinite(_ft) & (_ft != 0)
        n_forced_stack = int(np.asarray(forced_tag, dtype=bool).sum())
        # uw_phaseuw lon/lat matches unwrap stack but is pixel-geocoded; ps2 keeps survey lon/lat for forced PS
        uuw_path = os.path.join(
            self.config["processing_parameters"]["current_result"], "process", identity,
            'step6/uw_phaseuw.mat',
        )
        if os.path.exists(uuw_path):
            try:
                uuw = sio.loadmat(uuw_path)
                if 'lonlat' in uuw:
                    ll_uw = np.asarray(uuw['lonlat'], dtype=float)
                    if ll_uw.shape[0] == n_pts and ll_uw.shape[1] >= 2:
                        ll_uw = np.ascontiguousarray(ll_uw[:, :2])
                        use_uw = ~forced_tag
                        lonlat[use_uw] = ll_uw[use_uw]
            except Exception as _e:
                print(f"   -> Warning: could not load uw_phaseuw lonlat, using ps2.mat: {_e}")
        ll0 = ps2_data['ll0']
        xy = ps2_data['xy']
        coh_ps = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step4/pm2.mat'))['coh_ps'].flatten()
        hgt = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step4/hgt2.mat'))['hgt'].flatten()
        # Load incidence angle from la2.mat
        la_data = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step4/la2.mat'), squeeze_me=True)['la']
        # Convert look angle to incidence angle (incidence angle ≈ look angle + 3 degrees)
        # la is typically in radians, so we add 3 degrees in radians, then convert to degrees
        # If la is 2D, take first column; if 1D, use as is
        inc_rad = la_data.flatten()
        # Convert look angle (radians) to incidence angle (degrees)
        # Incidence angle ≈ look angle + 3 degrees
        inc = np.rad2deg(inc_rad)
        
        # Filter data based on region of interest (always include forced / points.csv PS)
        if lon_rg and lat_rg:
            mask = (lonlat[:, 0] >= min(lon_rg)) & (lonlat[:, 0] <= max(lon_rg)) & \
                (lonlat[:, 1] >= min(lat_rg)) & (lonlat[:, 1] <= max(lat_rg))
        else:
            mask = np.ones(lonlat.shape[0], dtype=bool)
        mask = mask | forced_tag

        xy = xy[mask]
        lonlat = lonlat[mask]
        lonlat_err = self.lonlat_err[mask]
        hgt = hgt[mask]
        dem_err = self.dem_err[mask]
        coh_ps = coh_ps[mask]
        ph_disp = ph_disp[mask]
        ph_mm = ph_mm[mask]
        ph_mm_raw = ph_mm_raw[mask]
        inc = inc[mask]
        forced_masked = forced_tag[mask].astype(np.uint8)

        forced_survey_path = os.path.join(
            self.config["processing_parameters"]["current_result"],
            "process",
            identity,
            "forced_survey.ll",
        )
        has_forced_survey = os.path.exists(forced_survey_path)

        if ortho is not None and ortho == 'ortho':
            ll_adj = lonlat - lonlat_err
            if has_forced_survey:
                fm = np.asarray(forced_masked).astype(bool).reshape(-1)
                lonlat = np.where(fm[:, None], lonlat, ll_adj)
            else:
                lonlat = ll_adj
            hgt = hgt + dem_err.T
        
        # Format data
        ids = [f'PS_{int(x)}' for x in xy[:, 0]]
        lon = [round(float(x), 8) for x in lonlat[:, 0]]
        lat = [round(float(x), 8) for x in lonlat[:, 1]]
        hgt = [round(float(x), 8) for x in hgt.flatten()]
        coh = [round(float(x), 8) for x in coh_ps]
        vlos = [round(float(x), 8) for x in ph_disp]
        inc = [round(float(x), 8) for x in inc]  # Incidence angle in degrees
        
        # Load days from RSLC (CSV column names)
        rslc_folder = os.path.join(self.config["processing_parameters"]["current_result"], "raw", 'rslc')
        rslc_files = [f for f in os.listdir(rslc_folder) if f.endswith('.rslc')]
        days = [f'D{f.split(".")[0]}' for f in sorted(rslc_files)]
        # Time axis aligned with ph_mm columns (same order as step7 ps_plot_ts_v-dao.mat)
        n_ts_export = int(np.asarray(ph_mm).shape[1])
        day_cols_for_smooth = None
        if "day" in ts_data:
            try:
                _da = np.asarray(ts_data["day"]).reshape(-1)
                if _da.size == n_ts_export:
                    day_cols_for_smooth = [
                        f"D{pd.Timestamp.fromordinal(int(float(x))).strftime('%Y%m%d')}"
                        for x in _da
                    ]
            except Exception:
                day_cols_for_smooth = None

        parms_path = os.path.join(self.config['processing_parameters']['current_result'], 'process', 'parms.json')
        ts_smooth_mode = "off"
        ts_smooth_yearly = False
        sigma_days = 365.25
        sigma_res_days = 120.0
        ts_smooth_auto_target_mm_yr = 2.0
        ts_smooth_auto_max_rows = 8000
        if os.path.exists(parms_path):
            try:
                with open(parms_path, 'r') as _pf:
                    _parmsj = json.load(_pf)
                _mode = str(_parmsj.get("ts_smooth_mode", "off")).strip().lower()
                if _mode in ("gaussian", "trend_preserving", "full", "yearly", "residual", "auto"):
                    ts_smooth_mode = _mode
                _v = _parmsj.get('ts_smooth_yearly', 'n')
                if isinstance(_v, bool):
                    ts_smooth_yearly = _v
                else:
                    ts_smooth_yearly = str(_v).strip().lower() in ('y', 'yes', '1', 'true')
                sigma_days = float(_parmsj.get('ts_smooth_sigma_days', 365.25))
                sigma_res_days = float(_parmsj.get("ts_smooth_residual_sigma_days", 120.0))
                if "ts_smooth_auto_target_mm_yr" in _parmsj:
                    ts_smooth_auto_target_mm_yr = float(_parmsj["ts_smooth_auto_target_mm_yr"])
                if "ts_smooth_auto_max_rows" in _parmsj:
                    ts_smooth_auto_max_rows = int(_parmsj["ts_smooth_auto_max_rows"])
            except Exception:
                pass
        # Project in.json (stamps.ps_parms) overrides parms for export so GIS run does not require run_normal
        try:
            _in_path = os.path.join(project_path, "in.json")
            if os.path.isfile(_in_path):
                with open(_in_path, "r", encoding="utf-8") as _inf:
                    _cfg = json.load(_inf)
                _spp = _cfg.get("stamps", {}).get("ps_parms", {})
                if _spp:
                    if "ts_smooth_mode" in _spp:
                        _m = str(_spp["ts_smooth_mode"]).strip().lower()
                        if _m in ("gaussian", "trend_preserving", "full", "yearly", "residual", "off", "auto"):
                            ts_smooth_mode = _m
                    if "ts_smooth_sigma_days" in _spp:
                        sigma_days = float(_spp["ts_smooth_sigma_days"])
                    if "ts_smooth_residual_sigma_days" in _spp:
                        sigma_res_days = float(_spp["ts_smooth_residual_sigma_days"])
                    if "ts_smooth_yearly" in _spp:
                        _vy = _spp["ts_smooth_yearly"]
                        if isinstance(_vy, bool):
                            ts_smooth_yearly = _vy
                        else:
                            ts_smooth_yearly = str(_vy).strip().lower() in ('y', 'yes', '1', 'true')
                    if "ts_smooth_auto_target_mm_yr" in _spp:
                        ts_smooth_auto_target_mm_yr = float(_spp["ts_smooth_auto_target_mm_yr"])
                    if "ts_smooth_auto_max_rows" in _spp:
                        ts_smooth_auto_max_rows = int(_spp["ts_smooth_auto_max_rows"])
        except Exception:
            pass
        if ts_smooth_mode == "off" and ts_smooth_yearly:
            ts_smooth_mode = "gaussian"
        if ts_smooth_mode in ("full", "yearly"):
            ts_smooth_mode = "gaussian"
        if ts_smooth_mode == "residual":
            ts_smooth_mode = "trend_preserving"

        if ts_smooth_mode == "auto" and ph_mm.shape[1] >= 2:
            if day_cols_for_smooth is not None:
                day_cols = day_cols_for_smooth
            else:
                day_cols = list(sorted(days, key=lambda x: int(x[1:])))
            if len(day_cols) != ph_mm.shape[1]:
                print(
                    f'   -> Warning: ts_smooth_mode=auto skipped (epoch count {len(day_cols)} '
                    f'!= ph_mm columns {ph_mm.shape[1]}); use day[] in ps_plot_ts_v-dao.mat or match RSLC list'
                )

            else:
                ph_mm, _am, _sg, _sr, _stdv, _alabel = self._auto_select_ts_smooth(
                    np.ascontiguousarray(ph_mm),
                    day_cols,
                    target_mm_yr=ts_smooth_auto_target_mm_yr,
                    max_rows=max(500, int(ts_smooth_auto_max_rows)),
                )
                print(f"   -> Export time-series smoothing: {_alabel}")
        elif ts_smooth_mode in ("gaussian", "trend_preserving") and ph_mm.shape[1] >= 2:
            if day_cols_for_smooth is not None:
                day_cols = day_cols_for_smooth
            else:
                day_cols = list(sorted(days, key=lambda x: int(x[1:])))
            if len(day_cols) != ph_mm.shape[1]:
                print(
                    f'   -> Warning: export time-series smoothing skipped (epoch count {len(day_cols)} '
                    f'!= ph_mm columns {ph_mm.shape[1]}); use day[] in ps_plot_ts_v-dao.mat or match RSLC list'
                )
            elif ts_smooth_mode == "gaussian":
                ph_mm = self._smooth_timeseries_yearly_gaussian(np.ascontiguousarray(ph_mm), day_cols, sigma_days)
                print(f'   -> Time-series smoothed for export (full Gaussian, sigma={sigma_days} days)')
            else:
                ph_mm = self._smooth_timeseries_trend_preserving(
                    np.ascontiguousarray(ph_mm), day_cols, sigma_res_days=sigma_res_days
                )
                print(
                    f'   -> Time-series smoothed for export (trend-preserving: linear+seasonal kept, '
                    f'residual Gaussian sigma={sigma_res_days} days)'
                )
        elif ts_smooth_mode == "off":
            print("   -> Export time-series smoothing: off (set stamps.ps_parms.ts_smooth_mode in in.json)")
        elif ts_smooth_mode == "auto" and ph_mm.shape[1] < 2:
            print("   -> Warning: ts_smooth_mode=auto needs >=2 epochs; export smoothing skipped")
        d_mm0 = ph_mm - ph_mm[:, [0]]            # smoothed, ref to first epoch
        d_mm_raw0 = ph_mm_raw - ph_mm_raw[:, [0]]  # raw (unsmoothed), same reference

        # Build DataFrame directly from numpy arrays — avoids costly .tolist() + zip transpose
        # on 500K×91 arrays. Align day labels with ph_mm column count.
        _days_sorted = list(sorted(days, key=lambda x: int(x[1:])))
        n_ts_cols = d_mm0.shape[1]
        n_day = min(len(_days_sorted), n_ts_cols)
        _days_used = _days_sorted[:n_day]

        gis_data = pd.DataFrame({
            'CODE': ids,
            'LON': np.asarray(lon, dtype=np.float64),
            'LAT': np.asarray(lat, dtype=np.float64),
            'HEIGHT': np.asarray(hgt, dtype=np.float64),
            'COHERENCE': np.asarray(coh, dtype=np.float64),
            'VLOS': np.asarray(vlos, dtype=np.float64),
            'INC': np.asarray(inc, dtype=np.float64),
            'FORCED': np.asarray(forced_masked, dtype=np.uint8),
        })
        # Attach smoothed D* and hidden raw _R_D* in one pass (before any row filtering)
        _d_arr = d_mm0[:, :n_day].astype(np.float32)
        _dr_arr = d_mm_raw0[:, :n_day].astype(np.float32)
        for _ki, _dc in enumerate(_days_used):
            gis_data[_dc] = _d_arr[:, _ki]
            gis_data[f'_R_{_dc}'] = _dr_arr[:, _ki]

        gis_data = gis_data.dropna(subset=["LON", "LAT"])
        _meta = {'CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'VLOS', 'INC', 'FORCED'}
        cols_ts = [c for c in gis_data.columns if c not in _meta and not c.startswith('_R_')]
        mask_nz = ~(gis_data[cols_ts] == 0).all(axis=1)
        gis_data = gis_data[mask_nz | (gis_data['FORCED'].astype(bool))]

        n_before = len(gis_data)
        gis_data = gis_data.sort_values('FORCED', ascending=False, kind='mergesort')
        gis_data = gis_data.drop_duplicates(subset=['LON', 'LAT'], keep='first')
        n_after = len(gis_data)
        if n_before > n_after:
            print(f"   -> Dropped {n_before - n_after} duplicate points (same LON/LAT; forced kept preferentially)")

        # Keep required columns + hidden raw columns
        required_cols = ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'INC', 'VLOS', 'FORCED']
        d_cols = [c for c in gis_data.columns if c.startswith('D') and len(c) == 9]
        r_cols_hidden = [c for c in gis_data.columns if c.startswith('_R_D')]
        cols_to_keep = [col for col in required_cols if col in gis_data.columns] + d_cols + r_cols_hidden
        gis_data = gis_data[cols_to_keep]

        gdf = gpd.GeoDataFrame(
            gis_data,
            geometry=gpd.points_from_xy(gis_data['LON'], gis_data['LAT'], crs="EPSG:4326"),
            crs="EPSG:4326",
        )
        gdf = gdf.dropna(subset=["LON", "LAT"])
        temp_shp_path = os.path.join(temp_geom_dir, 'temp_cr.shp')
        _gdf_for_temp = gdf.drop(columns=[c for c in gdf.columns if c.startswith('_R_D')], errors='ignore')
        _gdf_for_temp.to_file(temp_shp_path, driver='ESRI Shapefile')

        # Neighbour filter in UTM — use an in-memory copy. Do not gpd.read_file(): DBF rounds
        # LON/LAT and breaks PS grid spacing vs step7 / uw_phaseuw scatter.
        gdf_metric = gdf.copy()
        gdf_metric = gdf_metric.set_crs(4326, allow_override=True)
        if gdf_metric.crs.is_geographic:
            gdf_metric = gdf_metric.to_crs(epsg=32648)

        try:
            _xm = gdf_metric.geometry.x.to_numpy(dtype=np.float64)
            _ym = gdf_metric.geometry.y.to_numpy(dtype=np.float64)
            _hz = pd.to_numeric(gdf_metric['HEIGHT'], errors='coerce').to_numpy(dtype=np.float64)
            _slp, _asp = self._terrain_slope_aspect_knn(_xm, _ym, _hz, k=12)
            gdf_metric['SLOPE'] = np.round(_slp, 4)
            gdf_metric['ASPECT'] = np.round(_asp, 4)
            print(
                "   -> SLOPE_DEG / ASPECT_DEG derived"
            )
        except Exception as _e:
            print(f"   -> Warning: SLOPE_DEG/ASPECT_DEG not computed: {_e}")

        # Forced-only CSV: same rows as pre-neighbour filter, includes SLOPE/ASPECT when computed
        if n_forced_stack > 0 and 'FORCED' in gdf_metric.columns:
            _gf = pd.to_numeric(gdf_metric['FORCED'], errors='coerce').fillna(0)
            forced_stamps = gdf_metric[_gf != 0].copy()
            forced_stamps = forced_stamps.drop(columns=['geometry'], errors='ignore')
            _terrain_extra = [c for c in ('SLOPE', 'ASPECT') if c in forced_stamps.columns]
            _forced_out = [c for c in cols_to_keep if c in forced_stamps.columns] + [
                c for c in _terrain_extra if c not in cols_to_keep
            ]
            forced_stamps = forced_stamps[_forced_out]
            forced_stamps_path = os.path.splitext(shapefile_name)[0] + '_forced_stamps.csv'
            forced_stamps.to_csv(forced_stamps_path, index=False)
            _terr_note = " + SLOPE/ASPECT" if _terrain_extra else ""
            print(
                f"   -> Forced PS (StaMPS VLOS, pre-neighbour filter{_terr_note}) saved to {forced_stamps_path} "
                f"({len(forced_stamps)} rows)"
            )

        # Snap points to grid - set aggregate_overlaps=False to preserve original count
        # interpolated_data = self.snap_points_to_grid(gdf, pixel_size=10, aggregate_overlaps=False)
        interpolated_data = gdf_metric

        # Filter isolated points: keep only those with >= 5 neighbours within 100 m
        print("   -> Filtering isolated points (< 5 neighbours within 100 m)...")
        interpolated_data = self._filter_isolated_points(
            interpolated_data, min_neighbours=5, radius_m=100, forced_column='FORCED'
        )

        # Ensure proper coordinate conversion back to WGS84
        interpolated_data = interpolated_data.to_crs(epsg=4326)
        if 'FORCED' in interpolated_data.columns:
            interpolated_data = interpolated_data[
                interpolated_data['VLOS'].notna()
                | (interpolated_data['FORCED'].fillna(0).astype(int) == 1)
            ]
        else:
            interpolated_data = interpolated_data.dropna(subset=['VLOS'])
        
        # Keep StaMPS LON/LAT (ortho if requested); only rebuild WGS84 geometry from them.
        # Replacing LON/LAT from geometry.xy after CRS round-trip warped spacing vs the PS grid.
        _lon_keep = pd.to_numeric(interpolated_data['LON'], errors='coerce').to_numpy()
        _lat_keep = pd.to_numeric(interpolated_data['LAT'], errors='coerce').to_numpy()
        interpolated_data = gpd.GeoDataFrame(
            interpolated_data.drop(columns=['geometry'], errors='ignore'),
            geometry=gpd.points_from_xy(_lon_keep, _lat_keep, crs='EPSG:4326'),
            crs='EPSG:4326',
        )
        
        # Drop duplicate points based on LON and LAT (keep first occurrence)
        n_before = len(interpolated_data)
        if 'FORCED' in interpolated_data.columns:
            interpolated_data = interpolated_data.sort_values(
                'FORCED', ascending=False, kind='mergesort'
            )
        interpolated_data = interpolated_data.drop_duplicates(subset=['LON', 'LAT'], keep='first')
        n_after = len(interpolated_data)
        if n_before > n_after:
            print(f"   -> Dropped {n_before - n_after} duplicate points after snapping (same LON/LAT)")
        
        # Generate unique PS codes
        interpolated_data["CODE"] = [f"PS_{i}" for i in range(len(interpolated_data))]

        # Recompute VLOS velocity from the displacement time-series using auto-detected model
        print("   -> Recomputing VLOS velocity from displacement time-series...")
        try:
            recomputed_vlos = self._recompute_velocity(interpolated_data)
            interpolated_data = interpolated_data.copy()
            interpolated_data['VLOS'] = recomputed_vlos.values
            print(f"   -> VLOS updated (mean: {recomputed_vlos.mean():.4f} mm/yr, std: {recomputed_vlos.std():.4f} mm/yr)")
        except Exception as e:
            print(f"   -> Warning: Could not recompute VLOS: {e}")

        # Compute RMSE_RAW / RMSE_LIN / RMSE_SEAS (vectorized, no per-point loops)
        print("   -> Computing fit RMSE...")
        try:
            rmse_df = self._compute_fit_rmse(interpolated_data)
            interpolated_data['S_LIN']     = rmse_df['S_LIN'].values
            interpolated_data['S_SEAS']    = rmse_df['S_SEAS'].values
            interpolated_data['SEAS_PVAL'] = rmse_df['SEAS_PVAL'].values
            sig_pct = (rmse_df['SEAS_PVAL'] < 0.05).mean() * 100
            print(f"   -> S_SEAS mean: {rmse_df['S_SEAS'].mean():.3f} mm | seasonal significant (p<0.05): {sig_pct:.1f}% of PS")
        except Exception as e:
            print(f"   -> Warning: RMSE not computed: {e}")

        # Compute residual sigma for original time-series
        print("   -> Computing residual sigma for original time-series...")
        try:
            # Build time vector from D columns
            time_cols, time_years, _ = self._build_time_vector_from_displacement(interpolated_data, verbose=False)
            
            # Compute residuals (creates E columns)
            residual_df = self._compute_ps_residuals(interpolated_data, time_years, verbose=False)
            
            # Compute sigma (creates SIGMA_RESIDUALS column)
            results_sigma_df = self._compute_residual_sigma(residual_df, verbose=False)
            
            # Extract SIGMA_RESIDUALS values
            sigma_residuals = results_sigma_df['SIGMA_RESIDUALS'].values
            
            # Store sigma for later use when converting D columns
            interpolated_data['_SIGMA_RESIDUALS'] = sigma_residuals
            
            print(f"   -> ✅ Residual sigma computed (mean: {sigma_residuals.mean():.4f} mm)")
        except Exception as e:
            print(f"   -> Warning: Could not compute residual sigma: {e}")
            # Set default sigma values (NaN) if computation fails
            interpolated_data['_SIGMA_RESIDUALS'] = np.nan
        
        # Spatial thinning: keep best point within 1m radius
        print("   -> Spatial thinning (1m radius, keep lowest RMSE_RAW)...")
        try:
            _lon_t = pd.to_numeric(interpolated_data['LON'], errors='coerce').to_numpy(dtype=np.float64)
            _lat_t = pd.to_numeric(interpolated_data['LAT'], errors='coerce').to_numpy(dtype=np.float64)
            _mean_lat_t = float(np.nanmean(_lat_t))
            _x_m = _lon_t * 111111.0 * np.cos(np.radians(_mean_lat_t))
            _y_m = _lat_t * 111111.0
            _coords_m = np.column_stack([_x_m, _y_m])

            if 'RMSE_RAW' in interpolated_data.columns:
                _quality = pd.to_numeric(interpolated_data['RMSE_RAW'], errors='coerce').fillna(np.inf).to_numpy(dtype=np.float64)
            elif '_SIGMA_RESIDUALS' in interpolated_data.columns:
                _quality = pd.to_numeric(interpolated_data['_SIGMA_RESIDUALS'], errors='coerce').fillna(np.inf).to_numpy(dtype=np.float64)
            else:
                _quality = np.zeros(len(interpolated_data), dtype=np.float64)

            _forced_t = np.zeros(len(interpolated_data), dtype=bool)
            if 'FORCED' in interpolated_data.columns:
                _forced_t = pd.to_numeric(interpolated_data['FORCED'], errors='coerce').fillna(0).astype(bool).to_numpy()

            # Priority: forced always kept (-inf), then ascending RMSE (lower = better)
            _priority = _quality.copy()
            _priority[_forced_t] = -np.inf
            _sort_order = np.argsort(_priority)

            _n_thin = len(interpolated_data)
            _keep_mask = np.zeros(_n_thin, dtype=bool)
            _eliminated = np.zeros(_n_thin, dtype=bool)
            _tree_thin = cKDTree(_coords_m)

            for _idx in _sort_order:
                if _forced_t[_idx]:
                    _keep_mask[_idx] = True
                elif _eliminated[_idx]:
                    continue
                else:
                    _keep_mask[_idx] = True
                for _nb in _tree_thin.query_ball_point(_coords_m[_idx], 1.0):
                    if _nb != _idx and not _forced_t[_nb]:
                        _eliminated[_nb] = True

            interpolated_data = interpolated_data.iloc[_keep_mask].copy()
            n_thin_removed = _n_thin - int(_keep_mask.sum())
            if n_thin_removed > 0:
                print(f"   -> Spatial thinning: removed {n_thin_removed} near-duplicate points within 1m radius")
            else:
                print(f"   -> Spatial thinning: no near-duplicate points within 1m radius found")
        except Exception as _thin_e:
            print(f"   -> Warning: Spatial thinning failed: {_thin_e}")

        del gis_data
        del gdf
        # Temporarily disabled: Adding color schema
        # print("   -> Adding color schema...")
        # # Choose the number of classes
        # n_classes = 10  # adjust based on how much detail you want
        #
        # # Compute Jenks natural breaks
        # # Extract scalar VLOS_UPDATED values (handle both scalar and vector formats)
        # def extract_scalar_for_color(val):
        #     """Extract scalar value for color computation."""
        #     if isinstance(val, (list, tuple)) and len(val) > 0:
        #         return float(val[0]) if not np.isnan(val[0]) else np.nan
        #     elif isinstance(val, str) and val.startswith('['):
        #         try:
        #             import ast
        #             parsed = ast.literal_eval(val)
        #             if isinstance(parsed, (list, tuple)) and len(parsed) > 0:
        #                 return float(parsed[0]) if not np.isnan(parsed[0]) else np.nan
        #         except:
        #             pass
        #     try:
        #         return float(val) if not np.isnan(float(val)) else np.nan
        #     except:
        #         return np.nan
        #
        # vlos_values = interpolated_data['VLOS_UPDATED'].apply(extract_scalar_for_color).values
        #
        # breaks = jenkspy.jenks_breaks(vlos_values, n_classes=n_classes)
        #
        # # Create colormap (Spectral has max 11 distinct steps)
        # cmap = plt.get_cmap('Spectral', n_classes)
        # # norm = mcolors.BoundaryNorm(breaks, cmap.N)
        #
        # # Assign class index and corresponding color
        # interpolated_data['BINS'] = np.digitize(vlos_values, breaks, right=True) - 1
        # interpolated_data['COLOR'] = interpolated_data['BINS'].apply(lambda i: mcolors.to_hex(cmap(i)) if 0 <= i < cmap.N else "#000000")
        #
        # group_df = interpolated_data.groupby('COLOR')
        # legend_values = {"legend_settings": []}
        # color_dict = []
        # for idx, row in group_df["VLOS_UPDATED"].describe().iterrows():
        #     color_dict.append({
        #         "upper_threshold": row["max"],
        #         "color": idx
        #     })
        # legend_values["legend_settings"] = color_dict
        # legend_values["legend_settings"] = sorted(legend_values["legend_settings"], key=lambda x: x['upper_threshold'])
        # interpolated_data = interpolated_data.drop(columns=["BINS", "COLOR"])
        # interpolated_data["COLOR"] = None
        # interpolated_data.at[0, "COLOR"] = legend_values
        
        # # Correct the LON and LAT coordinates
        # expected_lon_center = ll0[0][0]
        # expected_lat_center = ll0[0][1]
        # # Calculate current center
        # current_lon_center = (interpolated_data['LON'].min() + interpolated_data['LON'].max()) / 2
        # current_lat_center = (interpolated_data['LAT'].min() + interpolated_data['LAT'].max()) / 2
        # lon_shift = - expected_lon_center + current_lon_center
        # lat_shift = - expected_lat_center + current_lat_center
        # interpolated_data['LON'] = interpolated_data['LON'] + lon_shift
        # interpolated_data['LAT'] = interpolated_data['LAT'] + lat_shift
        
        # Save shapefile with scalar values (before vector conversion)
        print("   -> Saving shapefile with scalar values...")
        interpolated_data_scalar = interpolated_data.copy()
        interpolated_data_scalar = interpolated_data_scalar.to_crs(epsg=4326)
        # Create a copy without COLOR for shapefile (shapefiles don't support complex types well)
        # Temporarily disabled: COLOR column is not created anymore
        # interpolated_data_scalar_shp = interpolated_data_scalar.drop(columns=["COLOR"]).copy()
        interpolated_data_scalar_shp = interpolated_data_scalar.copy()
        # Drop hidden raw columns before writing to shapefile
        _r_hidden = [c for c in interpolated_data_scalar_shp.columns if c.startswith('_R_D')]
        if _r_hidden:
            interpolated_data_scalar_shp = interpolated_data_scalar_shp.drop(columns=_r_hidden)
        interpolated_data_scalar_shp.geometry = [Point(x, y) for x, y in zip(interpolated_data_scalar['LON'], interpolated_data_scalar['LAT'])]
        interpolated_data_scalar_shp.drop(columns=["LON", "LAT"], inplace=True)
        interpolated_data_scalar_shp.to_file(shapefile_name, driver='ESRI Shapefile')
        print(f"   -> Scalar shapefile saved to {shapefile_name}")

        # Export GNSS calib shapefile (raw time-series) and seasonal shapefile
        _r_cols_avail = [c for c in interpolated_data_scalar.columns if c.startswith('_R_D') and len(c) == 12]
        if _r_cols_avail:
            try:
                _gnss_path = shapefile_name.replace('.shp', '_GNSS.shp')
                self._save_gnss_calib_shp(interpolated_data_scalar, _r_cols_avail, _gnss_path)
            except Exception as _e:
                print(f"   -> Warning: GNSS calib shapefile not saved: {_e}")
            try:
                _seas_path = shapefile_name.replace('.shp', '_SEA.shp')
                self._save_seasonal_shp(interpolated_data_scalar, _r_cols_avail, _seas_path)
            except Exception as _e:
                print(f"   -> Warning: Seasonal shapefile not saved: {_e}")
        
        # Convert VLOS, VLOS_UPDATED, and D columns to vector format [global_value, NaN, NaN, NaN]
        # This is for single orbit mode (not dual mode with 3D decomposition)
        print("   -> Converting VLOS, VLOS_UPDATED, and D columns to vector format for single orbit mode...")
        
        # Helper function to extract scalar value (handles both scalar and vector formats)
        def extract_scalar_value(val):
            """Extract scalar value from potentially vector-formatted column."""
            if isinstance(val, (list, tuple)) and len(val) > 0:
                return float(val[0]) if not np.isnan(val[0]) else np.nan
            elif isinstance(val, str) and val.startswith('['):
                try:
                    import ast
                    parsed = ast.literal_eval(val)
                    if isinstance(parsed, (list, tuple)) and len(parsed) > 0:
                        return float(parsed[0]) if not np.isnan(parsed[0]) else np.nan
                except:
                    pass
            try:
                return float(val) if not np.isnan(float(val)) else np.nan
            except:
                return np.nan
        
        # Convert VLOS to vector format [vlos_value, NaN, NaN, NaN]
        if 'VLOS' in interpolated_data.columns:
            vlos_values = interpolated_data['VLOS'].apply(extract_scalar_value)
            interpolated_data['VLOS'] = [[v, np.nan, np.nan, np.nan] for v in vlos_values]
        
        
        # Convert all D columns to vector format [Global, NaN, NaN, NaN, sigma_residual, NaN, NaN, NaN]
        # Format matches 3D decomposition: [Global, E, N, U, global_err, errE, errN, errU]
        # For single orbit: E, N, U = NaN (only Global has value)
        d_cols = [c for c in interpolated_data.columns if c.startswith('D') and len(c) == 9]  # DYYYYMMDD format
        sigma_residuals = interpolated_data.get('_SIGMA_RESIDUALS', pd.Series([np.nan] * len(interpolated_data))).values
        for col in d_cols:
            d_values = interpolated_data[col].apply(extract_scalar_value)
            # Format: [Global, NaN, NaN, NaN, sigma_residual, NaN, NaN, NaN]
            interpolated_data[col] = [[d, np.nan, np.nan, np.nan, sigma, np.nan, np.nan, np.nan] 
                                     for d, sigma in zip(d_values, sigma_residuals)]
        
        # Remove temporary sigma column and raw hidden columns before vector shapefile
        if '_SIGMA_RESIDUALS' in interpolated_data.columns:
            interpolated_data.drop(columns=['_SIGMA_RESIDUALS'], inplace=True)
        _r_vec_hidden = [c for c in interpolated_data.columns if c.startswith('_R_D')]
        if _r_vec_hidden:
            interpolated_data.drop(columns=_r_vec_hidden, inplace=True)

        # Save shapefile with vector format (for consistency with 3D decomposition)
        print("   -> Saving shapefile with vector format...")
        vector_shp_path = shapefile_name.replace('.shp', '_vector.shp')
        interpolated_data = interpolated_data.to_crs(epsg=4326)
        # Temporarily disabled: COLOR column is not created anymore
        # interpolated_data = interpolated_data.drop(columns=["COLOR"])
        interpolated_data.geometry = [Point(x, y) for x, y in zip(interpolated_data['LON'], interpolated_data['LAT'])]
        interpolated_data.drop(columns=["LON", "LAT"], inplace=True)
        interpolated_data.to_file(vector_shp_path, driver='ESRI Shapefile')
        print(f"   -> Vector shapefile saved to {vector_shp_path}")
        
        # Clean up temporary files
        temp_files = ['temp_cr.shp', 'temp_cr.shx', 'temp_cr.dbf', 'temp_cr.prj', 'temp_cr.cpg']
        for temp_file in temp_files:
            temp_path = os.path.join(temp_geom_dir, temp_file)
            if os.path.exists(temp_path):
                os.remove(temp_path)

        # Clean up temp_geom directory if empty
        try:
            if os.path.exists(temp_geom_dir) and not os.listdir(temp_geom_dir):
                os.rmdir(temp_geom_dir)
        except (OSError, PermissionError):
            pass  # Directory not empty or permission issue, skip cleanup
    
    def _load_static_water_mask_path(self):
        """Return path to the static water mask GeoTIFF (``modules.masking.static_mask``).

        Config (``water_mask`` in in.json):
          apply_static_mask (bool)   : master switch for masking at CSV export
          static_mask_source (str)   : ``auto`` (newest ``water_YYYYMMDD.tif`` in folder)
                                       or ``path`` (use ``static_mask_path``)
          static_mask_path   (str)   : explicit GeoTIFF when source is ``path``
          static_mask_folder (str)    : folder for ``auto`` (default ``data/mask``)
        """
        _in_json = os.path.join(project_path, "in.json")
        if not os.path.exists(_in_json):
            return None
        try:
            with open(_in_json) as _f:
                _cfg = json.load(_f)
        except Exception:
            return None

        wm_cfg = _cfg.get("water_mask", {})
        if not wm_cfg.get("apply_static_mask", False):
            return None

        try:
            from modules.masking.static_mask import resolve_static_water_mask_path
        except ImportError:
            print("   -> Warning: modules.masking.static_mask not available, skipping static mask")
            return None

        return resolve_static_water_mask_path(project_path, wm_cfg, verbose=True)

    def _apply_static_water_mask(self, csv_filename, mask_path):
        """Apply water mask GeoTIFF to CSV, saving *_vlos_masked.csv.

        Delegates to ``modules.masking.processor.apply_water_mask_to_csv``.
        Returns the path to the masked CSV, or ``None`` on error.
        """
        try:
            from modules.masking.processor import apply_water_mask_to_csv
        except ImportError:
            print("   -> Warning: modules.masking not available, skipping water mask")
            return None
        return apply_water_mask_to_csv(csv_filename, mask_path)

    def _is_stamps_complete(self, result_folder):
        """Check if StaMPS processing is already complete for this result folder."""
        import scipy.io as sio
        
        # Get the process folder path
        if "PART" in result_folder:
            process_folder = os.path.join(os.path.dirname(result_folder), "process")
        else:
            process_folder = os.path.join(os.path.dirname(result_folder), "process")
        
        if not os.path.exists(process_folder):
            return False
        
        # Check for patch directories
        patch_dirs = [f for f in os.listdir(process_folder) 
                     if f.startswith('PATCH_') and os.path.isdir(os.path.join(process_folder, f))]
        
        if not patch_dirs:
            return False
        
        # Check if all patches have completed step 7 (both passes)
        # Completion is indicated by:
        # 1. Step 7 output files exist (scla2.mat or scla_sb2.mat) - indicates first pass complete
        # 2. No left-off.txt files exist - indicates no interruption
        # 3. Step 7 output with tropo exists (check for second pass completion)
        
        psver = 2  # Default psver for step 7
        all_complete = True
        
        for patch_dir in patch_dirs:
            patch_path = os.path.join(process_folder, patch_dir)
            
            # Check for left-off.txt - if exists, processing was interrupted
            left_off_file = os.path.join(patch_path, 'left-off.txt')
            if os.path.exists(left_off_file):
                return False
            
            # Check for step 7 output files (first pass - without tropo)
            step7_scla = os.path.join(patch_path, f'step7/scla{psver}.mat')
            step7_scla_sb = os.path.join(patch_path, f'step7/scla_sb{psver}.mat')
            first_pass_exists = os.path.exists(step7_scla) or os.path.exists(step7_scla_sb)
            
            if not first_pass_exists:
                # Try to load psver from psver.mat if it exists
                psver_file = os.path.join(patch_path, 'psver.mat')
                if os.path.exists(psver_file):
                    try:
                        psver_data = sio.loadmat(psver_file)
                        if 'psver' in psver_data:
                            psver = int(psver_data['psver'][0][0])
                            step7_scla = os.path.join(patch_path, f'step7/scla{psver}.mat')
                            step7_scla_sb = os.path.join(patch_path, f'step7/scla_sb{psver}.mat')
                            first_pass_exists = os.path.exists(step7_scla) or os.path.exists(step7_scla_sb)
                    except:
                        pass
            
            # Check for step 7 output with tropo (second pass)
            # The second pass creates the same files but with tropo correction applied
            # We check if the files exist and are recent (not just from first pass)
            # Actually, both passes create the same output files, so we just need to check
            # if step 7 completed and there's no left-off.txt
            
            if not first_pass_exists:
                all_complete = False
                break
        
        return all_complete
    
    def _find_latest_result_folders(self):
        """
        Find the latest result folders for both DESCENDING and ASCENDING tracks.
        Returns tuple (descending_folder, ascending_folder) or (None, None) if not found.
        """
        import re
        from pathlib import Path
        
        # Get results directory from config
        stamp_folder = self.config.get('project_definition', {}).get('stamp_folder', '')
        if not stamp_folder or not os.path.exists(stamp_folder):
            # Fallback: try to find results folder relative to project root
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            stamp_folder = os.path.join(project_root, 'results')
        
        if not os.path.exists(stamp_folder):
            print(f"-> Warning: Results folder not found: {stamp_folder}")
            return None, None
        
        # Pattern: INSAR_YYYYMMDD_NORMAL_v<number> only (exclude PSDS and other types)
        pattern = re.compile(
            r"INSAR_(\d{8})_NORMAL_v(\d+)$",
            re.IGNORECASE
        )

        desc_folders = []
        asc_folders = []

        for subdir in Path(stamp_folder).iterdir():
            if not subdir.is_dir():
                continue

            m = pattern.match(subdir.name)
            if not m:
                continue
            
            master_date, version = m.groups()
            version = int(version)
            
            # Check for orbit.txt or infer from version parity
            direction = None
            orbit_files = list(subdir.rglob("orbit.txt"))
            if orbit_files:
                try:
                    with open(orbit_files[0], 'r') as f:
                        orbit_content = f.read().strip().upper()
                        if "DESCENDING" in orbit_content:
                            direction = "DESCENDING"
                        elif "ASCENDING" in orbit_content:
                            direction = "ASCENDING"
                except:
                    pass
            
            if not direction:
                # Fallback: Odd = Descending, Even = Ascending
                direction = "DESCENDING" if version % 2 != 0 else "ASCENDING"
            
            # Check for output folder to ensure it's a valid result folder (optional but good)
            # Actually, we want the latest PROCESSED folder, or just the latest folder to process?
            # run() uses this to decide which folders to process. So simply finding the folder is enough.
            # But let's check for at least input/orbit.txt existence or just folder existence.
            
            if direction == "DESCENDING":
                desc_folders.append({
                    "path": str(subdir),
                    "version": version
                })
            elif direction == "ASCENDING":
                asc_folders.append({
                    "path": str(subdir),
                    "version": version
                })

        # Find latest version for each
        latest_desc = None
        if desc_folders:
            desc_folders.sort(key=lambda x: x["version"], reverse=True)
            latest_desc = desc_folders[0]["path"]
            
        latest_asc = None
        if asc_folders:
            asc_folders.sort(key=lambda x: x["version"], reverse=True)
            latest_asc = asc_folders[0]["path"]
            
        if latest_desc is None and latest_asc is None:
            # Fallback to old behavior if nothing found? No, better return None
             print(f"-> Warning: No valid INSAR folders found in {stamp_folder}")
             
        return latest_desc, latest_asc
    
    def _build_time_vector_from_displacement(self, df, label=None, date_format='%Y%m%d', year_factor=365.25, verbose=True):
        """Build a time vector (in years) from displacement columns DYYYYMMDD."""
        time_cols = [col for col in df.columns if col.startswith('D')]
        if not time_cols:
            raise ValueError("No displacement columns starting with 'D' found")
        
        dates = pd.to_datetime([col[1:] for col in time_cols], format=date_format)
        ref_date = dates[0]
        time_years = (dates - ref_date).days / year_factor
        time_map = dict(zip(time_cols, time_years))
        
        return time_cols, time_years, time_map
    
    def _extract_scalar_from_vector(self, series, index=0):
        """Ultra-fast vectorized extraction of scalar value from vector column."""
        if series.empty: return np.array([])
        
        # Check if first element is already a list/tuple
        first = series.iloc[0]
        if isinstance(first, (list, tuple, np.ndarray)):
            # Fast numpy indexing (using a loop over rows but no parsing)
            # Actually, np.vstack/np.array can be used
            try:
                # If they are all the same length, this is very fast
                return np.array(series.tolist())[:, index]
            except:
                # Fallback for ragged or other issues
                return np.array([float(v[index]) if isinstance(v, (list, tuple, np.ndarray)) and len(v) > index else np.nan for v in series])
        
        # If it's a string format like "[1.2, 3.4]"
        if isinstance(first, str) and first.startswith('['):
            # Optimized parsing: strip [] and split by comma
            # This is much faster than ast.literal_eval for simple numeric lists
            temp = series.str.strip('[]').str.split(',', expand=True)
            if temp.shape[1] > index:
                return temp[index].astype(float).values
            else:
                return np.full(len(series), np.nan)
        
        # Fallback: just convert to float
        return pd.to_numeric(series, errors='coerce').values

    def _compute_ps_residuals(self, df, time_years, verbose=True):
        """Fast, fully vectorized computation of PS residuals."""
        if verbose:
            print("   -> Computing PS residuals (Vectorized)...")
        
        time_years = np.asarray(time_years, dtype=float)
        static_cols = ['CODE', 'LON', 'LAT', 'VLOS', 'INC', 'HEIGHT', 'COHERENCE']
        time_cols = sorted([c for c in df.columns if c.startswith('D') and len(c) == 9])
        
        if len(time_cols) != len(time_years):
            # Try to match the time_years to the columns if possible
            if len(time_cols) > 0:
                print(f"   -> Warning: time_years mismatch ({len(time_years)} vs {len(time_cols)})")
            
        D = df[time_cols].to_numpy(dtype=float)
        # Extract scalar VLOS using our fast helper
        V = self._extract_scalar_from_vector(df['VLOS'], index=0)[:, np.newaxis]
        t = time_years[np.newaxis, :]
        
        N, T = D.shape
        if T < 2: return df[static_cols].copy() # Not enough data
        
        t_mean = np.mean(t)
        d_mean = np.nanmean(D, axis=1, keepdims=True)
        denom = np.sum((t - t_mean) ** 2)
        
        # Vectorized slope/intercept
        slope = np.nansum((t - t_mean) * (D - d_mean), axis=1) / denom
        intercept = d_mean.flatten() - slope * t_mean
        
        D_model = V * t + intercept[:, np.newaxis]
        E = D - D_model
        
        # Stats
        ss_res = np.nansum((D - (slope[:, np.newaxis] * t + intercept[:, np.newaxis])) ** 2, axis=1)
        velocity_std_err = np.sqrt(ss_res / (T - 2) / denom)
        mean_residual_mag = np.nanmean(np.abs(E), axis=1)
        
        result = df[static_cols].copy()
        result['REGRESSED_INTERCEPT_b'] = intercept
        result['VLOS_USED_FOR_EPSILON'] = V.flatten()
        result['VELOCITY_STD_ERR'] = velocity_std_err
        result['MEAN_RESIDUAL_MAG'] = mean_residual_mag
        
        # Add residual columns EYYYYMMDD
        e_data = pd.DataFrame(E, columns=['E' + col[1:] for col in time_cols], index=df.index)
        result = pd.concat([result, e_data], axis=1)
        
        return result
    
    def _compute_residual_sigma(self, results_df, epsilon_prefix='E', verbose=True):
        """Compute residual uncertainty (sigma) for each PS point."""
        if verbose:
            print("=" * 80)
            print("Calculating sigma (uncertainty) of residuals")
            print("=" * 80)
        
        epsilon_cols = [col for col in results_df.columns if col.startswith(epsilon_prefix)]
        k = len(epsilon_cols)
        
        if k == 0:
            raise ValueError("No residual columns found")
        
        degrees_of_freedom = k - 2
        if degrees_of_freedom <= 0:
            raise ValueError(f"Degrees of freedom <= 0 (k={k}). Need k >= 3.")
        
        results_df_out = results_df.copy()
        ssr = (results_df_out[epsilon_cols] ** 2).sum(axis=1)
        results_df_out['SUM_SQUARED_EPSILON'] = ssr
        sigma = np.sqrt(ssr / degrees_of_freedom)
        results_df_out['SIGMA_RESIDUALS'] = sigma
        
        if verbose:
            print(f"✅ Calculated sigma of residuals")
            print(f"   Mean sigma: {sigma.mean():.4f} mm")
        
        return results_df_out
    
    def _extract_heading_from_result_folder(self, result_folder, rslc_subpath="raw/rslc", verbose=True):
        """Extract heading angles from Gamma .rslc.par files."""
        import re
        
        rslc_dir = os.path.join(result_folder, rslc_subpath)
        if not os.path.isdir(rslc_dir):
            raise FileNotFoundError(f"RSLC directory not found: {rslc_dir}")
        
        heading_data = []
        for root, _, files in os.walk(rslc_dir):
            for fname in files:
                if not fname.endswith(".rslc.par"):
                    continue
                
                par_path = os.path.join(root, fname)
                try:
                    with open(par_path, "r") as f:
                        for line in f:
                            if "heading" in line.lower():
                                parts = line.split(":")
                                if len(parts) < 2:
                                    continue
                                
                                match = re.search(r"([-+]?\d*\.\d+|\d+)", parts[1])
                                if not match:
                                    continue
                                
                                heading = float(match.group(1))
                                date_match = re.search(r"\d{8}", fname)
                                date = date_match.group(0) if date_match else "unknown"
                                
                                heading_data.append({
                                    "date": date,
                                    "heading_angle": heading,
                                    "file": fname
                                })
                                break
                except Exception as e:
                    if verbose:
                        print(f"Warning: failed to read {par_path} ({e})")
        
        if not heading_data:
            return pd.DataFrame(columns=["date", "heading_angle", "file"])
        
        df = pd.DataFrame(heading_data)
        df = df.sort_values("date").reset_index(drop=True)
        return df
    
    def _compute_has_matrix_eu(self, df, heading_df, heading_row=0):
        """Compute HAS matrix coefficients (East, Up) for an E–U deformation model."""
        df_incidence = df.set_index('CODE')
        theta = np.deg2rad(df_incidence['INC'].values)
        heading_deg = heading_df.loc[heading_row, 'heading_angle']
        alpha_rad = np.deg2rad(heading_deg)
        
        A_E = -np.sin(theta) * np.cos(alpha_rad)
        A_U = np.cos(theta)
        
        df_incidence['HAS_A_E'] = A_E
        df_incidence['HAS_A_U'] = A_U
        return df_incidence
    
    def _fast_interpolate(self, src_x, src_y, src_v, target_x, target_y, max_distance_km=5.0, power=2):
        """
        Hyper-fast vectorized interpolation from source to target points.
        Supports multi-column src_v (shape N_src, C).
        """
        is_multi = (src_v.ndim > 1)
        if is_multi:
            res_shape = (len(target_x), src_v.shape[1])
            src_v_arr = src_v
        else:
            res_shape = (len(target_x),)
            src_v_arr = src_v[:, np.newaxis]
            
        # Step 1: Linear interpolation
        # Using LinearNDInterpolator once for all values
        points_src = np.column_stack([src_x, src_y])
        lin_interp = LinearNDInterpolator(points_src, src_v_arr)
        result_mat = lin_interp(target_x, target_y) # (N_target, C)
        
        # Step 2: Handle NaNs with KDTree IDW
        nan_mask = np.isnan(result_mat[:, 0])
        if nan_mask.any():
            from scipy.spatial import KDTree
            
            mean_y = np.mean(src_y)
            src_km = np.column_stack([
                src_y * 111.0, 
                src_x * 111.0 * np.cos(np.deg2rad(mean_y))
            ])
            target_km = np.column_stack([
                target_y[nan_mask] * 111.0,
                target_x[nan_mask] * 111.0 * np.cos(np.deg2rad(mean_y))
            ])
            
            tree = KDTree(src_km)
            # Use k=8 nearest neighbors for local IDW
            dists, indices = tree.query(target_km, k=8, distance_upper_bound=max_distance_km)
            
            nan_indices = np.where(nan_mask)[0]
            for i, actual_idx in enumerate(nan_indices):
                d_row = dists[i]
                idx_row = indices[i]
                
                mask = d_row < max_distance_km
                if np.any(mask):
                    v_d = d_row[mask]
                    v_idx = idx_row[mask]
                    
                    z_mask = v_d < 1e-6
                    if np.any(z_mask):
                        result_mat[actual_idx] = src_v_arr[v_idx[np.where(z_mask)[0][0]]]
                    else:
                        w = 1.0 / (v_d ** power)
                        w /= np.sum(w)
                        result_mat[actual_idx] = w @ src_v_arr[v_idx]
        
        n_nans = np.sum(np.isnan(result_mat[:, 0]))
        
        if is_multi:
            return result_mat, n_nans
        else:
            return result_mat[:, 0], n_nans
    
    def _decompose_vlos_and_displacement(self, df_desc, df_asc, df_out, heading_df_desc, output_path, descending_color_schema=None):
        """Decompose VLOS and displacement into East and Up components."""
        print("=" * 80)
        print("COMBINED VLOS + DISPLACEMENT DECOMPOSITION")
        print("=" * 80)
        
        # Geometry
        HEADING_DESC = heading_df_desc["heading_angle"].min()
        theta = np.radians(df_desc["INC"].values)
        alpha = np.radians(HEADING_DESC)
        
        A2_E = -np.sin(theta) * np.cos(alpha)
        A2_U = np.cos(theta)
        
        A1_E = df_out["HAS_E_ASC_INTERP"].values
        A1_U = df_out["HAS_U_ASC_INTERP"].values
        
        # Velocity decomposition
        print("🧮 Solving VLOS velocity decomposition...")
        
        # Extract scalar VLOS values (first element if vector)
        u1 = self._extract_scalar_from_vector(df_out["VLOS_ASC_INTERP"], index=0)
        u2 = self._extract_scalar_from_vector(df_desc["VLOS"], index=0)
        
        s1 = df_out["SIGMA_ASC_INTERP"].values
        s2 = df_desc["SIGMA_RESIDUALS"].values
        
        w1 = np.where(s1 > 1e-6, 1 / s1**2, 0.0)
        w2 = np.where(s2 > 1e-6, 1 / s2**2, 0.0)
        
        M11 = A1_E*w1*A1_E + A2_E*w2*A2_E
        M12 = A1_E*w1*A1_U + A2_E*w2*A2_U
        M22 = A1_U*w1*A1_U + A2_U*w2*A2_U
        
        V1 = A1_E*w1*u1 + A2_E*w2*u2
        V2 = A1_U*w1*u1 + A2_U*w2*u2
        
        Det = M11*M22 - M12*M12
        valid = np.abs(Det) > 1e-9
        
        vlos_global = np.full_like(u2, np.nan)
        vE = np.full_like(vlos_global, np.nan)
        vU = np.full_like(vlos_global, np.nan)
        vN = np.full_like(vlos_global, np.nan)
        
        vE[valid] = (M22[valid]*V1[valid] - M12[valid]*V2[valid]) / Det[valid]
        vU[valid] = (-M12[valid]*V1[valid] + M11[valid]*V2[valid]) / Det[valid]
        
        errE = np.full_like(vE, np.nan)
        errU = np.full_like(vU, np.nan)
        errN = np.full_like(vE, np.nan)
        
        errE[valid] = np.sqrt(M22[valid] / Det[valid])
        errU[valid] = np.sqrt(M11[valid] / Det[valid])
        
        df_desc["VLOS"] = [[vlos_global[i], vE[i], vN[i], vU[i]] for i in range(len(df_desc))]
        df_desc["SIGMA_VLOS"] = [[np.nan, errE[i], errN[i], errU[i]] for i in range(len(df_desc))]
        
        print(f"   ✔ Velocity solved for {valid.sum()}/{len(df_desc)} points")
        
        # Displacement decomposition
        print("\n🧮 Decomposing displacement residuals (Vectorized)...")
        
        e_cols_desc = sorted([c for c in df_desc.columns if c.startswith("E") and len(c) == 9])
        e_cols_asc = sorted([c for c in df_asc.columns if c.startswith("E") and len(c) == 9])
        
        if not e_cols_desc or not e_cols_asc:
            print("   -> Warning: No displacement columns found for decomposition")
            return self._finalize_3d_results(df_desc, output_path, descending_color_schema)

        # 1. Align dates: for each DESC date, find nearest ASC date
        desc_dates = pd.to_datetime([c[1:] for c in e_cols_desc], format='%Y%m%d')
        asc_dates = pd.to_datetime([c[1:] for c in e_cols_asc], format='%Y%m%d')
        
        # Mapping indices
        asc_idx_map = []
        for d_date in desc_dates:
            nearest_idx = np.argmin(np.abs(asc_dates - d_date))
            asc_idx_map.append(nearest_idx)
        
        # 2. Extract and stack raw displacement data
        u_desc_all = df_desc[e_cols_desc].to_numpy(dtype=float)  # (N_desc, T_desc)
        asc_cols_aligned = [e_cols_asc[idx] for idx in asc_idx_map]
        u_asc_aligned = df_asc[asc_cols_aligned].to_numpy(dtype=float) # (N_asc, T_desc)
        
        # 3. Vectorized Interpolation
        lon_asc, lat_asc = df_asc["LON"].values, df_asc["LAT"].values
        lon_desc, lat_desc = df_desc["LON"].values, df_desc["LAT"].values
        pts_asc = np.column_stack([lon_asc, lat_asc])
        
        # Use LinearNDInterpolator on all columns at once
        # This is much faster as triangulation is only computed once
        lin = LinearNDInterpolator(pts_asc, u_asc_aligned)
        u_asc_interp = lin(lon_desc, lat_desc) # (N_desc, T_desc)
        
        # Handle NaNs with optimized IDW
        nan_mask = np.isnan(u_asc_interp)
        if nan_mask.any():
            print(f"   -> Filling {nan_mask.sum()} NaNs in interpolated ASC data using IDW...")
            from scipy.spatial import KDTree
            
            # Use mean latitude for approximate km scaling
            mean_lat = np.mean(lat_asc)
            src_coords_km = np.column_stack([
                lat_asc * 111.0,
                lon_asc * 111.0 * np.cos(np.radians(mean_lat))
            ])
            
            # Find points that have NaNs (any date is NaN for a point, or specific cells)
            # Actually we can do it row-wise or for all NaN entries
            # To be efficient, we find the unique target points that have at least one NaN
            nan_rows = np.any(nan_mask, axis=1)
            target_coords_km = np.column_stack([
                lat_desc[nan_rows] * 111.0,
                lon_desc[nan_rows] * 111.0 * np.cos(np.radians(mean_lat))
            ])
            
            tree = KDTree(src_coords_km)
            max_dist = 5.0
            power = 2
            
            # Query nearest neighbors within threshold
            # Using 8 neighbors for IDW is usually enough and much faster
            dists, indices = tree.query(target_coords_km, k=8, distance_upper_bound=max_dist)
            
            # Process each row that has NaNs
            nan_indices = np.where(nan_rows)[0]
            for i, target_idx in enumerate(nan_indices):
                d_row = dists[i]
                idx_row = indices[i]
                
                # Filter out points beyond max_dist (indices == tree.n)
                mask = d_row < max_dist
                if np.any(mask):
                    valid_d = d_row[mask]
                    valid_idx = idx_row[mask]
                    
                    # Weights for IDW
                    zero_mask = valid_d < 1e-6
                    if np.any(zero_mask):
                        # Use nearest point directly
                        weight = np.zeros_like(valid_d)
                        weight[np.where(zero_mask)[0][0]] = 1.0
                    else:
                        weight = 1.0 / (valid_d ** power)
                        weight /= np.sum(weight)
                    
                    # Values from ASC (all dates at once!)
                    src_vals = u_asc_aligned[valid_idx] # (K, T_desc)
                    interp_val = weight @ src_vals # (T_desc,)
                    
                    # Fill NaNs only
                    u_asc_interp[target_idx, nan_mask[target_idx]] = interp_val[nan_mask[target_idx]]

        # 4. Vectorized Decomposition
        print("   -> Running matrix decomposition for all dates...")
        # Recast geometry variables to correct shapes for broadcasting
        # u_asc_interp: (N_desc, T_desc)
        # u_desc_all: (N_desc, T_desc)
        # A1_E, A1_U, A2_E, A2_U, w1, w2: (N_desc,)
        
        # Reshape broadcasters to (N_desc, 1)
        B1E = A1_E[:, np.newaxis]; B1U = A1_U[:, np.newaxis]
        B2E = A2_E[:, np.newaxis]; B2U = A2_U[:, np.newaxis]
        BW1 = w1[:, np.newaxis]; BW2 = w2[:, np.newaxis]
        BDET = Det[:, np.newaxis]
        BM11 = M11[:, np.newaxis]; BM12 = M12[:, np.newaxis]; BM22 = M22[:, np.newaxis]
        
        V1d = B1E*BW1*u_asc_interp + B2E*BW2*u_desc_all
        V2d = B1U*BW1*u_asc_interp + B2U*BW2*u_desc_all
        
        DE = np.full_like(u_desc_all, np.nan)
        DU = np.full_like(u_desc_all, np.nan)
        DN = np.zeros_like(u_desc_all) # Reserved
        
        # Apply solution where Det is valid
        mask_v = valid # (N_desc,)
        DE[mask_v] = (BM22[mask_v]*V1d[mask_v] - BM12[mask_v]*V2d[mask_v]) / BDET[mask_v]
        DU[mask_v] = (-BM12[mask_v]*V1d[mask_v] + BM11[mask_v]*V2d[mask_v]) / BDET[mask_v]
        
        # Errors (constant over time for each point)
        ERRE = np.full(DE.shape[0], np.nan)
        ERRU = np.full(DU.shape[0], np.nan)
        ERRE[mask_v] = np.sqrt(M22[mask_v] / Det[mask_v])
        ERRU[mask_v] = np.sqrt(M11[mask_v] / Det[mask_v])
        
        # 5. Pack into vector columns
        print("   -> Packing results into 3D vectors...")
        T_desc = u_desc_all.shape[1]
        N_desc = u_desc_all.shape[0]
        
        # d_global = u_desc_all
        # err_global = s2
        
        for t in range(T_desc):
            date = e_cols_desc[t][1:]
            # Vector format: [d_global, dE, dN, dU, err_global, errE, errN, errU]
            # Optimization: Use list comprehension only for the final column creation
            data_stacked = np.column_stack([
                u_desc_all[:, t], # global
                DE[:, t],         # East
                DN[:, t],         # North
                DU[:, t],         # Up
                s2,               # err_global
                ERRE,             # errE
                np.full(N_desc, np.nan), # errN
                ERRU              # errU
            ])
            df_desc[f"D{date}"] = data_stacked.tolist()
            
        df_desc.drop(columns=e_cols_desc, inplace=True)
        print(f"   ✔ Processed {T_desc} dates for {N_desc} points")
        
        return self._finalize_3d_results(df_desc, output_path, descending_color_schema)

    def _finalize_3d_results(self, df_3d, output_path, descending_color_schema=None):
        """Finalize 3D decomposition: apply time-series refinement and zero-referencing."""
        # Apply time-series decomposition (Trend + Seasonal)
        print("\n🧮 Applying time-series decomposition to 3D result...")
        df_3d = self._apply_ts_decomposition_to_3d(df_3d, descending_color_schema)
        
        # Final Zero-Referencing Pass: ensure all components (Global, East, Up) start at zero
        print("\n🧮 Enforcing zero-referencing (Vectorized)...")
        d_cols = sorted([c for c in df_3d.columns if c.startswith('D') and len(c) == 9], key=lambda x: int(x[1:]))
        if d_cols:
            n_rows = len(df_3d)
            n_cols = len(d_cols)
            
            # Stack all D columns based on type
            sample_val = df_3d[d_cols[0]].iloc[0]
            if isinstance(sample_val, str) and sample_val.startswith('['):
                data_list = []
                for col in d_cols:
                    col_mat = df_3d[col].str.strip('[]').str.split(',', expand=True).astype(float).to_numpy()
                    data_list.append(col_mat)
                data_all = np.array(data_list)
            else:
                data_all = np.array([df_3d[col].tolist() for col in d_cols]) # (T, N, 8)
                
            if data_all.ndim == 3:
                data_all = np.transpose(data_all, (1, 0, 2)) # (N, T, 8)
            else:
                raise ValueError(f"Failed to stack displacement for zero-referencing. Got {data_all.ndim}D instead of 3D. Sample: {type(sample_val)}")
            
            # Zero-reference: Subtract first date values from all dates for each component
            # components 0-3: Global, East, North, Up
            first_vals = data_all[:, 0, :4][:, np.newaxis, :] # (N, 1, 4)
            data_all[:, :, :4] -= first_vals
            
            # Put back into DataFrame
            for i, col in enumerate(d_cols):
                df_3d[col] = data_all[:, i, :].tolist()
                
            print(f"   ✔ All components zero-referenced at {d_cols[0][1:]}")

        # Keep only required columns
        required_cols = ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'INC', 'VLOS', 'VLOS_UPDATED']
        cols_to_keep = [col for col in required_cols if col in df_3d.columns] + d_cols
        df_3d = df_3d[cols_to_keep]
        
        # Save
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df_3d.to_csv(output_path, index=False)
        
        print("\n" + "=" * 80)
        print("✅ 3D DECOMPOSITION REFINEMENT COMPLETE")
        print(f"Saved to: {output_path}")
        print("=" * 80)
        
        return df_3d
    
    def _apply_ts_decomposition_to_3d(self, df_3d, descending_color_schema=None):
        """Apply time-series decomposition to 3D result (East and Up) using vectorized ops."""
        d_cols = sorted([c for c in df_3d.columns if c.startswith('D') and len(c) == 9], key=lambda x: int(x[1:]))
        if not d_cols:
            return df_3d
        
        n_rows = len(df_3d)
        n_dates = len(d_cols)
        
        # 1. Vectorized extraction of components
        # We need to ensure that d_cols contain lists/tuples. If they are strings (e.g. from existing CSV), we parse them.
        sample_val = df_3d[d_cols[0]].iloc[0]
        if isinstance(sample_val, str) and sample_val.startswith('['):
            print("   -> Parsing string-formatted vectors (detected existing CSV format)...")
            data_list = []
            for col in d_cols:
                # Fast vectorized parsing of "[val1, val2, ...]" strings
                col_mat = df_3d[col].str.strip('[]').str.split(',', expand=True).astype(float).to_numpy()
                data_list.append(col_mat)
            data_all = np.array(data_list) # (T, N, 8)
        else:
            # Already objects (lists/tuples/numpy arrays)
            data_all = np.array([df_3d[col].tolist() for col in d_cols]) # (T, N, 8)
            
        # Reshape to (N, T, 8)
        if data_all.ndim == 3:
            data_all = np.transpose(data_all, (1, 0, 2))
        else:
            raise ValueError(f"Failed to stack displacement data. Expected 3D array, got {data_all.ndim}D with shape {data_all.shape}. Sample value type: {type(sample_val)}")
        
        # Extract East (1) and Up (3)
        east_mat = data_all[:, :, 1] # (N, T)
        up_mat = data_all[:, :, 3]   # (N, T)
        
        # 2. Refine East
        print("   -> Refining East component...")
        try:
            df_east = df_3d[['CODE', 'LON', 'LAT']].copy()
            e_col_names = [f'E{c[1:]}' for c in d_cols]
            for i, col_name in enumerate(e_col_names):
                df_east[col_name] = east_mat[:, i]
            
            season_df_east = self.extract_seasonal(df_east)
            df_east = self.update_ts_auto(df_east, season_df_east, residual_threshold=0.0, 
                                         master_date_str=d_cols[0][1:9])
            
            # Update data_all with refined East values
            data_all[:, :, 1] = df_east[e_col_names].to_numpy()
            print("   -> ✅ East component refined")
        except Exception as e:
            print(f"   -> Warning: East refinement failed: {e}")
            
        # 3. Refine Up
        print("   -> Refining Up component...")
        try:
            df_up = df_3d[['CODE', 'LON', 'LAT']].copy()
            u_col_names = [f'U{c[1:]}' for c in d_cols]
            for i, col_name in enumerate(u_col_names):
                df_up[col_name] = up_mat[:, i]
                
            season_df_up = self.extract_seasonal(df_up)
            df_up = self.update_ts_auto(df_up, season_df_up, residual_threshold=0.0, 
                                        master_date_str=d_cols[0][1:9])
            
            # Update data_all with refined Up values
            data_all[:, :, 3] = df_up[u_col_names].to_numpy()
            print("   -> ✅ Up component refined")
        except Exception as e:
            print(f"   -> Warning: Up refinement failed: {e}")
            
        # 4. Write back to DataFrame
        print("   -> Updating displacement vectors...")
        for i, col in enumerate(d_cols):
            df_3d[col] = data_all[:, i, :].tolist()
            
        return df_3d
    
    def _run_3d_decomposition(self, desc_folder=None, asc_folder=None):
        """Run 3D decomposition pipeline once after both orbits are complete.
        
        Parameters
        ----------
        desc_folder : str, optional
            Path to DESCENDING result folder. If None, will try to find automatically.
        asc_folder : str, optional
            Path to ASCENDING result folder. If None, will try to find automatically.
        """
        print("\n" + "=" * 80)
        print("STARTING 3D DECOMPOSITION PIPELINE")
        print("=" * 80)
        
        try:
            # Use provided folders or find latest result folders
            if desc_folder is None or asc_folder is None:
                found_desc, found_asc = self._find_latest_result_folders()
                if desc_folder is None:
                    desc_folder = found_desc
                if asc_folder is None:
                    asc_folder = found_asc
            
            if desc_folder is None or asc_folder is None:
                print("-> Skipping 3D decomposition: Could not find both DESCENDING and ASCENDING folders")
                return
            
            print(f"-> Both orbits complete - proceeding with 3D decomposition")
            print(f"   DESCENDING: {os.path.basename(desc_folder)}")
            print(f"   ASCENDING: {os.path.basename(asc_folder)}")
            
            # Check if output already exists (avoid re-running)
            # Extract version markers from folders (e.g., 'v1' -> '1')
            def get_v_marker(folder):
                name = os.path.basename(folder)
                v_match = re.search(r'v(\d+)$', name)
                if v_match:
                    return v_match.group(1)
                # Fallback: extraction from split logic
                parts = name.split("_")
                if len(parts) > 1:
                    return parts[1]
                return name

            v_desc = get_v_marker(desc_folder)
            v_asc = get_v_marker(asc_folder)
            output_filename = f"3D{v_desc}{v_asc}.csv"
            
            # Save to data/output folder
            data_folder = self.config['project_definition']['data_folder']
            output_dir = os.path.join(data_folder, "output")
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, output_filename)
            
            if os.path.exists(output_path):
                print(f"-> 3D decomposition output already exists: {output_filename}")
                print("-> Skipping geometry decomposition, jumping to time-series refinement...")
                df_existing = pd.read_csv(output_path)
                self._finalize_3d_results(df_existing, output_path)
                return
            
            # Verify both orbits have completed exports
            desc_output = os.path.join(desc_folder, "output")
            asc_output = os.path.join(asc_folder, "output")
            
            if not os.path.exists(desc_output) or not os.path.exists(asc_output):
                print("-> Skipping 3D decomposition: Output folders not found")
                return
            
            desc_shp_files = sorted(
                f
                for f in os.listdir(desc_output)
                if f.endswith(".shp") and "_vector" not in f
            )
            asc_shp_files = sorted(
                f
                for f in os.listdir(asc_output)
                if f.endswith(".shp") and "_vector" not in f
            )
            desc_csv_files = (
                []
                if desc_shp_files
                else [f for f in os.listdir(desc_output) if f.endswith("_cr.csv")]
            )
            asc_csv_files = (
                []
                if asc_shp_files
                else [f for f in os.listdir(asc_output) if f.endswith("_cr.csv")]
            )

            if (not desc_shp_files and not desc_csv_files) or (
                not asc_shp_files and not asc_csv_files
            ):
                print(
                    "-> Skipping 3D decomposition: No scalar shapefile or *_cr.csv in orbit output/"
                )
                return

            if desc_shp_files:
                desc_src = os.path.join(desc_output, desc_shp_files[0])
                print(f"-> Loading DESCENDING shapefile: {os.path.basename(desc_src)}")
                df_desc = _read_export_shp_as_dataframe(desc_src)
            else:
                desc_src = os.path.join(desc_output, desc_csv_files[0])
                print(f"-> Loading DESCENDING CSV: {os.path.basename(desc_src)}")
                df_desc = pd.read_csv(desc_src)

            if asc_shp_files:
                asc_src = os.path.join(asc_output, asc_shp_files[0])
                print(f"-> Loading ASCENDING shapefile: {os.path.basename(asc_src)}")
                df_asc = _read_export_shp_as_dataframe(asc_src)
            else:
                asc_src = os.path.join(asc_output, asc_csv_files[0])
                print(f"-> Loading ASCENDING CSV: {os.path.basename(asc_src)}")
                df_asc = pd.read_csv(asc_src)
            
            # Drop duplicate points based on LON and LAT (keep first occurrence)
            n_before_desc = len(df_desc)
            df_desc = df_desc.drop_duplicates(subset=['LON', 'LAT'], keep='first')
            n_after_desc = len(df_desc)
            if n_before_desc > n_after_desc:
                print(f"   -> Dropped {n_before_desc - n_after_desc} duplicate points in DESCENDING (same LON/LAT)")
            
            n_before_asc = len(df_asc)
            df_asc = df_asc.drop_duplicates(subset=['LON', 'LAT'], keep='first')
            n_after_asc = len(df_asc)
            if n_before_asc > n_after_asc:
                print(f"   -> Dropped {n_before_asc - n_after_asc} duplicate points in ASCENDING (same LON/LAT)")
            
            # Parse vector columns if they were saved as strings
            # VLOS and D columns may be vectors: VLOS=[vlos_global, vE, vN, vU], D=[d_global, dE, dN, dU, ...]
            def parse_vector_column(series):
                """Parse vector columns that may be stored as strings."""
                result = []
                for val in series:
                    if isinstance(val, (list, tuple)):
                        result.append(val)
                    elif isinstance(val, str) and val.startswith('['):
                        try:
                            import ast
                            parsed = ast.literal_eval(val)
                            result.append(parsed if isinstance(parsed, (list, tuple)) else val)
                        except:
                            result.append(val)
                    else:
                        result.append(val)
                return result
            
            # Parse VLOS if it's a vector (for compatibility with previously saved 3D results)
            if 'VLOS' in df_desc.columns:
                df_desc['VLOS'] = parse_vector_column(df_desc['VLOS'])
            if 'VLOS' in df_asc.columns:
                df_asc['VLOS'] = parse_vector_column(df_asc['VLOS'])
            
            # Parse D columns if they're vectors
            d_cols_desc = [c for c in df_desc.columns if c.startswith('D')]
            d_cols_asc = [c for c in df_asc.columns if c.startswith('D')]
            for col in d_cols_desc:
                df_desc[col] = parse_vector_column(df_desc[col])
            for col in d_cols_asc:
                df_asc[col] = parse_vector_column(df_asc[col])
            
            # Build time vectors
            time_cols_desc, time_years_desc, _ = self._build_time_vector_from_displacement(df_desc, label="DESCENDING")
            time_cols_asc, time_years_asc, _ = self._build_time_vector_from_displacement(df_asc, label="ASCENDING")
            
            # Compute residuals
            residual_df_desc = self._compute_ps_residuals(df_desc, time_years_desc)
            residual_df_asc = self._compute_ps_residuals(df_asc, time_years_asc)
            
            # Compute sigma
            results_sigma_desc = self._compute_residual_sigma(residual_df_desc)
            results_sigma_asc = self._compute_residual_sigma(residual_df_asc)
            
            # Extract headings
            heading_df_desc = self._extract_heading_from_result_folder(desc_folder)
            heading_df_asc = self._extract_heading_from_result_folder(asc_folder)
            
            if heading_df_desc.empty or heading_df_asc.empty:
                print("-> Warning: Could not extract heading angles")
                return
            
            # Compute HAS matrices
            df_desc_has = self._compute_has_matrix_eu(results_sigma_desc, heading_df_desc)
            df_desc_has.reset_index(inplace=True)
            df_asc_has = self._compute_has_matrix_eu(results_sigma_asc, heading_df_asc)
            df_asc_has.reset_index(inplace=True)
            
            # Ensure incidence angles are in degrees
            if df_desc_has["INC"].mean() < 1.6:
                df_desc_has["INC"] = np.degrees(df_desc_has["INC"])
            if df_asc_has["INC"].mean() < 1.6:
                df_asc_has["INC"] = np.degrees(df_asc_has["INC"])
            
            # Interpolate ascending data to descending grid
            print("\n🔄 Interpolating ascending data to descending grid...")
            cols_to_interpolate = {
                "VLOS": "VLOS_ASC_INTERP",
                "SIGMA_RESIDUALS": "SIGMA_ASC_INTERP",
                "HAS_A_E": "HAS_E_ASC_INTERP",
                "HAS_A_U": "HAS_U_ASC_INTERP"
            }
            
            src_x = df_asc_has["LON"].values
            src_y = df_asc_has["LAT"].values
            target_x = df_desc_has["LON"].values
            target_y = df_desc_has["LAT"].values
            
            df_out = df_desc_has.copy()
            
            for src_col, target_col_name in cols_to_interpolate.items():
                if src_col not in df_asc_has.columns:
                    continue
                
                values_to_interp = df_asc_has[src_col].values
                interpolated_vals, n_nans = self._fast_interpolate(
                    src_x, src_y, values_to_interp, target_x, target_y
                )
                df_out[target_col_name] = interpolated_vals
                if n_nans > 0:
                    print(f"   ✔ Interpolated {src_col} -> {target_col_name} ({n_nans} points beyond threshold remain NaN)")
                else:
                    print(f"   ✔ Interpolated {src_col} -> {target_col_name} (all points interpolated)")
            
            # Temporarily disabled: Get descending color schema from exported CSV if available
            # descending_color_schema = None
            # desc_final_csv = desc_csv.replace('_cr.csv', '.csv')
            # if os.path.exists(desc_final_csv):
            #     try:
            #         df_desc_final = pd.read_csv(desc_final_csv)
            #         if 'COLOR' in df_desc_final.columns:
            #             # Find first non-null COLOR value
            #             for idx in range(len(df_desc_final)):
            #                 color_val = df_desc_final['COLOR'].iloc[idx]
            #                 if pd.notna(color_val) and color_val is not None:
            #                     import ast
            #                     import json
            #                     if isinstance(color_val, str):
            #                         # Try JSON first, then ast.literal_eval
            #                         try:
            #                             descending_color_schema = json.loads(color_val)
            #                         except:
            #                             try:
            #                                 descending_color_schema = ast.literal_eval(color_val)
            #                             except:
            #                                 pass
            #                     else:
            #                         descending_color_schema = color_val
            #                     break
            #     except Exception as e:
            #         print(f"   -> Warning: Could not load color schema: {e}")
            
            # Decompose (output_path already computed above)
            # Note: descending_color_schema is temporarily disabled
            descending_color_schema = None
            final_result = self._decompose_vlos_and_displacement(
                df_desc_has, df_asc_has, df_out, heading_df_desc, output_path, descending_color_schema
            )
            
            print(f"\n✅ 3D decomposition complete: {output_filename}")
            
        except Exception as e:
            import traceback
            print(f"-> Error in 3D decomposition: {e}")
            print(f"-> Traceback: {traceback.format_exc()}")
            # Don't raise - allow processing to continue
    
    def _filter_isolated_points(self, gdf, min_neighbours=5, radius_m=100, forced_column='FORCED'):
        """Filter out PS points that have fewer than min_neighbours within radius_m meters.

        Must be called with a GeoDataFrame in a projected CRS (meters).

        Args:
            gdf: GeoDataFrame in projected CRS
            min_neighbours: Minimum number of neighbours required within the radius (default: 5)
            radius_m: Search radius in meters (default: 100)
            forced_column: If present, rows with this column truthy are never removed (points.csv PS)

        Returns:
            Filtered GeoDataFrame (copy)
        """
        if gdf.crs.is_geographic:
            raise ValueError("GeoDataFrame must be in a projected CRS (meters) for neighbour filtering.")

        coords = np.column_stack([gdf.geometry.x.to_numpy(dtype=np.float64),
                                   gdf.geometry.y.to_numpy(dtype=np.float64)])
        tree = cKDTree(coords)

        # query_ball_point counts include the point itself → subtract 1
        try:
            counts = tree.query_ball_point(coords, r=radius_m, return_length=True)
        except TypeError:
            counts = np.array([len(x) for x in tree.query_ball_point(coords, r=radius_m)])

        mask = (np.asarray(counts) - 1) >= min_neighbours
        if forced_column in gdf.columns:
            forced = gdf[forced_column].fillna(0).to_numpy().astype(bool)
            mask = mask | forced
        n_before = len(gdf)
        n_after = int(mask.sum())
        if n_before > n_after:
            print(f"   -> Filtered {n_before - n_after} isolated points (< {min_neighbours} neighbours within {radius_m} m); {n_after} points remaining")
        else:
            print(f"   -> All {n_before} points pass neighbour filter (≥ {min_neighbours} within {radius_m} m)")
        return gdf[mask].copy()

    def _recompute_velocity(self, df, min_images=12, min_span_years=1, verbose=True):
        """Recompute VLOS velocity (mm/yr) from displacement time-series using auto-selected model.

        Mirrors the model selection used in flow.py _ps_plot_v_dao:
          - n_images >= min_images AND time span >= min_span_years → linear + annual seasonal
          - otherwise                                               → linear only

        Args:
            df: DataFrame with DYYYYMMDD displacement columns (mm) and existing 'VLOS' column
            min_images: Image count threshold for seasonal model (default: 15)
            min_span_years: Time span threshold (years) for seasonal model (default: 0.8)
            verbose: print model choice (set False for ts_smooth auto trials)

        Returns:
            pandas Series with recomputed velocity (mm/yr), same index as df
        """
        d_cols = sorted(
            [c for c in df.columns if isinstance(c, str) and c.startswith('D') and len(c) == 9],
            key=lambda x: x[1:]
        )
        if len(d_cols) < 2:
            if verbose:
                print("   -> Warning: Not enough D columns for velocity recomputation; keeping original VLOS")
            return df['VLOS'].copy()

        dates = pd.to_datetime([c[1:] for c in d_cols], format='%Y%m%d')
        t_years = np.array((dates - dates[0]).days / 365.25, dtype=float)
        t_span = float(t_years[-1] - t_years[0])
        n_images = len(d_cols)

        if n_images >= min_images and t_span >= min_span_years:
            f = 1.0  # annual frequency
            G = np.column_stack([
                t_years,
                np.cos(2 * np.pi * f * t_years),
                np.sin(2 * np.pi * f * t_years),
                np.ones(n_images),
            ])
            if verbose:
                print(f"   -> Recomputing VLOS with seasonal+linear model (n={n_images}, span={t_span:.2f} yr)")
        else:
            G = np.column_stack([t_years, np.ones(n_images)])
            if verbose:
                print(f"   -> Recomputing VLOS with linear model (n={n_images}, span={t_span:.2f} yr)")

        D = df[d_cols].to_numpy(dtype=float)  # (n_ps, n_images)
        velocity = np.full(len(D), np.nan)

        # Fast path: rows without NaN
        has_nan = np.any(np.isnan(D), axis=1)
        if np.any(~has_nan):
            D_clean = D[~has_nan]
            try:
                GtG_inv = np.linalg.inv(G.T @ G)
                m_clean = (GtG_inv @ G.T @ D_clean.T).T  # (n_clean, n_params)
                velocity[~has_nan] = m_clean[:, 0]
            except np.linalg.LinAlgError:
                m_clean = (np.linalg.pinv(G) @ D_clean.T).T
                velocity[~has_nan] = m_clean[:, 0]

        # NaN rows: fill with row-mean then solve in one batch (avoids per-point Python loop)
        if np.any(has_nan):
            n_params = G.shape[1]
            valid_counts = (~np.isnan(D)).sum(axis=1)
            row_means = np.nanmean(D, axis=1, keepdims=True)
            D_filled = np.where(np.isnan(D), row_means, D)
            D_nan_rows = D_filled[has_nan]
            try:
                GtG_inv = np.linalg.inv(G.T @ G)
                m_nan = (GtG_inv @ G.T @ D_nan_rows.T).T
            except np.linalg.LinAlgError:
                m_nan = (np.linalg.pinv(G) @ D_nan_rows.T).T
            velocity[has_nan] = m_nan[:, 0]
            # Null out points with too few valid observations
            velocity[has_nan & (valid_counts < n_params)] = np.nan

        return pd.Series(velocity, index=df.index, name='VLOS')

    def _compute_fit_rmse(self, df, min_images=12, min_span_years=1) -> pd.DataFrame:
        """Compute fit quality metrics per PS point (vectorized).

        Columns returned
        ----------------
        S_LIN    : residual standard error of linear model  = sqrt(RSS_lin  / (n-2))  [mm]
        S_SEAS   : residual standard error of seasonal model= sqrt(RSS_seas / (n-4))  [mm]
                   Accounts for extra degrees of freedom — comparable to S_LIN.
        SEAS_PVAL: F-test p-value for H0: cos/sin coefficients are zero.
                   p < 0.05  → seasonal signal is statistically significant.
                   p >= 0.05 → seasonal may just be noise (don't trust S_SEAS < S_LIN).

        Note: raw RMSE_SEAS < RMSE_LIN is always true by OLS (more params → lower RSS).
        S_SEAS < S_LIN AND SEAS_PVAL < 0.05 together confirm real seasonal signal.
        """
        from scipy.stats import f as _f_dist

        d_cols = sorted(
            [c for c in df.columns if isinstance(c, str) and c.startswith('D') and len(c) == 9],
            key=lambda x: x[1:]
        )
        n_idx = len(df)
        nan_result = pd.DataFrame({
            'S_LIN':     np.full(n_idx, np.nan),
            'S_SEAS':    np.full(n_idx, np.nan),
            'SEAS_PVAL': np.full(n_idx, np.nan),
        }, index=df.index)
        if len(d_cols) < 5:   # need at least n > 4 params for seasonal df
            return nan_result

        dates = pd.to_datetime([c[1:] for c in d_cols], format='%Y%m%d')
        t_years = (dates - dates[0]).days.to_numpy(dtype=np.float64) / 365.25
        t_span = float(t_years[-1])
        n_t = len(d_cols)

        D = df[d_cols].to_numpy(dtype=np.float64)          # (n_ps, n_t)
        D_filled = np.where(np.isnan(D),
                            np.nanmean(D, axis=1, keepdims=True), D)

        # Linear model: G_lin = [t, 1]  (p=2)
        G_lin = np.column_stack([t_years, np.ones(n_t)])
        try:
            c_lin = (np.linalg.inv(G_lin.T @ G_lin) @ G_lin.T @ D_filled.T).T
        except np.linalg.LinAlgError:
            c_lin = (np.linalg.pinv(G_lin) @ D_filled.T).T
        RSS_lin = np.sum((D_filled - (G_lin @ c_lin.T).T) ** 2, axis=1)   # (n_ps,)
        df_lin  = max(n_t - 2, 1)
        s_lin   = np.sqrt(RSS_lin / df_lin)

        if n_t >= min_images and t_span >= min_span_years:
            # Seasonal model: G_seas = [t, cos(2πt), sin(2πt), 1]  (p=4)
            omega = 2.0 * np.pi
            G_seas = np.column_stack([
                t_years,
                np.cos(omega * t_years),
                np.sin(omega * t_years),
                np.ones(n_t),
            ])
            try:
                c_seas = (np.linalg.inv(G_seas.T @ G_seas) @ G_seas.T @ D_filled.T).T
            except np.linalg.LinAlgError:
                c_seas = (np.linalg.pinv(G_seas) @ D_filled.T).T
            RSS_seas = np.sum((D_filled - (G_seas @ c_seas.T).T) ** 2, axis=1)
            df_seas  = max(n_t - 4, 1)
            s_seas   = np.sqrt(RSS_seas / df_seas)

            # F-test: H0: cos+sin coefficients = 0
            # F = ((RSS_lin - RSS_seas) / 2) / (RSS_seas / df_seas)
            df_extra = 2
            with np.errstate(divide='ignore', invalid='ignore'):
                F = ((RSS_lin - RSS_seas) / df_extra) / (RSS_seas / df_seas)
            F = np.where(np.isfinite(F) & (F >= 0), F, 0.0)
            seas_pval = 1.0 - _f_dist.cdf(F, df_extra, df_seas)
        else:
            s_seas    = s_lin.copy()
            seas_pval = np.ones(n_idx)

        return pd.DataFrame({
            'S_LIN':     np.round(s_lin,    4),
            'S_SEAS':    np.round(s_seas,   4),
            'SEAS_PVAL': np.round(seas_pval, 4),
        }, index=df.index)

    def _spatial_std_vlos_mm_yr(
        self,
        ph_mm,
        day_cols_ordered,
        min_images=15,
        min_span_years=0.8,
    ):
        """Std (across PS) of recomputed VLOS in mm/yr; ph_mm columns match day_cols_ordered."""
        ph_mm = np.asarray(ph_mm, dtype=np.float64)
        if ph_mm.ndim != 2 or ph_mm.shape[1] < 2:
            return float("nan")
        if len(day_cols_ordered) != ph_mm.shape[1]:
            return float("nan")
        order = np.argsort(np.array([int(str(x)[1:]) for x in day_cols_ordered], dtype=np.int64))
        cols = [day_cols_ordered[i] for i in order]
        mat = ph_mm[:, order]
        df = pd.DataFrame({c: mat[:, j] for j, c in enumerate(cols)})
        df["VLOS"] = 0.0
        v = self._recompute_velocity(
            df, min_images=min_images, min_span_years=min_span_years, verbose=False
        )
        a = v.to_numpy(dtype=float)
        return float(np.nanstd(a))

    def _auto_select_ts_smooth(
        self,
        ph_mm,
        day_cols,
        target_mm_yr=2.0,
        max_rows=8000,
        candidates=None,
        seed=42,
    ):
        """Pick export smoothing from spatial std of VLOS (mm/yr) across PS.

        - If any candidate has std <= target_mm_yr: choose the one with **largest** std among
          those (weakest smoothing that still meets the ceiling — preserves displacement).
        - Else: choose std **closest** to target_mm_yr (original fallback when all are above).

        Returns:
            (ph_mm_out, mode, sigma_days, sigma_res_days, chosen_std, label_str)
        """
        ph_mm = np.asarray(ph_mm, dtype=np.float64)
        if candidates is None:
            candidates = list(_TS_SMOOTH_AUTO_CANDIDATES)
        n_ps = ph_mm.shape[0]
        rng = np.random.default_rng(seed)
        if n_ps > max_rows:
            idx = rng.choice(n_ps, size=max_rows, replace=False)
            ph_s = ph_mm[idx]
        else:
            ph_s = ph_mm

        scored = []
        for mode, sg, sr in candidates:
            try:
                ph_t = self._apply_ts_smooth_candidate(ph_s, day_cols, mode, sg, sr)
                std_v = self._spatial_std_vlos_mm_yr(ph_t, day_cols)
            except Exception:
                std_v = float("nan")
            scored.append((mode, sg, sr, std_v))

        valid = [(m, sg, sr, s) for m, sg, sr, s in scored if np.isfinite(s) and s <= target_mm_yr]
        if valid:
            # Max std among valid ⇒ least aggressive smoothing; min(std) over-smoothed the series
            best = max(valid, key=lambda x: x[3])
        else:
            finite = [(m, sg, sr, s) for m, sg, sr, s in scored if np.isfinite(s)]
            if not finite:
                return (
                    ph_mm.astype(np.float32),
                    "off",
                    None,
                    None,
                    float("nan"),
                    "auto: no valid candidates",
                )
            best = min(finite, key=lambda x: abs(x[3] - target_mm_yr))

        mode, sg, sr, std_sel = best[0], best[1], best[2], best[3]
        ph_out = self._apply_ts_smooth_candidate(ph_mm, day_cols, mode, sg, sr)
        if mode == "off":
            label = (
                f"auto: off (max std among <= {target_mm_yr} mm/yr; spatial std VLOS={std_sel:.4f})"
            )
        elif mode == "gaussian":
            label = (
                f"auto: gaussian sigma_days={sg} (weakest among <= {target_mm_yr}; "
                f"spatial std VLOS={std_sel:.4f} mm/yr)"
            )
        else:
            label = (
                f"auto: trend_preserving residual_sigma_days={sr} (weakest among <= {target_mm_yr}; "
                f"spatial std VLOS={std_sel:.4f} mm/yr)"
            )
        return ph_out, mode, sg, sr, std_sel, label

    def _process_single_orbit(self, result_folder, orbit_name="ORBIT"):
        """Process a single orbit folder (StaMPS processing and export)."""
        main_folder_name = os.path.basename(os.path.dirname(result_folder))
        print(f"\n-> Processing {orbit_name} result folder: {result_folder}")
        print(f"   Folder name: {main_folder_name}")
            
        if self._is_stamps_complete(result_folder):
            print(f"-> StaMPS processing already complete for {main_folder_name}, skipping...")
            skip_processing = True
        else:
            skip_processing = False
        
        # Determine the correct project_name for this orbit
        # Strip existing _DESC or _ASC suffix from self.project_name to get the base name
        base_project_name = self.project_name
        if base_project_name.endswith("_DESC"):
            base_project_name = base_project_name[:-5]
        elif base_project_name.endswith("_ASC"):
            base_project_name = base_project_name[:-4]

        if orbit_name == "DESCENDING":
            orbit_project_name = f"{base_project_name}_DESC"
        elif orbit_name == "ASCENDING":
            orbit_project_name = f"{base_project_name}_ASC"
        else:
            orbit_project_name = self.project_name
            
        # Save current state to restore after orbit processing
        original_config = self.config
        original_project_name = self.project_name
        original_current_result_base = self.current_result_base

        try:
            # Get the orbit-specific config
            orbit_config = self.config_parser.get_project_config(orbit_project_name)
            
            # Update config for this result folder so run_normal and GIS export use the correct path
            orbit_main_folder = os.path.dirname(result_folder)
            orbit_config["processing_parameters"]["current_result"] = orbit_main_folder
            
            # Temporarily update instance state to this orbit's context
            self.config = orbit_config
            self.project_name = orbit_project_name
            self.current_result_base = self._normalize_to_main_folder(orbit_main_folder)

            # 1. Run StaMPS flow if not already complete
            if not skip_processing:
                print(f"-> Running StaMPS flow for {main_folder_name}...")
                try:
                    # Temporarily save config so run_normal() can read the updated current_result
                    self.config_parser.update_project_config(orbit_project_name, orbit_config)

                    # Run the complete StaMPS workflow using run_normal function
                    run_normal(project_name=orbit_project_name)
                    print(f"-> StaMPS flow completed for {main_folder_name}")
                except Exception as e:
                    print(f"-> Error running StaMPS flow for {main_folder_name}: {e}")
                    raise

            # 2. Export shapefiles for this result folder
            print(f'-> Exporting shapefiles for {main_folder_name}...')
            
            # Use the updated current_result from self.config (which is orbit_main_folder)
            process_dir = os.path.join(orbit_main_folder, "process")
            if not os.path.exists(process_dir):
                print(f"   -> Warning: Process directory not found: {process_dir}")
                return

            patch_paths = [os.path.join(process_dir, f)
                            for f in os.listdir(process_dir)
                            if f.startswith('PATCH_')]
            patch_identifier = [f for f in os.listdir(process_dir)
                                if f.startswith('PATCH_')]

            if not patch_paths or not patch_identifier:
                print(f"   -> Warning: No PATCH folders found in {process_dir}")
                return

            # Load static water mask path once (None if disabled or not found)
            _static_wm_path = self._load_static_water_mask_path()

            for path, identity in zip(patch_paths, patch_identifier):
                try:
                    # Create output folder inside main result folder
                    output_folder = os.path.join(orbit_main_folder, "output")
                    os.makedirs(output_folder, exist_ok=True)

                    shp_filename = os.path.join(output_folder, f"{main_folder_name}_{identity}.shp")
                    vector_shp_path = os.path.join(
                        output_folder, f"{main_folder_name}_{identity}_vector.shp"
                    )

                    if os.path.exists(vector_shp_path) and not getattr(self, 'RENEW', 0):
                        print(f"   -> Export files for {identity} already exist, skipping...")
                        self.csv_files.append(shp_filename)
                        continue

                    print(f"   -> Exporting shapefiles for {identity}...")
                    self.csv_files.append(shp_filename)
                    self.ps_dem_err(identity)
                    self.ps_lonlat_err(identity)
                    self.ps_export_gis(csv_filename, shp_filename, None, None, 'ortho', identity)
                    print(f"   -> Successfully exported CSV for {identity}")
                    # Apply static water mask if configured; downstream steps use masked CSV
                    if _static_wm_path:
                        _masked = self._apply_static_water_mask(csv_filename, _static_wm_path)
                        if _masked:
                            self.csv_files[-1] = _masked
                    # Write ISO 19115 metadata alongside the CSV
                    try:
                        _qs = {}
                        if os.path.exists(shp_filename):
                            _df = _read_export_shp_as_dataframe(shp_filename)
                            _qs["n_points"] = len(_df)
                            if "COHERENCE" in _df.columns:
                                _qs["mean_coherence"] = float(
                                    pd.to_numeric(_df["COHERENCE"], errors="coerce").mean()
                                )
                            if "RMSE_RAW" in _df.columns:
                                _qs["mean_rmse"] = float(
                                    pd.to_numeric(_df["RMSE_RAW"], errors="coerce").mean()
                                )
                            _dcols = sorted(
                                [c for c in _df.columns if c.startswith("D") and len(c) == 9]
                            )
                            if _dcols:
                                _qs["date_min"] = _dcols[0][1:]
                                _qs["date_max"] = _dcols[-1][1:]
                        _in_cfg = {}
                        _in_json = os.path.join(project_path, "in.json")
                        if os.path.exists(_in_json):
                            with open(_in_json) as _f:
                                _in_cfg = json.load(_f)
                        write_metadata(shp_filename, orbit_name, _in_cfg, _qs)
                    except Exception as _meta_err:
                        print(f"   -> Warning: metadata write failed: {_meta_err}")
                except Exception as e:
                    import traceback
                    print(f"   -> Error exporting shapefiles for {identity}: {e}")
                    print(f"   -> Traceback: {traceback.format_exc()}")
                    continue

            print(f"-> Shapefile export completed for {main_folder_name}")

            # Archive settings into output folder
            self._archive_settings_to_output(orbit_main_folder, orbit_project_name, orbit_config)

        except Exception as e:
            import traceback
            print(f"-> Error in _process_single_orbit for {main_folder_name}: {e}")
            print(f"-> Traceback: {traceback.format_exc()}")
            raise
        finally:
            # Restore original instance state
            self.config = original_config
            self.project_name = original_project_name
            self.current_result_base = original_current_result_base
    
    def _archive_settings_to_output(self, orbit_main_folder, orbit_project_name, orbit_config):
        """Copy in.json and direction-specific config snapshot into output/ of the result folder."""
        output_folder = os.path.join(orbit_main_folder, "output")
        if not os.path.exists(output_folder):
            return

        from datetime import datetime
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        dir_suffix = 'des' if orbit_project_name.endswith('_DESC') else 'asc'

        # Copy in.json → in_des.json / in_asc.json
        in_json_src = os.path.join(project_path, 'in.json')
        if os.path.exists(in_json_src):
            shutil.copy2(in_json_src, os.path.join(output_folder, f'in_{dir_suffix}.json'))

        # Save direction-specific config → config_YYYYMMDD_HHMMSS.json
        config_dst = os.path.join(output_folder, f'config_{timestamp}.json')
        try:
            with open(config_dst, 'w') as f:
                json.dump(orbit_config, f, indent=4, default=str)
        except Exception as e:
            print(f"-> Warning: Failed to archive config: {e}")

    def run(self):
        self.csv_files = []
        
        # Check if we are running for a specific orbit or the base project
        # PSDS projects are single-orbit only — skip dual orbit detection
        current_folder_name = os.path.basename(self.current_result_base)
        is_psds = "_PSDS_" in current_folder_name.upper()
        _in_json = os.path.join(project_path, "in.json")
        _in_direction = json.load(open(_in_json)).get("DIRECTION") or None if os.path.exists(_in_json) else None
        is_specific_orbit = self.project_name.endswith("_DESC") or self.project_name.endswith("_ASC") or is_psds or bool(_in_direction)
        
        # Initialize folders
        desc_folder, asc_folder = None, None
        
        if not is_specific_orbit:
            # Base project: try to find and process both orbits (Dual Orbit Mode)
            desc_folder, asc_folder = self._find_latest_result_folders()
            has_dual_orbits = desc_folder is not None and asc_folder is not None
        
            if has_dual_orbits:
                print("\n" + "=" * 80)
                print("DUAL ORBIT MODE DETECTED")
                print("=" * 80)
                print(f"-> DESCENDING orbit: {os.path.basename(desc_folder)}")
                print(f"-> ASCENDING orbit: {os.path.basename(asc_folder)}")
                print("-> Will process both orbits before running 3D decomposition")
                print("=" * 80)
                
                # Process DESCENDING orbit
                desc_raw_folder = os.path.join(desc_folder, "raw")
                desc_processed = False
                if os.path.exists(desc_raw_folder):
                    self._process_single_orbit(desc_raw_folder, "DESCENDING")
                    desc_processed = True
                else:
                    print(f"-> Warning: DESCENDING raw folder not found: {desc_raw_folder}")
                
                # Process ASCENDING orbit
                asc_raw_folder = os.path.join(asc_folder, "raw")
                asc_processed = False
                if os.path.exists(asc_raw_folder):
                    self._process_single_orbit(asc_raw_folder, "ASCENDING")
                    asc_processed = True
                else:
                    print(f"-> Warning: ASCENDING raw folder not found: {asc_raw_folder}")
                
                # Run 3D decomposition after both orbits are complete
                if desc_processed and asc_processed:
                    print("\n-> Both orbits processed successfully, starting 3D decomposition...")
                    self._run_3d_decomposition(desc_folder=desc_folder, asc_folder=asc_folder)
                else:
                    self._run_3d_decomposition(desc_folder=desc_folder if desc_processed else None,
                                              asc_folder=asc_folder if asc_processed else None)
                return self.csv_files
        
        # Context-aware single orbit processing (or orbit-specific project context)
        print(f"\n-> Processing project: {self.project_name}")
        process_okay = 0
        for result_folder in self.result_folders:
            try:
                self._process_single_orbit(result_folder)
                process_okay += 1
            except Exception as e:
                import traceback
                print(f"-> Error processing {result_folder}: {e}")
                print(f"-> Traceback: {traceback.format_exc()}")
                continue
            
        if process_okay == 0:
            print(f"-> No valid result folders found for {self.project_name}")
            return self.csv_files

        # Only run 3D decomposition here if we are the base project
        if not is_specific_orbit:
            self._run_3d_decomposition(desc_folder=desc_folder, asc_folder=asc_folder)
        else:
            print(f"-> Finished orbit-specific processing for {self.project_name}")

        return self.csv_files

if __name__ == "__main__":
    StaMPSEXE(project_name="maychai").run()