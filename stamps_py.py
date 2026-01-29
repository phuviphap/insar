# type: ignore
import json
import os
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

from config.parser import ConfigParser
from modules.python.stamps.flow import run_normal
from modules.python.tomo.ps_parms import Parms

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
        # Go up one level to get the main folder
        if abs_path.endswith(("/raw", "/process")):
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

        if os.path.exists(main_result_path):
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
            raw_folder = self.config['processing_parameters']['current_result'].replace('process', 'raw')

        master_date = os.path.basename(self.config['processing_parameters']['current_result'].replace('/process', '')).split('_')[1]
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

        point_coords = np.array([[geom.x, geom.y] for geom in points_gdf.geometry])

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
        point_coords = np.array([[geom.x, geom.y] for geom in points_gdf.geometry])
        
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


    def extract_seasonal(self, ts_df, min_points=6, season_period_months=3, hampel_window=12, hampel_n_sigma=3, savgol_window=12, savgol_polyorder=2):
        """
        Faster seasonal extraction:
        - Precompute sin/cos basis (with configurable period)
        - Hampel filter for outlier detection
        - Adaptive Savitzky - Golay smoothing for trend
        - Seasonal regression only when valid points >= min_points
        
        Parameters
        ----------
        min_points : int
            Minimum number of points required for seasonal regression (default: 6)
        season_period_months : float
            Seasonal period in months (default: 3)
        hampel_window : int
            Window size for Hampel filter (default: 12)
        hampel_n_sigma : float
            Number of standard deviations for Hampel filter threshold (default: 3)
        savgol_window : int
            Window length for Savitzky-Golay filter (default: 12)
        savgol_polyorder : int
            Polynomial order for Savitzky-Golay filter (default: 2)
        """
        # --- Prepare date/time basis ---
        # Robustly find date columns starting with D, E, or U followed by 8 digits
        date_cols = [c for c in ts_df.columns if len(c) == 9 and c[0] in ['D', 'E', 'U'] and c[1:].isdigit()]
        if not date_cols:
            print("   -> Warning: No date columns found (format [DEU]YYYYMMDD)")
            return pd.DataFrame()
            
        dates = pd.to_datetime([c[1:] for c in date_cols], format='%Y%m%d')
        t_months = (dates - dates.min()).days / 30.437
        n_dates = len(dates)

        # Precompute sin/cos basis with configurable period
        sin_basis = np.sin(2 * np.pi * t_months / season_period_months)
        cos_basis = np.cos(2 * np.pi * t_months / season_period_months)
        A = np.vstack((sin_basis, cos_basis)).T  # (n_dates, 2)

        # --- Initialize result containers ---
        n_rows = len(ts_df)
        trend_arr = np.full((n_rows, n_dates), np.nan)
        seasonal_arr = np.zeros((n_rows, n_dates), dtype=float)
        residual_arr = np.full((n_rows, n_dates), np.nan)
        codes = ts_df['CODE'].values if 'CODE' in ts_df.columns else [None] * n_rows

        # --- Main loop over each time series ---
        for i, (_, row) in enumerate(ts_df.iterrows()):
            disp_raw = row[date_cols].values.astype(float)
            valid = ~np.isnan(disp_raw)

            if valid.sum() < min_points:
                # not enough data
                residual_arr[i, :] = disp_raw
                continue

            # 1. Hampel filter for outlier detection
            disp_hampel, _ = self._hampel_filter(disp_raw, window_size=hampel_window, n_sigma=hampel_n_sigma)

            # 2. Trend using Savitzky-Golay filter
            trend = self._adaptive_savgol(disp_hampel, window_length=savgol_window, polyorder=savgol_polyorder)
            trend_arr[i, :] = trend

            # 3. Detrend (use hampel-filtered data)
            detrended = disp_hampel - trend

            # 4. Harmonic regression (annual)
            valid_idx = np.where(valid)[0]
            if len(valid_idx) >= min_points:
                A_valid = A[valid_idx]
                y_valid = detrended[valid_idx]
                coef, _, _, _ = np.linalg.lstsq(A_valid, y_valid, rcond=None)
                seasonal_arr[i, :] = A @ coef
            else:
                seasonal_arr[i, :] = 0.0

            # 5. Residual (use original data, not filtered)
            residual_arr[i, :] = disp_raw - trend - seasonal_arr[i, :]

        # --- Construct result DataFrame ---
        out = pd.DataFrame({
            'CODE': codes,
            'TREND': list(trend_arr),
            'SEASONAL': list(seasonal_arr),
            'RESIDUAL': list(residual_arr)
        })

        return out

    def update_ts_auto(self, ts_df, result_df, min_improvement=0.05, residual_threshold=0.4, master_date_str="20240515"):
        """
        Ultra-fast version: Auto-updates time-series using trend or trend+seasonal
        based on RMSE improvement and residual contribution percentage.
        Adds VLOS re-estimation logic depending on MODEL_USED.
        """

        ts_df = ts_df.copy()
        # Robustly find date columns starting with D, E, or U followed by 8 digits
        date_cols = [c for c in ts_df.columns if len(c) == 9 and c[0] in ['D', 'E', 'U'] and c[1:].isdigit()]
        if not date_cols:
            print("   -> Warning: No date columns found for update_ts_auto")
            return ts_df
            
        data = ts_df[date_cols].to_numpy(dtype=float)

        # Extract arrays from result_df
        trends = np.vstack(result_df['TREND'].values)
        seasonals = np.vstack(result_df['SEASONAL'].values)
        residuals = np.vstack(result_df['RESIDUAL'].values)

        n_rows, n_dates = data.shape
        model_used = np.empty(n_rows, dtype=object)
        rmse_raw_arr = np.zeros(n_rows)
        rmse_trend_arr = np.zeros(n_rows)
        rmse_trend_seasonal_arr = np.zeros(n_rows)
        residual_ratio_arr = np.zeros(n_rows)
        imp_trend_arr = np.zeros(n_rows)
        imp_trend_seasonal_arr = np.zeros(n_rows)

        # === Phase 1: Update time series based on improvement + residual ratio ===
        # Ensure zero-referencing: models should start at 0 at the first acquisition date
        dates_dt = pd.to_datetime([c[1:] for c in date_cols], format='%Y%m%d')
        # Use simple argmin to find the first chronological date
        master_idx = np.argmin(dates_dt)
        first_date_str = date_cols[master_idx][1:]
        print(f"   -> Zero-referencing time-series models at first date: {first_date_str}")
        
        for i in range(n_rows):
            y = data[i]
            valid = ~np.isnan(y)
            if not np.any(valid):
                model_used[i] = "original"
                continue

            yt = trends[i]
            ys = seasonals[i]
            yr = residuals[i]

            # Zero-reference models at master_idx
            yt_zeroed = yt - yt[master_idx]
            ys_zeroed = ys - ys[master_idx] if not np.all(ys == 0) else ys
            
            y_valid = y[valid]
            yt_valid = yt_zeroed[valid]
            ys_valid = ys_zeroed[valid]
            yr_valid = yr[valid]

            # --- RMSE computation ---
            y_mean = np.nanmean(y_valid)
            rmse_raw = np.sqrt(np.nanmean((y_valid - y_mean) ** 2))
            rmse_trend = np.sqrt(np.nanmean((y_valid - yt_valid) ** 2))
            rmse_trend_seasonal = np.sqrt(np.nanmean((y_valid - (yt_valid + ys_valid)) ** 2))
            rmse_residual = np.sqrt(np.nanmean((yr_valid - np.nanmean(yr_valid)) ** 2))

            rmse_raw_arr[i] = rmse_raw
            rmse_trend_arr[i] = rmse_trend
            rmse_trend_seasonal_arr[i] = rmse_trend_seasonal
            residual_ratio = rmse_residual / rmse_raw if rmse_raw > 0 else np.nan
            residual_ratio_arr[i] = residual_ratio

            # --- Improvement ratios ---
            imp_trend = (rmse_raw - rmse_trend) / rmse_raw if rmse_raw > 0 else 0
            imp_trend_seasonal = (rmse_raw - rmse_trend_seasonal) / rmse_raw if rmse_raw > 0 else 0
            imp_trend_arr[i] = imp_trend
            imp_trend_seasonal_arr[i] = imp_trend_seasonal

            # --- Decision logic ---
            if residual_ratio > residual_threshold:
                model_used[i] = "original"
            elif imp_trend_seasonal > imp_trend and imp_trend_seasonal > min_improvement:
                data[i] = yt_zeroed + ys_zeroed
                model_used[i] = "trend+seasonal"
            elif imp_trend > min_improvement:
                data[i] = yt_zeroed
                model_used[i] = "trend"
            else:
                model_used[i] = "original"

        # === Update DataFrame with decision metrics ===
        ts_df[date_cols] = data
        ts_df["MODEL_USED"] = model_used
        ts_df["RMSE_RAW"] = rmse_raw_arr
        ts_df["RMSE_TREND"] = rmse_trend_arr
        ts_df["RMSE_TREND_SEASONAL"] = rmse_trend_seasonal_arr
        ts_df["IMP_TREND"] = imp_trend_arr
        ts_df["IMP_TREND_SEASONAL"] = imp_trend_seasonal_arr
        ts_df["RESIDUAL_RATIO"] = residual_ratio_arr

        # === Phase 2: Re-estimate VLOS (based on MODEL_USED) ===
        master_date = pd.to_datetime(master_date_str)
        col_dates = [pd.to_datetime(c[1:], errors="coerce") for c in date_cols]
        valid_idx = [i for i, dt in enumerate(col_dates) if pd.notnull(dt)]
        valid_d_cols = [date_cols[i] for i in valid_idx]
        col_dates = [col_dates[i] for i in valid_idx]

        delta_days = np.array([(dt - master_date).days for dt in col_dates])
        delta_years = delta_days / 365.25
        G = np.column_stack([delta_years, np.ones_like(delta_years)])  # (n_dates, 2)
        y_array = ts_df[valid_d_cols].to_numpy()

        vlos_estimates = []
        intercept_estimates = []

        existing_vlos = ts_df["vlos_lsq"] if "vlos_lsq" in ts_df.columns else pd.Series([np.nan] * len(ts_df))
        existing_intercept = ts_df["vlos_lsq_intercept"] if "vlos_lsq_intercept" in ts_df.columns else pd.Series([np.nan] * len(ts_df))

        for i, row in enumerate(y_array):
            mdl = model_used[i].lower() if model_used[i] is not None else "original"
            if mdl == "original":
                vlos_estimates.append(existing_vlos.iloc[i])
                intercept_estimates.append(existing_intercept.iloc[i])
            else:
                mask = ~np.isnan(row)
                if np.sum(mask) >= 2:
                    G_valid = G[mask]
                    y_valid = row[mask]
                    coef, _, _, _ = np.linalg.lstsq(G_valid, y_valid, rcond=None)
                    vlos_estimates.append(coef[0])
                    intercept_estimates.append(coef[1])
                else:
                    vlos_estimates.append(np.nan)
                    intercept_estimates.append(np.nan)

        ts_df["vlos_lsq"] = vlos_estimates
        ts_df["vlos_lsq_intercept"] = intercept_estimates
        ts_df["VLOS_UPDATED"] = np.where(
            ts_df["MODEL_USED"].astype(str).str.lower() == "original",
            ts_df.get("VLOS", ts_df["vlos_lsq"]),  # use original vlos if exists
            ts_df["vlos_lsq"]                     # use re-estimated one
        )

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

    def ps_export_gis(self, csv_filename, shapefile_name, lon_rg=None, lat_rg=None, ortho=None, identity=None):
        # Extract output directory from csv_filename path
        output_dir = os.path.dirname(csv_filename)
        temp_geom_dir = os.path.join(output_dir, "temp_geom")
        if not os.path.exists(temp_geom_dir):
            os.makedirs(temp_geom_dir)
        # Load necessary data
        ph_disp = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step7/ps_plot_v-dao.mat'))['ph_disp'].flatten()
        ts_data = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step7/ps_plot_ts_v-dao.mat'))
        ph_mm = ts_data['ph_mm']
        ps2_data = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], "process", identity, 'step4/ps2.mat'))
        lonlat = ps2_data['lonlat']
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
        
        # Filter data based on region of interest
        if lon_rg and lat_rg:
            mask = (lonlat[:, 0] >= min(lon_rg)) & (lonlat[:, 0] <= max(lon_rg)) & \
                (lonlat[:, 1] >= min(lat_rg)) & (lonlat[:, 1] <= max(lat_rg))
        else:
            mask = np.ones(lonlat.shape[0], dtype=bool)
        
        xy = xy[mask]
        lonlat = lonlat[mask]
        lonlat_err = self.lonlat_err[mask]
        hgt = hgt[mask]
        dem_err = self.dem_err[mask]
        coh_ps = coh_ps[mask]
        ph_disp = ph_disp[mask]
        ph_mm = ph_mm[mask]
        inc = inc[mask]

        if ortho is not None and ortho == 'ortho':
            lonlat = lonlat - lonlat_err
            hgt = hgt + dem_err.T
        
        # Format data
        ids = [f'PS_{int(x)}' for x in xy[:, 0]]
        lon = [round(float(x), 8) for x in lonlat[:, 0]]
        lat = [round(float(x), 8) for x in lonlat[:, 1]]
        hgt = [round(float(x), 8) for x in hgt.flatten()]
        coh = [round(float(x), 8) for x in coh_ps]
        vlos = [round(float(x), 8) for x in ph_disp]
        inc = [round(float(x), 8) for x in inc]  # Incidence angle in degrees
        
        # Load days from RSLC
        rslc_folder = os.path.join(self.config["processing_parameters"]["current_result"], "raw", 'rslc')
        rslc_files = [f for f in os.listdir(rslc_folder) if f.endswith('.rslc')]
        days = [f'D{f.split(".")[0]}' for f in sorted(rslc_files)]
        d_mm0 = ph_mm - ph_mm[:, [0]]  # First measurement as reference
        d_mm = d_mm0.tolist()

        # Create DataFrame
        header = ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'VLOS', 'INC'] + days
        data = list(zip(ids, lon, lat, hgt, coh, vlos, inc, *zip(*d_mm)))
        
        # Verify length match again just to be safe
        if len(header) != len(data[0]):
             print(f"   -> Error: Header length {len(header)} != Data row length {len(data[0])}")
             # Force match
             header = header[:len(data[0])]
             
        gis_data = pd.DataFrame(data, columns=header)
        gis_data = gis_data[['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'VLOS', 'INC'] + list(sorted(days, key=lambda x: int(x[1:])))]
        gis_data = gis_data.dropna(subset=["LON", "LAT"])
        # Drop rows where all values from column 6 onwards are zero
        cols_to_check = gis_data.columns[6:]  # Get columns from VLOS onwards
        mask = ~(gis_data[cols_to_check] == 0).all(axis=1)  # Create mask where not all values are 0
        gis_data = gis_data[mask]  # Apply mask to keep only rows with some non-zero values
        
        # Drop duplicate points based on LON and LAT (keep first occurrence)
        n_before = len(gis_data)
        gis_data = gis_data.drop_duplicates(subset=['LON', 'LAT'], keep='first')
        n_after = len(gis_data)
        if n_before > n_after:
            print(f"   -> Dropped {n_before - n_after} duplicate points (same LON/LAT)")
        
        # Keep only required columns: CODE, LON, LAT, HEIGHT, COHERENCE, INC, VLOS, DYYYYMMDD
        required_cols = ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'INC', 'VLOS']
        d_cols = [c for c in gis_data.columns if c.startswith('D') and len(c) == 9]
        cols_to_keep = [col for col in required_cols if col in gis_data.columns] + d_cols
        gis_data = gis_data[cols_to_keep]
        
        gis_data.to_csv(csv_filename, index=False) # need to save file for CRLink
        coordinates = gpd.GeoSeries([Point(float(lon[i]), float(lat[i])) for i in range(len(lon))])
        gdf = gpd.GeoDataFrame(gis_data, geometry=coordinates, crs="EPSG:4326")
        gdf = gdf.dropna(subset=["LON", "LAT"])
        temp_shp_path = os.path.join(temp_geom_dir, 'temp_cr.shp')
        gdf.to_file(temp_shp_path, driver='ESRI Shapefile')

        # Snap points to 10m grid while preserving original point count
        print("   -> Snapping points to 10m grid...")
        gdf = gpd.read_file(temp_shp_path)  # or create it manually
        gdf = gdf.set_crs(4326)
        if gdf.crs.is_geographic:
            gdf = gdf.to_crs(epsg=32648)
        
        # Snap points to grid - set aggregate_overlaps=False to preserve original count
        interpolated_data = self.snap_points_to_grid(gdf, pixel_size=10, aggregate_overlaps=False)
        
        # Ensure proper coordinate conversion back to WGS84
        interpolated_data = interpolated_data.to_crs(epsg=4326)
        interpolated_data = interpolated_data.dropna(subset=['VLOS'])
        
        # Update LON and LAT columns with the new coordinates
        interpolated_data['LON'] = None
        interpolated_data['LAT'] = None
        interpolated_data['LON'] = interpolated_data.geometry.x
        interpolated_data['LAT'] = interpolated_data.geometry.y
        
        # Drop duplicate points based on LON and LAT (keep first occurrence)
        n_before = len(interpolated_data)
        interpolated_data = interpolated_data.drop_duplicates(subset=['LON', 'LAT'], keep='first')
        n_after = len(interpolated_data)
        if n_before > n_after:
            print(f"   -> Dropped {n_before - n_after} duplicate points after snapping (same LON/LAT)")
        
        # Generate unique PS codes
        interpolated_data["CODE"] = [f"PS_{i}" for i in range(len(interpolated_data))]
        
        # Keep only required columns: CODE, LON, LAT, HEIGHT, COHERENCE, INC, VLOS, DYYYYMMDD
        required_cols = ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'INC', 'VLOS']
        d_cols = [c for c in interpolated_data.columns if c.startswith('D') and len(c) == 9]
        cols_to_keep = [col for col in required_cols if col in interpolated_data.columns] + d_cols
        interpolated_data_for_csv = interpolated_data[cols_to_keep].copy()
        interpolated_data_for_csv.to_csv(f"{csv_filename.replace('_cr.csv', '_interpolated.csv')}", index=False)

        # Update VLOS column with the new VLOS values
        print("   -> Extracting time-series components...")
        season_df = self.extract_seasonal(interpolated_data)
        print("   -> Updating time-series...")
        interpolated_data = self.update_ts_auto(interpolated_data, season_df, residual_threshold=0.0, master_date_str=os.path.basename(self.current_result_base).split('_')[1])
        # Re-subtract the first date column (re-reference) for all D* columns
        d_cols = [c for c in interpolated_data.columns if isinstance(c, str) and c.startswith('D')]
        if d_cols:
            first_col = sorted(d_cols, key=lambda x: int(x[1:]))[0]
            first_vals = interpolated_data[first_col].values
            for c in d_cols:
                interpolated_data[c] = interpolated_data[c] - first_vals
        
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
        
        # Save CSV with scalar values (before vector conversion) for QGIS time-series plotting
        print("   -> Saving CSV with scalar values for GIS plotting...")
        scalar_csv_path = csv_filename.replace('_cr', '')
        # Create a copy for scalar CSV with SIGMA_RESIDUALS (remove temporary _SIGMA_RESIDUALS)
        interpolated_data_scalar_for_csv = interpolated_data.copy()
        if '_SIGMA_RESIDUALS' in interpolated_data_scalar_for_csv.columns:
            interpolated_data_scalar_for_csv['SIGMA_RESIDUALS'] = interpolated_data_scalar_for_csv['_SIGMA_RESIDUALS']
            # Remove temporary column before saving scalar CSV
            interpolated_data_scalar_for_csv = interpolated_data_scalar_for_csv.drop(columns=['_SIGMA_RESIDUALS'])
        gis_data_scalar = pd.DataFrame(interpolated_data_scalar_for_csv.drop(columns=["geometry"]))
        
        # Keep only required columns: CODE, LON, LAT, HEIGHT, COHERENCE, INC, VLOS, VLOS_UPDATED, DYYYYMMDD
        required_cols = ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'INC', 'VLOS', 'VLOS_UPDATED']
        d_cols = [c for c in gis_data_scalar.columns if c.startswith('D') and len(c) == 9]
        cols_to_keep = [col for col in required_cols if col in gis_data_scalar.columns] + d_cols
        gis_data_scalar = gis_data_scalar[cols_to_keep]
        
        gis_data_scalar.to_csv(scalar_csv_path, index=False)
        print(f"   -> Scalar CSV saved to {scalar_csv_path}")
        
        # Save shapefile with scalar values (before vector conversion)
        print("   -> Saving shapefile with scalar values...")
        interpolated_data_scalar = interpolated_data.copy()
        interpolated_data_scalar = interpolated_data_scalar.to_crs(epsg=4326)
        # Create a copy without COLOR for shapefile (shapefiles don't support complex types well)
        # Temporarily disabled: COLOR column is not created anymore
        # interpolated_data_scalar_shp = interpolated_data_scalar.drop(columns=["COLOR"]).copy()
        interpolated_data_scalar_shp = interpolated_data_scalar.copy()
        interpolated_data_scalar_shp.geometry = [Point(x, y) for x, y in zip(interpolated_data_scalar['LON'], interpolated_data_scalar['LAT'])]
        interpolated_data_scalar_shp.drop(columns=["LON", "LAT"], inplace=True)
        interpolated_data_scalar_shp.to_file(shapefile_name, driver='ESRI Shapefile')
        print(f"   -> Scalar shapefile saved to {shapefile_name}")
        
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
        
        # Convert VLOS_UPDATED to vector format [vlos_updated_value, NaN, NaN, NaN]
        if 'VLOS_UPDATED' in interpolated_data.columns:
            vlos_updated_values = interpolated_data['VLOS_UPDATED'].apply(extract_scalar_value)
            interpolated_data['VLOS_UPDATED'] = [[v, np.nan, np.nan, np.nan] for v in vlos_updated_values]
        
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
        
        # Remove temporary sigma column
        if '_SIGMA_RESIDUALS' in interpolated_data.columns:
            interpolated_data.drop(columns=['_SIGMA_RESIDUALS'], inplace=True)
        
        # Save CSV with vector format (for consistency with 3D decomposition)
        print("   -> Saving CSV with vector format...")
        vector_csv_path = csv_filename.replace('_cr', '_vector')
        gis_data = pd.DataFrame(interpolated_data.drop(columns=["geometry"]))
        
        # Keep only required columns: CODE, LON, LAT, HEIGHT, COHERENCE, INC, VLOS, VLOS_UPDATED, DYYYYMMDD
        required_cols = ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'INC', 'VLOS', 'VLOS_UPDATED']
        d_cols = [c for c in gis_data.columns if c.startswith('D') and len(c) == 9]
        cols_to_keep = [col for col in required_cols if col in gis_data.columns] + d_cols
        gis_data = gis_data[cols_to_keep]
        
        gis_data.to_csv(vector_csv_path, index=False)
        print(f"   -> Vector CSV saved to {vector_csv_path}")
        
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
        
        # Pattern: INSAR_YYYYMMDD_<anything>_v<number>
        pattern = re.compile(
            r"INSAR_(\d{8})_.*_v(\d+)$",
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
        """Extract scalar value from vector column (handles both list/tuple and string formats)."""
        result = []
        for val in series:
            if isinstance(val, (list, tuple)) and len(val) > index:
                result.append(float(val[index]))
            elif isinstance(val, str) and val.startswith('['):
                try:
                    import ast
                    parsed = ast.literal_eval(val)
                    if isinstance(parsed, (list, tuple)) and len(parsed) > index:
                        result.append(float(parsed[index]))
                    else:
                        result.append(float(val) if not np.isnan(float(val)) else np.nan)
                except:
                    try:
                        result.append(float(val))
                    except:
                        result.append(np.nan)
            else:
                try:
                    result.append(float(val))
                except:
                    result.append(np.nan)
        return np.array(result)
    
    def _compute_ps_residuals(self, df, time_years, verbose=True):
        """Fast, vectorized computation of PS residuals."""
        if verbose:
            print("=" * 80)
            print("FAST residual computation (vectorized)")
            print("=" * 80)
        
        time_years = np.asarray(time_years, dtype=float)
        static_cols = ['CODE', 'LON', 'LAT', 'VLOS', 'INC', 'HEIGHT', 'COHERENCE']
        time_cols = [c for c in df.columns if c.startswith('D')]
        
        if len(time_cols) != len(time_years):
            raise ValueError("time_years length mismatch")
        
        D = df[time_cols].to_numpy(dtype=float)
        # Extract scalar VLOS (first element if vector, otherwise use as-is)
        V = self._extract_scalar_from_vector(df['VLOS'], index=0)[:, None]
        t = time_years[None, :]
        
        N, T = D.shape
        
        t_mean = t.mean()
        d_mean = D.mean(axis=1)
        denom = ((t - t_mean) ** 2).sum()
        slope = ((t - t_mean) * (D - d_mean[:, None])).sum(axis=1) / denom
        intercept = d_mean - slope * t_mean
        
        D_model = V * t + intercept[:, None]
        E = D - D_model
        
        ss_tot = ((D - d_mean[:, None]) ** 2).sum(axis=1)
        ss_res = ((D - (slope[:, None] * t + intercept[:, None])) ** 2).sum(axis=1)
        r_squared = 1.0 - ss_res / ss_tot
        velocity_std_err = np.sqrt(ss_res / (T - 2) / denom)
        mean_residual_mag = np.mean(np.abs(E), axis=1)
        
        result = df[static_cols].copy()
        result['REGRESSED_INTERCEPT_b'] = intercept
        # Store scalar VLOS (extract first element if vector)
        vlos_scalar = self._extract_scalar_from_vector(df['VLOS'], index=0)
        result['VLOS_USED_FOR_EPSILON'] = vlos_scalar
        result['R_SQUARED_OF_FIT'] = r_squared
        result['VELOCITY_STD_ERR'] = velocity_std_err
        result['MEAN_RESIDUAL_MAG'] = mean_residual_mag
        
        for i, col in enumerate(time_cols):
            result['E' + col[1:]] = E[:, i]
        
        if verbose:
            print(f"✅ Processed {N} PS points × {T} epochs (vectorized)")
        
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
        """Interpolate values from source grid to target grid.
        
        Uses:
        - Linear interpolation (Delaunay triangulation) for points inside convex hull
        - Inverse Distance Weighting (IDW) for edge points with distance threshold
        - Points beyond threshold remain NaN (excluded from decomposition)
        
        Parameters
        ----------
        src_x, src_y : array-like
            Source grid coordinates (longitude, latitude)
        src_v : array-like
            Source values to interpolate
        target_x, target_y : array-like
            Target grid coordinates
        max_distance_km : float, optional
            Maximum distance (in km) for IDW interpolation at edges. Default: 5.0 km
        power : float, optional
            Power parameter for IDW (higher = more weight to closer points). Default: 2
        
        Returns
        -------
        result : ndarray
            Interpolated values on target grid
        n_nans : int
            Number of points that remain NaN (beyond threshold)
        """
        points_src = list(zip(src_x, src_y))
        
        # Step 1: Linear interpolation (high accuracy inside convex hull)
        lin_interp = LinearNDInterpolator(points_src, src_v)
        result = lin_interp(target_x, target_y)
        
        # Step 2: Handle edge points (NaNs) with IDW
        nan_mask = np.isnan(result)
        n_nans_before = np.sum(nan_mask)
        
        if n_nans_before > 0:
            # Convert lat/lon to approximate km for distance calculation
            # 1 degree lat ≈ 111 km, 1 degree lon ≈ 111 km * cos(lat)
            from scipy.spatial.distance import cdist
            
            # Use approximate km conversion (good enough for distance threshold)
            # For more accuracy, could use geopy or similar, but this is faster
            src_coords_km = np.column_stack([
                src_y * 111.0,  # latitude to km
                src_x * 111.0 * np.cos(np.radians(np.mean(src_y)))  # longitude to km
            ])
            target_coords_km = np.column_stack([
                target_y[nan_mask] * 111.0,
                target_x[nan_mask] * 111.0 * np.cos(np.radians(np.mean(target_y[nan_mask])))
            ])
            
            # Calculate distances from each NaN point to all source points
            distances = cdist(target_coords_km, src_coords_km)  # shape: (n_nans, n_src)
            
            # Apply IDW for points within threshold
            max_distance_km_val = max_distance_km
            for i, (tgt_idx, dist_row) in enumerate(zip(np.where(nan_mask)[0], distances)):
                # Find source points within threshold
                within_threshold = dist_row < max_distance_km_val
                
                if np.any(within_threshold):
                    # Get distances and values for points within threshold
                    valid_distances = dist_row[within_threshold]
                    valid_values = src_v[within_threshold]
                    
                    # Avoid division by zero (if distance is exactly 0, use that value)
                    zero_dist_mask = valid_distances < 1e-6
                    if np.any(zero_dist_mask):
                        result[tgt_idx] = valid_values[zero_dist_mask][0]
                    else:
                        # IDW: weighted average where weight = 1 / distance^power
                        weights = 1.0 / (valid_distances ** power)
                        result[tgt_idx] = np.average(valid_values, weights=weights)
                # else: remains NaN (beyond threshold)
        
        n_nans_after = np.sum(np.isnan(result))
        
        return result, n_nans_after
    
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
        print("\n🧮 Decomposing displacement residuals...")
        
        e_cols_desc = [c for c in df_desc.columns if c.startswith("E")]
        e_cols_asc = [c for c in df_asc.columns if c.startswith("E")]
        
        lon_asc, lat_asc = df_asc["LON"].values, df_asc["LAT"].values
        lon_desc, lat_desc = df_desc["LON"].values, df_desc["LAT"].values
        pts_asc = np.column_stack([lon_asc, lat_asc])
        
        for col_d in e_cols_desc:
            date = col_d[1:]
            col_a = min(e_cols_asc, key=lambda c: abs(
                pd.to_datetime(c[1:], format='%Y%m%d', errors='coerce') - pd.to_datetime(date, format='%Y%m%d', errors='coerce')
            ))
            
            u_desc = df_desc[col_d].values
            u_asc = df_asc[col_a].values
            
            # Use the same interpolation approach as _fast_interpolate
            # First try linear interpolation
            lin = LinearNDInterpolator(pts_asc, u_asc)
            u_asc_i = lin(lon_desc, lat_desc)
            
            # Fill edge points with IDW (same approach as _fast_interpolate)
            nan = np.isnan(u_asc_i)
            if nan.any():
                from scipy.spatial.distance import cdist
                
                # Convert to approximate km
                src_coords_km = np.column_stack([
                    lat_asc * 111.0,
                    lon_asc * 111.0 * np.cos(np.radians(np.mean(lat_asc)))
                ])
                target_coords_km = np.column_stack([
                    lat_desc[nan] * 111.0,
                    lon_desc[nan] * 111.0 * np.cos(np.radians(np.mean(lat_desc[nan])))
                ])
                
                distances = cdist(target_coords_km, src_coords_km)
                max_distance_km = 5.0
                power = 2
                
                for i, (tgt_idx, dist_row) in enumerate(zip(np.where(nan)[0], distances)):
                    within_threshold = dist_row < max_distance_km
                    if np.any(within_threshold):
                        valid_distances = dist_row[within_threshold]
                        valid_values = u_asc[within_threshold]
                        
                        zero_dist_mask = valid_distances < 1e-6
                        if np.any(zero_dist_mask):
                            u_asc_i[tgt_idx] = valid_values[zero_dist_mask][0]
                        else:
                            weights = 1.0 / (valid_distances ** power)
                            u_asc_i[tgt_idx] = np.average(valid_values, weights=weights)
                # Points beyond threshold remain NaN
            
            # Global value is the DESCENDING value (ASCENDING already interpolated to DESCENDING grid)
            d_global = u_desc.copy()
            
            V1d = A1_E*w1*u_asc_i + A2_E*w2*u_desc
            V2d = A1_U*w1*u_asc_i + A2_U*w2*u_desc
            
            dE = np.full_like(d_global, np.nan)
            dU = np.full_like(d_global, np.nan)
            dN = np.full_like(d_global, np.nan)
            
            dE[valid] = (M22[valid]*V1d[valid] - M12[valid]*V2d[valid]) / Det[valid]
            dU[valid] = (-M12[valid]*V1d[valid] + M11[valid]*V2d[valid]) / Det[valid]
            
            # Calculate errors for each component from covariance matrix
            errE = np.full_like(dE, np.nan)
            errU = np.full_like(dU, np.nan)
            errN = np.full_like(dE, np.nan)
            # Error for East component: sqrt(M22 / Det)
            errE[valid] = np.sqrt(M22[valid] / Det[valid])
            # Error for Up component: sqrt(M11 / Det)
            errU[valid] = np.sqrt(M11[valid] / Det[valid])
            # Error for North component: NaN (not decomposed)
            # Global error is sigma_residual of DESCENDING
            err_global = s2.copy()
            
            df_desc[f"D{date}"] = [
                [d_global[i], dE[i], dN[i], dU[i], err_global[i], errE[i], errN[i], errU[i]]
                for i in range(len(df_desc))
            ]
            
            df_desc.drop(columns=[col_d], inplace=True)
            print(f"   ✔ {date}: decomposed")
        
        return self._finalize_3d_results(df_desc, output_path, descending_color_schema)

    def _finalize_3d_results(self, df_3d, output_path, descending_color_schema=None):
        """Finalize 3D decomposition: apply time-series refinement and zero-referencing."""
        # Apply time-series decomposition (Trend + Seasonal)
        print("\n🧮 Applying time-series decomposition to 3D result...")
        df_3d = self._apply_ts_decomposition_to_3d(df_3d, descending_color_schema)
        
        # Final Zero-Referencing Pass: ensure all components (Global, East, Up) start at zero
        print("\n🧮 Enforcing zero-referencing at first acquisition date...")
        d_cols = sorted([c for c in df_3d.columns if c.startswith('D') and len(c) == 9], key=lambda x: int(x[1:]))
        if d_cols:
            first_col = d_cols[0]
            # Extract first image values
            first_vals = df_3d[first_col].tolist()
            
            for col in d_cols:
                updated_col = []
                for i, val in enumerate(df_3d[col]):
                    # val and first_val are vectors: [d_global, dE, dN, dU, err_global, errE, errN, errU]
                    f_v = first_val = first_vals[i]
                    
                    # Handle string-formatted vectors if loading from existing CSV
                    if isinstance(val, str) and val.startswith('['):
                        try:
                            import ast
                            val = ast.literal_eval(val)
                        except: pass
                    if isinstance(f_v, str) and f_v.startswith('['):
                        try:
                            import ast
                            f_v = ast.literal_eval(f_v)
                        except: pass

                    if isinstance(val, (list, tuple)) and isinstance(f_v, (list, tuple)):
                        new_val = list(val)
                        # Zero-reference first 4 components: Global, East, North, Up
                        for j in range(4):
                            if not np.isnan(new_val[j]) and not np.isnan(f_v[j]):
                                new_val[j] -= f_v[j]
                        updated_col.append(new_val)
                    else:
                        updated_col.append(val)
                df_3d[col] = updated_col
            print(f"   ✔ All components zero-referenced at {first_col[1:]}")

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
    
    def _extract_vector_component(self, series, index):
        """Extract component from vector column (handles both list/tuple and string formats)."""
        result = []
        for val in series:
            if isinstance(val, (list, tuple)) and len(val) > index:
                result.append(val[index])
            elif isinstance(val, str) and val.startswith('['):
                try:
                    import ast
                    parsed = ast.literal_eval(val)
                    if isinstance(parsed, (list, tuple)) and len(parsed) > index:
                        result.append(parsed[index])
                    else:
                        result.append(np.nan)
                except:
                    result.append(np.nan)
            else:
                result.append(np.nan)
        return result
    
    def _apply_ts_decomposition_to_3d(self, df_3d, descending_color_schema=None):
        """Apply time-series decomposition to 3D decomposition result and apply color schema.
        
        Parameters
        ----------
        df_3d : pd.DataFrame
            3D decomposition result DataFrame
        descending_color_schema : dict, optional
            Color schema from descending orbit CSV COLOR column (already computed during export)
        """
        # Extract D columns (displacement time series)
        d_cols = [c for c in df_3d.columns if c.startswith('D') and len(c) == 9]  # DYYYYMMDD format
        
        if not d_cols:
            print("   -> Warning: No displacement columns found for time-series decomposition")
            return df_3d
        
        # Extract East and Up components from vector columns
        # D columns are vectors: [d_global, dE, dN, dU, err_global, errE, errN, errU]
        # VLOS is also vector: [vlos_global, vE, vN, vU]
        east_cols = {}
        up_cols = {}
        
        for col in d_cols:
            # Extract East (index 1) and Up (index 3) components from vector
            east_vals = self._extract_vector_component(df_3d[col], index=1)  # dE
            up_vals = self._extract_vector_component(df_3d[col], index=3)     # dU
            east_cols[f'E{col[1:]}'] = east_vals
            up_cols[f'U{col[1:]}'] = up_vals
        
        # Create temporary DataFrames for time-series decomposition
        df_east = df_3d[['CODE', 'LON', 'LAT']].copy()
        df_up = df_3d[['CODE', 'LON', 'LAT']].copy()
        
        for col_name, values in east_cols.items():
            df_east[col_name] = values
        for col_name, values in up_cols.items():
            df_up[col_name] = values
        
        # Apply time-series decomposition to East component
        print("   -> Extracting seasonal components for East component...")
        try:
            season_df_east = self.extract_seasonal(df_east)
            df_east = self.update_ts_auto(df_east, season_df_east, residual_threshold=0.0, 
                                         master_date_str=sorted(d_cols, key=lambda x: int(x[1:]))[0][1:9])
            
            # Update D columns with decomposed East values
            for col in d_cols:
                date = col[1:]
                east_col = f'E{date}'
                if east_col in df_east.columns:
                    # Update the East component (index 1) in the vector
                    updated_vectors = []
                    for i, val in enumerate(df_3d[col]):
                        if isinstance(val, (list, tuple)) and len(val) >= 4:
                            new_val = list(val)
                            new_val[1] = df_east[east_col].iloc[i]  # Update dE
                            updated_vectors.append(new_val)
                        elif isinstance(val, str) and val.startswith('['):
                            try:
                                import ast
                                parsed = ast.literal_eval(val)
                                if isinstance(parsed, (list, tuple)) and len(parsed) >= 4:
                                    new_val = list(parsed)
                                    new_val[1] = df_east[east_col].iloc[i]
                                    updated_vectors.append(new_val)
                                else:
                                    updated_vectors.append(val)
                            except:
                                updated_vectors.append(val)
                        else:
                            updated_vectors.append(val)
                    df_3d[col] = updated_vectors
            print("   -> ✅ East component time-series decomposition complete")
        except Exception as e:
            print(f"   -> Warning: Could not apply time-series decomposition to East component: {e}")
        
        # Apply time-series decomposition to Up component
        print("   -> Extracting seasonal components for Up component...")
        try:
            season_df_up = self.extract_seasonal(df_up)
            df_up = self.update_ts_auto(df_up, season_df_up, residual_threshold=0.0, 
                                        master_date_str=sorted(d_cols, key=lambda x: int(x[1:]))[0][1:9])
            
            # Update D columns with decomposed Up values
            for col in d_cols:
                date = col[1:]
                up_col = f'U{date}'
                if up_col in df_up.columns:
                    # Update the Up component (index 3) in the vector
                    updated_vectors = []
                    for i, val in enumerate(df_3d[col]):
                        if isinstance(val, (list, tuple)) and len(val) >= 4:
                            new_val = list(val)
                            new_val[3] = df_up[up_col].iloc[i]  # Update dU
                            updated_vectors.append(new_val)
                        elif isinstance(val, str) and val.startswith('['):
                            try:
                                import ast
                                parsed = ast.literal_eval(val)
                                if isinstance(parsed, (list, tuple)) and len(parsed) >= 4:
                                    new_val = list(parsed)
                                    new_val[3] = df_up[up_col].iloc[i]
                                    updated_vectors.append(new_val)
                                else:
                                    updated_vectors.append(val)
                            except:
                                updated_vectors.append(val)
                        else:
                            updated_vectors.append(val)
                    df_3d[col] = updated_vectors
            print("   -> ✅ Up component time-series decomposition complete")
        except Exception as e:
            print(f"   -> Warning: Could not apply time-series decomposition to Up component: {e}")
        
        # Temporarily disabled: Use descending color schema from COLOR column (already computed during export)
        # if descending_color_schema is not None:
        #     # Use the color schema directly from descending result COLOR column
        #     legend_values = descending_color_schema
        # else:
        #     # Fallback: if color schema not found, create a simple default one
        #     print("   -> Warning: Color schema not found in descending result, using default")
        #     legend_values = {"legend_settings": [{"upper_threshold": 0, "color": "#000000"}]}
        #
        # # Add COLOR column to result
        # df_3d["COLOR"] = None
        # df_3d.at[0, "COLOR"] = legend_values
        
        print("   ✅ Time-series decomposition (East and Up) complete")
        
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
            
            desc_csv_files = [f for f in os.listdir(desc_output) if f.endswith('_cr.csv')]
            asc_csv_files = [f for f in os.listdir(asc_output) if f.endswith('_cr.csv')]
            
            if not desc_csv_files or not asc_csv_files:
                print("-> Skipping 3D decomposition: No CSV files found")
                return
            
            # Temporarily disabled: Check for final CSV files (with color schema) - optional, only needed for color schema
            # desc_final_csv_files = [f for f in os.listdir(desc_output) if f.endswith('.csv') and not f.endswith('_cr.csv') and not f.endswith('_vector.csv')]
            # asc_final_csv_files = [f for f in os.listdir(asc_output) if f.endswith('.csv') and not f.endswith('_cr.csv') and not f.endswith('_vector.csv')]
            #
            # if not desc_final_csv_files or not asc_final_csv_files:
            #     print("-> Warning: Final CSV files (with color schema) not found - proceeding without color schema")
            
            # Use first CSV file from each (or match by patch name if possible)
            desc_csv = os.path.join(desc_output, desc_csv_files[0])
            asc_csv = os.path.join(asc_output, asc_csv_files[0])
            
            print(f"-> Loading DESCENDING CSV: {os.path.basename(desc_csv)}")
            print(f"-> Loading ASCENDING CSV: {os.path.basename(asc_csv)}")
            
            df_desc = pd.read_csv(desc_csv)
            df_asc = pd.read_csv(asc_csv)
            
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

            # 2. Export CSV data and Shapefiles for this result folder
            print(f'-> Exporting CSV data and Shapefiles for {main_folder_name}...')
            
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

            for path, identity in zip(patch_paths, patch_identifier):
                try:
                    # Create output folder inside main result folder
                    output_folder = os.path.join(orbit_main_folder, "output")
                    os.makedirs(output_folder, exist_ok=True)

                    csv_filename = os.path.join(output_folder, f"{main_folder_name}_{identity}_cr.csv")
                    shp_filename = os.path.join(output_folder, f"{main_folder_name}_{identity}.shp")
                    vector_filename = os.path.join(output_folder, f"{main_folder_name}_{identity}_vector.csv")
                    
                    # Skip export if _vector.csv already exists
                    if os.path.exists(vector_filename):
                        print(f"   -> Vector CSV exists: {os.path.basename(vector_filename)}, skipping GIS export for {identity}...")
                        if os.path.exists(csv_filename):
                            self.csv_files.append(csv_filename)
                        continue
                    
                    print(f"   -> Exporting CSV for {identity}...")
                    self.csv_files.append(csv_filename)
                    self.ps_dem_err(identity)
                    self.ps_lonlat_err(identity)
                    self.ps_export_gis(csv_filename, shp_filename, None, None, 'ortho', identity)
                    print(f"   -> Successfully exported CSV for {identity}")
                except Exception as e:
                    import traceback
                    print(f"   -> Error exporting CSV for {identity}: {e}")
                    print(f"   -> Traceback: {traceback.format_exc()}")
                    continue

            print(f"-> CSV and Shapefile export completed for {main_folder_name}")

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
    
    def run(self):
        self.csv_files = []
        
        # Check if we are running for a specific orbit or the base project
        is_specific_orbit = self.project_name.endswith("_DESC") or self.project_name.endswith("_ASC")
        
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