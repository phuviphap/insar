# type: ignore
import json
import os
import sys
import warnings

from scipy import linalg
from scipy.interpolate import CubicSpline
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

    def _hampel_filter(self, ts, window_size=3, n_sigma=3):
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

    def _adaptive_savgol(self, y):
        """Adaptive Savitzky - Golay smoothing with segment handling."""
        y = np.asarray(y, dtype=float)
        n = len(y)
        if n == 0:
            return y

        window_length = min(max(5, (n // 5) * 2 + 1), n if n % 2 == 1 else n - 1)
        polyorder = 2 if n > 10 else 1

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


    def extract_seasonal(self, ts_df, min_points=12):
        """
        Faster seasonal extraction:
        - Precompute sin/cos basis (annual)
        - Adaptive Savitzky - Golay smoothing for trend
        - Seasonal regression only when valid points >= min_points
        """
        # --- Prepare date/time basis ---
        date_cols = [c for c in ts_df.columns if c.startswith('D')]
        dates = pd.to_datetime([c[1:] for c in date_cols], format='%Y%m%d')
        t_months = (dates - dates.min()).days / 30.437
        n_dates = len(dates)

        # Precompute sin/cos basis
        sin_basis = np.sin(2 * np.pi * t_months / min_points)
        cos_basis = np.cos(2 * np.pi * t_months / min_points)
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

            # # 1. Hampel filter
            # disp_hampel, _ = self._hampel_filter(disp_raw)

            # 2. Trend
            trend = self._adaptive_savgol(disp_raw)
            trend_arr[i, :] = trend

            # 3. Detrend
            detrended = disp_raw - trend

            # 4. Harmonic regression (annual)
            valid_idx = np.where(valid)[0]
            if len(valid_idx) >= min_points:
                A_valid = A[valid_idx]
                y_valid = detrended[valid_idx]
                coef, _, _, _ = np.linalg.lstsq(A_valid, y_valid, rcond=None)
                seasonal_arr[i, :] = A @ coef
            else:
                seasonal_arr[i, :] = 0.0

            # 5. Residual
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
        date_cols = [c for c in ts_df.columns if c.startswith('D')]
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
        for i in range(n_rows):
            y = data[i]
            valid = ~np.isnan(y)
            if not np.any(valid):
                model_used[i] = "original"
                continue

            yt = trends[i]
            ys = seasonals[i]
            yr = residuals[i]

            y_valid = y[valid]
            yt_valid = yt[valid]
            ys_valid = ys[valid]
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
                data[i] = yt + ys
                model_used[i] = "trend+seasonal"
            elif imp_trend > min_improvement:
                data[i] = yt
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
        
        # Add master column of zeros to ph_mm after applying mask
        # ph_mm has n_ifg columns (7 IFGs, no master), we need to add master column
        master_ix = ps2_data["master_ix"][0][0]
        ph_mm = np.hstack((ph_mm[:, :master_ix], np.zeros((ph_mm.shape[0], 1)), ph_mm[:, master_ix:]))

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
        rslc_folder = os.path.join(self.config["processing_parameters"]["current_result"], "raw", 'rslc')
        rslc_files = [f for f in os.listdir(rslc_folder) if f.endswith('.rslc')]
        days = [f'D{f.split(".")[0]}' for f in sorted(rslc_files)]
        
        d_mm0 = ph_mm - ph_mm[:, [0]]  # First measurement as reference
        d_mm = d_mm0.tolist()
        
        # Create DataFrame
        header = ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'VLOS', 'INC'] + days
        data = list(zip(ids, lon, lat, hgt, coh, vlos, inc, *zip(*d_mm)))
        gis_data = pd.DataFrame(data, columns=header)
        gis_data = gis_data[['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'VLOS', 'INC'] + list(sorted(days, key=lambda x: int(x[1:])))]
        gis_data = gis_data.dropna(subset=["LON", "LAT"])
        # Drop rows where all values from column 6 onwards are zero
        cols_to_check = gis_data.columns[6:]  # Get columns from VLOS onwards
        mask = ~(gis_data[cols_to_check] == 0).all(axis=1)  # Create mask where not all values are 0
        gis_data = gis_data[mask]  # Apply mask to keep only rows with some non-zero values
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
        
        # Generate unique PS codes
        interpolated_data["CODE"] = [f"PS_{i}" for i in range(len(interpolated_data))]
        interpolated_data.to_csv(f"{csv_filename.replace('_cr.csv', '_interpolated.csv')}", index=False)

        # Update VLOS column with the new VLOS values
        print("   -> Extracting time-series components...")
        season_df = self.extract_seasonal(interpolated_data)
        print("   -> Updating time-series...")
        interpolated_data = self.update_ts_auto(interpolated_data, season_df, residual_threshold=0.5, master_date_str=os.path.basename(self.current_result_base).split('_')[1])
        # Re-subtract the first date column (re-reference) for all D* columns
        d_cols = [c for c in interpolated_data.columns if isinstance(c, str) and c.startswith('D')]
        if d_cols:
            first_col = sorted(d_cols, key=lambda x: int(x[1:]))[0]
            first_vals = interpolated_data[first_col].values
            for c in d_cols:
                interpolated_data[c] = interpolated_data[c] - first_vals
        
        del gis_data
        del gdf
        print("   -> Adding color schema...")
        # Choose the number of classes
        n_classes = 10  # adjust based on how much detail you want

        # Compute Jenks natural breaks
        vlos_values = interpolated_data['VLOS_UPDATED'].values
        
        breaks = jenkspy.jenks_breaks(vlos_values, n_classes=n_classes)

        # Create colormap (Spectral has max 11 distinct steps)
        cmap = plt.get_cmap('Spectral', n_classes)
        # norm = mcolors.BoundaryNorm(breaks, cmap.N)

        # Assign class index and corresponding color
        interpolated_data['BINS'] = np.digitize(vlos_values, breaks, right=True) - 1
        interpolated_data['COLOR'] = interpolated_data['BINS'].apply(lambda i: mcolors.to_hex(cmap(i)) if 0 <= i < cmap.N else "#000000")

        group_df = interpolated_data.groupby('COLOR')
        legend_values = {"legend_settings": []}
        color_dict = []
        for idx, row in group_df["VLOS_UPDATED"].describe().iterrows():
            color_dict.append({
                "upper_threshold": row["max"],
                "color": idx
            })
        legend_values["legend_settings"] = color_dict
        legend_values["legend_settings"] = sorted(legend_values["legend_settings"], key=lambda x: x['upper_threshold'])
        interpolated_data = interpolated_data.drop(columns=["BINS", "COLOR"])
        interpolated_data["COLOR"] = None
        interpolated_data.at[0, "COLOR"] = legend_values
        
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
        
        # Save to CSV
        gis_data = pd.DataFrame(interpolated_data.drop(columns=["geometry"]))
        gis_data.to_csv(csv_filename.replace('_cr', ''), index=False)
        print(f"   -> CSV data saved to {csv_filename.replace('_cr', '')}")
        
        # Convert to Shapefile
        interpolated_data = interpolated_data.to_crs(epsg=4326)
        interpolated_data = interpolated_data.drop(columns=["COLOR"])
        interpolated_data.geometry = [Point(x, y) for x, y in zip(interpolated_data['LON'], interpolated_data['LAT'])]
        interpolated_data.drop(columns=["LON", "LAT"], inplace=True)
        interpolated_data.to_file(shapefile_name, driver='ESRI Shapefile')
        print(f"   -> Shapefile saved to {shapefile_name}")
        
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
    
    def run(self):
        self.csv_files = []

        # Process each detected result folder
        for result_folder in self.result_folders:
            print(f"\n-> Processing result folder: {result_folder}")
            
            # Check if StaMPS processing is already complete
            if self._is_stamps_complete(result_folder):
                print(f"-> StaMPS processing already complete for {os.path.dirname(result_folder)}, skipping...")
                # Still export CSV/shapefiles - jump to export section
                result_folder_skipped = result_folder
                # Set flag to skip processing but continue to export
                skip_processing = True
            else:
                skip_processing = False
                result_folder_skipped = None
            
            if not skip_processing:
                # Run StaMPS flow for this result folder
                print(f"-> Running StaMPS flow for {os.path.dirname(result_folder)}...")
                try:

                    # Store original current_result
                    original_current_result = self.config["processing_parameters"]["current_result"]

                    # Update config for this result folder so run_normal uses the correct path
                    if "PART" in result_folder:
                        self.config["processing_parameters"]["current_result"] = os.path.dirname(result_folder)

                    # Temporarily save config so run_normal() can read the updated current_result
                    self.config_parser.update_project_config(self.project_name, self.config)

                    # Run the complete StaMPS workflow using run_normal function
                    # Pass the project_name to ensure it uses the correct direction-specific config
                    run_normal(project_name=self.project_name)

                    # Restore the original config after processing
                    original_config = self.config_parser.get_project_config(self.project_name)
                    # Keep the current_result as the base path, not the PART-specific path
                    # Normalize to ensure it's always the main folder
                    original_config["processing_parameters"]["current_result"] = self._normalize_to_main_folder(self.current_result_base)
                    self.config_parser.update_project_config(self.project_name, original_config)

                    print(f"-> StaMPS flow completed for {os.path.dirname(result_folder)}")

                except Exception as e:
                    print(f"-> Error running StaMPS flow for {os.path.dirname(result_folder)}: {e}")
                    continue

            # Export CSV data and Shapefiles for this result folder
            print(f'-> Exporting CSV data and Shapefiles for {os.path.dirname(result_folder)}...')
            try:
                patch_paths = [os.path.join(os.path.dirname(result_folder), "process", f)
                                for f in os.listdir(os.path.join(os.path.dirname(result_folder), "process"))
                                if f.startswith('PATCH_')]
                patch_identifier = [f for f in os.listdir(os.path.join(os.path.dirname(result_folder), "process"))
                                    if f.startswith('PATCH_')]

                if not patch_paths or not patch_identifier:
                    print(f"   -> Warning: No PATCH folders found in {os.path.dirname(result_folder)}/process")
                    continue

                for path, identity in zip(patch_paths, patch_identifier):
                    try:
                        # Extract the main folder path for consistent naming
                        main_folder_path = os.path.dirname(result_folder)
                        main_folder_name = os.path.basename(main_folder_path)

                        # Create output folder inside main result folder
                        output_folder = os.path.join(main_folder_path, "output")
                        os.makedirs(output_folder, exist_ok=True)

                        csv_filename = os.path.join(output_folder, f"{main_folder_name}_{identity}_cr.csv")
                        shp_filename = os.path.join(output_folder, f"{main_folder_name}_{identity}.shp")
                        
                        # Check if CSV already exists - skip export if it does
                        if os.path.exists(csv_filename):
                            print(f"   -> CSV file already exists: {os.path.basename(csv_filename)}, skipping export...")
                            self.csv_files.append(csv_filename)
                            continue
                        
                        # Export only if CSV doesn't exist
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
                        # Continue with next patch instead of failing completely
                        continue

                print(f"-> CSV and Shapefile export completed for {os.path.dirname(result_folder)}")

            except Exception as e:
                import traceback
                print(f"-> Error exporting CSV/Shapefiles for {os.path.dirname(result_folder)}: {e}")
                print(f"-> Traceback: {traceback.format_exc()}")
                # Don't continue - let the error propagate so it's visible
                raise

        return self.csv_files

if __name__ == "__main__":
    StaMPSEXE(project_name="maychai").run()