# type: ignore
import os
import platform
import re
import subprocess
import sys
import time

import geopandas as gpd
import jenkspy
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
from affine import Affine
from scipy import linalg
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from shapely.geometry import Point
from statsmodels.tsa.seasonal import STL, seasonal_decompose

project_folder = os.path.split(os.path.abspath(__file__))[0].replace("\\", "/")
sys.path.append(project_folder)

from config.parser import ConfigParser


class StaMPSEXE:
    def __init__(self, oobj="normal", project_name="default"):
        super().__init__()
        
        if platform.system() == 'Windows':
            self.display = '-nodesktop'
        else:
            self.display = '-nodisplay'
        self.oobj = oobj
        self.project_name = project_name
        
        # Initialize config parser
        config_path = os.path.join(os.path.dirname(__file__), 'config', 'config.json')
        self.config_parser = ConfigParser(config_path)
        self.config = self.config_parser.get_project_config(self.project_name)
        
        # Set attributes from config
        for section, values in self.config.items():
            if isinstance(values, dict):
                for key, value in values.items():
                    setattr(self, key.upper(), value)
        
        # self._load_rslcpar()
        print(f"############## Running: Step 10: StaMPS ##############")
        
    def _csvtoshp(self):
        for patch in [os.path.join(self.config['processing_parameters']['current_result'], f) for f in os.listdir(self.config['processing_parameters']['current_result']) if f.startswith('PATCH_')]:
            csv_file = [f for f in os.listdir(patch) if f.endswith('.csv')]
            folder = patch.split('/')[-2]
            if csv_file:
                data = gpd.read_file(csv_file[0])
                data.geometry = [Point(x, y) for x, y in zip(data.LON, data.LAT)]
                data.to_file(os.path.join(self.config['project_definition']['data_folder'], f"geom/{self.config['processing_parameters']['current_result'].split('/')[-1]}_{folder}.shp"))

    def _auto_detect_result_folder(self):
        """Auto-detect the current result folder from the results directory"""
        config_result = self.config['processing_parameters']['current_result']

        # If config already specifies a PART folder (tiling mode), use it directly
        if config_result and 'PART' in config_result:
            if os.path.exists(config_result):
                return config_result
            else:
                # Try to find it relative to results directory
                results_dir = os.path.join(self.config['project_definition']['project_folder'], 'results')
                potential_path = os.path.join(results_dir, config_result)
                if os.path.exists(potential_path):
                    return potential_path

        # If config specifies a valid path, return it as-is (could be INSAR folder for non-tiling mode)
        if config_result and os.path.exists(config_result):
            return config_result

        # If no config or config doesn't exist, auto-detect from results directory
        results_dir = os.path.join(self.config['project_definition']['project_folder'], 'results')

        # Look for INSAR_* folders first, then return the most recent one
        insar_candidates = []
        if os.path.exists(results_dir):
            for item in os.listdir(results_dir):
                item_path = os.path.join(results_dir, item)
                if os.path.isdir(item_path) and item.startswith('INSAR_'):
                    insar_candidates.append(item_path)

        if insar_candidates:
            # Return the most recent INSAR folder (by modification time)
            insar_candidates.sort(key=lambda x: int(x.split('_')[-1][1:]), reverse=True)
            return insar_candidates[0]

        # Final fallback to config
        return config_result

    def _load_rslcpar(self, result_folder=None):
        if result_folder is None:
            self.current_result = self._auto_detect_result_folder()
        else:
            self.current_result = result_folder

        try:
            master_date = self.current_result.split('/')[-1].split('_')[1]
        except:
            master_date = os.listdir(self.config['project_definition']['master_folder'])[0]
        
        # Determine the path to rslc folder
        # If current_result is the main folder (starts with INSAR_), check for raw/rslc
        # Otherwise, use rslc directly (for PART folders or raw subdirectories)
        rslc_path = None
        if os.path.basename(self.current_result).startswith("INSAR_"):
            # Main folder - check for raw/rslc
            raw_rslc_path = os.path.join(self.current_result, "raw", "rslc")
            if os.path.exists(raw_rslc_path):
                rslc_path = raw_rslc_path
            else:
                # Fallback: try rslc directly in main folder
                direct_rslc_path = os.path.join(self.current_result, "rslc")
                if os.path.exists(direct_rslc_path):
                    rslc_path = direct_rslc_path
        else:
            # PART folder or raw subdirectory - use rslc directly
            rslc_path = os.path.join(self.current_result, "rslc")
        
        if rslc_path is None or not os.path.exists(rslc_path):
            raise FileNotFoundError(f"RSLC directory not found. Checked: {os.path.join(self.current_result, 'raw/rslc')} and {os.path.join(self.current_result, 'rslc')}")
        
        par_file_path = os.path.join(rslc_path, f'{master_date}.rslc.par')
        with open(par_file_path, 'r') as file:
            for line in file.readlines():
                line = line.strip().split('\t')
                if line[0].startswith('range_pixel_spacing'):
                    self.range_pixel_spacing = float(line[1])
                elif line[0].startswith('near_range_slc'):
                    self.near_range_slc = float(line[1])
                elif line[0].startswith('sar_to_earth_center'):
                    self.sar_to_earth_center = float(line[1])
                elif line[0].startswith('earth_radius_below_sensor'):
                    self.earth_radius_below_sensor = float(line[1])
                elif line[0].startswith('center_range_slc'):
                    self.center_range_slc = float(line[1])
                elif line[0].startswith('azimuth_lines'):
                    self.azimuth_lines = float(line[1])
                elif line[0].startswith('prf'):
                    self.prf = float(line[1])
                elif line[0].startswith('heading'):
                    self.heading = float(line[1])
                elif line[0].startswith('radar_frequency'):
                    self.lambda_val = 299792458 / float(line[1])
                elif line[0].startswith('sensor'):
                    if 'ASAR' in line[1]:
                        self.platform = 'ENVISAT'
                    else:
                        self.platform = line[1]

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
    
    def ps_dem_err(self):
        slant_range = self.range_pixel_spacing
        near_range = self.near_range_slc
        re = self.earth_radius_below_sensor
        rs = self.sar_to_earth_center
        lambda_val = self.lambda_val
        
        ij = sio.loadmat("ps2.mat")['ij']
        K_ps_uw = sio.loadmat("scla2.mat")['K_ps_uw']
        
        
        range_pixel = ij[:, 2].reshape(-1, 1)
        del ij
        rg = near_range + range_pixel * slant_range
        alpha = np.pi - np.arccos((rg**2 + re**2 - rs**2) / (2 * rg * re))
        dem_err = -K_ps_uw * lambda_val * rg * np.sin(alpha) / (4 * np.pi)
        dem_err = dem_err.reshape(-1, 1)
        
        # Save result
        sio.savemat("dem_err.mat", {"dem_err": dem_err})
        return dem_err
        
    def ps_lonlat_err(self, dem_err):
        la = sio.loadmat("la2.mat")['la']
        heading = self.heading
        re = self.earth_radius_below_sensor
        theta = (180 - heading) * np.pi / 180
        Dx = dem_err * (1 / np.tan(la)) * np.cos(theta)
        Dy = dem_err * (1 / np.tan(la)) * np.sin(theta)
        Dlon = np.arccos(1 - (Dx**2) / (2 * re**2)) * 180 / np.pi
        Dlat = np.arccos(1 - (Dy**2) / (2 * re**2)) * 180 / np.pi
        self.lonlat_err = np.array([Dlon, Dlat])
        sio.savemat("lonlat_err.mat", {"lonlat_err": self.lonlat_err})
        
    # ----------------- TS Decomposition -----------------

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

            # 1. Hampel filter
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


    def ps_export_gis(self, csv_filename, shapefile_name, lon_rg=None, lat_rg=None, ortho=None):
        # Check if basic StaMPS files exist (indicating processing is complete)
        required_files = ["ps2.mat", "la2.mat", "hgt2.mat", "pm2.mat"]
        missing_files = [f for f in required_files if not os.path.exists(f)]
        if missing_files:
            print(f"   -> Warning: StaMPS processing not complete. Missing files: {missing_files}")
            print("   -> Skipping GIS export for this PATCH folder")
            return

        # Define MATLAB module paths for path management
        stamps_path = os.path.join(self.config["project_definition"]["project_folder"], "modules", "StaMPS", "matlab")
        train_path = os.path.join(self.config["project_definition"]["project_folder"], "modules", "TRAIN", "matlab")

        if not os.path.exists("ps_plot_ts_v-dao.mat"):
            if platform.system() == 'Windows':
                matlab_cmd = (
                f"\"C:/Program Files/MATLAB/R2024a/bin/matlab.exe\" -wait -nosplash {self.display} "
                f"-r \"ps_plot('v-dao', 'a_linear', 'ts'); exit;\""
            )
                subprocess.run(matlab_cmd, shell=True)
            else:
                # Properly build the MATLAB command string for os.system
                matlab_cmd = (
                    f"matlab -nojvm -nosplash -nodisplay "
                    f"-r \""
                    f"if contains(path, '{train_path}'), rmpath('{train_path}'); end; "
                    f"if contains(path, '{stamps_path}'), rmpath('{stamps_path}'); end; "
                    f"addpath('{stamps_path}', '-begin'); "
                    f"addpath('{train_path}', '-end'); "
                    f"ps_plot('v-dao', 'a_linear', 'ts'); exit;\""
                )
                os.system(matlab_cmd)
        print("   -> TS V-dao done")
        
        if not os.path.exists("ps_plot_v-dao.mat"):
            if platform.system() == 'Windows':
                matlab_cmd = (
                f"\"C:/Program Files/MATLAB/R2024a/bin/matlab.exe\" -wait -nosplash {self.display} "
                f"-r \"ps_plot('v-dao', 'a_linear', -1); exit;\""
            )
                subprocess.run(matlab_cmd, shell=True)
            else:
                # Prepare the StaMPS path setup script
                stamps_path_setup = os.path.join(
                    os.path.split(os.path.abspath(__file__))[0],
                    "modules",
                    "StaMPS",
                    "set_defaultpath.m"
                )

                # Build the MATLAB command string
                # Build the MATLAB command string more robustly, escaping single quotes and handling paths
                cmd = (
                    f"matlab -nojvm -nosplash -nodisplay "
                    f"-r \""
                    f"if contains(path, '{train_path}'), rmpath('{train_path}'); end; "
                    f"if contains(path, '{stamps_path}'), rmpath('{stamps_path}'); end; "
                    f"addpath('{stamps_path}', '-begin'); "
                    f"addpath('{train_path}', '-end'); "
                    f"ps_plot('v-dao', 'a_linear', -1); "
                    f"exit;\""
                )

                # Execute
                os.system(cmd)
        print("   -> V-dao done")
        
        # Load necessary data
        ph_disp = sio.loadmat("ps_plot_v-dao.mat")['ph_disp'].flatten()
        ts_data = sio.loadmat("ps_plot_ts_v-dao.mat")
        ph_mm = ts_data['ph_mm']
        day = ts_data['day'].flatten()
        ps2_data = sio.loadmat("ps2.mat")
        lonlat = ps2_data['lonlat']
        xy = ps2_data['xy']
        lonlat_err = sio.loadmat("lonlat_err.mat")['lonlat_err']
        dem_err = sio.loadmat("dem_err.mat")['dem_err'].flatten()
        hgt = sio.loadmat("hgt2.mat")['hgt'].flatten()
        coh_ps = sio.loadmat("pm2.mat")['coh_ps'].flatten()
        
        # Filter data based on region of interest
        if lon_rg and lat_rg:
            mask = (lonlat[:, 0] >= min(lon_rg)) & (lonlat[:, 0] <= max(lon_rg)) & \
                (lonlat[:, 1] >= min(lat_rg)) & (lonlat[:, 1] <= max(lat_rg))
        else:
            mask = np.ones(lonlat.shape[0], dtype=bool)
        
        xy = xy[mask]
        lonlat = lonlat[mask]
        lonlat_err = lonlat_err[:, mask, 0]
        hgt = hgt[mask]
        dem_err = dem_err[mask]
        coh_ps = coh_ps[mask]
        ph_disp = ph_disp[mask]
        ph_mm = ph_mm[mask]
        
        # DEM ORTHO CORRECTION
        if ortho == 'ortho':
            lonlat_err = lonlat_err.T
            lonlat -= lonlat_err
            hgt += dem_err
        
        # Format data
        ids = [f'PS_{int(x)}' for x in xy[:, 0]]
        lon = [round(float(x), 8) for x in lonlat[:, 0]]
        lat = [round(float(x), 8) for x in lonlat[:, 1]]
        hgt = [round(float(x), 8) for x in hgt]
        coh = [round(float(x), 8) for x in coh_ps]
        vlos = [round(float(x), 8) for x in ph_disp]
        days = [f'D{pd.to_datetime(d - 693960, origin="1899-12-30", unit="D").strftime("%Y%m%d")}' for d in day]
        
        d_mm0 = ph_mm - ph_mm[:, [0]]  # First measurement as reference
        d_mm = d_mm0.tolist()
        
        # Create DataFrame
        header = ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'VLOS'] + days
        data = list(zip(ids, lon, lat, hgt, coh, vlos, *zip(*d_mm)))
        gis_data = pd.DataFrame(data, columns=header)
        gis_data = gis_data[['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'VLOS'] + list(sorted(days, key=lambda x: int(x[1:])))]
        gis_data.to_csv(csv_filename, index=False) # need to save file for CRLink
        coordinates = gpd.GeoSeries([Point(float(lon[i]), float(lat[i])) for i in range(len(lon))])
        gdf = gpd.GeoDataFrame(gis_data, geometry=coordinates, crs="EPSG:4326")
        gdf.to_file(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.shp', driver='ESRI Shapefile')

        # Rasterize the data
        print("   -> Interpolating data...")
        gdf = gpd.read_file(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.shp')  # or create it manually
        gdf = gdf.set_crs(4326)
        if gdf.crs.is_geographic:
            gdf = gdf.to_crs(epsg=32648)
        
        # Use smaller buffer for more precise pixel centers
        buffer = 8  # reduced from 16 for better precision
        columns = ['HEIGHT', 'VLOS', 'COHERENCE'] + [c for c in gdf.columns if re.match(r'^D', c)]
        stacked_array, transform = self.rasterize_preserve_and_stack(gdf, columns, pixel_size=10, window_radius=buffer)
        
        print("   -> Converting raster to points...")
        interpolated_data = self.raster_to_points(stacked_array, transform, columns)
        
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
        interpolated_data.to_csv(csv_filename.replace('_cr.csv', '_interpolated.csv'), index=False)

        print("   -> Extracting time-series components...")
        season_df = self.extract_seasonal(interpolated_data)
        print("   -> Updating time-series...")
        interpolated_data = self.update_ts_auto(interpolated_data, season_df, residual_threshold=0.5, master_date_str=os.path.basename(self.current_result).split('_')[1])
        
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
        
        # Save to CSV
        final_csv_filename = csv_filename.replace('_cr', '')
        gis_data = pd.DataFrame(interpolated_data.drop(columns=["geometry"]))
        gis_data.to_csv(final_csv_filename, index=False)
        print(f"   -> CSV data saved to {final_csv_filename}")

        # Convert to Shapefile
        interpolated_data = interpolated_data.to_crs(epsg=4326)
        interpolated_data = interpolated_data.drop(columns=["COLOR"])
        interpolated_data.to_file(shapefile_name, driver='ESRI Shapefile')
        print(f"   -> Shapefile saved to {shapefile_name}")
        
        # Clean up temporary file
        if os.path.exists(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.shp'):
            os.remove(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.shp')
            os.remove(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.shx')
            os.remove(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.dbf')
            os.remove(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.prj')
            os.remove(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.cpg')
    
    def run(self):
        self.csv_files = []
        # Use auto-detected current_result
        current_result = self.config['processing_parameters']['current_result']

        # Auto-detect if there are PART folders inside current_result
        items = os.listdir(current_result)
        part_folders = [f for f in items if f.startswith('PART') and os.path.isdir(os.path.join(current_result, f))]
        patch_folders = [f for f in items if f.startswith('PATCH_') and os.path.isdir(os.path.join(current_result, f))]

        # Determine output directory location (always in the current_result folder)
        output_dir = os.path.join(current_result, 'output')
        insar_folder_name = current_result.split('/')[-1]

        os.makedirs(output_dir, exist_ok=True)

        if part_folders:
            # Tiling mode: Process each PART folder individually
            print(f"Tiling mode: Found {len(part_folders)} PART folders, processing each...")

            for part_folder in part_folders:
                part_path = os.path.join(current_result, part_folder)
                print(f"Processing PART: {part_folder}")

                # Load parameters for this PART folder
                self._load_rslcpar(result_folder=part_path)

                # Change to PART folder directory for MATLAB processing
                original_dir = os.getcwd()
                os.chdir(part_path)

                # Get absolute path to project.conf
                project_root = os.path.split(os.path.abspath(__file__))[0]
                project_conf_path = os.path.join(project_root, "config", "project.conf")
                
                # Run MATLAB StaMPS processing for this PART with proper path management
                stamps_path = os.path.join(project_root, "modules", "matlab", "StaMPS", "matlab")
                train_path = os.path.join(project_root, "modules", "matlab", "TRAIN", "matlab")
                autorun_path = os.path.join(project_root, "modules", "matlab", "StaMPS", f"autorun_{self.oobj.lower()}.m")

                # Normalize path separators for MATLAB (use forward slashes)
                project_conf_path_matlab = project_conf_path.replace('\\', '/')
                autorun_path_matlab = autorun_path.replace('\\', '/')
                stamps_path_matlab = stamps_path.replace('\\', '/')
                train_path_matlab = train_path.replace('\\', '/')
                
                matlab_cmd = (
                    f"matlab -nojvm -nosplash -nodisplay "
                    f"-r \""
                    f"if contains(path, '{train_path_matlab}'), rmpath('{train_path_matlab}'); end; "
                    f"if contains(path, '{stamps_path_matlab}'), rmpath('{stamps_path_matlab}'); end; "
                    f"addpath('{stamps_path_matlab}', '-begin'); "
                    f"addpath('{train_path_matlab}', '-end'); "
                    f"project_conf_path='{project_conf_path_matlab}'; "
                    f"fprintf('project_conf_path set to: %s\\n', project_conf_path); "
                    f"run('{autorun_path_matlab}'); "
                    f"exit;\" > {part_path}/STAMPS.log 2>&1"
                )
                os.system(matlab_cmd)
                time.sleep(1)

                # Restore original directory
                os.chdir(original_dir)

                print(f'-> Exporting CSV data and Shapefiles for PART: {part_folder}...')
                # Get PATCH folders within this PART
                part_items = os.listdir(part_path)
                part_patch_folders = [f for f in part_items if f.startswith('PATCH_') and os.path.isdir(os.path.join(part_path, f))]

                for patch_folder in part_patch_folders:
                    patch_path = os.path.join(part_path, patch_folder)
                    identity = f"{part_folder}_{patch_folder}"
                    csv_filename = os.path.join(output_dir, f"{insar_folder_name}_{identity}_cr.csv")

                    self.csv_files.append(csv_filename)
                    os.chdir(patch_path)
                    dem_err = self.ps_dem_err()
                    self.ps_lonlat_err(dem_err)
                    self.ps_export_gis(csv_filename, os.path.join(output_dir, f"{insar_folder_name}_{identity}.shp"), [], [], 'ortho')
        else:
            # Normal mode: Process current_result directly (no PART folders)
            print(f"Normal mode: Processing {current_result.split('/')[-1]} directly")

            # Load parameters for current_result
            self._load_rslcpar(result_folder=current_result)

            # Change to current_result directory for MATLAB processing
            original_dir = os.getcwd()
            # Normalize current_result to main folder (remove raw if present)
            main_result_folder = current_result
            if main_result_folder.endswith("/raw") or main_result_folder.endswith("\\raw"):
                main_result_folder = os.path.dirname(main_result_folder)
            os.chdir(main_result_folder)

            # Get absolute path to project.conf
            project_root = os.path.split(os.path.abspath(__file__))[0]
            project_conf_path = os.path.join(project_root, "config", "project.conf")
            
            # Run MATLAB StaMPS processing with proper path management
            stamps_path = os.path.join(project_root, "modules", "matlab", "StaMPS", "matlab")
            train_path = os.path.join(project_root, "modules", "matlab", "TRAIN", "matlab")
            autorun_path = os.path.join(project_root, "modules", "matlab", "StaMPS", f"autorun_{self.oobj.lower()}.m")

            # Normalize path separators for MATLAB (use forward slashes)
            project_conf_path_matlab = project_conf_path.replace('\\', '/')
            autorun_path_matlab = autorun_path.replace('\\', '/')
            stamps_path_matlab = stamps_path.replace('\\', '/')
            train_path_matlab = train_path.replace('\\', '/')
            
            matlab_cmd = (
                f"matlab -nojvm -nosplash -nodisplay "
                f"-r \""
                f"if contains(path, '{train_path_matlab}'), rmpath('{train_path_matlab}'); end; "
                f"if contains(path, '{stamps_path_matlab}'), rmpath('{stamps_path_matlab}'); end; "
                f"addpath('{stamps_path_matlab}', '-begin'); "
                f"addpath('{train_path_matlab}', '-end'); "
                f"project_conf_path='{project_conf_path_matlab}'; "
                f"fprintf('project_conf_path set to: %s\\n', project_conf_path); "
                f"run('{autorun_path_matlab}'); "
                f"exit;\" > {main_result_folder}/STAMPS.log 2>&1"
            )
            os.system(matlab_cmd)
            time.sleep(1)

            # Restore original directory
            os.chdir(original_dir)

            print('-> Exporting CSV data and Shapefiles...')
            if patch_folders:
                print(f"Found {len(patch_folders)} PATCH folders directly, processing...")
                for patch_folder in patch_folders:
                    patch_path = os.path.join(current_result, patch_folder)
                    identity = patch_folder
                    csv_filename = os.path.join(output_dir, f"{insar_folder_name}_{identity}_cr.csv")

                    self.csv_files.append(csv_filename)
                    os.chdir(patch_path)
                    dem_err = self.ps_dem_err()
                    self.ps_lonlat_err(dem_err)
                    self.ps_export_gis(csv_filename, os.path.join(output_dir, f"{insar_folder_name}_{identity}.shp"), [], [], 'ortho')
                    os.chdir(current_result)
            else:
                print("No PATCH folders found. Processing complete.")

        os.chdir(self.config["project_definition"]["project_folder"])
        print(f"All results saved to: {output_dir}")
        return self.csv_files

if __name__ == "__main__":
    StaMPSEXE(project_name="maychai").run()