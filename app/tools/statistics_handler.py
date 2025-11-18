"""
Statistics handler for time-series analysis.
Handles trend computation and display of trend analysis statistics.
"""
import customtkinter as ctk
import numpy as np
from datetime import datetime


class StatisticsHandler:
    """Handles statistics computation and display for time-series data"""
    
    def __init__(self, parent_component):
        """
        Initialize the statistics handler.
        
        Args:
            parent_component: The TimeSeriesBoard component instance
        """
        self.parent = parent_component
    
    def _hampel_filter(self, ts, window_size=3, n_sigma=3):
        """
        Detect outliers in a 1D time series using a Hampel filter,
        then replace outliers with linearly interpolated values.
        
        Args:
            ts: Time series array
            window_size: Window size for median calculation
            n_sigma: Number of standard deviations for threshold
            
        Returns:
            tuple: (cleaned_series, outlier_mask)
        """
        ts = np.array(ts, dtype=float)
        ts_clean = ts.copy()
        n = len(ts)

        # Identify outliers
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

        # Interpolate over outliers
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
    
    def calculate_trend_analysis(self):
        """
        Calculate trend analysis for all records.
        Computes trend, seasonal, and residual components with RMSE metrics.
        Stores results in parent._trend_data.
        """
        try:
            if not hasattr(self.parent, '_row_by_iid') or not self.parent._row_by_iid:
                return
            s = getattr(self.parent, 'trend_settings', {})
            min_points = int(s.get('min_points', 12))
            hampel_w = int(s.get('hampel_window_size', 0))
            hampel_sigma = int(s.get('hampel_n_sigma', 3))
            sg_w = int(s.get('savgol_window_length', 0))
            sg_p = int(s.get('savgol_polyorder', 0))
            period_m = float(s.get('season_period_months', 12)) or 12.0

            d_cols = [c for c in (self.parent._current_columns or []) if isinstance(c, str) and c.upper().startswith('D')]
            d_cols.sort()
            if not d_cols:
                return
            dates = []
            for c in d_cols:
                dc = ''.join(ch for ch in c if ch.isdigit())
                try:
                    dt = datetime.strptime(dc[:8], '%Y%m%d')
                except Exception:
                    dt = None
                dates.append(dt)

            self.parent._trend_data = {}
            for iid, rec in self.parent._row_by_iid.items():
                ys = []
                for col in d_cols:
                    val = rec.get(col, None)
                    try:
                        num = float(val)
                    except Exception:
                        num = None
                    ys.append(num)
                x_idx = [i for i, dt in enumerate(dates) if dt is not None and ys[i] is not None]
                if len(x_idx) < min_points:
                    continue
                y_vals = np.array([ys[i] for i in x_idx], dtype=float)
                valid_dates = [dates[i] for i in x_idx]

                # Hampel (optional)
                if hampel_w > 0:
                    try:
                        y_vals, _ = self._hampel_filter(y_vals, window_size=hampel_w, n_sigma=hampel_sigma)
                    except Exception:
                        pass
                # Trend (Savitzky–Golay)
                def savgol_auto(y):
                    try:
                        from scipy.signal import savgol_filter
                    except Exception:
                        return y
                    n = len(y)
                    wl = sg_w if sg_w > 0 else min(max(5, (n // 5) * 2 + 1), n if n % 2 == 1 else n - 1)
                    po = sg_p if sg_p > 0 else (2 if n > 10 else 1)
                    try:
                        return savgol_filter(y, wl, po)
                    except Exception:
                        return y
                trend = savgol_auto(y_vals)

                # Seasonal (harmonic regression)
                try:
                    t_months = [(d - valid_dates[0]).days / 30.437 for d in valid_dates]
                    sin_basis = np.sin(2 * np.pi * np.array(t_months) / period_m)
                    cos_basis = np.cos(2 * np.pi * np.array(t_months) / period_m)
                    detrended = y_vals - trend
                    A = np.vstack((sin_basis, cos_basis)).T
                    mask = ~np.isnan(detrended)
                    if np.sum(mask) >= min_points:
                        coef, _, _, _ = np.linalg.lstsq(A[mask], detrended[mask], rcond=None)
                        seasonal = (A @ coef)
                    else:
                        seasonal = np.zeros_like(y_vals)
                except Exception:
                    seasonal = np.zeros_like(y_vals)

                residual = y_vals - trend - seasonal
                # RMSEs computed after de-reconstruction (minus first value)
                try:
                    y0 = float(y_vals[0]) if len(y_vals) else float('nan')
                except Exception:
                    y0 = float('nan')
                try:
                    t0 = float(trend[0]) if len(trend) else float('nan')
                except Exception:
                    t0 = float('nan')
                try:
                    s0 = float(seasonal[0]) if len(seasonal) else float('nan')
                except Exception:
                    s0 = float('nan')
                try:
                    y_shift = y_vals - y0 if y0 == y0 else y_vals
                    trend_shift = trend - t0 if t0 == t0 else trend
                    seasonal_shift = seasonal - s0 if s0 == s0 else seasonal
                    ts_shift = trend_shift + seasonal_shift
                    rmse_trend = float(np.sqrt(np.nanmean((trend_shift - y_shift) ** 2)))
                    rmse_ts = float(np.sqrt(np.nanmean((ts_shift - y_shift) ** 2)))
                    # residual RMSE stays as magnitude of residual (no baseline shift)
                    rmse_res = float(np.sqrt(np.nanmean((residual) ** 2)))
                except Exception:
                    rmse_trend = rmse_ts = rmse_res = float('nan')
                try:
                    rmse = float(np.sqrt(np.nanmean((residual[~np.isnan(residual)]) ** 2)))
                except Exception:
                    rmse = float('nan')

                self.parent._trend_data[iid] = {
                    'x_idx': x_idx,
                    'y_vals': y_vals.tolist() if hasattr(y_vals, 'tolist') else list(y_vals),
                    'trend': trend,
                    'seasonal': seasonal,
                    'residual': residual,
                    'dates': valid_dates,
                    'rmse': rmse,
                    'rmse_trend': rmse_trend,
                    'rmse_trend_plus_seasonal': rmse_ts,
                    'rmse_seasonal': rmse_ts,
                    'rmse_seasonal_component': float(np.sqrt(np.nanmean(((seasonal_shift if 'seasonal_shift' in locals() else seasonal) - (y_shift if 'y_shift' in locals() else y_vals)) ** 2))) if len(y_vals) else float('nan'),
                    'rmse_residual': rmse_res
                }
        except Exception:
            pass
    
    def update_statistics(self, iid):
        """
        Update the statistics display area with trend analysis data.
        
        Args:
            iid: The item ID of the record to display statistics for
        """
        try:
            area = getattr(self.parent, '_stats_area', None)
            if area is None:
                return
            for child in area.winfo_children():
                try:
                    child.destroy()
                except Exception:
                    pass
            data = getattr(self.parent, '_trend_data', {}).get(iid)
            # Header
            header = ctk.CTkLabel(area, text="Statistics", font=("Inter Bold", 12))
            header.pack(anchor="w", padx=8, pady=(8,6))
            if not data:
                ctk.CTkLabel(area, text="No statistics available", font=("Inter", 11), text_color="#666666").pack(expand=True)
                return
            # Mode update status row
            status_row = ctk.CTkFrame(area, fg_color="#FFFFFF")
            status_row.pack(fill="x", padx=8, pady=(0,6))
            # Stats grid
            stats = ctk.CTkFrame(area, fg_color="#FFFFFF")
            stats.pack(fill="x", padx=8, pady=(0,8))
            def add_row(label, value):
                row = ctk.CTkFrame(stats, fg_color="transparent"); row.pack(fill="x", pady=(0,2))
                ctk.CTkLabel(row, text=label, font=("Inter", 11), text_color="#444444").pack(side="left")
                ctk.CTkLabel(row, text=value, font=("Inter", 11)).pack(side="right")
            # Compute percentage contribution of components by RMSE share and raw rmse
            r_tr = float(data.get('rmse_trend', float('nan')))
            r_se_comp = float(data.get('rmse_seasonal_component', float('nan')))
            r_res = float(data.get('rmse_residual', float('nan')))
            parts = [v for v in [r_tr, r_se_comp, r_res] if v == v and v >= 0]
            total = float(sum(parts)) if parts else float('nan')
            def pct(v):
                try:
                    return (v / total * 100.0) if total and total > 0 else float('nan')
                except Exception:
                    return float('nan')
            # Compute raw rmse (vs mean) regardless of UI mode
            try:
                y_vals = data.get('y_vals') or []
                y_arr = np.array(y_vals, dtype=float)
                y_mean = float(np.nanmean(y_arr))
                rmse_raw = float(np.sqrt(np.nanmean((y_arr - y_mean) ** 2)))
            except Exception:
                rmse_raw = float('nan')

            # Residual percentage threshold (in percent)
            try:
                s = getattr(self.parent, 'trend_settings', {})
                res_pct_th = float(s.get('residual_percent_threshold', 40))  # default 40%
            except Exception:
                res_pct_th = 40.0
            res_pct = pct(r_res)

            # Conditions for CAN UPDATE per mode
            can_trend = (res_pct == res_pct) and (res_pct <= res_pct_th) and (r_tr == r_tr) and (rmse_raw == rmse_raw) and (r_tr < rmse_raw)
            rmse_ts = float(data.get('rmse_trend_plus_seasonal', float('nan')))
            can_ts = (res_pct == res_pct) and (res_pct <= res_pct_th) and (rmse_ts == rmse_ts) and (rmse_raw == rmse_raw) and (rmse_ts < rmse_raw)

            def add_status(label_text, can_update):
                row = ctk.CTkFrame(status_row, fg_color="transparent")
                row.pack(side="left", padx=(0,10))
                ctk.CTkLabel(row, text=label_text, font=("Inter", 11), text_color="#444444").pack(side="left", padx=(0,6))
                fg = "#16C49A" if can_update else "#EF4444"
                txt = "CAN UPDATE" if can_update else "CAN'T UPDATE"
                btn = ctk.CTkButton(row, text=txt, fg_color=fg, hover_color=fg, text_color="#FFFFFF", height=22, width=110)
                btn.pack(side="left")

            add_status("Trend", can_trend)
            add_status("Trend+Seasonal", can_ts)
            add_row("RMSE Trend (% trend):", f"{r_tr:.3f} ({pct(r_tr):.0f}%)")
            add_row("RMSE Trend+Seasonal:", f"{rmse_ts:.3f}")
            add_row("RMSE Seasonal (% seasonal):", f"{r_se_comp:.3f} ({pct(r_se_comp):.0f}%)")
            add_row("RMSE Residual (% residual):", f"{r_res:.3f} ({pct(r_res):.0f}%)")
            add_row("RMSE Raw (vs mean):", f"{rmse_raw:.3f}")
        except Exception:
            pass

