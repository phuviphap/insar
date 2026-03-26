from qgis.PyQt.QtWidgets import (
    QDockWidget,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QPushButton,
    QFileDialog,
    QCheckBox,
)
from qgis.PyQt.QtCore import Qt, pyqtSignal
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
import os

class PSTimeSeriesViewer(QDockWidget):
    """Dock widget for viewing InSAR PS time-series."""
    
    def __init__(self, parent=None):
        super().__init__("InSAR PS Time-series Viewer", parent)
        self.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.RightDockWidgetArea)
        self.setObjectName("InSARPSTimeSeriesViewer")
        
        # Main widget and layout
        self.main_widget = QWidget()
        self.layout = QVBoxLayout(self.main_widget)
        
        # 1. Info Bar (Point details)
        self.info_layout = QHBoxLayout()
        self.lbl_code = QLabel("ID: -")
        self.lbl_lon = QLabel("Lon: -")
        self.lbl_lat = QLabel("Lat: -")
        self.lbl_coh = QLabel("Coh: -")
        
        self.info_layout.addWidget(self.lbl_code)
        self.info_layout.addWidget(self.lbl_lon)
        self.info_layout.addWidget(self.lbl_lat)
        self.info_layout.addWidget(self.lbl_coh)
        self.info_layout.addStretch()
        
        # 2. Controls Bar
        self.ctrl_layout = QHBoxLayout()
        self.lbl_mode = QLabel("Component:")
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Global", "East (E)", "Up (U)", "All (G, E, U)"])
        
        self.btn_export = QPushButton("Export CSV")
        self.btn_export.clicked.connect(self.export_csv)

        self.chk_residual = QCheckBox("Residual vs linear fit")
        self.chk_residual.setToolTip(
            "Second panel: scatter of (displacement − OLS line). "
            "Top panel shows the same linear trend (dashed)."
        )
        self.chk_residual.stateChanged.connect(self.replot)
        
        self.ctrl_layout.addWidget(self.lbl_mode)
        self.ctrl_layout.addWidget(self.combo_mode)
        self.ctrl_layout.addWidget(self.chk_residual)
        self.ctrl_layout.addStretch()
        self.ctrl_layout.addWidget(self.btn_export)
        
        # 3. Matplotlib Figure
        self.figure = Figure(tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax_res = None  # residual axis when two-panel layout is used
        self.mpl_toolbar = NavigationToolbar(self.canvas, self.main_widget)
        
        # Assemble logic
        self.layout.addLayout(self.info_layout)
        self.layout.addLayout(self.ctrl_layout)
        self.layout.addWidget(self.mpl_toolbar)
        self.layout.addWidget(self.canvas)
        
        self.setWidget(self.main_widget)
        
        # Internal data storage
        self.current_data = None # List of dicts
        self.current_dates = None
        self.current_meta = {}

        # Connect combo change to replot
        self.combo_mode.currentIndexChanged.connect(self.replot)

    def update_data(self, dates, data_all, meta):
        """Update the plot with new PS point data."""
        self.current_dates = dates
        self.current_data = data_all
        self.current_meta = meta
        
        # Update Info Bar
        self.lbl_code.setText(f"ID: {meta.get('CODE', 'N/A')}")
        self.lbl_lon.setText(f"Lon: {meta.get('LON', 'N/A'):.6f}")
        self.lbl_lat.setText(f"Lat: {meta.get('LAT', 'N/A'):.6f}")
        self.lbl_coh.setText(f"Coh: {meta.get('COHERENCE', 'N/A'):.2f}")
        
        self.replot()

    def zero_ref(self, series):
        if not series: return series
        # Find first non-nan
        first_val = np.nan
        for v in series:
            if not np.isnan(v):
                first_val = v
                break
        if not np.isnan(first_val) and first_val != 0:
            return [v - first_val for v in series]
        return series

    @staticmethod
    def _ols_linear_fit(dates, y_list):
        """OLS slope/intercept on matplotlib date numbers; ignores NaNs."""
        y = np.asarray(y_list, dtype=np.float64)
        t = mdates.date2num(pd.DatetimeIndex(dates))
        valid = np.isfinite(y) & np.isfinite(t)
        if valid.sum() < 2:
            return None
        slope, intercept = np.polyfit(t[valid], y[valid], 1)
        fit = slope * t + intercept
        resid = y - fit
        rmse = float(np.sqrt(np.nanmean(resid[valid] ** 2)))
        std = float(np.nanstd(resid[valid], ddof=1)) if valid.sum() > 2 else float("nan")
        v_mm_yr = float(slope * 365.25)
        return {
            "slope": float(slope),
            "intercept": float(intercept),
            "fit": fit,
            "residual": resid,
            "rmse_mm": rmse,
            "std_mm": std,
            "vel_mm_per_yr": v_mm_yr,
            "valid": valid,
        }

    def replot(self):
        if self.current_data is None or self.current_dates is None:
            return
            
        mode = self.combo_mode.currentText()
        self.figure.clear()
        show_res = self.chk_residual.isChecked() and mode in (
            "Global",
            "East (E)",
            "Up (U)",
        )
        if show_res:
            self.ax = self.figure.add_subplot(211)
            self.ax_res = self.figure.add_subplot(212, sharex=self.ax)
        else:
            self.ax = self.figure.add_subplot(111)
            self.ax_res = None

        if mode == "Global":
            vals = self.zero_ref([d['Global'] for d in self.current_data])
            self.ax.plot(self.current_dates, vals, marker='o', label='Global', color='black')
        elif mode == "East (E)":
            vals = self.zero_ref([d['East'] for d in self.current_data])
            self.ax.plot(self.current_dates, vals, marker='o', label='East Component', color='red')
        elif mode == "Up (U)":
            vals = self.zero_ref([d['Up'] for d in self.current_data])
            self.ax.plot(self.current_dates, vals, marker='o', label='Up Component', color='blue')
        elif mode == "All (G, E, U)":
            g_vals = self.zero_ref([d['Global'] for d in self.current_data])
            e_vals = self.zero_ref([d['East'] for d in self.current_data])
            u_vals = self.zero_ref([d['Up'] for d in self.current_data])
            self.ax.plot(self.current_dates, g_vals, marker='o', label='Global', color='black', alpha=0.5, linestyle='--')
            self.ax.plot(self.current_dates, e_vals, marker='s', label='East Component', color='red')
            self.ax.plot(self.current_dates, u_vals, marker='^', label='Up Component', color='blue')

        stats_txt = ""
        if show_res and mode in ("Global", "East (E)", "Up (U)"):
            fit_info = self._ols_linear_fit(self.current_dates, vals)
            if fit_info is not None:
                v = fit_info["valid"]
                self.ax.plot(
                    self.current_dates,
                    fit_info["fit"],
                    "--",
                    color="tab:orange",
                    lw=1.8,
                    label="OLS linear",
                )
                self.ax_res.axhline(0.0, color="black", lw=0.8)
                dt_idx = pd.DatetimeIndex(self.current_dates)
                self.ax_res.scatter(
                    dt_idx[v],
                    fit_info["residual"][v],
                    s=22,
                    color="tab:green",
                    alpha=0.85,
                    zorder=3,
                )
                self.ax_res.set_ylabel("Residual (mm)")
                self.ax_res.grid(True, linestyle="--", alpha=0.6)
                stats_txt = (
                    f"σ(resid)={fit_info['std_mm']:.2f} mm  |  "
                    f"RMSE={fit_info['rmse_mm']:.2f} mm  |  "
                    f"v≈{fit_info['vel_mm_per_yr']:.2f} mm/yr (OLS)"
                )
                self.ax_res.set_title(stats_txt, fontsize=9)

        title = f"PS Time-series (Mode: {mode})"
        if mode == "All (G, E, U)" and self.chk_residual.isChecked():
            title += " — enable single component to see residual panel"
        self.ax.set_title(title, fontsize=10)
        if not show_res:
            self.ax.set_xlabel("Date")
        self.ax.set_ylabel("Relative Displacement (mm)")
        self.ax.grid(True, linestyle='--', alpha=0.6)
        self.ax.axhline(0, color='black', linewidth=0.8)
        self.ax.legend(prop={'size': 8})
        if show_res:
            self.ax_res.set_xlabel("Date")
        
        # Formatting X axis nicely
        self.figure.autofmt_xdate()
        self.canvas.draw()

    def export_csv(self):
        if self.current_data is None: return
        
        path, _ = QFileDialog.getSaveFileName(self, "Export TS Data", "", "CSV Files (*.csv)")
        if path:
            df = pd.DataFrame(self.current_data)
            df['Date'] = self.current_dates
            # Reorder columns
            cols = ['Date', 'Global', 'East', 'Up']
            df = df[cols]

            mode = self.combo_mode.currentText()
            key_map = {
                "Global": "Global",
                "East (E)": "East",
                "Up (U)": "Up",
            }
            if mode in key_map:
                comp = key_map[mode]
                z = self.zero_ref([d[comp] for d in self.current_data])
                fit_info = self._ols_linear_fit(self.current_dates, z)
                if fit_info is not None:
                    df[f"{comp}_zero_ref_mm"] = z
                    df[f"{comp}_ols_fit_mm"] = fit_info["fit"]
                    df[f"{comp}_residual_vs_ols_mm"] = fit_info["residual"]

            df.to_csv(path, index=False)
            print(f"Exported to {path}")
