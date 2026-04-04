import math
import re

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from qgis.PyQt.QtWidgets import (
    QDockWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton, QFileDialog,
    QCheckBox, QTabWidget, QDoubleSpinBox,
)
from qgis.PyQt.QtCore import Qt, pyqtSignal


class PSTimeSeriesViewer(QDockWidget):
    """Dock widget: time-series viewer + profile cross-section for InSAR PS."""

    # Emitted when user clicks "Draw Profile Line"
    profile_draw_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__("InSAR PS Viewer", parent)
        self.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.RightDockWidgetArea)
        self.setObjectName("InSARPSViewer")

        self.main_widget = QWidget()
        root = QVBoxLayout(self.main_widget)
        root.setContentsMargins(4, 4, 4, 4)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        self._build_ts_tab()
        self._build_profile_tab()

        self.setWidget(self.main_widget)

        # Internal state
        self.current_dates = None       # list[datetime] – D* displacement
        self.current_data  = None       # list[dict]     – {Global, East, Up}
        self.current_meta  = {}
        self._s_dates      = []         # list[datetime] – S_* seasonal
        self._s_data       = []         # list[float]
        self.profile_results = None     # list[dict] from _compute_profile

    # =========================================================================
    # Tab 0 – Time Series
    # =========================================================================

    def _build_ts_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        # Info bar
        info = QHBoxLayout()
        self.lbl_code = QLabel("ID: -")
        self.lbl_lon  = QLabel("Lon: -")
        self.lbl_lat  = QLabel("Lat: -")
        self.lbl_coh  = QLabel("Coh: -")
        self.lbl_hgt  = QLabel("H: -")
        self.lbl_vlos = QLabel("VLOS: -")
        for lbl in (self.lbl_code, self.lbl_lon, self.lbl_lat,
                    self.lbl_coh, self.lbl_hgt, self.lbl_vlos):
            info.addWidget(lbl)
        info.addStretch()

        # Controls
        ctrl = QHBoxLayout()

        self.combo_coltype = QComboBox()
        self.combo_coltype.addItems(["Displacement (D*)", "Seasonal (S_*)"])
        self.combo_coltype.setToolTip(
            "Select column group to display.\n"
            "Displacement (D*): DYYYYMMDD columns (raw or smoothed).\n"
            "Seasonal (S_*): S_YYYYMMDD columns from _SEA shapefile."
        )
        self.combo_coltype.currentIndexChanged.connect(self.replot)

        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Global", "East (E)", "Up (U)", "All (G, E, U)"])
        self.combo_mode.currentIndexChanged.connect(self.replot)

        self.chk_residual = QCheckBox("Residual vs linear")
        self.chk_residual.setToolTip(
            "Second panel: displacement − OLS linear fit."
        )
        self.chk_residual.stateChanged.connect(self.replot)

        self.btn_export = QPushButton("Export CSV")
        self.btn_export.clicked.connect(self.export_csv)

        for lbl, combo in (("Column:", self.combo_coltype), ("Component:", self.combo_mode)):
            ctrl.addWidget(QLabel(lbl))
            ctrl.addWidget(combo)
        ctrl.addWidget(self.chk_residual)
        ctrl.addStretch()
        ctrl.addWidget(self.btn_export)

        # Matplotlib
        self.ts_fig    = Figure(tight_layout=True)
        self.ts_canvas = FigureCanvas(self.ts_fig)
        self.ts_tb     = NavigationToolbar(self.ts_canvas, w)

        layout.addLayout(info)
        layout.addLayout(ctrl)
        layout.addWidget(self.ts_tb)
        layout.addWidget(self.ts_canvas)

        self.tabs.addTab(w, "Time Series")

    # =========================================================================
    # Tab 1 – Profile
    # =========================================================================

    def _build_profile_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        ctrl = QHBoxLayout()

        self.btn_draw = QPushButton("✏ Draw Profile Line")
        self.btn_draw.setCheckable(True)
        self.btn_draw.setToolTip(
            "Click two points on the map to define a profile line.\n"
            "Points within the buffer distance of the line will be included."
        )
        self.btn_draw.clicked.connect(self._on_draw_clicked)

        self.spin_buffer = QDoubleSpinBox()
        self.spin_buffer.setRange(1, 10000)
        self.spin_buffer.setValue(50)
        self.spin_buffer.setSuffix(" m")
        self.spin_buffer.setToolTip("Maximum perpendicular distance from profile line to include points.")

        self.combo_prof_val = QComboBox()
        self.combo_prof_val.addItem("VLOS (mm/yr)")
        self.combo_prof_val.setToolTip(
            "Select the attribute to overlay on the profile.\n"
            "VLOS: LOS velocity. HEIGHT: elevation. D*/S_*: time-series epoch."
        )
        self.combo_prof_val.currentIndexChanged.connect(self._replot_profile)

        ctrl.addWidget(self.btn_draw)
        ctrl.addWidget(QLabel("Buffer:"))
        ctrl.addWidget(self.spin_buffer)
        ctrl.addWidget(QLabel("Overlay:"))
        ctrl.addWidget(self.combo_prof_val)
        ctrl.addStretch()

        self.lbl_profile_info = QLabel(
            "Click 'Draw Profile Line', then click two points on the map."
        )
        self.lbl_profile_info.setWordWrap(True)

        self.prof_fig    = Figure(tight_layout=True)
        self.prof_canvas = FigureCanvas(self.prof_fig)
        self.prof_tb     = NavigationToolbar(self.prof_canvas, w)

        layout.addLayout(ctrl)
        layout.addWidget(self.lbl_profile_info)
        layout.addWidget(self.prof_tb)
        layout.addWidget(self.prof_canvas)

        self.tabs.addTab(w, "Profile")

    def _on_draw_clicked(self, checked):
        if checked:
            self.lbl_profile_info.setText(
                "Click first point → then second point to complete the profile."
            )
            self.profile_draw_requested.emit()
        else:
            self.lbl_profile_info.setText("Draw cancelled.")

    # =========================================================================
    # Public API – Time Series
    # =========================================================================

    def update_data(self, dates, data_all, meta, s_dates=None, s_data=None):
        """Update time-series panel with new PS point.

        Parameters
        ----------
        dates    : list[datetime] – epochs for D* displacement columns
        data_all : list[dict]     – {Global, East, Up} per epoch
        meta     : dict           – CODE, LON, LAT, COHERENCE, HEIGHT, VLOS
        s_dates  : list[datetime] – epochs for S_* seasonal columns (may be empty)
        s_data   : list[float]   – seasonal values (may be empty)
        """
        self.current_dates = dates
        self.current_data  = data_all
        self.current_meta  = meta
        self._s_dates      = s_dates or []
        self._s_data       = s_data  or []

        self.lbl_code.setText(f"ID: {meta.get('CODE', 'N/A')}")
        self.lbl_lon.setText(f"Lon: {meta.get('LON', 0.0):.6f}")
        self.lbl_lat.setText(f"Lat: {meta.get('LAT', 0.0):.6f}")
        coh = meta.get('COHERENCE', 0.0)
        try:
            self.lbl_coh.setText(f"Coh: {float(coh):.2f}")
        except Exception:
            self.lbl_coh.setText(f"Coh: {coh}")
        hgt  = meta.get('HEIGHT', np.nan)
        vlos = meta.get('VLOS', np.nan)
        try:
            self.lbl_hgt.setText(f"H: {float(hgt):.1f} m")
        except Exception:
            self.lbl_hgt.setText("H: -")
        try:
            self.lbl_vlos.setText(f"VLOS: {float(vlos):.2f} mm/yr")
        except Exception:
            self.lbl_vlos.setText("VLOS: -")

        # Auto-select column type based on available data
        has_d = bool(dates)
        has_s = bool(s_dates)
        if has_s and not has_d:
            self.combo_coltype.setCurrentIndex(1)
        else:
            self.combo_coltype.setCurrentIndex(0)

        self.tabs.setCurrentIndex(0)
        self.replot()

    # =========================================================================
    # Time-series plotting
    # =========================================================================

    @staticmethod
    def _zero_ref(series):
        for v in series:
            if v is not None and not np.isnan(v):
                return [x - v for x in series]
        return list(series)

    @staticmethod
    def _ols_fit(dates, y_list):
        y = np.asarray(y_list, dtype=np.float64)
        t = mdates.date2num(pd.DatetimeIndex(dates))
        valid = np.isfinite(y) & np.isfinite(t)
        if valid.sum() < 2:
            return None
        slope, intercept = np.polyfit(t[valid], y[valid], 1)
        fit   = slope * t + intercept
        resid = y - fit
        return {
            "fit":         fit,
            "residual":    resid,
            "rmse_mm":     float(np.sqrt(np.nanmean(resid[valid] ** 2))),
            "std_mm":      float(np.nanstd(resid[valid], ddof=1)) if valid.sum() > 2 else float("nan"),
            "vel_mm_yr":   float(slope * 365.25),
            "valid":       valid,
        }

    def replot(self):
        coltype = self.combo_coltype.currentText()
        if coltype.startswith("Seasonal") and self._s_dates:
            self._plot_seasonal()
        else:
            self._plot_displacement()

    def _plot_displacement(self):
        if not self.current_data or not self.current_dates:
            return

        mode = self.combo_mode.currentText()
        show_res = self.chk_residual.isChecked() and mode in ("Global", "East (E)", "Up (U)")

        self.ts_fig.clear()
        if show_res:
            ax     = self.ts_fig.add_subplot(211)
            ax_res = self.ts_fig.add_subplot(212, sharex=ax)
        else:
            ax     = self.ts_fig.add_subplot(111)
            ax_res = None

        COMP = {"Global": ("Global", "black", "o"),
                "East (E)": ("East", "tab:red", "s"),
                "Up (U)":   ("Up",   "tab:blue", "^")}

        if mode in COMP:
            key, color, marker = COMP[mode]
            vals = self._zero_ref([d[key] for d in self.current_data])
            ax.plot(self.current_dates, vals, marker=marker, color=color,
                    ms=4, lw=1.2, label=mode)

            if show_res:
                fit = self._ols_fit(self.current_dates, vals)
                if fit:
                    ax.plot(self.current_dates, fit["fit"], "--",
                            color="tab:orange", lw=1.6, label="OLS linear")
                    v = fit["valid"]
                    dt_idx = pd.DatetimeIndex(self.current_dates)
                    ax_res.axhline(0, color="black", lw=0.8)
                    ax_res.scatter(dt_idx[v], fit["residual"][v],
                                   s=18, color="tab:green", alpha=0.85, zorder=3)
                    ax_res.set_ylabel("Residual (mm)")
                    ax_res.grid(True, linestyle="--", alpha=0.5)
                    ax_res.set_title(
                        f"σ={fit['std_mm']:.2f} mm  RMSE={fit['rmse_mm']:.2f} mm  "
                        f"v≈{fit['vel_mm_yr']:.2f} mm/yr (OLS)",
                        fontsize=8,
                    )
        else:  # All
            for key, color, marker in COMP.values():
                vals = self._zero_ref([d[key] for d in self.current_data])
                ax.plot(self.current_dates, vals, marker=marker, color=color,
                        ms=4, lw=1.2, alpha=0.75, label=key)

        ax.set_title(f"PS Displacement – {mode}", fontsize=10)
        ax.set_ylabel("Relative Displacement (mm)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.axhline(0, color="black", lw=0.7)
        ax.legend(prop={"size": 8})
        if show_res:
            ax_res.set_xlabel("Date")
        else:
            ax.set_xlabel("Date")

        self.ts_fig.autofmt_xdate()
        self.ts_canvas.draw()

    def _plot_seasonal(self):
        self.ts_fig.clear()
        ax = self.ts_fig.add_subplot(111)
        vals = self._zero_ref(self._s_data)
        ax.plot(self._s_dates, vals, marker="o", color="tab:purple",
                ms=4, lw=1.2, label="Seasonal (S_*)")
        ax.set_title("Seasonal Component", fontsize=10)
        ax.set_ylabel("Seasonal Displacement (mm)")
        ax.set_xlabel("Date")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.axhline(0, color="black", lw=0.7)
        ax.legend(prop={"size": 8})
        self.ts_fig.autofmt_xdate()
        self.ts_canvas.draw()

    # =========================================================================
    # Profile – public API (called by plugin when tool emits profile_ready)
    # =========================================================================

    def on_profile_done(self, pt1, pt2, layer):
        """Compute and display the cross-section profile."""
        self.btn_draw.setChecked(False)
        if layer is None:
            self.lbl_profile_info.setText("No active layer found. Select a PS layer in QGIS.")
            return

        self.lbl_profile_info.setText("Computing profile…")
        buffer_m = float(self.spin_buffer.value())

        results, d_cols, s_cols = self._compute_profile(pt1, pt2, layer, buffer_m)

        if not results:
            self.lbl_profile_info.setText(
                "No points found within buffer. Try increasing buffer size or check active layer."
            )
            return

        # Refresh overlay combo (block signals so first item is selected silently)
        self.combo_prof_val.blockSignals(True)
        self.combo_prof_val.clear()
        self.combo_prof_val.addItem("VLOS (mm/yr)")
        for c in d_cols:
            self.combo_prof_val.addItem(c)
        for c in s_cols:
            self.combo_prof_val.addItem(c)
        self.combo_prof_val.addItem("HEIGHT")
        self.combo_prof_val.blockSignals(False)

        self.profile_results = results
        extent = results[-1]["dist_m"] - results[0]["dist_m"]
        self.lbl_profile_info.setText(
            f"Profile: {len(results)} points  |  extent ≈ {extent:.0f} m"
        )
        self._replot_profile()
        self.tabs.setCurrentIndex(1)

    # =========================================================================
    # Profile – computation
    # =========================================================================

    @staticmethod
    def _attr_scalar(val):
        """Extract first scalar from attribute (handles vector string format)."""
        if val is None:
            return np.nan
        if isinstance(val, (int, float)):
            return float(val)
        s = str(val)
        if "[" in s:
            nums = re.findall(r'nan|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', s)
            for m in nums:
                if m.lower() == "nan":
                    return np.nan
                try:
                    return float(m)
                except Exception:
                    pass
            return np.nan
        try:
            return float(s)
        except Exception:
            return np.nan

    def _compute_profile(self, pt1, pt2, layer, buffer_m):
        """Return (results, d_cols, s_cols).

        results is a list of dicts sorted by distance along the profile line.
        """
        from qgis.core import QgsFeatureRequest, QgsRectangle

        mean_lat   = (pt1.y() + pt2.y()) / 2.0
        m_per_lon  = 111111.0 * math.cos(math.radians(mean_lat))
        m_per_lat  = 111111.0

        def deg2m(x, y):
            return x * m_per_lon, y * m_per_lat

        x1m, y1m = deg2m(pt1.x(), pt1.y())
        x2m, y2m = deg2m(pt2.x(), pt2.y())
        dx_m = x2m - x1m
        dy_m = y2m - y1m
        line_len_m = math.sqrt(dx_m ** 2 + dy_m ** 2)
        if line_len_m < 1e-6:
            return [], [], []

        buf_deg = buffer_m / 111111.0
        bb = QgsRectangle(
            min(pt1.x(), pt2.x()) - buf_deg,
            min(pt1.y(), pt2.y()) - buf_deg,
            max(pt1.x(), pt2.x()) + buf_deg,
            max(pt1.y(), pt2.y()) + buf_deg,
        )

        names   = layer.fields().names()
        d_cols  = sorted([n for n in names if re.match(r'^D\d{8}$', n)])
        s_cols  = sorted([n for n in names if re.match(r'^S_\d{8}$', n)])
        has_hgt = "HEIGHT" in names
        has_vlos = "VLOS" in names

        results = []
        for feat in layer.getFeatures(QgsFeatureRequest(bb)):
            geom = feat.geometry()
            if geom.isNull():
                continue
            p   = geom.asPoint()
            pxm, pym = deg2m(p.x(), p.y())

            # Signed distance along line and perpendicular distance
            t        = ((pxm - x1m) * dx_m + (pym - y1m) * dy_m) / (dx_m ** 2 + dy_m ** 2)
            proj_xm  = x1m + t * dx_m
            proj_ym  = y1m + t * dy_m
            perp_m   = math.sqrt((pxm - proj_xm) ** 2 + (pym - proj_ym) ** 2)

            if perp_m > buffer_m:
                continue

            dist_along = t * line_len_m

            height = float(feat["HEIGHT"]) if has_hgt and feat["HEIGHT"] is not None else np.nan
            vlos   = self._attr_scalar(feat["VLOS"]) if has_vlos else np.nan

            d_vals = {c: self._attr_scalar(feat[c]) for c in d_cols}
            s_vals = {}
            for c in s_cols:
                raw = feat[c]
                try:
                    s_vals[c] = float(raw) if raw is not None else np.nan
                except Exception:
                    s_vals[c] = np.nan

            results.append({
                "dist_m":  dist_along,
                "perp_m":  perp_m,
                "height":  height,
                "vlos":    vlos,
                "d_vals":  d_vals,
                "s_vals":  s_vals,
                "code":    feat["CODE"] if "CODE" in names else "",
            })

        results.sort(key=lambda r: r["dist_m"])
        return results, d_cols, s_cols

    # =========================================================================
    # Profile – plotting
    # =========================================================================

    def _replot_profile(self):
        if not self.profile_results:
            return

        sel    = self.combo_prof_val.currentText()
        dists  = [r["dist_m"] for r in self.profile_results]
        heights = [r["height"] for r in self.profile_results]

        # --- Determine overlay values ---
        if sel == "VLOS (mm/yr)":
            overlay = [r["vlos"]            for r in self.profile_results]
            y_label  = "VLOS (mm/yr)"
            cbar_lbl = "mm/yr"
        elif sel == "HEIGHT":
            overlay = heights
            y_label  = "Height (m a.s.l.)"
            cbar_lbl = "m"
        elif re.match(r'^D\d{8}$', sel):
            overlay = [r["d_vals"].get(sel, np.nan) for r in self.profile_results]
            y_label  = f"Displacement {sel[1:]} (mm)"
            cbar_lbl = "mm"
        elif re.match(r'^S_\d{8}$', sel):
            overlay = [r["s_vals"].get(sel, np.nan) for r in self.profile_results]
            y_label  = f"Seasonal {sel[2:]} (mm)"
            cbar_lbl = "mm"
        else:
            overlay = [np.nan] * len(dists)
            y_label  = ""
            cbar_lbl = ""

        self.prof_fig.clear()

        has_height  = any(not np.isnan(h) for h in heights)
        show_height = has_height and sel != "HEIGHT"

        if show_height:
            gs     = gridspec.GridSpec(2, 1, figure=self.prof_fig,
                                       height_ratios=[1, 1.6], hspace=0.38)
            ax_hgt = self.prof_fig.add_subplot(gs[0])
            ax_val = self.prof_fig.add_subplot(gs[1], sharex=ax_hgt)
        else:
            ax_hgt = None
            ax_val = self.prof_fig.add_subplot(111)

        # --- Height panel (background) ---
        if ax_hgt is not None:
            hd = [d for d, h in zip(dists, heights) if not np.isnan(h)]
            hh = [h for d, h in zip(dists, heights) if not np.isnan(h)]
            if hd:
                bar_w = max((max(dists) - min(dists)) / max(len(dists) * 1.5, 1), 0.5)
                ax_hgt.bar(hd, hh, width=bar_w, color="saddlebrown", alpha=0.55, label="Height")
                # Baseline from minimum height
                ax_hgt.set_ylim(bottom=min(hh) - 0.05 * (max(hh) - min(hh) + 1))
            ax_hgt.set_ylabel("Height (m a.s.l.)", fontsize=8)
            ax_hgt.set_title("Elevation along profile", fontsize=9)
            ax_hgt.grid(True, linestyle="--", alpha=0.4)
            ax_hgt.legend(prop={"size": 7}, loc="upper right")
            ax_hgt.tick_params(axis="x", labelbottom=False)

        # --- Displacement / value panel ---
        ov_valid = [(d, v) for d, v in zip(dists, overlay) if not np.isnan(v)]
        if ov_valid:
            od, ov = zip(*ov_valid)
            ov_arr = np.asarray(ov)
            vmin   = float(np.nanpercentile(ov_arr, 5))
            vmax   = float(np.nanpercentile(ov_arr, 95))
            if abs(vmax - vmin) < 1e-9:
                vmin -= 0.5; vmax += 0.5

            sc = ax_val.scatter(od, ov, c=ov_arr, cmap="RdBu_r", s=30,
                                zorder=3, vmin=vmin, vmax=vmax)
            ax_val.axhline(0, color="black", lw=0.8, linestyle="--", alpha=0.6)
            cbar = self.prof_fig.colorbar(sc, ax=ax_val, pad=0.01, fraction=0.03)
            cbar.set_label(cbar_lbl, fontsize=8)

        ax_val.set_xlabel("Distance along profile (m)", fontsize=8)
        ax_val.set_ylabel(y_label, fontsize=8)
        ax_val.set_title(y_label, fontsize=9)
        ax_val.grid(True, linestyle="--", alpha=0.4)

        self.prof_canvas.draw()

    # =========================================================================
    # Export
    # =========================================================================

    def export_csv(self):
        if self.current_data is None and not self._s_dates:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export TS Data", "", "CSV Files (*.csv)")
        if not path:
            return

        coltype = self.combo_coltype.currentText()
        if coltype.startswith("Seasonal") and self._s_dates:
            df = pd.DataFrame({"Date": self._s_dates, "Seasonal_mm": self._s_data})
        else:
            mode    = self.combo_mode.currentText()
            df      = pd.DataFrame(self.current_data)
            df["Date"] = self.current_dates
            df = df[["Date"] + [c for c in ("Global", "East", "Up") if c in df.columns]]

            comp_map = {"Global": "Global", "East (E)": "East", "Up (U)": "Up"}
            if mode in comp_map:
                comp = comp_map[mode]
                z    = self._zero_ref([d[comp] for d in self.current_data])
                fit  = self._ols_fit(self.current_dates, z)
                if fit:
                    df[f"{comp}_zero_ref_mm"]       = z
                    df[f"{comp}_ols_fit_mm"]        = fit["fit"]
                    df[f"{comp}_residual_ols_mm"]   = fit["residual"]

        df.to_csv(path, index=False)
        print(f"Exported to {path}")
