from qgis.PyQt.QtWidgets import QDockWidget, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QPushButton, QFileDialog
from qgis.PyQt.QtCore import Qt, pyqtSignal
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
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
        
        self.ctrl_layout.addWidget(self.lbl_mode)
        self.ctrl_layout.addWidget(self.combo_mode)
        self.ctrl_layout.addStretch()
        self.ctrl_layout.addWidget(self.btn_export)
        
        # 3. Matplotlib Figure
        self.figure = Figure(tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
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

    def replot(self):
        if self.current_data is None or self.current_dates is None:
            return
            
        mode = self.combo_mode.currentText()
        self.ax.clear()
        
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

        self.ax.set_title(f"PS Time-series (Mode: {mode})", fontsize=10)
        self.ax.set_xlabel("Date")
        self.ax.set_ylabel("Relative Displacement (mm)")
        self.ax.grid(True, linestyle='--', alpha=0.6)
        self.ax.axhline(0, color='black', linewidth=0.8)
        self.ax.legend(prop={'size': 8})
        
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
            df.to_csv(path, index=False)
            print(f"Exported to {path}")
