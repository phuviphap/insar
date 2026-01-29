from qgis.gui import QgsMapToolIdentify
from qgis.core import QgsProject, QgsVectorLayer
from qgis.PyQt.QtWidgets import QMessageBox
import matplotlib.pyplot as plt
import numpy as np
import re
import pandas as pd

class PSPlotterTool(QgsMapToolIdentify):
    def __init__(self, iface, dock):
        super().__init__(iface.mapCanvas())
        self.iface = iface
        self.dock = dock

    def deactivate(self):
        """Standard QgsMapTool deactivate call."""
        super().deactivate()

    def canvasReleaseEvent(self, event):
        # Identify features at the clicked point
        # Mode: TopDownStopAtFirst (stops at first layer with features)
        # Type: VectorLayer (only interested in vector data)
        found_features = self.identify(event.x(), event.y(), self.TopDownStopAtFirst, self.VectorLayer) or []
        
        if not found_features:
            return

        # Get the first feature identified
        feature = found_features[0].mFeature
        layer = found_features[0].mLayer
        
        self.process_feature(feature, layer)

    def parse_vector_all_components(self, val):
        """
        Parses vector strings like '[d_global, dE, dN, dU, ...]' 
        Returns a dictionary with Global, East, and Up components.
        """
        if not isinstance(val, str) or '[' not in val:
            try:
                v = float(val)
                return {'Global': v, 'East': np.nan, 'Up': np.nan}
            except:
                return {'Global': 0.0, 'East': 0.0, 'Up': 0.0}
                
        pattern = r'nan|[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+'
        matches = re.findall(pattern, val)
        
        if not matches:
            return {'Global': 0.0, 'East': 0.0, 'Up': 0.0}
            
        values = []
        for m in matches:
            if m.lower() == 'nan':
                values.append(np.nan)
            else:
                try:
                    values.append(float(m))
                except:
                    values.append(np.nan)
        
        # Vector structure: [d_global, dE, dN, dU, err_global, errE, errN, errU]
        result = {'Global': np.nan, 'East': np.nan, 'Up': np.nan}
        if len(values) >= 1: result['Global'] = values[0]
        if len(values) >= 2: result['East'] = values[1]
        if len(values) >= 4: result['Up'] = values[3]
        
        return result

    def process_feature(self, feature, layer):
        attrs = feature.attributes()
        fields = layer.fields()
        
        # Identify DYYYYMMDD columns
        d_cols = []
        d_indices = []
        for i, field in enumerate(fields):
            name = field.name()
            if re.match(r'^D\d{8}$', name):
                d_cols.append(name)
                d_indices.append(i)
        
        if not d_cols:
            QMessageBox.information(None, "No Data", "No time-series columns (DYYYYMMDD) found in this layer.")
            return

        # Sort columns by date
        sorted_indices = sorted(range(len(d_cols)), key=lambda i: d_cols[i])
        sorted_dates = [d_cols[i] for i in sorted_indices]
        
        # Fetch values and filter out NaNs in Global component
        full_dates = [pd.to_datetime(d[1:], format='%Y%m%d') for d in sorted_dates]
        raw_data = []
        for i in sorted_indices:
            raw_val = attrs[d_indices[i]]
            raw_data.append(self.parse_vector_all_components(raw_val))
            
        # Filter: Skip indices where Global is NaN
        valid_indices = [i for i, d in enumerate(raw_data) if not np.isnan(d['Global'])]
        
        if not valid_indices:
            QMessageBox.information(None, "No Data", "All Global values are NaN for this point.")
            return
            
        dates = [full_dates[i] for i in valid_indices]
        data_all = [raw_data[i] for i in valid_indices]
        
        # Prepare point metadata
        meta = {
            'CODE': feature['CODE'] if 'CODE' in fields.names() else "N/A",
            'LON': feature.geometry().asPoint().x() if not feature.geometry().isNull() else 0.0,
            'LAT': feature.geometry().asPoint().y() if not feature.geometry().isNull() else 0.0,
            'COHERENCE': feature['COHERENCE'] if 'COHERENCE' in fields.names() else 0.0
        }
        
        # Send data to Dock Widget
        if self.dock:
            self.dock.update_data(dates, data_all, meta)
            self.dock.show()
