from qgis.gui import QgsMapToolIdentify, QgsMapTool, QgsRubberBand
from qgis.core import QgsWkbTypes
from qgis.PyQt.QtWidgets import QMessageBox
from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtGui import QColor
import numpy as np
import re
import pandas as pd


class PSPlotterTool(QgsMapToolIdentify):
    """Click-to-identify tool: reads D* (displacement) and S_* (seasonal) columns."""

    def __init__(self, iface, dock):
        super().__init__(iface.mapCanvas())
        self.iface = iface
        self.dock = dock

    def deactivate(self):
        super().deactivate()

    def canvasReleaseEvent(self, event):
        found = self.identify(event.x(), event.y(), self.TopDownStopAtFirst, self.VectorLayer) or []
        if not found:
            return
        self.process_feature(found[0].mFeature, found[0].mLayer)

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_vector(val):
        """Parse scalar or vector-string attribute → {Global, East, Up}."""
        if val is None:
            return {'Global': np.nan, 'East': np.nan, 'Up': np.nan}
        s = str(val)
        if '[' not in s:
            try:
                v = float(s)
                return {'Global': v, 'East': np.nan, 'Up': np.nan}
            except Exception:
                return {'Global': np.nan, 'East': np.nan, 'Up': np.nan}
        nums = re.findall(r'nan|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', s)
        values = []
        for m in nums:
            if m.lower() == 'nan':
                values.append(np.nan)
            else:
                try:
                    values.append(float(m))
                except Exception:
                    values.append(np.nan)
        result = {'Global': np.nan, 'East': np.nan, 'Up': np.nan}
        if len(values) >= 1:
            result['Global'] = values[0]
        if len(values) >= 2:
            result['East'] = values[1]
        if len(values) >= 4:
            result['Up'] = values[3]
        return result

    @staticmethod
    def _parse_scalar(val):
        """Return float from attribute (scalar or first element of vector string)."""
        if val is None:
            return np.nan
        if isinstance(val, (int, float)):
            return float(val)
        s = str(val)
        if '[' in s:
            nums = re.findall(r'nan|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', s)
            for m in nums:
                if m.lower() == 'nan':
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

    # ------------------------------------------------------------------
    # Feature processing
    # ------------------------------------------------------------------

    def process_feature(self, feature, layer):
        attrs = feature.attributes()
        fields = layer.fields()
        names = fields.names()

        # Detect D* and S_* columns
        d_pairs = sorted(
            [(i, n) for i, n in enumerate(names) if re.match(r'^D\d{8}$', n)],
            key=lambda x: x[1],
        )
        s_pairs = sorted(
            [(i, n) for i, n in enumerate(names) if re.match(r'^S_\d{8}$', n)],
            key=lambda x: x[1],
        )

        if not d_pairs and not s_pairs:
            QMessageBox.information(
                None, "No Data",
                "No time-series columns (DYYYYMMDD or S_YYYYMMDD) found in this layer.",
            )
            return

        # --- Displacement D* (scalar or vector format) ---
        dates_d, data_d = [], []
        for idx, name in d_pairs:
            parsed = self._parse_vector(attrs[idx])
            if not np.isnan(parsed['Global']):
                dates_d.append(pd.to_datetime(name[1:], format='%Y%m%d'))
                data_d.append(parsed)

        # --- Seasonal S_* (always scalar) ---
        dates_s, data_s = [], []
        for idx, name in s_pairs:
            v = self._parse_scalar(attrs[idx])
            dates_s.append(pd.to_datetime(name[2:], format='%Y%m%d'))
            data_s.append(v)

        if not dates_d and not dates_s:
            QMessageBox.information(None, "No Data", "All time-series values are NaN for this point.")
            return

        meta = {
            'CODE':      feature['CODE']      if 'CODE'      in names else 'N/A',
            'LON':       feature.geometry().asPoint().x() if not feature.geometry().isNull() else 0.0,
            'LAT':       feature.geometry().asPoint().y() if not feature.geometry().isNull() else 0.0,
            'COHERENCE': feature['COHERENCE'] if 'COHERENCE' in names else 0.0,
            'HEIGHT':    feature['HEIGHT']    if 'HEIGHT'    in names else np.nan,
            'VLOS':      self._parse_scalar(feature['VLOS']) if 'VLOS' in names else np.nan,
        }

        if self.dock:
            self.dock.update_data(dates_d, data_d, meta, s_dates=dates_s, s_data=data_s)
            self.dock.show()


# ---------------------------------------------------------------------------

class PSProfileTool(QgsMapTool):
    """Two-click rubber-band line tool for profile cross-section.

    Emits ``profile_ready(pt1, pt2, layer)`` after the second click.
    ``layer_getter`` is a callable that returns the target QgsVectorLayer.
    """

    profile_ready = pyqtSignal(object, object, object)

    def __init__(self, canvas, layer_getter):
        super().__init__(canvas)
        self._layer_getter = layer_getter
        self._start = None
        self._rb = QgsRubberBand(canvas, QgsWkbTypes.LineGeometry)
        self._rb.setColor(QColor(255, 80, 0))
        self._rb.setWidth(2)
        self._rb.setLineStyle(0x3333)  # dashed

    def canvasPressEvent(self, event):
        pt = self.toMapCoordinates(event.pos())
        if self._start is None:
            self._start = pt
            self._rb.reset(QgsWkbTypes.LineGeometry)
            self._rb.addPoint(pt, True)
        else:
            self._rb.addPoint(pt, True)
            layer = self._layer_getter()
            self.profile_ready.emit(self._start, pt, layer)
            self._start = None
            self._rb.reset(QgsWkbTypes.LineGeometry)

    def canvasMoveEvent(self, event):
        if self._start is not None:
            pt = self.toMapCoordinates(event.pos())
            if self._rb.numberOfVertices() < 2:
                self._rb.addPoint(pt, True)
            else:
                self._rb.movePoint(pt)

    def deactivate(self):
        self._rb.reset(QgsWkbTypes.LineGeometry)
        self._start = None
        super().deactivate()
