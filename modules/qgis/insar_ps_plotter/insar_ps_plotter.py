from qgis.PyQt.QtCore import QCoreApplication, Qt
from qgis.PyQt.QtWidgets import QAction
from qgis.PyQt.QtGui import QIcon
from qgis.core import QgsProject
import os

from .ps_plotter_tool import PSPlotterTool, PSProfileTool
from .ts_viewer_dock import PSTimeSeriesViewer


class InSARPlotter:
    def __init__(self, iface):
        self.iface       = iface
        self.plugin_dir  = os.path.dirname(__file__)
        self.action      = None
        self.menu_name   = "&InSAR PS Plotter"
        self.tool        = None      # PSPlotterTool  (click-identify)
        self.prof_tool   = None      # PSProfileTool  (two-click line)
        self.dock        = None

        self.iface.insar_plotter_plugin = self

    def tr(self, message):
        return QCoreApplication.translate("InSARPlotter", message)

    def initGui(self):
        icon_path = os.path.join(self.plugin_dir, "icon.png")
        icon = QIcon(icon_path) if os.path.exists(icon_path) else QIcon()

        self.action = QAction(icon, self.tr("InSAR PS Plotter"), self.iface.mainWindow())
        self.action.setToolTip(self.tr("Click on a PS point to plot time-series"))
        self.action.setCheckable(True)
        self.action.toggled.connect(self.run)

        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu(self.menu_name, self.action)

        # Dock
        self.dock = PSTimeSeriesViewer(self.iface.mainWindow())
        self.iface.addDockWidget(Qt.BottomDockWidgetArea, self.dock)
        self.dock.hide()

        # Wire profile draw request: dock button → switch to profile tool
        self.dock.profile_draw_requested.connect(self._activate_profile_tool)

    def unload(self):
        if self.action:
            self.iface.removePluginMenu(self.menu_name, self.action)
            self.iface.removeToolBarIcon(self.action)
            self.action.setChecked(False)

        if self.dock:
            self.iface.removeDockWidget(self.dock)
            self.dock.deleteLater()

        canvas = self.iface.mapCanvas()
        for t in (self.tool, self.prof_tool):
            if t and canvas.mapTool() == t:
                canvas.setMapTool(None)

        if hasattr(self.iface, "insar_plotter_plugin"):
            del self.iface.insar_plotter_plugin

    # -------------------------------------------------------------------------

    def run(self, checked):
        canvas = self.iface.mapCanvas()
        if checked:
            if not self.tool:
                self.tool = PSPlotterTool(self.iface, self.dock)
                self.tool.deactivated.connect(lambda: self.action.setChecked(False))
            canvas.setMapTool(self.tool)
            self.dock.show()
            self.dock.raise_()
        else:
            if canvas.mapTool() in (self.tool, self.prof_tool):
                canvas.setMapTool(None)

    # -------------------------------------------------------------------------

    def _activate_profile_tool(self):
        """Switch canvas to PSProfileTool; called when dock emits profile_draw_requested."""
        canvas = self.iface.mapCanvas()

        if not self.prof_tool:
            self.prof_tool = PSProfileTool(canvas, self._active_layer)
            self.prof_tool.profile_ready.connect(self._on_profile_ready)
            self.prof_tool.deactivated.connect(self._on_profile_tool_deactivated)

        canvas.setMapTool(self.prof_tool)

    def _on_profile_ready(self, pt1, pt2, layer):
        """Receive drawn line from PSProfileTool, hand off to dock."""
        canvas = self.iface.mapCanvas()
        # Restore click-identify tool if it was active before
        if self.tool:
            canvas.setMapTool(self.tool)

        if self.dock:
            self.dock.on_profile_done(pt1, pt2, layer)

    def _on_profile_tool_deactivated(self):
        if self.dock:
            self.dock.btn_draw.setChecked(False)

    def _active_layer(self):
        """Return currently selected/active vector layer (for profile queries)."""
        layer = self.iface.activeLayer()
        if layer is None:
            # Fallback: first vector layer in project
            for lyr in QgsProject.instance().mapLayers().values():
                from qgis.core import QgsVectorLayer
                if isinstance(lyr, QgsVectorLayer):
                    return lyr
        return layer
