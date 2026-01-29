from qgis.PyQt.QtCore import QCoreApplication, Qt
from qgis.PyQt.QtWidgets import QAction
from qgis.PyQt.QtGui import QIcon
import os

from .ps_plotter_tool import PSPlotterTool
from .ts_viewer_dock import PSTimeSeriesViewer

class InSARPlotter:
    def __init__(self, iface):
        self.iface = iface
        self.plugin_dir = os.path.dirname(__file__)
        self.action = None
        self.menu_name = "&InSAR PS Plotter"
        self.tool = None
        self.dock = None
        
        # Store reference for the map tool
        self.iface.insar_plotter_plugin = self

    def tr(self, message):
        return QCoreApplication.translate("InSARPlotter", message)

    def initGui(self):
        icon_path = os.path.join(self.plugin_dir, "icon.png")
        icon = QIcon(icon_path) if os.path.exists(icon_path) else QIcon()

        # 1. Selection Action
        self.action = QAction(icon, self.tr("InSAR PS Plotter"), self.iface.mainWindow())
        self.action.setToolTip(self.tr("Click on a PS point to plot time-series"))
        self.action.setStatusTip(self.tr("Activate PS time-series plotting tool"))
        self.action.setCheckable(True)
        self.action.toggled.connect(self.run)

        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu(self.menu_name, self.action)

        # 2. Initialize Dock Widget (hidden by default)
        self.dock = PSTimeSeriesViewer(self.iface.mainWindow())
        self.iface.addDockWidget(Qt.BottomDockWidgetArea, self.dock)
        self.dock.hide()

    def unload(self):
        if self.action:
            self.iface.removePluginMenu(self.menu_name, self.action)
            self.iface.removeToolBarIcon(self.action)
            self.action.setChecked(False)

        if self.dock:
            self.iface.removeDockWidget(self.dock)
            self.dock.deleteLater()

        if self.tool:
            canvas = self.iface.mapCanvas()
            if canvas.mapTool() == self.tool:
                canvas.setMapTool(None)
            self.tool = None
            
        if hasattr(self.iface, 'insar_plotter_plugin'):
            del self.iface.insar_plotter_plugin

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
            if canvas.mapTool() == self.tool:
                canvas.setMapTool(None)
            # We keep the dock visible even if tool is inactive, 
            # as typical for PS TS Viewer plugins unless explicitly closed.
