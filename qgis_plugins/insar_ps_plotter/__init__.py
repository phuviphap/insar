def classFactory(iface):
    from .insar_ps_plotter import InSARPlotter
    return InSARPlotter(iface)
