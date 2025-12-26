import xml.etree.ElementTree as ET
import numpy as np
from scipy.interpolate import interp1d

def read_calibration_xml(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    cal_vectors = []

    for vec in root.findall('.//calibrationVector'):
        line = int(vec.find('line').text)

        pixels = np.array(
            list(map(int, vec.find('pixel').text.split()))
        )

        sigma = np.array(
            list(map(float, vec.find('sigmaNought').text.split()))
        )

        cal_vectors.append({
            'line': line,
            'pixel': pixels,
            'sigma': sigma
        })

    return cal_vectors

def build_sigma0_grid(cal_vectors, n_lines, n_pixels):
    lines = np.array([v['line'] for v in cal_vectors])
    sigma_grid = np.zeros((len(cal_vectors), n_pixels), dtype=np.float32)

    # Interpolate in range
    for i, v in enumerate(cal_vectors):
        f = interp1d(
            v['pixel'],
            v['sigma'],
            kind='linear',
            bounds_error=False,
            fill_value='extrapolate'
        )
        sigma_grid[i, :] = f(np.arange(n_pixels))

    # Interpolate in azimuth
    full_sigma = np.zeros((n_lines, n_pixels), dtype=np.float32)

    for col in range(n_pixels):
        f = interp1d(
            lines,
            sigma_grid[:, col],
            kind='linear',
            bounds_error=False,
            fill_value='extrapolate'
        )
        full_sigma[:, col] = f(np.arange(n_lines))

    return full_sigma

def export_shapefile_from_lonlat(lons, lats, out_shapefile, crs_epsg=4326):
    """
    Exports a shapefile with Point geometries from lists/arrays of longitudes and latitudes using geopandas.

    Parameters
    ----------
    lons : array-like
        List or numpy array of longitudes.
    lats : array-like
        List or numpy array of latitudes.
    out_shapefile : str
        Output filepath for the .shp file.
    crs_epsg : int
        EPSG code for CRS. Default is 4326 (WGS84).
    """
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError:
        raise ImportError("Please install geopandas and shapely to use this function.")

    if not (len(lons) == len(lats)):
        raise ValueError("Longitude and latitude arrays must have the same length.")

    # Create list of Point geometries
    geometry = [Point(lon, lat) for lon, lat in zip(lons, lats)]
    gdf = gpd.GeoDataFrame({"id": range(len(lons))}, geometry=geometry, crs=f"EPSG:{crs_epsg}")
    gdf.to_file(out_shapefile)


if __name__ == "__main__":
    export_shapefile_from_lonlat([105.732935], [21.008247], "dev/cr.shp")
    cal_xml = r"D:\projects\insar\dev\data\S1A_IW_SLC__1SDV_20251212T225101_20251212T225129_062288_07CCA4_D67D.SAFE\annotation\calibration\calibration-s1a-iw2-slc-vv-20251212t225102-20251212t225127-062288-07cca4-005.xml"

    # --- Read calibration ---
    cal_vectors = read_calibration_xml(cal_xml)
    width, height = 24585, 4182

    # --- Build calibration factor ---
    K_sigma = build_sigma0_grid(
        cal_vectors=cal_vectors,
        n_lines=height,
        n_pixels=width,
    )
    print(K_sigma.mean())

