# type: ignore
import os
import platform
import re
import sys
import warnings

from scipy.spatial import cKDTree

# Suppress pkg_resources deprecation warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API", category=UserWarning)

import geopandas as gpd
import jenkspy
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
from affine import Affine
from shapely.geometry import Point

project_folder = os.path.split(os.path.abspath(__file__))[0].replace("\\", "/")
sys.path.append(project_folder)

from config.parser import ConfigParser
from modules.tomo.ps_parms import Parms


class StaMPSEXE:
    def __init__(self, oobj="normal", project_name="default"):
        super().__init__()
        
        if platform.system() == 'Windows':
            self.display = '-nodesktop'
        else:
            self.display = '-nodisplay'
        self.oobj = oobj
        self.project_name = project_name
        
        # Initialize config parser
        config_path = os.path.join(os.path.dirname(__file__), 'config', 'config.json')
        self.config_parser = ConfigParser(config_path)
        self.config = self.config_parser.get_project_config(self.project_name)
        self.config['processing_parameters']['current_result'] = self.config['processing_parameters']['current_result'] + '/process'
        
        # Set attributes from config
        for section, values in self.config.items():
            if isinstance(values, dict):
                for key, value in values.items():
                    setattr(self, key.upper(), value)
        
        self._load_rslcpar()
        print(f"############## Running: Step 10: StaMPS ##############")
        
    def _csvtoshp(self):
        for patch in [os.path.join(self.config['processing_parameters']['current_result'], f) for f in os.listdir(self.config['processing_parameters']['current_result']) if f.startswith('PATCH_')]:
            csv_file = [f for f in os.listdir(patch) if f.endswith('.csv')]
            folder = patch.split('/')[-2]
            if csv_file:
                data = gpd.read_file(csv_file[0])
                data.geometry = [Point(x, y) for x, y in zip(data.LON, data.LAT)]
                data.to_file(os.path.join(self.config['project_definition']['data_folder'], f"geom/{self.config['processing_parameters']['current_result'].split('/')[-1]}_{folder}.shp"))

    def _load_rslcpar(self):
        parms = Parms(self.project_name)
        parms.load()
        master_date = os.path.basename(self.config['processing_parameters']['current_result'].replace('/process', '')).split('_')[1]
        with open(os.path.join(self.config['processing_parameters']['current_result'].replace('process', 'raw'), f'rslc/{master_date}.rslc.par'), 'r') as file:
            for line in file.readlines():
                line = line.strip().split('\t')
                if line[0].startswith('range_pixel_spacing'):
                    parms.set('range_pixel_spacing', float(line[1]))
                elif line[0].startswith('near_range_slc'):
                    parms.set('near_range_slc', float(line[1]))
                elif line[0].startswith('sar_to_earth_center'):
                    parms.set('sar_to_earth_center', float(line[1]))
                elif line[0].startswith('earth_radius_below_sensor'):
                    parms.set('earth_radius_below_sensor', float(line[1]))
                elif line[0].startswith('center_range_slc'):
                    parms.set('center_range_slc', float(line[1]))
                elif line[0].startswith('azimuth_lines'):
                    parms.set('azimuth_lines', float(line[1]))
                elif line[0].startswith('prf'):
                    parms.set('prf', float(line[1]))
                elif line[0].startswith('heading'):
                    parms.set('heading', float(line[1]))
                elif line[0].startswith('radar_frequency'):
                    parms.set('lambda', 299792458 / float(line[1]))
                elif line[0].startswith('sensor'):
                    if 'ASAR' in line[1]:
                        parms.set('platform', 'ENVISAT')
                    else:
                        parms.set('platform', line[1])
        parms.save()

    def rasterize_preserve_and_stack(self, points_gdf, 
                                    columns, 
                                    pixel_size=10, 
                                    window_radius=15, 
                                    bounds=None):
        """
        Rasterize and stack multiple columns from point GeoDataFrame:
        - Preserve original values at point locations.
        - Only assign values to pixels containing points; do not interpolate or fill other pixels.
        Returns:
            stacked_raster: (bands, height, width) array
            transform: affine transform
        """
        # Ensure projected CRS
        if points_gdf.crs.is_geographic:
            raise ValueError("GeoDataFrame must use a projected CRS in meters.")
        
        # Compute bounds
        if bounds is None:
            minx, miny, maxx, maxy = points_gdf.total_bounds
            buffer = window_radius
            minx = np.floor((minx - buffer) / pixel_size) * pixel_size
            miny = np.floor((miny - buffer) / pixel_size) * pixel_size
            maxx = np.ceil((maxx + buffer) / pixel_size) * pixel_size
            maxy = np.ceil((maxy + buffer) / pixel_size) * pixel_size
            bounds = (minx, miny, maxx, maxy)
        else:
            minx, miny, maxx, maxy = bounds

        width = int(np.ceil((maxx - minx) / pixel_size))
        height = int(np.ceil((maxy - miny) / pixel_size))
        
        transform = Affine(pixel_size, 0, minx, 0, -pixel_size, maxy)

        stacked_bands = []

        point_coords = np.array([[geom.x, geom.y] for geom in points_gdf.geometry])

        for col in columns:
            values = points_gdf[col].values
            band = np.full((height, width), np.nan)

            # Assign known point values only
            for i, (x, y) in enumerate(point_coords):
                col_idx = int((x - minx) // pixel_size)
                row_idx = int((maxy - y) // pixel_size)
                if 0 <= row_idx < height and 0 <= col_idx < width:
                    band[row_idx, col_idx] = values[i]
            stacked_bands.append(band)

        stacked_array = np.stack(stacked_bands, axis=0)  # shape: (bands, height, width)
        return stacked_array, transform
    
    def snap_points_to_grid(self, points_gdf, pixel_size=10, aggregate_overlaps=True):
        """
        Snap original points to a regular grid while preserving the original point count.
        Points are moved to the nearest grid cell center.
        
        Parameters:
            points_gdf: GeoDataFrame with point geometries
            pixel_size: Grid cell size in meters (default 10m)
            aggregate_overlaps: If True, average values for points that snap to same grid cell
            
        Returns:
            GeoDataFrame with points snapped to grid centers
        """
        # Ensure projected CRS
        if points_gdf.crs.is_geographic:
            raise ValueError("GeoDataFrame must use a projected CRS in meters.")
        
        # Get point coordinates
        point_coords = np.array([[geom.x, geom.y] for geom in points_gdf.geometry])
        
        # Calculate grid bounds
        minx, miny = np.min(point_coords, axis=0)
        maxx, maxy = np.max(point_coords, axis=0)
        
        # Align bounds to grid
        grid_minx = np.floor(minx / pixel_size) * pixel_size
        grid_miny = np.floor(miny / pixel_size) * pixel_size
        
        # Snap each point to nearest grid center
        snapped_coords = []
        for x, y in point_coords:
            # Find grid cell indices
            grid_x = np.round((x - grid_minx) / pixel_size) * pixel_size + grid_minx + pixel_size/2
            grid_y = np.round((y - grid_miny) / pixel_size) * pixel_size + grid_miny + pixel_size/2
            snapped_coords.append([grid_x, grid_y])
        
        snapped_coords = np.array(snapped_coords)
        
        # Create new GeoDataFrame with snapped coordinates
        snapped_gdf = points_gdf.copy()
        snapped_gdf.geometry = [Point(x, y) for x, y in snapped_coords]
        
        if aggregate_overlaps:
            # Group by coordinates and aggregate overlapping points
            snapped_gdf['grid_x'] = [geom.x for geom in snapped_gdf.geometry]
            snapped_gdf['grid_y'] = [geom.y for geom in snapped_gdf.geometry]
            
            # Get numeric columns for aggregation
            numeric_cols = snapped_gdf.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols = [col for col in numeric_cols if col not in ['grid_x', 'grid_y']]
            
            # Aggregate overlapping points by averaging
            agg_dict = {col: 'mean' for col in numeric_cols}
            if 'CODE' in snapped_gdf.columns:
                agg_dict['CODE'] = 'first'  # Keep first CODE for each group
                
            grouped = snapped_gdf.groupby(['grid_x', 'grid_y']).agg(agg_dict).reset_index()
            
            # Recreate geometry
            grouped['geometry'] = [Point(x, y) for x, y in zip(grouped['grid_x'], grouped['grid_y'])]
            grouped = grouped.drop(columns=['grid_x', 'grid_y'])
            
            # Create final GeoDataFrame
            snapped_gdf = gpd.GeoDataFrame(grouped, geometry='geometry', crs=snapped_gdf.crs)
        
        return snapped_gdf

    def raster_to_points(self, stacked_array, transform, columns):
        """
        Convert raster array back to point GeoDataFrame with center coords.
        
        Parameters:
            stacked_array: (bands, height, width) numpy array
            transform: Affine transform used for the raster
            columns: list of band names corresponding to array layers

        Returns:
            GeoDataFrame with columns from stacked_array and geometry as point centers
        """
        bands, height, width = stacked_array.shape
        assert bands == len(columns), "Mismatch between number of bands and columns"

        # Compute coordinates of pixel centers
        xs = np.arange(width)
        ys = np.arange(height)
        xv, yv = np.meshgrid(xs, ys)

        x_coords, y_coords = transform * (xv + 0.5, yv + 0.5)  # center of pixel
        x_coords = x_coords.ravel()
        y_coords = y_coords.ravel()

        # Extract values from each band
        data = {}
        for i, col in enumerate(columns):
            band_values = stacked_array[i].ravel()
            data[col] = band_values

        # Only keep pixels with at least one non-NaN value
        valid_mask = ~np.all(np.isnan(stacked_array), axis=0).ravel()
        
        # Build GeoDataFrame
        geometries = [Point(x, y) for x, y in zip(x_coords[valid_mask], y_coords[valid_mask])]
        data = {col: np.array(vals)[valid_mask] for col, vals in data.items()}
        gdf = gpd.GeoDataFrame(data, geometry=geometries, crs="EPSG:32648")  # Change to match original CRS
        
        return gdf
    
    def ps_dem_err(self, identity):
        parms = Parms(self.project_name)
        parms.load()
        slant_range = parms.get('range_pixel_spacing')
        near_range = parms.get('near_range_slc')
        re = parms.get('earth_radius_below_sensor')
        rs = parms.get('sar_to_earth_center')
        lambda_val = parms.get('lambda')
        
        ij = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step4/ps2.mat'))['ij']
        K_ps_uw = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step7/scla2.mat'))['K_ps_uw']
        
        range_pixel = ij[:, 2].reshape(-1, 1)
        del ij
        rg = near_range + range_pixel * slant_range
        alpha = np.pi - np.arccos((rg**2 + re**2 - rs**2) / (2 * rg * re))
        self.dem_err = -K_ps_uw.T * lambda_val * rg * np.sin(alpha) / (4 * np.pi)
        self.dem_err = self.dem_err.reshape(-1, 1)
        
        # Save result
        sio.savemat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step8/dem_err.mat'), {"dem_err": self.dem_err})
        
    def ps_lonlat_err(self, identity):
        parms = Parms(self.project_name)
        parms.load()
        la = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step4/la2.mat'))['la']
        heading = parms.get('heading')
        re = parms.get('earth_radius_below_sensor')
        theta = (180 - heading) * np.pi / 180
        Dx = self.dem_err * (1 / np.tan(la)) * np.cos(theta)
        Dy = self.dem_err * (1 / np.tan(la)) * np.sin(theta)
        Dlon = np.arccos(1 - (Dx**2) / (2 * re**2)) * 180 / np.pi
        Dlat = np.arccos(1 - (Dy**2) / (2 * re**2)) * 180 / np.pi
        self.lonlat_err = np.array([Dlon, Dlat])
        sio.savemat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step8/lonlat_err.mat'), {"lonlat_err": self.lonlat_err})

    def ps_export_gis(self, csv_filename, shapefile_name, lon_rg=None, lat_rg=None, ortho=None, identity=None):
        if not os.path.exists("data/geom/"):
            os.makedirs("data/geom/")
        # Load necessary data
        ph_disp = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step7/ps_plot_v-dao.mat'))['ph_disp'].flatten()
        ts_data = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step7/ps_plot_ts_v-dao.mat'))
        ph_mm = ts_data['ph_mm']
        ps2_data = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step4/ps2.mat'))
        lonlat = ps2_data['lonlat']
        ll0 = ps2_data['ll0']
        xy = ps2_data['xy']
        coh_ps = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step4/pm2.mat'))['coh_ps'].flatten()
        hgt = sio.loadmat(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step4/hgt2.mat'))['hgt'].flatten()
        ph_mm = np.hstack((ph_mm[:, :ps2_data["master_ix"][0][0]], np.zeros((ph_mm.shape[0], 1)), ph_mm[:, ps2_data["master_ix"][0][0]:]))
        
        # Filter data based on region of interest
        if lon_rg and lat_rg:
            mask = (lonlat[:, 0] >= min(lon_rg)) & (lonlat[:, 0] <= max(lon_rg)) & \
                (lonlat[:, 1] >= min(lat_rg)) & (lonlat[:, 1] <= max(lat_rg))
        else:
            mask = np.ones(lonlat.shape[0], dtype=bool)

        # Load raw lonlat
        raw_lonlat_file = os.path.join(self.config["processing_parameters"]["current_result"], identity, 'pscands.1.ll')
        raw_lonlat_actual = np.loadtxt(raw_lonlat_file).reshape((-1, 2))  # (N_raw, 2)

        # Load interp lonlat
        interp_lonlat_file = os.path.join(self.config["processing_parameters"]["current_result"], identity, 'step6/phuw2.mat')
        interp_lonlat_actual = sio.loadmat(interp_lonlat_file)['lonlat']  # (2, N_interp)
        interp_points = interp_lonlat_actual  # (N_interp, 2)

        # Build KD-tree for fast nearest-neighbor search
        tree = cKDTree(raw_lonlat_actual)

        # Query nearest raw point for each interp point
        distances, nearest_indices = tree.query(interp_points, k=1)

        # Map back to raw coordinates
        interp_lonlat_corrected = raw_lonlat_actual[nearest_indices]  # (N_interp, 2)

        # Calculate RMSE and residual errors
        # Error between original interp and nearest raw points
        original_interp_error = np.sqrt(np.mean((interp_points - raw_lonlat_actual[nearest_indices])**2))

        # Error between corrected interp and nearest raw points (should be 0 since they're mapped to raw points)
        corrected_interp_error = np.sqrt(np.mean((interp_lonlat_corrected - raw_lonlat_actual[nearest_indices])**2))

        # Calculate residuals for each coordinate
        lon_residuals = interp_points[:, 0] - raw_lonlat_actual[nearest_indices, 0]
        lat_residuals = interp_points[:, 1] - raw_lonlat_actual[nearest_indices, 1]

        # Calculate coordinate-wise RMSE
        lon_rmse = np.sqrt(np.mean(lon_residuals**2))
        lat_rmse = np.sqrt(np.mean(lat_residuals**2))

        print(f"\n   === ERROR ANALYSIS ===")
        print(f"   Original Interp vs Raw RMSE: {original_interp_error:.16f} degrees")
        print(f"   Corrected Interp vs Raw RMSE: {corrected_interp_error:.16f} degrees")
        print(f"   Longitude RMSE: {lon_rmse:.16f} degrees")
        print(f"   Latitude RMSE: {lat_rmse:.16f} degrees")
        print(f"   Mean nearest distance: {np.mean(distances):.16f} degrees")
        print(f"   Max nearest distance: {np.max(distances):.16f} degrees")
        print(f"   Standard deviation of distances: {np.std(distances):.16f} degrees")

        # Convert to meters (approximate)
        earth_radius_km = 6371.0
        deg_to_km = np.pi * earth_radius_km / 180.0
        print(f"\n   === ERROR IN METERS (approximate) ===")
        print(f"   Original Interp vs Raw RMSE: {original_interp_error * deg_to_km * 1000:.16f} meters")
        print(f"   Longitude RMSE: {lon_rmse * deg_to_km * 1000:.16f} meters")
        print(f"   Latitude RMSE: {lat_rmse * deg_to_km * 1000:.16f} meters")
        print(f"   Mean nearest distance: {np.mean(distances) * deg_to_km * 1000:.16f} meters\n")

        # Plot the interp corrected points
        plt.figure(figsize=(24, 12))

        # Plot raw points
        plt.scatter(raw_lonlat_actual[:, 0], raw_lonlat_actual[:, 1], 
                c='blue', s=10, alpha=0.5, label='Raw Points')

        # Plot original interp points
        plt.scatter(interp_points[:, 0], interp_points[:, 1], 
                c='red', s=5, alpha=0.5, label='Original Interp Points')

        # Plot corrected interp points
        plt.scatter(interp_lonlat_corrected[:, 0], interp_lonlat_corrected[:, 1], 
                c='green', s=5, alpha=0.5, label='Corrected Interp Points')

        plt.xlabel('Longitude (degrees)')
        plt.ylabel('Latitude (degrees)')
        plt.title(f'Comparison: Raw, Original Interp, and Corrected Interp Points\nRMSE: {original_interp_error:.16f}° ({original_interp_error * deg_to_km * 1000:.1f}m)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'img_results/lonlat_correction.png'))
        plt.clf()
        plt.close()

        # Plot residual distribution
        plt.figure(figsize=(24, 12))

        plt.subplot(1, 3, 1)
        plt.hist(lon_residuals, bins=50, alpha=0.7, color='red')
        plt.xlabel('Longitude Residual (degrees)')
        plt.ylabel('Frequency')
        plt.title(f'Longitude Residuals\nRMSE: {lon_rmse:.16f}°')
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 3, 2)
        plt.hist(lat_residuals, bins=50, alpha=0.7, color='blue')
        plt.xlabel('Latitude Residual (degrees)')
        plt.ylabel('Frequency')
        plt.title(f'Latitude Residuals\nRMSE: {lat_rmse:.16f}°')
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 3, 3)
        plt.hist(distances, bins=50, alpha=0.7, color='green')
        plt.xlabel('Distance to Nearest Raw Point (degrees)')
        plt.ylabel('Frequency')
        plt.title(f'Distance Distribution\nMean: {np.mean(distances):.16f}°')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.config["processing_parameters"]["current_result"], identity, 'img_results/lonlat_residuals.png'))
        plt.clf()
        plt.close()
        
        xy = xy[mask]
        lonlat = interp_lonlat_corrected[mask]
        hgt = hgt[mask]
        coh_ps = coh_ps[mask]
        ph_disp = ph_disp[mask]
        ph_mm = ph_mm[mask]
        
        # Format data
        ids = [f'PS_{int(x)}' for x in xy[:, 0]]
        lon = [round(float(x), 8) for x in lonlat[:, 0]]
        lat = [round(float(x), 8) for x in lonlat[:, 1]]
        hgt = [round(float(x), 8) for x in hgt]
        coh = [round(float(x), 8) for x in coh_ps]
        vlos = [round(float(x), 8) for x in ph_disp]
        rslc_folder = os.path.join(self.config["processing_parameters"]["current_result"].replace('process', 'raw'), 'rslc')
        rslc_files = [f for f in os.listdir(rslc_folder) if f.endswith('.rslc')]
        days = [f'D{f.split(".")[0]}' for f in sorted(rslc_files)]
        
        d_mm0 = ph_mm - ph_mm[:, [0]]  # First measurement as reference
        d_mm = d_mm0.tolist()
        
        # Create DataFrame
        header = ['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'VLOS'] + days
        data = list(zip(ids, lon, lat, hgt, coh, vlos, *zip(*d_mm)))
        gis_data = pd.DataFrame(data, columns=header)
        gis_data = gis_data[['CODE', 'LON', 'LAT', 'HEIGHT', 'COHERENCE', 'VLOS'] + list(sorted(days, key=lambda x: int(x[1:])))]
        gis_data = gis_data.dropna(subset=["LON", "LAT"])
        # Drop rows where all values from column 6 onwards are zero
        cols_to_check = gis_data.columns[6:]  # Get columns from VLOS onwards
        mask = ~(gis_data[cols_to_check] == 0).all(axis=1)  # Create mask where not all values are 0
        gis_data = gis_data[mask]  # Apply mask to keep only rows with some non-zero values
        gis_data.to_csv(csv_filename, index=False) # need to save file for CRLink
        coordinates = gpd.GeoSeries([Point(float(lon[i]), float(lat[i])) for i in range(len(lon))])
        gdf = gpd.GeoDataFrame(gis_data, geometry=coordinates, crs="EPSG:4326")
        gdf = gdf.dropna(subset=["LON", "LAT"])
        gdf.to_file(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.shp', driver='ESRI Shapefile')

        # Snap points to 10m grid while preserving original point count
        print("   -> Snapping points to 10m grid...")
        gdf = gpd.read_file(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.shp')  # or create it manually
        gdf = gdf.set_crs(4326)
        if gdf.crs.is_geographic:
            gdf = gdf.to_crs(epsg=32648)
        
        # Snap points to grid - set aggregate_overlaps=False to preserve original count
        interpolated_data = self.snap_points_to_grid(gdf, pixel_size=10, aggregate_overlaps=False)
        
        # Ensure proper coordinate conversion back to WGS84
        interpolated_data = interpolated_data.to_crs(epsg=4326)
        interpolated_data = interpolated_data.dropna(subset=['VLOS'])
        
        # Update LON and LAT columns with the new coordinates
        interpolated_data['LON'] = None
        interpolated_data['LAT'] = None
        interpolated_data['LON'] = interpolated_data.geometry.x
        interpolated_data['LAT'] = interpolated_data.geometry.y
        
        # Generate unique PS codes
        interpolated_data["CODE"] = [f"PS_{i}" for i in range(len(interpolated_data))]
        
        del gis_data
        del gdf
        print("   -> Adding color schema...")
        # Choose the number of classes
        n_classes = 10  # adjust based on how much detail you want

        # Compute Jenks natural breaks
        vlos_values = interpolated_data['VLOS'].values
        
        breaks = jenkspy.jenks_breaks(vlos_values, n_classes=n_classes)

        # Create colormap (Spectral has max 11 distinct steps)
        cmap = plt.get_cmap('Spectral', n_classes)
        # norm = mcolors.BoundaryNorm(breaks, cmap.N)

        # Assign class index and corresponding color
        interpolated_data['BINS'] = np.digitize(vlos_values, breaks, right=True) - 1
        interpolated_data['COLOR'] = interpolated_data['BINS'].apply(lambda i: mcolors.to_hex(cmap(i)) if 0 <= i < cmap.N else "#000000")

        group_df = interpolated_data.groupby('COLOR')
        legend_values = {"legend_settings": []}
        color_dict = []
        for idx, row in group_df["VLOS"].describe().iterrows():
            color_dict.append({
                "upper_threshold": row["max"],
                "color": idx
            })
        legend_values["legend_settings"] = color_dict
        legend_values["legend_settings"] = sorted(legend_values["legend_settings"], key=lambda x: x['upper_threshold'])
        interpolated_data = interpolated_data.drop(columns=["BINS", "COLOR"])
        interpolated_data["COLOR"] = None
        interpolated_data.at[0, "COLOR"] = legend_values
        
        # Correct the LON and LAT coordinates
        expected_lon_center = ll0[0][0]
        expected_lat_center = ll0[0][1]
        # Calculate current center
        current_lon_center = (interpolated_data['LON'].min() + interpolated_data['LON'].max()) / 2
        current_lat_center = (interpolated_data['LAT'].min() + interpolated_data['LAT'].max()) / 2
        lon_shift = - expected_lon_center + current_lon_center
        lat_shift = - expected_lat_center + current_lat_center
        interpolated_data['LON'] = interpolated_data['LON'] + lon_shift
        interpolated_data['LAT'] = interpolated_data['LAT'] + lat_shift
        
        # Save to CSV
        gis_data = pd.DataFrame(interpolated_data.drop(columns=["geometry"]))
        gis_data.to_csv(csv_filename.replace('_cr', ''), index=False)
        print(f"   -> CSV data saved to {csv_filename.replace('_cr', '')}")
        
        # Convert to Shapefile
        interpolated_data = interpolated_data.to_crs(epsg=4326)
        interpolated_data = interpolated_data.drop(columns=["COLOR"])
        interpolated_data.geometry = [Point(x, y) for x, y in zip(interpolated_data['LON'], interpolated_data['LAT'])]
        interpolated_data.drop(columns=["LON", "LAT"], inplace=True)
        interpolated_data.to_file(shapefile_name, driver='ESRI Shapefile')
        print(f"   -> Shapefile saved to {shapefile_name}")
        
        # Clean up temporary file
        if os.path.exists(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.shp'):
            os.remove(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.shp')
            os.remove(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.shx')
            os.remove(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.dbf')
            os.remove(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.prj')
            os.remove(f'{self.config["project_definition"]["data_folder"]}geom/temp_cr.cpg')
    
    def run(self):
        self.csv_files = []
        print('-> Exporting CSV data and Shapefiles...')
        patch_paths = [os.path.join(self.config["processing_parameters"]["current_result"], f) for f in os.listdir(self.config["processing_parameters"]["current_result"]) if f.startswith('PATCH_')]
        patch_identifier = [f for f in os.listdir(self.config["processing_parameters"]["current_result"]) if f.startswith('PATCH_')]
        for path, identity in zip(patch_paths, patch_identifier):
            csv_filename = os.path.join(self.config["project_definition"]["data_folder"], f"geom/{self.config['processing_parameters']['current_result'].split('/')[-2]}_{identity}_cr.csv")
            self.csv_files.append(csv_filename)
            self.ps_export_gis(csv_filename, os.path.join(self.config["project_definition"]["data_folder"], f"geom/{self.config['processing_parameters']['current_result'].split('/')[-2]}_{identity}.shp"), [], [], 'ortho', identity)
        return self.csv_files

if __name__ == "__main__":
    StaMPSEXE(project_name="maychai").run()