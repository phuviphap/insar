import geopandas as gpd
from shapely.wkt import loads
import os
class GeomConverter:
    def __init__(self):
        super().__init__()
    
    def wkttoshp(self, wkt_string, filename):
        geometry = loads(wkt_string)
        gdf = gpd.GeoDataFrame({"geometry": [geometry]})
        gdf.set_crs(epsg=4326, inplace=True)
        if not os.path.exists("data/geom"):
            os.makedirs("data/geom")
        gdf.to_file(f"data/geom/{filename}")
        
    def shptobbox(self, shp_file):
        gdf = gpd.read_file(shp_file)
        bbox = gdf.geometry.total_bounds
        return list(bbox)
        
    def wkt_to_bbox(self, wkt_string):
        try:
            # Parse the WKT string into a Shapely geometry
            geometry = loads(wkt_string)
            # Get the bounding box
            bbox = geometry.bounds
            return list(bbox)
        except Exception as e:
            print(f"Error converting WKT to bbox: {e}")
            return None
        
    def bboxtowkt(self, bbox):
        return f"POLYGON(({bbox[0]} {bbox[1]}, {bbox[2]} {bbox[1]}, {bbox[2]} {bbox[3]}, {bbox[0]} {bbox[3]}, {bbox[0]} {bbox[1]}))"

if __name__ == "__main__":
    wkt_string = "POLYGON((-0.0687 51.4683, 0.0451 51.4683, 0.0451 51.5334, -0.0687 51.5334, -0.0687 51.4683))"
    bbox = [
        -0.0687, 51.4683, 0.0451, 51.5334
    ]
    converter = GeomConverter()
    print(converter.bboxtowkt(bbox))
    print(converter.wkt_to_bbox(wkt_string))
    converter.wkttoshp(wkt_string, "london.shp")
    print(converter.shptobbox(r"D:\projects\insar\dev\geom\LONDON.shp"))