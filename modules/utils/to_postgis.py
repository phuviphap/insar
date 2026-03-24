import geopandas as gpd
from sqlalchemy import create_engine, text

# ========================
# CONFIG
# ========================
DB_USER = "postgres"
DB_PASS = "postgres"
DB_HOST = "192.168.100.103"
DB_PORT = "5433"
DB_NAME = "webgis"

SCHEMA = "benthanhcangio"
TABLE_NAME = "benthanhcangio_housing"

GPKG_PATH = r"D:\Projects\hcmmetro\benthanh_cangio\shp\only_housing_pol_4326.gpkg"
LAYER_NAME = None  # None = layer đầu tiên, hoặc ghi rõ tên layer

# ========================
# CONNECT DB
# ========================
engine = create_engine(
    f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# ========================
# CREATE SCHEMA IF NOT EXISTS
# ========================
with engine.connect() as conn:
    conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA};"))
    conn.commit()

# ========================
# READ GPKG
# ========================
gdf = gpd.read_file(GPKG_PATH, layer=LAYER_NAME)

# ========================
# ENSURE CRS = EPSG:4326
# ========================
if gdf.crs is None or gdf.crs.to_epsg() != 4326:
    gdf = gdf.to_crs(epsg=4326)

# ========================
# NORMALIZE COLUMNS
# ========================
gdf.columns = [c.lower() for c in gdf.columns]
gdf = gdf.rename_geometry("geom")

# ========================
# ENSURE fid AND id COLUMNS
# ========================
gdf = gdf.reset_index(drop=True)
if "fid" not in gdf.columns:
    gdf.insert(0, "fid", gdf.index + 1)
if "id" not in gdf.columns:
    gdf.insert(1, "id", gdf["fid"])

# ========================
# ENSURE lon, lat COLUMNS (only for tables with "vlos" in name)
# ========================
if "vlos" in TABLE_NAME.lower():
    if "lon" not in gdf.columns or "lat" not in gdf.columns:
        centroids = gdf["geom"].to_crs(epsg=3857).centroid.to_crs(epsg=4326)
        if "lon" not in gdf.columns:
            gdf["lon"] = centroids.x
        if "lat" not in gdf.columns:
            gdf["lat"] = centroids.y

# ========================
# PUSH TO POSTGIS
# ========================
gdf.to_postgis(
    name=TABLE_NAME,
    con=engine,
    schema=SCHEMA,
    if_exists="replace",   # replace | append
    index=False,
)

print("✅ Import thành công!")