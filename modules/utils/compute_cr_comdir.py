"""
compute_cr_install_guide.py

Produces orientation guide for installing a Corner Reflector (CR)
so it reflects Sentinel-1 (or any satellite) at a chosen sensing time.

Compatible with a wide range of Skyfield versions via multiple fallbacks.

Outputs:
 - Printed human-readable installation guide
 - CSV file "cr_install_guide.csv" with numeric outputs
"""

import sys
import csv
from datetime import datetime, timezone
import numpy as np

# ---- User inputs: change these -----------------------------------------
# TLE lines (use your provided TLE)
LINE1 = "1 39634U 14016A   25346.16758352  .00000313  00000-0  76023-4 0  9993"
LINE2 = "2 39634  98.1805 351.4171 0001228  83.7781 276.3559 14.59200145622746"
TLE_NAME = "SENTINEL-1A"

# Corner reflector location (WGS84)
SITE_LAT_DEG = 21.008247
SITE_LON_DEG = 105.732935
SITE_ELEV_M  = 15.0   # meters

# Sensing time (UTC) - ISO format or tuple accepted
SENSING_TIME_ISO = "2025-11-30T22:51:02"   # example: replace as needed

# CSV output path
CSV_PATH = "cr_install_guide.csv"
# -----------------------------------------------------------------------


# ------------------ internal utility functions -------------------------
def parse_time_iso(iso_str):
    try:
        # naive parse (no timezone) -> assume UTC
        dt = datetime.strptime(iso_str, "%Y-%m-%dT%H:%M:%S")
        return dt.replace(tzinfo=timezone.utc)
    except Exception:
        # try full datetime parse fallback
        return datetime.fromisoformat(iso_str)

def ecef_to_enu_matrix(lat_deg, lon_deg):
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    R = np.array([
        [-np.sin(lon),              np.cos(lon),             0.0],
        [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)],
        [ np.cos(lat)*np.cos(lon),  np.cos(lat)*np.sin(lon), np.sin(lat)]
    ])
    return R

def compute_az_el_from_enu(E, N, U):
    # Azimuth: 0 = North, 90 = East
    az_rad = np.arctan2(E, N)
    az_deg = (np.degrees(az_rad) + 360.0) % 360.0
    # elevation above horizon
    slant = np.sqrt(E*E + N*N + U*U)
    el_rad = np.arcsin(U / slant)
    el_deg = np.degrees(el_rad)
    return az_deg, el_deg, slant

def compute_mount_from_normal(n_unit):
    # n_unit is unit normal pointing to satellite in ENU
    nx, ny, nz = n_unit
    az_rad = np.arctan2(nx, ny)
    az_deg = (np.degrees(az_rad) + 360.0) % 360.0
    elev_rad = np.arctan2(nz, np.hypot(nx, ny))
    elev_deg = np.degrees(elev_rad)
    tilt_from_horizontal = 90.0 - elev_deg
    return az_deg, elev_deg, tilt_from_horizontal

# ------------------ robust Skyfield helpers ----------------------------
def get_skyfield_objects():
    """
    Import skyfield and create satellite and timescale objects.
    Wrap import so script fails gracefully if skyfield missing.
    """
    try:
        from skyfield.api import EarthSatellite, load, wgs84
    except Exception as e:
        print("ERROR: skyfield not installed or import failed:", e)
        print("Install with: pip install skyfield")
        sys.exit(1)
    return EarthSatellite, load, wgs84

def make_satellite_from_tle(EarthSatellite, ts):
    """Create EarthSatellite instance (compatibility with different versions)."""
    try:
        sat = EarthSatellite(LINE1, LINE2, TLE_NAME, ts)
        return sat
    except TypeError:
        # some versions require different args; try classic call
        try:
            sat = EarthSatellite(LINE1, LINE2, TLE_NAME)
            return sat
        except Exception as e:
            raise

def get_position_vectors(sat, site, t):
    """
    Return (sat_pos_km, site_pos_km, sat_vel_km_s or None).
    Attempt multiple methods to work across Skyfield versions.
    """
    # 1) satellite geocentric / position.km
    try:
        sat_at_t = sat.at(t)
        sat_pos_km = sat_at_t.position.km
    except Exception:
        # older versions: sat.at may return object with .position.km anyway; raise if fails
        raise RuntimeError("Failed to obtain satellite position with sat.at(t).position.km")

    # 2) site geocentric: try several fallbacks
    #  - site.at(t).position.km
    #  - site.at(t).to_geocentric().position.km
    #  - site.at(t).to_ecef_vector().km
    site_pos_km = None
    try:
        site_at_t = site.at(t)
        # common case
        if hasattr(site_at_t, "position"):
            site_pos_km = site_at_t.position.km
        else:
            # try conversion methods
            if hasattr(site_at_t, "to_geocentric"):
                site_pos_km = site_at_t.to_geocentric().position.km
            elif hasattr(site_at_t, "to_ecef_vector"):
                vec = site_at_t.to_ecef_vector()
                site_pos_km = vec.km
            else:
                # search attributes
                for name in ("position", "xyz", "au", "itrs", "to_geocentric"):
                    if hasattr(site_at_t, name):
                        try:
                            val = getattr(site_at_t, name)
                            # if callable
                            if callable(val):
                                v = val()
                            else:
                                v = val
                            if hasattr(v, "km"):
                                site_pos_km = v.km
                                break
                        except Exception:
                            pass
    except Exception:
        pass

    # If still None try direct wgs84 conversion
    if site_pos_km is None:
        # use wgs84 latlon -> to_geocentric via manual conversion
        try:
            # site is the wgs84.Latlon object passed in; use its .at(t).position in another fallback
            site_at_t = site.at(t)
            if hasattr(site_at_t, "to_ecef_vector"):
                site_pos_km = site_at_t.to_ecef_vector().km
        except Exception:
            pass

    if site_pos_km is None:
        raise RuntimeError("Failed to obtain site ECEF position in km - Skyfield compatibility issue")

    # optionally get sat velocity
    sat_vel_km_s = None
    try:
        sat_vel_km_s = sat_at_t.velocity.km_per_s
    except Exception:
        try:
            if hasattr(sat_at_t, "velocity"):
                sat_vel_km_s = sat_at_t.velocity.km_per_s
        except Exception:
            sat_vel_km_s = None

    return np.asarray(sat_pos_km, dtype=float), np.asarray(site_pos_km, dtype=float), sat_vel_km_s

# ------------------ main routine --------------------------------------
def main():
    EarthSatellite, load, wgs84 = get_skyfield_objects()
    ts = load.timescale()

    # parse time
    dt = parse_time_iso(SENSING_TIME_ISO)
    # convert to skyfield time; try multiple creation methods
    try:
        t = ts.utc(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
    except Exception:
        try:
            t = ts.from_datetime(dt)
        except Exception:
            t = ts.utc(dt)  # last resort; many versions support

    # create satellite object (robust)
    sat = make_satellite_from_tle(EarthSatellite, ts)

    # create site wgs84 object
    # use multiple argument names for different versions:
    try:
        site = wgs84.latlon(SITE_LAT_DEG, SITE_LON_DEG, SITE_ELEV_M)
    except TypeError:
        # some APIs use named args
        site = wgs84.latlon(latitude_degrees=SITE_LAT_DEG,
                             longitude_degrees=SITE_LON_DEG,
                             elevation_m=SITE_ELEV_M)

    # get position vectors (km)
    sat_pos_km, site_pos_km, sat_vel_km_s = get_position_vectors(sat, site, t)

    # vector from site to satellite in ECEF (km)
    dx_km = sat_pos_km[0] - site_pos_km[0]
    dy_km = sat_pos_km[1] - site_pos_km[1]
    dz_km = sat_pos_km[2] - site_pos_km[2]

    # convert ECEF (km) -> ENU (km)
    R = ecef_to_enu_matrix(SITE_LAT_DEG, SITE_LON_DEG)
    E_km, N_km, U_km = R.dot(np.array([dx_km, dy_km, dz_km], dtype=float))

    # azimuth/elevation/slant in degrees and km
    az_deg, el_deg, slant_km = compute_az_el_from_enu(E_km, N_km, U_km)

    # required surface normal: unit vector toward satellite in ENU
    v = np.array([E_km, N_km, U_km], dtype=float)
    norm_v = np.linalg.norm(v)
    n_unit = v / norm_v

    # mount commands
    mount_az_deg, normal_elev_deg, tilt_from_horiz_deg = compute_mount_from_normal(n_unit)

    # compute incidence angle from nadir (optional)
    # incidence = 90 - elevation wrt local vertical? For SAR LOS incidence on ground plane:
    incidence_deg = 90.0 - el_deg  # angle from local vertical to LOS projected to plane

    # prepare human-readable guide
    guide_lines = []
    guide_lines.append("CORNER REFLECTOR INSTALLATION GUIDE")
    guide_lines.append("-----------------------------------")
    guide_lines.append(f"Sensing time (UTC) : {dt.isoformat()}")
    guide_lines.append(f"Site (lat, lon, elev) : {SITE_LAT_DEG:.6f}°, {SITE_LON_DEG:.6f}°, {SITE_ELEV_M:.1f} m")
    guide_lines.append("")
    guide_lines.append("LINE-OF-SIGHT (from site to satellite):")
    guide_lines.append(f"  Azimuth (bearing, 0°=N, 90°=E): {az_deg:.3f}°")
    guide_lines.append(f"  Elevation (above horizon):       {el_deg:.3f}°")
    guide_lines.append(f"  Slant range:                     {slant_km:.3f} km")
    guide_lines.append("")
    guide_lines.append("CR SURFACE ORIENTATION (to reflect back to satellite):")
    guide_lines.append(f"  Surface normal (unit ENU):       [{n_unit[0]:.6f}, {n_unit[1]:.6f}, {n_unit[2]:.6f}]")
    guide_lines.append(f"  Normal elevation (deg):          {normal_elev_deg:.3f}°")
    guide_lines.append(f"  Command azimuth (deg, compass):  {mount_az_deg:.3f}°")
    guide_lines.append(f"  Tilt from horizontal (deg):      {tilt_from_horiz_deg:.3f}°  (0° flat/horizontal, 90° vertical)")
    guide_lines.append("")
    guide_lines.append("NOTES & ACTIONS:")
    guide_lines.append(" - Rotate the CR azimuth (compass) so the face normal points at the given azimuth.")
    guide_lines.append(" - Tilt the CR so the face has tilt = 'Tilt from horizontal' (raise front edge).")
    guide_lines.append(" - Verify physically the face normal points roughly to the satellite; adjust by small steps and test returns.")
    guide_lines.append(" - If using a trihedral reflector, align its symmetry axis to the same azimuth/elevation for best return.")
    guide_lines.append(" - For high-precision pointing (<°), use precise orbit ephemerides instead of TLE and verify with test passes.")
    guide_lines.append("")
    guide_text = "\n".join(guide_lines)

    # print guide
    print(guide_text)

    # write CSV summary
    with open(CSV_PATH, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["parameter", "value", "units"])
        writer.writerow(["sensing_time_utc", dt.isoformat(), ""])
        writer.writerow(["site_lat_deg", f"{SITE_LAT_DEG:.8f}", "deg"])
        writer.writerow(["site_lon_deg", f"{SITE_LON_DEG:.8f}", "deg"])
        writer.writerow(["site_elev_m", f"{SITE_ELEV_M:.3f}", "m"])
        writer.writerow(["los_az_deg", f"{az_deg:.6f}", "deg"])
        writer.writerow(["los_el_deg", f"{el_deg:.6f}", "deg"])
        writer.writerow(["slant_range_km", f"{slant_km:.6f}", "km"])
        writer.writerow(["surface_normal_enux", f"{n_unit[0]:.8f}", "unit"])
        writer.writerow(["surface_normal_enuy", f"{n_unit[1]:.8f}", "unit"])
        writer.writerow(["surface_normal_enuz", f"{n_unit[2]:.8f}", "unit"])
        writer.writerow(["mount_azimuth_deg", f"{mount_az_deg:.6f}", "deg"])
        writer.writerow(["tilt_from_horizontal_deg", f"{tilt_from_horiz_deg:.6f}", "deg"])
    print(f"\nNumeric summary written to: {CSV_PATH}")

if __name__ == "__main__":
    main()
