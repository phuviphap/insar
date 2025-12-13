import numpy as np

def sentinel1_los_geometry(
    lat_deg,
    incidence_deg=39.0,
    orbit_inclination_deg=98.18,
    descending=True
):
    """
    Compute TLE-free mean Sentinel-1 LOS azimuth and elevation.

    Parameters
    ----------
    lat_deg : float
        Site latitude (degrees)
    incidence_deg : float
        Incidence angle from vertical (degrees)
    orbit_inclination_deg : float
        Sentinel-1 orbit inclination (degrees)
    descending : bool
        True for descending pass, False for ascending

    Returns
    -------
    los_az_deg : float
        LOS azimuth (deg, 0=N, 90=E)
    los_el_deg : float
        LOS elevation above horizon (deg)
    """

    lat = np.radians(lat_deg)
    inc = np.radians(incidence_deg)
    inc_orb = np.radians(orbit_inclination_deg)

    # Ground-track heading magnitude
    track_angle = np.arccos(np.cos(inc_orb) / np.cos(lat))
    track_angle_deg = np.degrees(track_angle)

    if descending:
        # satellite moves north -> south
        heading = 180.0 - track_angle_deg
        # right-looking radar looks west of track
        los_az = heading - 90.0
    else:
        # ascending: south -> north
        heading = track_angle_deg
        # right-looking radar looks east of track
        los_az = heading + 90.0

    los_az = (los_az + 360.0) % 360.0

    # Elevation above horizon
    los_el = 90.0 - incidence_deg

    return los_az, los_el


# ------------------------------------------------
# Example usage (your site, descending Sentinel-1)
# ------------------------------------------------
lat = 21.008247  # degrees

az, el = sentinel1_los_geometry(
    lat_deg=lat,
    incidence_deg=39.0,     # IW mid-swath
    descending=True
)

print(f"TLE-free LOS azimuth  : {az:.2f}°")
print(f"TLE-free LOS elevation: {el:.2f}°")
