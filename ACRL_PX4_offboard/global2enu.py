import numpy as np
class global2enu():
    def global2ecef(lat, lon, alt):
        R = 6378137.0  # Earth's radius in meters
        e_sq = 0.00669437999014  # Earth's eccentricity squared

        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)

        N = R / np.sqrt(1 - e_sq * np.sin(lat_rad) ** 2)

        x = (N + alt) * np.cos(lat_rad) * np.cos(lon_rad)
        y = (N + alt) * np.cos(lat_rad) * np.sin(lon_rad)
        z = ((1 - e_sq) * N + alt) * np.sin(lat_rad)

        return np.array([x, y, z])
    
    def ecef2enu(posref, poscurrent):

        lat, lon, alt = poscurrent
        lat0, lon0, alt0 = posref
        
        base_ecef = global2enu.global2ecef(lat0, lon0, alt0)
        current_ecef = global2enu.global2ecef(lat, lon, alt)

        d = current_ecef - base_ecef

        rotation_matrix = np.array([
            [-np.sin(np.radians(lon0)), np.cos(np.radians(lon0)), 0],
            [-np.sin(np.radians(lat0)) * np.cos(np.radians(lon0)), -np.sin(np.radians(lat0)) * np.sin(np.radians(lon0)), np.cos(np.radians(lat0))],
            [np.cos(np.radians(lat0)) * np.cos(np.radians(lon0)), np.cos(np.radians(lat0)) * np.sin(np.radians(lon0)), np.sin(np.radians(lat0))]
        ])

        enu = rotation_matrix @ d

        enu[2] += alt0  # Adjust for altitude reference 

        return enu


