"""Approximate sun-glint geometry for a MODIS true-colour snapshot (no image content used beyond the swath-gap mask).
Track centre = 1165 km (half the 2330 km MODIS swath) from the nearest swath edge in the pixel's row, into the valid side.
Sensor azimuth taken as due east/west (rows run E-W; track tilt ~10 deg ignored). Overpass local time 10.5 h (Terra) /
13.5 h (Aqua) at the track-centre longitude. Solar position from NOAA approximations. Returns glint angle (deg) per pixel."""
import numpy as np, datetime as dt

R, H, HALF = 6371.0, 705.0, 1165.0
LOCAL = {'Terra': 10.5, 'Aqua': 13.5}


def edge_distance(valid):
    """Per valid pixel: signed column offset (pixels) to the nearest swath edge in its row (+ = edge lies to the west)."""
    h, w = valid.shape
    out = np.full((h, w), np.nan)
    cols = np.arange(w)
    for i in range(h):
        v = valid[i]
        e = np.nonzero(v[1:] != v[:-1])[0]          # transition between columns e and e+1
        if len(e) == 0: continue
        edge_pos = e + 0.5
        d = cols[:, None] - edge_pos[None, :]          # >0: pixel east of edge
        k = np.argmin(np.abs(d), axis=1)
        out[i] = np.where(v, d[cols, k], np.nan)
    return out


def glint_angle(valid, box, sat, date):
    lo0, lo1, la0, la1 = box
    h, w = valid.shape
    lat = la1 - (np.arange(h) + 0.5) * (la1 - la0) / h
    lon = lo0 + (np.arange(w) + 0.5) * (lo1 - lo0) / w
    LON, LAT = np.meshgrid(lon, lat)
    kmpp = (lo1 - lo0) / w * 111.32 * np.cos(np.deg2rad(LAT))   # km per pixel E-W
    off = edge_distance(valid)                                  # pixels; sign = side of edge
    dist = np.abs(off) * kmpp                                   # km from swath edge
    side = np.sign(off)                                         # +1: valid side is east of edge -> track centre east of edge
    to_centre = side * (HALF - dist)                            # km, + = track centre lies east of pixel
    d = np.abs(to_centre)
    beta = d / R
    scan = np.arctan2(R * np.sin(beta), R + H - R * np.cos(beta))
    vza = scan + beta
    vaz = np.where(to_centre >= 0, np.pi / 2, 3 * np.pi / 2)    # azimuth of sensor seen from pixel
    lon_c = LON + to_centre / (111.32 * np.cos(np.deg2rad(LAT)))
    D = dt.datetime.strptime(str(date), '%Y%m%d')
    utc = (LOCAL[sat] - lon_c / 15.0) % 24
    g = 2 * np.pi / 365 * (D.timetuple().tm_yday - 1 + (utc - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    tst = utc * 60 + eot + 4 * LON
    ha = np.deg2rad(tst / 4 - 180)
    phi = np.deg2rad(LAT)
    cz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    sza = np.arccos(np.clip(cz, -1, 1))
    saz = np.arctan2(np.sin(ha), np.cos(ha) * np.sin(phi) - np.tan(decl) * np.cos(phi)) + np.pi   # from north, clockwise
    cg = np.cos(sza) * np.cos(vza) - np.sin(sza) * np.sin(vza) * np.cos(saz - vaz)
    return np.rad2deg(np.arccos(np.clip(cg, -1, 1))), np.rad2deg(sza), np.rad2deg(vza)
