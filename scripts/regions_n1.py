"""N1 (PROTOCOL_NEWREGIONS.json): three new trade-cumulus boxes, same size as the originals (21 x 14 deg), open ocean.
Box = (lon0, lon1, lat0, lat1). MERRA-2 index ranges = grid points inside the box (lat -90 + 0.5 i, lon -180 + 0.625 j)."""
BOX = {'Region4': (-150, -129, 12, 26),    # NE Pacific trades, east of Hawaii
       'Region5': (-28, -7, -24, -10),     # South Atlantic SE trades
       'Region6': (65, 86, -24, -10)}      # South Indian Ocean SE trades
BLOCKS = [('Region4', 'DJF'), ('Region4', 'MAM'), ('Region5', 'JJA'), ('Region5', 'SON'), ('Region6', 'JJA'), ('Region6', 'SON')]
MONTHS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}
YEARS = list(range(2007, 2018))
REG_LON = {r: (b[0] + b[1]) / 2 for r, b in BOX.items()}
IDX = {'Region4': ((204, 232), (48, 81)), 'Region5': ((132, 160), (244, 276)), 'Region6': ((132, 160), (392, 425))}


def install():
    """Register the new boxes with the shared helpers (passtime, merra2) without editing them."""
    import passtime, merra2
    passtime.REG_LON.update(REG_LON); merra2.IDX.update(IDX)
