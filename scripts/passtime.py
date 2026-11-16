"""UTC time of a pass over a region box for image date D (GIBS daily image).
UTC = D 00:00 + (local overpass hour - box-centre lon / 15) hours, with NO wrap into the same UTC day:
for Region2 (169.5E) the Terra pass of image date D is at about 23:12 UTC on D-1. This matches the
empirical CERES alignment (out/ceres_alignment.json: Region2_Terra offset -1, all others 0)."""
import pandas as pd

REG_LON = {'Region1': -50.5, 'Region2': 169.5, 'Region3': -124.5}
LOCAL = {'Terra': 10.5, 'Aqua': 13.5}


def pass_utc(date, region, sat='Terra'):
    return pd.Timestamp(str(date)) + pd.Timedelta(hours=LOCAL[sat] - REG_LON[region] / 15)
