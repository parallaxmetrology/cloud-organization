"""R1 (PROTOCOL_REPLICATION.json): download Worldview Terra/Aqua snapshots for every day in the
region-season blocks of 2003-2006 and 2018-2021. Names follow the original fn convention.
Writes data/scenes_r1/MANIFEST.csv. Re-run to resume."""
import os, sys, time, datetime as dt, urllib.request, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}
BLOCKS = [('Region1', 'DJF'), ('Region1', 'MAM'), ('Region2', 'DJF'), ('Region3', 'DJF'), ('Region3', 'SON')]
MONTHS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5), 'SON': (9, 10, 11)}
YEARS = [2003, 2004, 2005, 2006, 2018, 2019, 2020, 2021]
OUT = 'data/scenes_r1'
os.makedirs(OUT, exist_ok=True)


def fn_of(reg, season, sat, day):
    lo0, lo1, la0, la1 = BOX[reg]
    return f'{reg}_{season}_{sat}/{sat}_CorrectedReflectance{day:%Y%m%d}_{lo0}-{lo1}_{la0}-{la1}.jpeg'


rows = []
for y in YEARS:
    d = dt.date(y, 1, 1)
    while d.year == y:
        for reg, season in BLOCKS:
            if d.month in MONTHS[season]:
                for sat in ('Terra', 'Aqua'):
                    lo0, lo1, la0, la1 = BOX[reg]
                    url = ('https://wvs.earthdata.nasa.gov/api/v1/snapshot?REQUEST=GetSnapshot'
                           f'&LAYERS=MODIS_{sat}_CorrectedReflectance_TrueColor&CRS=EPSG:4326&TIME={d:%Y-%m-%d}'
                           f'&BBOX={la0},{lo0},{la1},{lo1}&FORMAT=image/jpeg&WIDTH=2100&HEIGHT=1400')
                    rows.append(dict(fn=fn_of(reg, season, sat, d), date=int(f'{d:%Y%m%d}'), region=reg, season=season, sat=sat, url=url))
        d += dt.timedelta(days=1)
M = pd.DataFrame(rows)
M.to_csv(f'{OUT}/MANIFEST.csv', index=False)


def ok(p):
    try:
        im = Image.open(p); im.load(); return im.size == (2100, 1400)
    except Exception:
        return False


def get(r):
    p = f"{OUT}/{r['fn'].replace('/', '__')}"
    if os.path.exists(p) and ok(p):
        return 'have'
    for a in range(6):
        try:
            urllib.request.urlretrieve(r['url'], p + '.part')
            if ok(p + '.part'):
                os.replace(p + '.part', p); return 'ok'
        except Exception:
            pass
        time.sleep(5 * (a + 1))
    return 'fail'


if __name__ == '__main__':
    print('images', len(M), flush=True)
    res = []
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as ex:
        for i, s in enumerate(ex.map(get, [r for _, r in M.iterrows()])):
            res.append(s)
            if i % 500 == 0: print(i, pd.Series(res).value_counts().to_dict(), flush=True)
    print('done', pd.Series(res).value_counts().to_dict())
