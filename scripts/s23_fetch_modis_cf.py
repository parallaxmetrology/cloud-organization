"""M1 (PROTOCOL_MODIS_CF.json): fetch GIBS MODIS cloud-fraction snapshots (Terra, Aqua) for every pair in
the P1 candidate sets (common_frac >= 0.5), 2007-2017 first, then the untouched years. Lossless PNG,
1050x700, same boxes as the images. Re-run to resume."""
import os, sys, time, urllib.request, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}
OUT = 'data/modis_cf'
os.makedirs(OUT, exist_ok=True)


def dst(reg, sat, date): return f'{OUT}/{reg}_{sat}_{date}.png'


def get(job):
    reg, sat, date = job
    p = dst(reg, sat, date)
    if os.path.exists(p): return 'have'
    lo0, lo1, la0, la1 = BOX[reg]; d = str(date)
    url = ('https://wvs.earthdata.nasa.gov/api/v1/snapshot?REQUEST=GetSnapshot'
           f'&LAYERS=MODIS_{sat}_Cloud_Fraction_Day&CRS=EPSG:4326&TIME={d[:4]}-{d[4:6]}-{d[6:]}'
           f'&BBOX={la0},{lo0},{la1},{lo1}&FORMAT=image/png&WIDTH=1050&HEIGHT=700')
    for a in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(p + '.part', 'wb') as fh: fh.write(r.read())
            if Image.open(p + '.part').size != (1050, 700): raise ValueError('size')
            os.replace(p + '.part', p); return 'ok'
        except Exception as e:
            err = str(e)[:80]; time.sleep(5 * (a + 1))
    return 'fail: ' + err


if __name__ == '__main__':
    jobs = []
    for f in ('out/p1_outcome.csv', 'out/p1_outcome_r1.csv'):
        O = pd.read_csv(f); O = O[O.common_frac >= 0.5]
        jobs += [(r.region, s, int(r.date)) for r in O.itertuples() for s in ('Terra', 'Aqua')]
    print('files', len(jobs), flush=True)
    res = []
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as ex:
        for i, s in enumerate(ex.map(get, jobs)):
            res.append(s.split(':')[0])
            if i % 500 == 0: print(i, pd.Series(res).value_counts().to_dict(), time.strftime('%H:%M'), flush=True)
    print('done', pd.Series(res).value_counts().to_dict())
