"""VM prep (images only): Aqua true-colour snapshots for the new-region blocks in 2018-2021, same request as s29
(2100x1400 JPEG), and the frozen scene reading (scene.read_scene, W = 256) as in s30.
Writes data/scenes_n1_late/MANIFEST.csv, out/features_n1_late/*.json and out/features_n1_late.csv. Re-run to resume."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, time, datetime as dt, urllib.request, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
from PIL import Image
sys.path.insert(0, 'scripts'); import regions_n1 as N
OUT = 'data/scenes_n1_late'; FC = 'out/features_n1_late'
YEARS = range(2018, 2022)


def fn_of(reg, season, sat, day):
    lo0, lo1, la0, la1 = N.BOX[reg]
    return f'{reg}_{season}_{sat}/{sat}_CorrectedReflectance{day:%Y%m%d}_{lo0}-{lo1}_{la0}-{la1}.jpeg'


def manifest():
    rows = []
    for y in YEARS:
        d = dt.date(y, 1, 1)
        while d.year == y:
            for reg, season in N.BLOCKS:
                if d.month in N.MONTHS[season]:
                    lo0, lo1, la0, la1 = N.BOX[reg]
                    url = ('https://wvs.earthdata.nasa.gov/api/v1/snapshot?REQUEST=GetSnapshot'
                           f'&LAYERS=MODIS_Aqua_CorrectedReflectance_TrueColor&CRS=EPSG:4326&TIME={d:%Y-%m-%d}'
                           f'&BBOX={la0},{lo0},{la1},{lo1}&FORMAT=image/jpeg&WIDTH=2100&HEIGHT=1400')
                    rows.append(dict(fn=fn_of(reg, season, 'Aqua', d), date=int(f'{d:%Y%m%d}'), region=reg, season=season, sat='Aqua', url=url))
            d += dt.timedelta(days=1)
    return pd.DataFrame(rows)


def ok(p):
    try:
        im = Image.open(p); im.load(); return im.size == (2100, 1400)
    except Exception:
        return False


def path(fn): return f"{OUT}/{fn.replace('/', '__')}"
def cache(fn): return f"{FC}/{fn.replace('/', '__')}.json"


def get(r):
    p = path(r['fn'])
    if os.path.exists(p) and ok(p): return 'have'
    for a in range(6):
        try:
            urllib.request.urlretrieve(r['url'], p + '.part')
            if ok(p + '.part'): os.replace(p + '.part', p); return 'ok'
        except Exception:
            pass
        time.sleep(5 * (a + 1))
    return 'fail'


def one(fn):
    import cv2; cv2.setNumThreads(1)
    import scene
    try:
        r = scene.read_scene(scene.load_gray(path(fn)), 256)
    except Exception as e:
        r = dict(error=str(e)[:200])
    r['fn'] = fn
    json.dump(r, open(cache(fn), 'w'), default=float)
    return fn


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); os.makedirs(FC, exist_ok=True)
    M = manifest(); M.to_csv(f'{OUT}/MANIFEST.csv', index=False)
    print('images', len(M), flush=True)
    res = []
    with ThreadPoolExecutor(8) as ex:
        for i, s in enumerate(ex.map(get, [r for _, r in M.iterrows()])):
            res.append(s)
            if i % 500 == 0: print('fetch', i, pd.Series(res).value_counts().to_dict(), time.strftime('%H:%M'), flush=True)
    print('fetched', pd.Series(res).value_counts().to_dict(), flush=True)
    todo = [fn for fn in M.fn if not os.path.exists(cache(fn)) and os.path.exists(path(fn))]
    print('to extract', len(todo), flush=True)
    with mp.get_context('spawn').Pool(10) as pool:
        for i, _ in enumerate(pool.imap_unordered(one, todo, chunksize=2)):
            if i % 250 == 0: print('extract', i, time.strftime('%H:%M'), flush=True)
    have = [fn for fn in M.fn if os.path.exists(cache(fn))]
    pd.DataFrame([json.load(open(cache(fn))) for fn in have]).to_csv('out/features_n1_late.csv', index=False)
    print('done; features', len(have), 'of', len(M), flush=True)
