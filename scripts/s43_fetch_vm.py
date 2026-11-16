"""VM prep (products only, no kernel): for every Aqua pass 2012-2021 in the SFFG regions (1-3) and new regions (4-6):
GIBS Cloud_Top_Height_Day snapshots for MODIS Aqua and VIIRS SNPP (lossless PNG, 1050x700, same box as the images),
and CMR day-granule records (start/end time, footprint polygons) for MYD06_L2 and CLDPROP_L2_VIIRS_SNPP.
Writes data/vm/masks/<region>_<date>_<M|V>.png, data/vm/cmr/<region>_<date>.json, data/vm/PASSES.csv. Re-run to resume."""
import os, sys, re, json, time, urllib.request, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
sys.path.insert(0, 'scripts'); import regions_n1 as N
BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1), **N.BOX}
LAYER = {'M': 'MODIS_Aqua_Cloud_Top_Height_Day', 'V': 'VIIRS_SNPP_Cloud_Top_Height_Day'}
PROD = {'M': 'MYD06_L2', 'V': 'CLDPROP_L2_VIIRS_SNPP'}
OUT = 'data/vm'


def passes():
    rows = []
    for d, sample in (('data/scenes', 'A'), ('data/scenes_r1', 'A'), ('data/scenes_n1', 'B'), ('data/scenes_n1_late', 'B')):
        for f in os.listdir(d):
            m = re.match(r'(Region\d)_(\w{3})_Aqua__Aqua_CorrectedReflectance(\d{8})_', f)
            if m and 2012 <= int(m.group(3)[:4]) <= 2021:
                rows.append(dict(sample=sample, region=m.group(1), season=m.group(2), date=int(m.group(3)), fn=f"{f.split('__')[0]}/{f.split('__')[1]}", img_dir=d))
    for r in pd.read_csv('data/scenes_n1_late/MANIFEST.csv').itertuples():   # manifest rows, in case images are still arriving
        rows.append(dict(sample='B', region=r.region, season=r.season, date=r.date, fn=r.fn, img_dir='data/scenes_n1_late'))
    return pd.DataFrame(rows).drop_duplicates(['region', 'date']).sort_values(['sample', 'region', 'date']).reset_index(drop=True)


def fetch(url, p, check):
    if os.path.exists(p): return 'have'
    err = ''
    for a in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(p + '.part', 'wb') as fh: fh.write(r.read())
            check(p + '.part'); os.replace(p + '.part', p); return 'ok'
        except Exception as e:
            err = str(e)[:80]; time.sleep(5 * (a + 1))
    return 'fail: ' + err


def png_ok(p):
    if Image.open(p).size != (1050, 700): raise ValueError('size')


def json_ok(p): json.load(open(p))


def job(r):
    lo0, lo1, la0, la1 = BOX[r['region']]; d = str(r['date']); day = f'{d[:4]}-{d[4:6]}-{d[6:]}'
    out = []
    for k, L in LAYER.items():
        url = ('https://wvs.earthdata.nasa.gov/api/v1/snapshot?REQUEST=GetSnapshot'
               f'&LAYERS={L}&CRS=EPSG:4326&TIME={day}&BBOX={la0},{lo0},{la1},{lo1}&FORMAT=image/png&WIDTH=1050&HEIGHT=700')
        out.append(fetch(url, f"{OUT}/masks/{r['region']}_{d}_{k}.png", png_ok))
    p = f"{OUT}/cmr/{r['region']}_{d}.json"
    if os.path.exists(p): out.append('have'); return out
    # day granules within +-1 day of the image date (GIBS daily image = one local day; Region2 crosses the date line)
    try:
        rec = {}
        for k, sn in PROD.items():
            prev = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime('%Y-%m-%d'); nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            url = (f'https://cmr.earthdata.nasa.gov/search/granules.json?short_name={sn}&bounding_box={lo0},{la0},{lo1},{la1}'
                   f'&temporal={prev}T00:00:00Z,{nxt}T23:59:59Z&day_night_flag=day&page_size=100')
            for a in range(6):
                try:
                    E = json.load(urllib.request.urlopen(url, timeout=60))['feed']['entry']; break
                except Exception:
                    time.sleep(5 * (a + 1))
            else:
                raise RuntimeError('cmr')
            rec[k] = [dict(start=e['time_start'], end=e['time_end'], polygons=e.get('polygons'), boxes=e.get('boxes')) for e in E]
        json.dump(rec, open(p + '.part', 'w')); os.replace(p + '.part', p); out.append('ok')
    except Exception as e:
        out.append('fail: ' + str(e)[:60])
    return out


if __name__ == '__main__':
    os.makedirs(f'{OUT}/masks', exist_ok=True); os.makedirs(f'{OUT}/cmr', exist_ok=True)
    P = passes(); P.to_csv(f'{OUT}/PASSES.csv', index=False)
    print('passes', len(P), P.groupby('sample').size().to_dict(), flush=True)
    res = []
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
        for i, s in enumerate(ex.map(job, P.to_dict('records'))):
            res += [x.split(':')[0] for x in s]
            if i % 500 == 0: print(i, pd.Series(res).value_counts().to_dict(), time.strftime('%H:%M'), flush=True)
    print('done', pd.Series(res).value_counts().to_dict(), flush=True)
