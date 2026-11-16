"""Fetch a seeded random sample of 12 scenes (6 Terra/Aqua same-day pairs).
Selection uses only metadata (seed 20261029), never disagreement values.
For each: (a) the exact JPEG the labelers saw (Zooniverse CDN),
(b) a fresh NASA Worldview Snapshot re-render of the same layer/date/bbox."""
import json, re, hashlib, urllib.request, pandas as pd, numpy as np
df = pd.read_csv('out/scene_disagreement.csv')
sub = pd.read_csv('data/labels/zooniverse_raw_sugar-flower-fish-or-gravel-subjects_19_01_14.csv')
sub['fn'] = sub.metadata.map(lambda m: json.loads(m).get('fn', '').split('cloud-classification/')[-1])
sub['url'] = sub.locations.map(lambda l: json.loads(l)['0'])
url = dict(zip(sub.subject_id, sub.url))
d = df[df.n_class >= 3]
pairs = d.groupby(['date', 'region']).filter(lambda g: set(g.sat) == {'Aqua', 'Terra'})
keys = pairs[['date', 'region']].drop_duplicates().reset_index(drop=True)
rng = np.random.default_rng(20261029)
pick = keys.iloc[rng.choice(len(keys), 6, replace=False)]
rows = pairs.merge(pick).sort_values(['date', 'sat'])
man = []
for r in rows.itertuples():
    sat = r.sat; ds = str(r.date); Y, M, D = ds[:4], ds[4:6], ds[6:]
    # filename encodes lon range then lat range, e.g. -61--40_10-24 or -135--114_-15--1
    rng_lon, rng_lat = r.fn.split('Reflectance')[1].split('.jpeg')[0].split('_')[1:3]
    lon0, lon1 = map(int, re.fullmatch(r'(-?\d+)-(-?\d+)', rng_lon).groups())
    lat0, lat1 = map(int, re.fullmatch(r'(-?\d+)-(-?\d+)', rng_lat).groups())
    tag = f'{sat}_{Y}{M}{D}_{r.region}'
    a_path = f'data/tiles/{tag}_zooniverse.jpeg'
    urllib.request.urlretrieve(url[r.subject], a_path)
    wv = ('https://wvs.earthdata.nasa.gov/api/v1/snapshot?REQUEST=GetSnapshot'
          f'&LAYERS=MODIS_{sat}_CorrectedReflectance_TrueColor&CRS=EPSG:4326&TIME={Y}-{M}-{D}'
          f'&BBOX={lat0},{lon0},{lat1},{lon1}&FORMAT=image/jpeg&WIDTH=2100&HEIGHT=1400')
    b_path = f'data/tiles/{tag}_worldview.jpeg'
    try:
        urllib.request.urlretrieve(wv, b_path); ok = True
    except Exception as e:
        ok = str(e)
    h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    man.append(dict(tag=tag, subject=int(r.subject), fn=r.fn, n_class=int(r.n_class),
                    bbox_lat=[lat0, lat1], bbox_lon=[lon0, lon1], zooniverse_url=url[r.subject],
                    zooniverse_sha256=h(a_path), worldview_url=wv,
                    worldview_sha256=h(b_path) if ok is True else None, worldview_status=ok))
    print(tag, ok)
json.dump(man, open('data/tiles/MANIFEST.json', 'w'), indent=1)
