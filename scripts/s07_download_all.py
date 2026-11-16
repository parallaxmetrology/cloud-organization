"""Download all 9,744 labelled scene JPEGs (labelers' copies). Resumable."""
import json, os, hashlib, urllib.request, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sub = pd.read_csv('data/labels/zooniverse_raw_sugar-flower-fish-or-gravel-subjects_19_01_14.csv')
sub['fn'] = sub.metadata.map(lambda m: json.loads(m).get('fn', '').split('cloud-classification/')[-1])
sub['url'] = sub.locations.map(lambda l: json.loads(l)['0'])
df = pd.read_csv('out/scene_disagreement.csv')
s = sub[sub.fn.isin(df.fn)].drop_duplicates('fn')
os.makedirs('data/scenes', exist_ok=True)
def get(r):
    p = f"data/scenes/{r.fn.replace('/', '__')}"
    if os.path.exists(p) and os.path.getsize(p) > 10000: return p, 'cached'
    for _ in range(4):
        try:
            urllib.request.urlretrieve(r.url, p + '.part'); os.replace(p + '.part', p); return p, 'ok'
        except Exception as e: err = str(e)
    return p, 'FAIL ' + err
with ThreadPoolExecutor(6) as ex:
    res = list(ex.map(get, s.itertuples()))
bad = [r for r in res if r[1].startswith('FAIL')]
print(len(res), 'done;', len(bad), 'failed')
json.dump(bad, open('data/scenes_failed.json', 'w'))
