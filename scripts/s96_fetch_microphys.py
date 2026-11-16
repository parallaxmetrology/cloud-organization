"""Embedding follow-up (PROTOCOL_EMB): fetch GIBS MODIS Terra morning cloud-property layers for the P1 rows of all three
samples: optical thickness (cot; orig and r1 already in data/markers from s25), cloud water path (cwp) and cloud-top height
(cth). PNG 1050x700, same boxes and request form as s25. Re-run to resume."""
import os, sys, time, urllib.request, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
sys.path.insert(0, 'scripts')
from s25_fetch_markers import BOX as B1, get as _g, OUT
import s25_fetch_markers as F
from regions_n1 import BOX as B4
F.BOX.update(B4)
F.LAYERS.update({'cwp': 'Cloud_Water_Path', 'cth': 'Cloud_Top_Height_Day'})

if __name__ == '__main__':
    jobs = []
    for m in ('orig', 'r1', 'n1'):
        M = pd.read_csv(f'out/modis_outcome_{m}.csv'); M = M[M.mcommon_frac >= 0.5]
        keys = ('cot', 'cwp', 'cth') if m == 'n1' else ('cwp', 'cth')
        jobs += [(k, r.region, 'Terra', int(r.date)) for r in M.itertuples() for k in keys]
    print('files', len(jobs), flush=True); res = []
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
        for i, s in enumerate(ex.map(F.get, jobs)):
            res.append(s.split(':')[0])
            if i % 2000 == 0: print(i, pd.Series(res).value_counts().to_dict(), time.strftime('%H:%M'), flush=True)
    print('done', pd.Series(res).value_counts().to_dict(), flush=True)
