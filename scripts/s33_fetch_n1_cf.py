"""N1: GIBS MODIS cloud fraction (Terra, Aqua) for every N1 pair with common_frac >= 0.5. Same request as s23."""
import os, sys, time, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'scripts'); import regions_n1 as N
import importlib.util
spec = importlib.util.spec_from_file_location('s23', 'scripts/s23_fetch_modis_cf.py'); s23 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s23)
s23.BOX.update(N.BOX)
if __name__ == '__main__':
    O = pd.read_csv('out/p1_outcome_n1.csv'); O = O[O.common_frac >= 0.5]
    jobs = [(r.region, s, int(r.date)) for r in O.itertuples() for s in ('Terra', 'Aqua')]
    print('files', len(jobs), flush=True); res = []
    with ThreadPoolExecutor(8) as ex:
        for i, s in enumerate(ex.map(s23.get, jobs)):
            res.append(s.split(':')[0])
            if i % 1000 == 0: print(i, pd.Series(res).value_counts().to_dict(), time.strftime('%H:%M'), flush=True)
    print('done', pd.Series(res).value_counts().to_dict(), flush=True)
