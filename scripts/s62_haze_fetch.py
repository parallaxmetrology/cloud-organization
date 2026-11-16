"""EXPLORATORY (follows s61): fetch MERRA-2 aerosol (M2T1NXAER) and radiation-diagnostic cloud (M2T1NXRAD) hourly fields
for the region boxes, cached per (product, region, UTC day) as npz in data/merra2 (same mechanism as merra2.py; token read
from secrets, never printed). Days: a random 2,000 r1 pairs and 1,500 n1 pairs (seed 20261109), the UTC days covering
local 09:00-15:00 (Terra ~10:30, Aqua ~13:30 local solar time).
Usage: s62_haze_fetch.py test | run"""
import os, sys, time, io, urllib.request, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'scripts')
import merra2 as M
import regions_n1 as N
COLL = {'aer': ('C1276812830-GES_DISC', 'M2T1NXAER', 'tavg1_2d_aer_Nx'), 'rad': ('C1276812851-GES_DISC', 'M2T1NXRAD', 'tavg1_2d_rad_Nx')}
VARS = {'aer': ['TOTEXTTAU', 'TOTSCATAU', 'TOTANGSTR', 'DUEXTTAU', 'SSEXTTAU', 'SUEXTTAU', 'OCEXTTAU', 'BCEXTTAU'],
        'rad': ['CLDHGH', 'CLDMID', 'CLDLOW', 'CLDTOT', 'TAUHGH', 'TAUMID', 'TAULOW', 'TAUTOT']}
IDX = dict(M.IDX); IDX.update(N.IDX)
BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}; BOX.update(N.BOX)


def fetch(prod, reg, day):
    import h5py
    p = M.path(prod, reg, day)
    if os.path.exists(p): return 'have'
    cid, short, long = COLL[prod]; (a0, a1), (o0, o1) = IDX[reg]
    ce = ';'.join(f'/{v}[0:23][{a0}:{a1}][{o0}:{o1}]' for v in VARS[prod]) + f';/lat[{a0}:{a1}];/lon[{o0}:{o1}]'
    ce = ce.replace('[', '%5B').replace(']', '%5D').replace(';', '%3B'); err = ''
    for s in M.streams(day):
        url = (f'https://opendap.earthdata.nasa.gov/collections/{cid}/granules/{short}.5.12.4%3AMERRA2_{s}.{long}.{day:%Y%m%d}.nc4'
               f'.dap.nc4?dap4.ce={ce}')
        for a in range(4):
            try:
                b = M.OPENER.open(urllib.request.Request(url, headers={'Authorization': 'Bearer ' + M.TOK}), timeout=180).read()
                f = h5py.File(io.BytesIO(b))
                d = {v: np.asarray(f[v][:], dtype=np.float32) for v in VARS[prod]}
                d['lat'], d['lon'] = f['lat'][:], f['lon'][:]
                np.savez_compressed(p + '.part.npz', stream=s, **d); os.replace(p + '.part.npz', p)
                return 'ok'
            except urllib.error.HTTPError as e:
                err = f'HTTP {e.code}'
                if e.code in (400, 404): break
                time.sleep(10 * (a + 1))
            except Exception as e:
                err = str(e)[:80]; time.sleep(10 * (a + 1))
    return 'fail: ' + err


def pass_time(reg, date, sat):
    lon = (BOX[reg][0] + BOX[reg][1]) / 2
    return pd.Timestamp(str(date)) + pd.Timedelta(hours=(10.5 if sat == 'Terra' else 13.5) - lon / 15)


def pairs():
    import s36_seek as S
    out = []
    for m, n in (('r1', 2000), ('n1', 1500)):
        _, X = S.scenes(m); P = X[['date', 'region']].drop_duplicates()
        if n: P = P.sample(n, random_state=20261109)
        out.append(P.assign(mode=m))
    return pd.concat(out, ignore_index=True)


def jobs(P):
    J = set()
    for r in P.itertuples():
        for sat in ('Terra', 'Aqua'):
            for d in M.days_needed(pass_time(r.region, r.date, sat)):
                for prod in COLL: J.add((prod, r.region, d))
    return sorted(J)


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'run'
    P = pairs(); P.to_csv('out/s62_pairs.csv', index=False); J = jobs(P)
    print('pairs', len(P), 'requests', len(J), flush=True)
    if stage == 'test':
        t0 = time.time(); print([fetch(*j) for j in J[:2]], round(time.time() - t0, 1), 's for 2', flush=True); sys.exit()
    t0 = time.time(); n = 0; bad = 0
    with ThreadPoolExecutor(12) as ex:
        for i, r in enumerate(ex.map(lambda j: fetch(*j), J)):
            bad += r.startswith('fail')
            if i % 500 == 0: print(i, 'fails', bad, round(time.time() - t0), flush=True)
    print('done fails', bad, round(time.time() - t0), flush=True)
