"""N1: ERA5 wind (Open-Meteo, same 3x3 points rule and variables as s15) and MERRA-2 (same as s27) for every
date in the N1 manifest. Then wind features at the Terra pass (same definitions as s16, corrected timing).
Writes out/wind_terra_time_n1.csv. Re-run to resume."""
import os, sys, json, time, urllib.request, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'scripts'); import regions_n1 as N, merra2, passtime
import importlib.util
spec = importlib.util.spec_from_file_location('s15', 'scripts/s15_fetch_wind.py'); s15 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s15)
N.install()
Mf = pd.read_csv('data/scenes_n1/MANIFEST.csv')[['date', 'region']].drop_duplicates()
os.makedirs('data/wind_n1', exist_ok=True)

if __name__ == '__main__':
    # ---- MERRA-2 in a background pool while wind is fetched politely ----
    jobs, seen = [], set()
    for d, r in Mf.itertuples(index=False):
        for day in merra2.days_needed(passtime.pass_utc(d, r)):
            if (r, day) not in seen: seen.add((r, day)); jobs += [(p, r, day) for p in ('slv', 'np')]
    print('merra2 requests', len(jobs), flush=True)
    ex = ThreadPoolExecutor(12); fut = ex.map(lambda j: merra2.fetch(*j), jobs)
    for reg, box in N.BOX.items():
        for lon, lat in s15.points(box):
            path = f'data/wind_n1/{reg}_{lon}_{lat}.json'
            if os.path.exists(path): continue
            url = (f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}'
                   f'&start_date=2006-12-31&end_date=2017-12-31&hourly={s15.VARS}&models=era5&wind_speed_unit=ms&timezone=GMT')
            for a in range(8):
                try: d = json.load(urllib.request.urlopen(url, timeout=180)); break
                except Exception as e: print('retry', path, str(e)[:60], flush=True); time.sleep(65)
            else: raise SystemExit('failed ' + path)
            json.dump(dict(lon=lon, lat=lat, source=url, hourly=d['hourly']), open(path, 'w')); print('ok', path, flush=True); time.sleep(20)
    res = [s.split(':')[0] for s in fut]
    print('merra2 done', pd.Series(res).value_counts().to_dict(), flush=True)
    # ---- wind features (as s16) ----
    pts = {}
    for fn in sorted(os.listdir('data/wind_n1')):
        d = json.load(open(f'data/wind_n1/{fn}')); reg = fn.split('_')[0]; h = d['hourly']
        df = pd.DataFrame({'s10': h['wind_speed_10m'], 'd10': h['wind_direction_10m'], 's100': h['wind_speed_100m'], 'd100': h['wind_direction_100m']},
                          index=pd.to_datetime(h['time'])).astype(float)
        for z in ('10', '100'):
            r = np.deg2rad(df['d' + z]); df['u' + z] = -df['s' + z] * np.sin(r); df['v' + z] = -df['s' + z] * np.cos(r)
        pts.setdefault(reg, []).append(df[['u10', 'v10', 's10', 'u100', 'v100', 's100']])
    assert sum(len(v) for v in pts.values()) == 27
    rows = []
    for date, reg in Mf.itertuples(index=False):
        t0 = passtime.pass_utc(date, reg, 'Terra'); sl = slice(t0 - pd.Timedelta(hours=1.5), t0 + pd.Timedelta(hours=1.5))
        m = pd.concat([df.loc[sl].mean() for df in pts[reg]], axis=1).T
        u10, v10 = m.u10.mean(), m.v10.mean()
        rows.append(dict(date=date, region=reg, u10=u10, v10=v10, speed10=m.s10.mean(), u100=m.u100.mean(), v100=m.v100.mean(),
                         speed100=m.s100.mean(), shear=m.s100.mean() - m.s10.mean(), speed10_sd=m.s10.std(),
                         dir10_sin=np.sin(np.arctan2(u10, v10)), dir10_cos=np.cos(np.arctan2(u10, v10))))
    pd.DataFrame(rows).to_csv('out/wind_terra_time_n1.csv', index=False); print('wind rows', len(rows), flush=True)
