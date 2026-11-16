"""VM prep (no kernel, no outcome): ERA5 10 m wind speed at the Aqua pass, mean of the 9 box points (s15 rule),
linearly interpolated between hours. Uses cached Open-Meteo files (data/wind, data/wind_r1, data/wind_n1) and fetches
the new regions for 2018-2021 into data/wind_n1_late. Writes out/vm_wind.csv."""
import os, sys, json, time, glob, urllib.request, numpy as np, pandas as pd
sys.path.insert(0, 'scripts'); import regions_n1 as N, passtime
import importlib.util
spec = importlib.util.spec_from_file_location('s15', 'scripts/s15_fetch_wind.py'); s15 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s15)
N.install()
from s43_fetch_vm import BOX


def fetch_late():
    os.makedirs('data/wind_n1_late', exist_ok=True)
    for reg, box in N.BOX.items():
        for lon, lat in s15.points(box):
            p = f'data/wind_n1_late/{reg}_{lon}_{lat}.json'
            if os.path.exists(p): continue
            url = (f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}'
                   f'&start_date=2017-12-31&end_date=2021-12-31&hourly={s15.VARS}&models=era5&wind_speed_unit=ms&timezone=GMT')
            for a in range(8):
                try: d = json.load(urllib.request.urlopen(url, timeout=180)); break
                except Exception as e: print('retry', p, str(e)[:60], flush=True); time.sleep(65)
            else: raise SystemExit('failed ' + p)
            json.dump(d, open(p, 'w'))


def series():
    """region -> pandas Series of box-mean 10 m wind speed, hourly UTC"""
    out = {}
    for reg, box in BOX.items():
        parts = []
        for lon, lat in s15.points(box):
            for f in glob.glob(f'data/wind*/{reg}_{lon}_{lat}*.json'):
                h = json.load(open(f))['hourly']
                parts.append(pd.DataFrame({'t': pd.to_datetime(h['time']), 'ws': h['wind_speed_10m'], 'pt': f'{lon}_{lat}'}))
        D = pd.concat(parts).drop_duplicates(['t', 'pt']).dropna()
        out[reg] = D.groupby('t').ws.mean().sort_index()
    return out


if __name__ == '__main__':
    fetch_late()
    S = series(); P = pd.read_csv('data/vm/PASSES.csv'); rows = []
    for r in P.itertuples():
        t = passtime.pass_utc(r.date, r.region, 'Aqua'); s = S[r.region]
        t0 = t.floor('h'); t1 = t0 + pd.Timedelta(hours=1)
        if t0 in s.index and t1 in s.index:
            w = (t - t0).total_seconds() / 3600; rows.append(dict(region=r.region, date=r.date, ws10_aqua=(1 - w) * s[t0] + w * s[t1]))
        else:
            rows.append(dict(region=r.region, date=r.date, ws10_aqua=np.nan))
    W = pd.DataFrame(rows); W.to_csv('out/vm_wind.csv', index=False)
    print('passes', len(W), 'missing', int(W.ws10_aqua.isna().sum()), flush=True)
