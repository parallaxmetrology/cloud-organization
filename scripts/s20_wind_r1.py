"""R1-wind: ERA5 wind (same 27 points, same Terra-time features as s16) for the untouched years."""
import sys; sys.path.insert(0, 'scripts'); from passtime import pass_utc
import json, os, time, glob, urllib.request, urllib.error, numpy as np, pandas as pd
import importlib.util
spec = importlib.util.spec_from_file_location('s15', 'scripts/s15_fetch_wind.py'); s15 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s15)
os.makedirs('data/wind_r1', exist_ok=True)
for reg, box in s15.REGIONS.items():
    for lon, lat in s15.points(box):
        for y0, y1 in [(2003, 2006), (2018, 2021)]:
            path = f'data/wind_r1/{reg}_{lon}_{lat}_{y0}.json'
            if os.path.exists(path): continue
            url = (f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}'
                   f'&start_date={y0}-01-01&end_date={y1}-12-31&hourly={s15.VARS}&models=era5&wind_speed_unit=ms&timezone=GMT')
            for a in range(8):
                try: d = json.load(urllib.request.urlopen(url, timeout=180)); break
                except Exception as e: print('retry', path, str(e)[:60], flush=True); time.sleep(65)
            else: raise SystemExit('failed ' + path)
            json.dump(dict(lon=lon, lat=lat, source=url, hourly=d['hourly']), open(path, 'w')); print('ok', path, flush=True); time.sleep(15)
REG_LON = {'Region1': -50.5, 'Region2': 169.5, 'Region3': -124.5}
pp = {}
for p in sorted(glob.glob('data/wind_r1/*.json')):
    d = json.load(open(p)); reg = os.path.basename(p).split('_')[0]; h = d['hourly']
    df = pd.DataFrame({'s10': h['wind_speed_10m'], 'd10': h['wind_direction_10m'], 's100': h['wind_speed_100m'], 'd100': h['wind_direction_100m']}, index=pd.to_datetime(h['time'])).astype(float)
    for z in ('10', '100'):
        r = np.deg2rad(df['d' + z]); df['u' + z] = -df['s' + z] * np.sin(r); df['v' + z] = -df['s' + z] * np.cos(r)
    key = (reg, d['lon'], d['lat']); pp.setdefault(reg, {}).setdefault(key, []).append(df[['u10', 'v10', 's10', 'u100', 'v100', 's100']])
pts = {reg: [pd.concat(v).sort_index() for v in d.values()] for reg, d in pp.items()}
assert sum(len(v) for v in pts.values()) == 27
M = pd.read_csv('data/scenes_r1/MANIFEST.csv')[['date', 'region']].drop_duplicates()
rows = []
for date, reg in M.itertuples(index=False):
    t0 = pass_utc(date, reg, 'Terra')  # corrected 2026-10-30: no wrap (Region2 = D-1 23:12 UTC)
    sl = slice(t0 - pd.Timedelta(hours=1.5), t0 + pd.Timedelta(hours=1.5))
    m = pd.concat([df.loc[sl].mean() for df in pts[reg]], axis=1).T
    u10, v10 = m.u10.mean(), m.v10.mean()
    rows.append(dict(date=date, region=reg, u10=u10, v10=v10, speed10=m.s10.mean(), u100=m.u100.mean(), v100=m.v100.mean(),
                     speed100=m.s100.mean(), shear=m.s100.mean() - m.s10.mean(), speed10_sd=m.s10.std(),
                     dir10_sin=np.sin(np.arctan2(u10, v10)), dir10_cos=np.cos(np.arctan2(u10, v10))))
pd.DataFrame(rows).to_csv('out/wind_terra_time_r1.csv', index=False); print('wrote', len(rows))
