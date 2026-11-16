"""Fetch ERA5 hourly wind (Open-Meteo archive, models=era5) on a 3x3 grid per region box,
2007-2017, cached per point in data/wind/. PROTOCOL_WIND.json."""
import json, os, time, urllib.request, urllib.error

REGIONS = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}
VARS = 'wind_speed_10m,wind_direction_10m,wind_speed_100m,wind_direction_100m'
os.makedirs('data/wind', exist_ok=True)


def points(box):
    lo0, lo1, la0, la1 = box
    for fy in (1 / 6, 1 / 2, 5 / 6):
        for fx in (1 / 6, 1 / 2, 5 / 6):
            yield round(min(lo0 + fx * (lo1 - lo0), 179.75), 3), round(la0 + fy * (la1 - la0), 3)


if __name__ == '__main__':
    for reg, box in REGIONS.items():
        for lon, lat in points(box):
            path = f'data/wind/{reg}_{lon}_{lat}.json'
            if os.path.exists(path):
                continue
            url = (f'https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}'
                   f'&start_date=2007-01-01&end_date=2017-12-31&hourly={VARS}&models=era5&wind_speed_unit=ms&timezone=GMT')
            for attempt in range(8):
                try:
                    d = json.load(urllib.request.urlopen(url, timeout=180))
                    break
                except urllib.error.HTTPError as e:
                    print(reg, lon, lat, 'HTTP', e.code, 'retry', flush=True); time.sleep(65)
                except Exception as e:
                    print(reg, lon, lat, 'err', str(e)[:80], flush=True); time.sleep(20)
            else:
                raise SystemExit(f'failed {path}')
            json.dump(dict(lon=lon, lat=lat, source=url, hourly=d['hourly']), open(path, 'w'))
            print('ok', path, len(d['hourly']['time']), flush=True)
            time.sleep(20)
