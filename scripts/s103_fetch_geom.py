"""PROTOCOL_EMB3 (entry 39): view and sun geometry and ice retrieval fraction from the MODIS Terra (MOD08_D3) and
Aqua (MYD08_D3) Level-3 daily products, same mechanism as s99. Usage: s103_fetch_geom.py terra|aqua [years].
Original s99 description follows:
MODIS Terra Level-3 daily atmosphere product (MOD08_D3, collection 6.1, 1 degree grid)
for every day used by the three P1 samples, fetched through NASA Harmony with variable subsetting only
(Cloud_Optical_Thickness_Liquid_Mean, Cloud_Water_Path_Liquid_Mean, Cloud_Top_Height_Day_Mean,
Cloud_Retrieval_Fraction_Liquid). These are computed from Level-2 retrievals by the MODIS atmosphere team, a
processing path independent of the GIBS colour images decoded in entry 37.
One Harmony job per calendar year; files to data/mod08/; existing files are skipped. Token read from
secrets/earthdata_token.txt (never printed). Log: out/s99_fetch_log.txt."""
import json, os, sys, time, urllib.request, urllib.parse
import pandas as pd

raw = open('secrets/earthdata_token.txt').read().strip()
TOK = raw.split('=', 1)[1].strip() if raw.lower().startswith('earthdata_token=') else raw
H = {'Authorization': 'Bearer ' + TOK}
SAT = sys.argv[1]
COLL = {'terra': 'C1443727145-LAADS', 'aqua': 'C1443729298-LAADS'}[SAT]
VARS = {'terra': 'Sensor_Zenith_Mean,Sensor_Azimuth_Mean,Solar_Zenith_Mean,Solar_Azimuth_Mean,Cloud_Retrieval_Fraction_Ice',
        'aqua': 'Sensor_Zenith/Mean,Sensor_Azimuth/Mean,Solar_Zenith/Mean,Solar_Azimuth/Mean,Cloud_Retrieval_Fraction_Ice'}[SAT]  # CMR names differ by collection; SDS names in the files are the same
OUT = f'data/geom_{SAT}'; os.makedirs(OUT, exist_ok=True)
log = open(f'out/s103_fetch_{SAT}_log.txt', 'a')


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a): return None


def get(url, follow=True):
    op = urllib.request.build_opener() if follow else urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(url, headers=H)
    for t in range(60):   # survive network drops (wifi changes, sleep): retry up to ~30 min
        try:
            with op.open(req, timeout=300) as r: return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()
        except Exception:
            time.sleep(30)
    raise RuntimeError('network unavailable for 30 min: ' + url)


def submit(y):
    q = urllib.parse.urlencode([('variable', v) for v in VARS.split(',')] + [('subset', f'time("{y}-01-01T00:00:00Z":"{y}-12-31T23:59:59Z")'), ('forceAsync', 'true'), ('skipPreview', 'true'), ('maxResults', 400)])
    st, hd, body = get(f'https://harmony.earthdata.nasa.gov/{COLL}/ogc-api-coverages/1.0.0/collections/parameter_vars/coverage/rangeset?{q}', follow=False)
    loc = hd.get('Location', '') if hd else ''
    if '/jobs/' in loc: return loc.rsplit('/jobs/', 1)[1]
    return json.loads(body)['jobID']


def links(job):
    out, url = [], f'https://harmony.earthdata.nasa.gov/jobs/{job}?page_size=2000'
    while url:
        st, hd, body = get(url); d = json.loads(body)
        out += [l['href'] for l in d['links'] if l.get('rel') == 'data']
        nx = [l['href'] for l in d['links'] if l.get('rel') == 'next']
        url = nx[0] if nx else None
    return d, out


def need_years():
    ys = set()
    for m in ('orig', 'r1', 'n1'):
        ys |= set(pd.read_csv(f'out/microphys_{m}.csv', usecols=['date']).date.astype(str).str[:4].astype(int))
    return sorted(ys)


def fetch(u):
    fn = u.rsplit('/', 1)[1]; dst = f'{OUT}/{fn}'
    if os.path.exists(dst): return True
    for t in range(4):
        st, hd, body = get(u)
        if st == 200 and body[:4] == b'\x0e\x03\x13\x01':
            open(dst + '.tmp', 'wb').write(body); os.replace(dst + '.tmp', dst); return True
        time.sleep(5 * (t + 1))
    return False


if __name__ == '__main__':
    from concurrent.futures import ThreadPoolExecutor
    years = [int(a) for a in sys.argv[2:]] or need_years()
    say('# start', time.strftime('%Y-%m-%d %H:%M'), 'years', years, '(all jobs submitted first, parallel downloads)')
    jobs = {}
    for y in years:
        have = [f for f in os.listdir(OUT) if f'.A{y}' in f]
        if len(have) >= 365: say(y, 'have', len(have)); continue
        jobs[y] = submit(y); say(y, 'job', jobs[y])
    pending = dict(jobs)
    with ThreadPoolExecutor(8) as ex:
        while pending:
            for y, job in list(pending.items()):
                st, hd, body = get(f'https://harmony.earthdata.nasa.gov/jobs/{job}?page_size=1'); d = json.loads(body)
                if d['status'] == 'paused':
                    urllib.request.build_opener().open(urllib.request.Request(f'https://harmony.earthdata.nasa.gov/jobs/{job}/resume', headers=H, method='POST'), timeout=60).read()
                if d['status'] in ('successful', 'failed', 'canceled', 'complete_with_errors'):
                    d, ls = links(job); r = list(ex.map(fetch, ls))
                    say(y, d['status'], 'files', len(ls), 'downloaded', sum(r), 'failed', len(r) - sum(r)); del pending[y]
            time.sleep(15)
    say('done')
