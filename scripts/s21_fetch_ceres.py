"""CERES addendum (PROTOCOL_CERES.json): fetch SSF1deg-Hour Ed4A daily files (Terra, Aqua) for every
analysis date +-1 day, cut out the three region boxes (all 24 GMT hours), save compact npz, delete the HDF.
Token read from secrets/earthdata_token.txt (never printed). Original years first, then R1 years."""
import os, sys, time, json, datetime as dt, urllib.request, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from pyhdf.SD import SD, SDC

raw = open('secrets/earthdata_token.txt').read().strip()
TOK = raw.split('=', 1)[1].strip() if raw.lower().startswith('earthdata_token=') else raw
BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}
VARS = {'nfp': 'num_footprints', 'alb': 'all_toa_alb', 'clr_alb': 'clr_toa_alb', 'sza': 'sza_cent_footprint',
        'eis': 'estim_inversion_strength', 'cld': 'cld_amount'}
COLL = {'Terra': 'C3880506126-LARC_CLOUD', 'Aqua': 'C3880505675-LARC_CLOUD'}
OUT, TMP = 'data/ceres', 'data/ceres_tmp'
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)


class Keep(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, hdrs, newurl):
        n = super().redirect_request(req, fp, code, msg, hdrs, newurl)
        if n is not None: n.add_unredirected_header('Authorization', 'Bearer ' + TOK)
        return n


OPENER = urllib.request.build_opener(Keep)


def url_of(sat, d):
    # file version tag differs by period; resolve via CMR once per (sat, date)
    q = (f'https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id={COLL[sat]}'
         f'&temporal={d:%Y-%m-%d}T00:00:00Z,{d:%Y-%m-%d}T23:59:59Z&page_size=5')
    for e in json.load(urllib.request.urlopen(q, timeout=60))['feed']['entry']:
        if e['title'].endswith(f'{d:%Y%m%d}'):
            for l in e['links']:
                if l['href'].startswith('https://data.asdc.earthdata.nasa.gov/'): return l['href']
    return None


def cut(path):
    f = SD(path, SDC.READ)
    lat, lon = f.select('latitude').get(), f.select('longitude').get()
    out = {}
    for reg, (lo0, lo1, la0, la1) in BOX.items():
        li = np.nonzero((lat > la0) & (lat < la1))[0]; lj = np.nonzero((lon > lo0) & (lon < lo1))[0]
        for k, v in VARS.items():
            d = f.select(v); a = d.get().astype(np.float32); vr = d.attributes().get('valid_range')
            if vr is not None: a[(a < vr[0]) | (a > vr[1])] = np.nan
            if k == 'cld':
                out[f'{reg}_cld_total'] = a[4][:, li][:, :, lj]; out[f'{reg}_cld_low'] = a[3][:, li][:, :, lj]
            else:
                out[f'{reg}_{k}'] = a[:, li][:, :, lj]
        out[f'{reg}_lat'], out[f'{reg}_lon'] = lat[li], lon[lj]
    f.end()
    return out


def get(job):
    sat, d = job
    dst = f'{OUT}/{sat}_{d:%Y%m%d}.npz'
    if os.path.exists(dst): return 'have'
    for a in range(5):
        try:
            u = url_of(sat, d)
            if u is None: return 'nogranule'
            tmp = f'{TMP}/{sat}_{d:%Y%m%d}.hdf'
            with OPENER.open(urllib.request.Request(u, headers={'Authorization': 'Bearer ' + TOK}), timeout=600) as r, open(tmp, 'wb') as fh:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    fh.write(b)
            np.savez_compressed(dst + '.part.npz', **cut(tmp)); os.replace(dst + '.part.npz', dst); os.remove(tmp)
            return 'ok'
        except Exception as e:
            err = str(e)[:100]; time.sleep(10 * (a + 1))
    return 'fail: ' + err


def dates():
    O = pd.read_csv('out/p1_outcome.csv'); M = pd.read_csv('data/scenes_r1/MANIFEST.csv')
    d0 = sorted({pd.Timestamp(str(x)).date() for x in O.date}); d1 = sorted({pd.Timestamp(str(x)).date() for x in M.date})
    pad = lambda ds: sorted({d + dt.timedelta(days=k) for d in ds for k in (-1, 0, 1)})
    p0 = pad(d0); p1 = [d for d in pad(d1) if d not in set(p0)]
    return p0, p1


if __name__ == '__main__':
    p0, p1 = dates()
    jobs = [(s, d) for d in p0 for s in ('Terra', 'Aqua')] + [(s, d) for d in p1 for s in ('Terra', 'Aqua')]
    print('files', len(jobs), '(original-year block', 2 * len(p0), ')', flush=True)
    res = []
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as ex:
        for i, s in enumerate(ex.map(get, jobs)):
            res.append(s.split(':')[0])
            if i % 200 == 0: print(i, pd.Series(res).value_counts().to_dict(), time.strftime('%H:%M'), flush=True)
    print('done', pd.Series(res).value_counts().to_dict())
