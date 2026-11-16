"""EXPLORATORY (follows s73): the shared Terra-Aqua part with a reference outside the MODIS cloud-mask family on BOTH passes.
Reference: NOAA GOES-R ABI Clear Sky Mask (ABI-L2-ACMF, binary cloud mask BCM, 2 km at nadir, full disk every 10 min;
NOAA enterprise algorithm, not MOD35-derived). AWS open archive starts 2019-12-02, so: r1 box-days from that date in
Region1 (GOES-16, 75.2 W) and Region3 (GOES-17, 137.2 W).
Timing: every image pixel is assigned the MODIS L2 granule covering it (CMR footprints, as in the VM preparation; Terra MOD06_L2
fetched here, Aqua MYD06_L2 from data/vm/cmr); each granule (mid-time) gets the GOES scan whose estimated time over the box is
nearest. Pixels without a granule, with a GOES fill/quality flag, or near footprint edges (10-px erosion) are excluded.
Area: MODIS common area where both passes have a valid GOES reference. Outcomes per pass: image against cf (MODIS cloud
fraction, control), G (GOES BCM on the box grid, nearest neighbour), G3 (G smoothed 3 x 3 grid pixels).
Stages: cmr | plan | fetch | feats | test. Data in data/goes/, outputs out/s75_*."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, io, re, json, time, urllib.request, numpy as np, pandas as pd, warnings
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
SAT = {'Region1': ('noaa-goes16', -75.2), 'Region3': ('noaa-goes17', -137.2)}
OUT = 'data/goes'; START = 20191202
H, W = 700, 1050


def days():
    L = pd.read_csv('out/s64_leftover.csv')
    return L[(L['mode'] == 'r1') & (L.date >= START) & L.region.isin(list(SAT))].reset_index(drop=True)


def get(url, tries=6, timeout=60):
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r: return r.read()
        except Exception:
            if a == tries - 1: raise
            time.sleep(4 * (a + 1))


# ---------- geometry ----------
def geo_xy(lon, lat, lon0):
    req, rpol, Hh = 6378137.0, 6356752.31414, 35786023.0 + 6378137.0
    e2 = 1 - rpol ** 2 / req ** 2
    la, lo = np.radians(lat), np.radians(lon - lon0)
    pc = np.arctan(rpol ** 2 / req ** 2 * np.tan(la)); rc = rpol / np.sqrt(1 - e2 * np.cos(pc) ** 2)
    sx = Hh - rc * np.cos(pc) * np.cos(lo); sy = -rc * np.cos(pc) * np.sin(lo); sz = rc * np.sin(pc)
    return np.arcsin(-sy / np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)), np.arctan(sz / sx)


def box_xy(region):
    from s43_fetch_vm import BOX
    lo0, lo1, la0, la1 = BOX[region]
    lon = lo0 + (np.arange(W) + 0.5) * (lo1 - lo0) / W; lat = la1 - (np.arange(H) + 0.5) * (la1 - la0) / H
    LO, LA = np.meshgrid(lon, lat)
    return geo_xy(LO, LA, SAT[region][1])


def lag_min(region):   # minutes from full-disk scan start to the box centre (scan runs north to south over y = +0.1518 .. -0.1518 rad in ~9.5 min)
    x, y = box_xy(region)
    return float(9.5 * (0.1518 - np.median(y)) / (2 * 0.1518))


# ---------- stages ----------
def cmr_job(r):
    from s43_fetch_vm import BOX
    p = f'{OUT}/cmr/{r.region}_{r.date}_T.json'
    if os.path.exists(p): return 'have'
    lo0, lo1, la0, la1 = BOX[r.region]; d = pd.Timestamp(str(r.date))
    url = (f'https://cmr.earthdata.nasa.gov/search/granules.json?short_name=MOD06_L2&bounding_box={lo0},{la0},{lo1},{la1}'
           f'&temporal={(d - pd.Timedelta(days=1)):%Y-%m-%d}T00:00:00Z,{(d + pd.Timedelta(days=1)):%Y-%m-%d}T23:59:59Z&day_night_flag=day&page_size=100')
    try:
        E = json.loads(get(url))['feed']['entry']
        json.dump({'M': [dict(start=e['time_start'], end=e['time_end'], polygons=e.get('polygons'), boxes=e.get('boxes')) for e in E]}, open(p, 'w'))
        return 'ok'
    except Exception as e:
        return 'fail ' + str(e)[:50]


def tmaps(region, date):
    import passtime, s44_vm_outcome as VM
    from s43_fetch_vm import BOX
    box = BOX[region]; centre = (box[0] + box[1]) / 2; pts = VM.grid(box); out = {}
    for s, p, f in (('Terra', 't', f'{OUT}/cmr/{region}_{date}_T.json'), ('Aqua', 'a', f'data/vm/cmr/{region}_{date}.json')):
        expect = passtime.pass_utc(date, region, s)
        out[p] = (expect, VM.time_map(json.load(open(f))['M'], pts, centre, expect))
    return out


_LIST = {}
def scans(bucket, t):
    k = f'{bucket}/{t:%Y/%j/%H}'
    if k not in _LIST:
        x = get(f'https://{bucket}.s3.amazonaws.com/?list-type=2&prefix=ABI-L2-ACMF/{t:%Y/%j/%H}/').decode()
        _LIST[k] = [(pd.to_datetime(re.search(r'_s(\d{13})', key).group(1), format='%Y%j%H%M%S'), key) for key in re.findall(r'<Key>([^<]+)</Key>', x)]
    return _LIST[k]


def plan_job(r):
    try:
        T = tmaps(r.region, r.date); bucket = SAT[r.region][0]; lag = lag_min(r.region); rows = []
        for p, (expect, tm) in T.items():
            for g in np.unique(tm[np.isfinite(tm)]):
                tg = expect + pd.Timedelta(minutes=float(g) + 2.5)
                cand = []
                for h in (-1, 0, 1): cand += scans(bucket, tg + pd.Timedelta(hours=h))
                if not cand: continue
                st, key = min(cand, key=lambda c: abs((c[0] + pd.Timedelta(minutes=lag) - tg).total_seconds()))
                rows.append(dict(region=r.region, date=r.date, p=p, g=float(g), key=key, dt=float((st + pd.Timedelta(minutes=lag) - tg).total_seconds() / 60)))
        return rows
    except Exception as e:
        return [dict(region=r.region, date=r.date, error=str(e)[:80])]


def fetch_job(a):
    key, bucket, regions = a
    import h5py
    outs = [f'{OUT}/sub/{os.path.basename(key)[:-3]}_{rg}.npz' for rg in regions]
    if all(os.path.exists(o) for o in outs): return 'have'
    try:
        f = h5py.File(io.BytesIO(get(f'https://{bucket}.s3.amazonaws.com/{key}', timeout=120)), 'r')
        xs, xo = float(f['x'].attrs['scale_factor'][0]), float(f['x'].attrs['add_offset'][0])
        ys, yo = float(f['y'].attrs['scale_factor'][0]), float(f['y'].attrs['add_offset'][0])
        bcm = f['BCM'][:].view(np.uint8); dqf = f['DQF'][:].view(np.uint8)
        for rg, o in zip(regions, outs):
            x, y = box_xy(rg)
            ix = np.clip(np.rint((x - xo) / xs).astype(int), 0, bcm.shape[1] - 1); iy = np.clip(np.rint((y - yo) / ys).astype(int), 0, bcm.shape[0] - 1)
            b = bcm[iy, ix].copy(); b[(b > 1) | (dqf[iy, ix] != 0)] = 255
            np.savez_compressed(o + '.tmp.npz', b=b); os.replace(o + '.tmp.npz', o)
        return 'ok'
    except Exception as e:
        return 'fail ' + str(e)[:60]


def feat_job(job):
    from s69_subpixel import common
    import scene
    from scipy.ndimage import binary_erosion, uniform_filter
    r, plan = job; out = dict(date=r['date'], region=r['region'])
    try:
        g, v, cf, mc = common(r['region'], r['date'], r['fn_t'], r['fn_a'], 'r1')
        T = tmaps(r['region'], r['date']); G, ok, dts = {}, {}, {}
        for p in ('t', 'a'):
            tm = T[p][1]; Gp = np.full((H, W), 255, np.uint8); dmap = np.full((H, W), np.nan)
            for q in plan[plan.p == p].itertuples():
                sel = tm == q.g
                Gp[sel] = np.load(f'{OUT}/sub/{os.path.basename(q.key)[:-3]}_{r["region"]}.npz')['b'][sel]; dmap[sel] = abs(q.dt)
            ok[p] = binary_erosion(np.isfinite(tm), iterations=10) & (Gp <= 1); G[p] = Gp.astype(float); dts[p] = dmap
        sel = mc & ok['t'] & ok['a']
        out['frac'] = float(sel.sum() / max(mc.sum(), 1))
        if sel.sum() < 200: return out
        for s, p in (('Terra', 't'), ('Aqua', 'a')):
            ci = scene.cloud_mask(g[s], v[s]).reshape(H, 2, W, 2).mean(axis=(1, 3))
            vf = ok[p].astype(float); g3 = uniform_filter(G[p] * vf, 3) / np.maximum(uniform_filter(vf, 3), 1e-9)
            out[f'dt_{p}'] = float(np.nanmean(dts[p][sel])); out[f'cimg_{p}'] = float(ci[sel].mean())
            for k, ref in (('cf', cf[s]), ('G', G[p]), ('G3', g3)):
                d = ci[sel] - ref[sel]
                out[f'FP_{p}_{k}'] = float(np.maximum(d, 0).mean()); out[f'FN_{p}_{k}'] = float(np.maximum(-d, 0).mean()); out[f'ref_{p}_{k}'] = float(ref[sel].mean())
        out['G_ta_agree'] = float((G['t'][sel] == G['a'][sel]).mean())
    except Exception as e:
        out['error'] = str(e)[:100]
    return out


COMBOS = [('cf', 'cf'), ('G', 'G'), ('G3', 'G3'), ('cf', 'G'), ('G', 'cf')]

if __name__ == '__main__':
    stage = sys.argv[1]; D = days()
    if 'smoke' in sys.argv: D = D.groupby('region').head(3).reset_index(drop=True)
    for d in ('cmr', 'sub'): os.makedirs(f'{OUT}/{d}', exist_ok=True)
    if stage == 'cmr':
        with ThreadPoolExecutor(8) as ex: res = list(ex.map(cmr_job, D.itertuples()))
        print('cmr', pd.Series([x.split()[0] for x in res]).value_counts().to_dict(), flush=True)
    elif stage == 'plan':
        with ThreadPoolExecutor(8) as ex: rows = [x for rr in ex.map(plan_job, D.itertuples()) for x in rr]
        P = pd.DataFrame(rows); P.to_csv(f'{OUT}/plan' + ('_smoke' if 'smoke' in sys.argv else '') + '.csv', index=False)
        print('plan rows', len(P), 'errors', int(P['error'].notna().sum()) if 'error' in P else 0, 'scans', P.key.nunique(), '|dt| mean', round(P.dt.abs().mean(), 2), flush=True)
    elif stage == 'fetch':
        P = pd.read_csv(f'{OUT}/plan' + ('_smoke' if 'smoke' in sys.argv else '') + '.csv').dropna(subset=['key'])
        U = P.groupby('key').region.unique()
        jobs = [(k, SAT[rg[0]][0], list(rg)) for k, rg in U.items()]
        res = []
        with ThreadPoolExecutor(8) as ex:
            for i, s in enumerate(ex.map(fetch_job, jobs)):
                res.append(s.split()[0])
                if i % 200 == 0: print(i, len(jobs), pd.Series(res).value_counts().to_dict(), time.strftime('%H:%M'), flush=True)
        print('fetch done', pd.Series(res).value_counts().to_dict(), flush=True)
    elif stage == 'feats':
        P = pd.read_csv(f'{OUT}/plan' + ('_smoke' if 'smoke' in sys.argv else '') + '.csv').dropna(subset=['key'])
        jobs = [(r, P[(P.region == r['region']) & (P.date == r['date'])]) for r in D.to_dict('records')]
        with mp.get_context('spawn').Pool(10) as pool: R = pd.DataFrame(pool.map(feat_job, jobs, chunksize=2))
        R.to_csv('out/s75_goes' + ('_smoke' if 'smoke' in sys.argv else '') + '.csv', index=False)
        print('feats', len(R), 'errors', int(R['error'].notna().sum()) if 'error' in R else 0, flush=True)
    elif stage == 'test':
        import s36_seek as S, s53_aq as A, s68_cloudtype as C
        from s60_persist_ladder import CG
        g0, _ = S.scenes('orig'); K = g0['K']; log = open('out/s75_log.txt', 'w')
        def say(*a):
            s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
        g, B = C.base('r1'); Ck = pd.read_csv('out/s68_ctx_r1.csv'); Rs = pd.read_csv('out/s75_goes.csv')
        Rs = Rs[(Rs['error'].isna() if 'error' in Rs else True) & (Rs.frac >= 0.2) & Rs.FP_t_G.notna()]
        res = {}
        for scope in ('all', 'Region1', 'Region3'):
            Rq = Rs if scope == 'all' else Rs[Rs.region == scope]
            Dd = {t: B[t].merge(Ck, on=['date', 'region']).merge(Rq, on=['date', 'region']).reset_index(drop=True) for t in ('t', 'a')}
            R = {'n': int(len(Dd['t'])), 'frac': float(Dd['t'].frac.mean()), 'dt_t': float(Dd['t'].dt_t.mean()), 'dt_a': float(Dd['t'].dt_a.mean())}
            for c in ('cimg', 'ref_{}_cf', 'ref_{}_G'):
                R[c.format('x')] = [float(Dd['t'][c.format(p) if '{}' in c else f'{c}_{p}'].mean()) for p in ('t', 'a')]
            def run(name, rt, ra, stored=False):
                per, o = {}, {}
                for t, k in (('t', rt), ('a', ra)):
                    X = Dd[t].copy()
                    for c in C.COMP: X[c] = X[f'{c}_{t}']
                    if stored:
                        y = (2 * np.minimum(X.FP, X.FN)).values; cols = g['B'] + A.EX + K + CG + C.COMP
                    else:
                        X['cimg'] = X[f'cimg_{t}']; X['cfm'] = X[f'ref_{t}_{k}']
                        X['cimg_x_cfm'] = X.cimg * X.cfm; X['cimg_var'] = X.cimg * (1 - X.cimg); X['cfm_var'] = X.cfm * (1 - X.cfm)
                        X['mcommon_frac'] = X.frac; X['dtg'] = X[f'dt_{t}']
                        y = (2 * np.minimum(X[f'FP_{t}_{k}'], X[f'FN_{t}_{k}'])).values; cols = g['B'] + A.EX + K + CG + C.COMP + ['dtg']
                    p = S._oof(X[cols].values.astype(float), y, X.year.values, A.R10)
                    o[f'meanD_{t}'] = float(y.mean()); o[f'R2_{t}'] = float(S._r2(y, p))
                    per[t] = X[['date', 'region', 'year']].assign(r=y - p)
                o['persist'], o['lag1'], PP = C.persist(per)
                o['cov'] = float(np.cov(PP.r_t, PP.r_a)[0, 1]); o['sd_t'] = float(PP.r_t.std()); o['sd_a'] = float(PP.r_a.std())
                say(scope, name, {a: round(b, 4) for a, b in o.items() if a != 'cov'}, 'cov', f"{o['cov']:.3g}")
                return o, PP
            R['stored'], _ = run('stored outcome, same box-days', None, None, stored=True)
            PPs = {}
            for rt, ra in COMBOS: R[f'{rt}|{ra}'], PPs[(rt, ra)] = run(f'Terra ref {rt} / Aqua ref {ra}', rt, ra)
            rng = np.random.default_rng(20261103); n = len(PPs[('cf', 'cf')]); bs = {c: [] for c in COMBOS[1:]}
            for _ in range(1000):
                i = rng.integers(0, n, n); c0 = np.cov(PPs[('cf', 'cf')].r_t.values[i], PPs[('cf', 'cf')].r_a.values[i])[0, 1]
                for c in COMBOS[1:]: bs[c].append(np.cov(PPs[c].r_t.values[i], PPs[c].r_a.values[i])[0, 1] / c0)
            R['cov_ratio'] = {f'{a}|{b}': dict(est=R[f'{a}|{b}']['cov'] / R['cf|cf']['cov'], lo=float(np.percentile(bs[(a, b)], 2.5)), hi=float(np.percentile(bs[(a, b)], 97.5))) for a, b in COMBOS[1:]}
            R['leftover_corr_with_control'] = {f'{a}|{b}': [float(np.corrcoef(PPs[('cf', 'cf')].r_t, PPs[(a, b)].r_t)[0, 1]), float(np.corrcoef(PPs[('cf', 'cf')].r_a, PPs[(a, b)].r_a)[0, 1])] for a, b in COMBOS[1:]}
            say(scope, 'n', R['n'], 'shared covariance / control (95%)', {k: [round(v['est'], 2), round(v['lo'], 2), round(v['hi'], 2)] for k, v in R['cov_ratio'].items()})
            say(scope, 'leftover corr with control [T, A]', {k: [round(x, 2) for x in v] for k, v in R['leftover_corr_with_control'].items()})
            res[scope] = R
        json.dump(res, open('out/s75_goes.json', 'w'), indent=1); log.close()
