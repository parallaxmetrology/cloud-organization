"""CALIPSO referee (PROTOCOL_CALIPSO.json, frozen + hashed before any lidar cloud value was read).
Stages:  plan   CMR: daytime CAL_LID_L2_333mMLay-Standard-V5-00 granules crossing each n1 box on each box-day's date
         fetch  download each granule, cut the profiles inside the box (+0.2 deg), save data/calipso/<granule>.npz, delete HDF
         feats  per box-day: lidar cloud fraction L per 2.2 km map pixel on the track vs image mask I and MODIS M (Aqua)
         test   frozen statistics and readings
Token read from secrets/earthdata_token.txt (never printed). Writes data/calipso/plan.csv, out/s77_*."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, shutil, urllib.request, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'scripts')
COLL = 'C3551627915-LARC_CLOUD'
DIR, TMP = 'data/calipso', 'data/calipso_tmp'
IMG = 'data/scenes_n1'
VARS = ['Latitude', 'Longitude', 'Profile_UTC_Time', 'Day_Night_Flag', 'Number_Layers_Found', 'Feature_Classification_Flags',
        'CAD_Score', 'Layer_Top_Altitude', 'Layer_Base_Altitude']
NB = 2000; SEED = 20261102


def box():
    import regions_n1 as N
    return N.BOX


def opener():
    raw = open('secrets/earthdata_token.txt').read().strip()
    tok = raw.split('=', 1)[1].strip() if raw.lower().startswith('earthdata_token=') else raw

    class Keep(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, hdrs, newurl):
            n = super().redirect_request(req, fp, code, msg, hdrs, newurl)
            if n is not None: n.add_unredirected_header('Authorization', 'Bearer ' + tok)
            return n
    return urllib.request.build_opener(Keep), tok


# ---------------------------------------------------------------- plan
def cmr_month(args):
    region, ym = args
    lo0, lo1, la0, la1 = box()[region]
    y, m = ym
    end = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
    out, page = [], 1
    while True:
        q = (f'https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id={COLL}&bounding_box={lo0},{la0},{lo1},{la1}'
             f'&temporal={y}-{m:02d}-01T00:00:00Z,{end:%Y-%m-%d}T23:59:59Z&day_night_flag=day&page_size=200&page_num={page}')
        for k in range(5):
            try: E = json.load(urllib.request.urlopen(q, timeout=90))['feed']['entry']; break
            except Exception: time.sleep(3 + 5 * k)
        else: raise RuntimeError(q)
        for e in E:
            href = [l['href'] for l in e['links'] if l['href'].startswith('https://data.asdc') and l['href'].endswith('.hdf')]
            if href: out.append(dict(region=region, title=e['title'], url=href[0], start=e['time_start']))
        if len(E) < 200: return out
        page += 1


def plan():
    G = pd.read_csv('out/s56_groups.csv'); G = G[G['mode'] == 'n1']
    G['ym'] = list(zip(G.date // 10000, G.date // 100 % 100))
    jobs = sorted(set(zip(G.region, G.ym)))
    with ThreadPoolExecutor(8) as ex: R = [r for rr in ex.map(cmr_month, jobs) for r in rr]
    P = pd.DataFrame(R).drop_duplicates('title')
    P['date'] = pd.to_datetime(P.start).dt.strftime('%Y%m%d').astype(int)
    P = P.merge(G[['region', 'date']], on=['region', 'date'])
    os.makedirs(DIR, exist_ok=True); P.to_csv(f'{DIR}/plan.csv', index=False)
    print('box-days', len(G), 'with granule', P[['region', 'date']].drop_duplicates().shape[0], 'granules', len(P))


# ---------------------------------------------------------------- fetch
def fetch_one(row):
    from pyhdf.SD import SD, SDC
    out = f"{DIR}/{row['title'].replace('.hdf', '')}.npz"
    if os.path.exists(out): return 'have'
    O, tok = opener(); tmp = f"{TMP}/{row['title']}"
    lo0, lo1, la0, la1 = box()[row['region']]
    for k in range(4):
        try:
            with O.open(urllib.request.Request(row['url'], headers={'Authorization': 'Bearer ' + tok}), timeout=900) as r, open(tmp, 'wb') as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
            f = SD(tmp, SDC.READ)
            lat = f.select('Latitude').get()[:, 0]; lon = f.select('Longitude').get()[:, 0]
            m = (lat >= la0 - 0.2) & (lat <= la1 + 0.2) & (lon >= lo0 - 0.2) & (lon <= lo1 + 0.2)
            np.savez_compressed(out, **{v: f.select(v).get()[m] for v in VARS})
            f.end(); os.remove(tmp)
            return int(m.sum())
        except Exception as e:
            err = repr(e)
            if os.path.exists(tmp): os.remove(tmp)
            time.sleep(5 + 10 * k)
    return 'error ' + err


def fetch():
    os.makedirs(TMP, exist_ok=True)
    P = pd.read_csv(f'{DIR}/plan.csv')
    rows = P.to_dict('records'); t0 = time.time(); log = open('out/s77_fetch_log.txt', 'a')
    with ThreadPoolExecutor(8) as ex:
        for i, (r, res) in enumerate(zip(rows, ex.map(fetch_one, rows))):
            log.write(f"{r['title']}\t{res}\n")
            if i % 100 == 0: log.flush(); print(i, len(rows), round(time.time() - t0), res, flush=True)
    log.close()


# ---------------------------------------------------------------- feats
def blk(x): return x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))


def lidar_cloud(z, cad_min=20, low_only=False):
    n = z['Number_Layers_Found'][:, 0]
    idx = np.arange(z['Feature_Classification_Flags'].shape[1])[None, :] < n[:, None]
    typ = z['Feature_Classification_Flags'] & 7
    cl = idx & (typ == 2) & (z['CAD_Score'] >= cad_min)
    if not low_only: return cl.any(axis=1)
    top = z['Layer_Top_Altitude']
    return (cl & (top < 4)).any(axis=1) & ~(cl & (top >= 4)).any(axis=1)


def feats_one(job):
    import scene, glint
    from s34_n1_test import decode
    region, date, ft, fa, titles = job
    out = dict(region=region, date=date)
    try:
        Z = [dict(np.load(f'{DIR}/{t}.npz')) for t in titles if os.path.exists(f'{DIR}/{t}.npz')]
        if not Z: out['error'] = 'no lidar'; return out
        z = {k: np.concatenate([q[k] for q in Z]) for k in Z[0]}
        day = z['Day_Night_Flag'][:, 0] == 0
        z = {k: v[day] for k, v in z.items()}
        lo0, lo1, la0, la1 = box()[region]
        lat, lon = z['Latitude'][:, 0], z['Longitude'][:, 0]
        r = np.floor((la1 - lat) * 50).astype(int); c = np.floor((lon - lo0) * 50).astype(int)
        ok = (r >= 0) & (r < 700) & (c >= 0) & (c < 1050)
        g = {s: scene.load_gray(f"{IMG}/{fn.replace('/', '__')}") for s, fn in (('Terra', ft), ('Aqua', fa))}
        v = {s: scene.valid_mask(g[s]) for s in g}
        I = blk(scene.cloud_mask(g['Aqua'], v['Aqua']).astype(float))
        cf = {s: decode(f'data/modis_cf/{region}_{s}_{date}.png') for s in g}
        block = (v['Terra'] & v['Aqua']).reshape(700, 2, 1050, 2).all(axis=(1, 3))
        mc = block & np.isfinite(cf['Terra']) & np.isfinite(cf['Aqua'])
        a, _, _ = glint.glint_angle(~scene.gap_mask(g['Aqua']), box()[region], 'Aqua', date)
        ga = blk(np.nan_to_num(a, nan=999.0))
        keep = mc & (ga >= 40)
        pix = r[ok] * 1050 + c[ok]
        res = {}
        for name, kw in (('', {}), ('_low', dict(low_only=True)), ('_cad70', dict(cad_min=70))):
            cl = lidar_cloud(z, **kw)[ok].astype(float)
            cnt = np.bincount(pix, minlength=700 * 1050); sm = np.bincount(pix, weights=cl, minlength=700 * 1050)
            p = np.nonzero((cnt >= 3) & keep.ravel())[0]
            L = sm[p] / cnt[p]; Ii = I.ravel()[p]; Mi = cf['Aqua'].ravel()[p]
            res[name] = (L, Ii, Mi)
        L, Ii, Mi = res['']
        out['n_pix'] = int(len(L)); out['n_prof'] = int(ok.sum())
        if len(L) < 100: out['error'] = 'few pixels'; return out
        for name, (L, Ii, Mi) in res.items():
            d = Ii - Mi; fp, fn = d >= 0.5, d <= -0.5
            out.update({f'L{name}': L.mean(), f'I{name}': Ii.mean(), f'M{name}': Mi.mean(),
                        f'E_I{name}': np.abs(Ii - L).mean(), f'E_M{name}': np.abs(Mi - L).mean(),
                        f'S_I{name}': (Ii - L).mean(), f'S_M{name}': (Mi - L).mean(),
                        f'nFP{name}': int(fp.sum()), f'nFN{name}': int(fn.sum()),
                        f'L_FP{name}': L[fp].mean() if fp.any() else np.nan, f'L_FN{name}': L[fn].mean() if fn.any() else np.nan,
                        f'Dtrack{name}': 2 * min(np.clip(d, 0, None).mean(), np.clip(-d, 0, None).mean())})
        return out
    except Exception as e:
        out['error'] = repr(e); return out


def feats():
    import multiprocessing as mp
    G = pd.read_csv('out/s56_groups.csv'); G = G[G['mode'] == 'n1']
    P = pd.read_csv(f'{DIR}/plan.csv').assign(title=lambda d: d.title.str.replace('.hdf', '', regex=False))
    T = P.groupby(['region', 'date']).title.apply(list).reset_index()
    G = G.merge(T, on=['region', 'date'])
    jobs = list(zip(G.region, G.date, G.fn, G.fn_a, G.title))
    with mp.get_context('spawn').Pool(10) as pool:
        R = pool.map(feats_one, jobs, chunksize=4)
    F = pd.DataFrame(R)
    F.to_csv('out/s77_calipso.csv', index=False)
    with open('out/s77_feats_log.txt', 'w') as fh:
        fh.write(f"jobs {len(jobs)}\n{F['error'].value_counts(dropna=False).to_string() if 'error' in F else 'no errors'}\n")
    print(open('out/s77_feats_log.txt').read())


# ---------------------------------------------------------------- test
def rank(x): return pd.Series(x).rank().values


def partial_rank(y, x, Z):
    """Spearman partial: Pearson of ranks after regressing both on ranks of Z."""
    R = np.column_stack([np.ones(len(y))] + [rank(z) for z in Z])
    ry, rx = rank(y), rank(x)
    e = lambda v: v - R @ np.linalg.lstsq(R, v, rcond=None)[0]
    a, b = e(ry), e(rx)
    return float(np.corrcoef(a, b)[0, 1])


def stats(D, lv, suf=''):
    sp = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])
    y = D[lv].values; Z = [D[f'L{suf}'].values, D[f'I{suf}'].values, D[f'M{suf}'].values]
    rI, rM = sp(y, D[f'E_I{suf}']), sp(y, D[f'E_M{suf}'])
    pI, pM = partial_rank(y, D[f'E_I{suf}'].values, Z), partial_rank(y, D[f'E_M{suf}'].values, Z)
    return dict(rho_I=rI, rho_M=rM, diff=rM - rI, prho_I=pI, prho_M=pM, pdiff=pM - pI)


def boot(D, lv, suf=''):
    rng = np.random.default_rng(SEED); Y = D.year.unique(); out = []
    idx = {y: np.nonzero(D.year.values == y)[0] for y in Y}
    for _ in range(NB):
        s = np.concatenate([idx[y] for y in rng.choice(Y, len(Y))])
        out.append(stats(D.iloc[s], lv, suf))
    B = pd.DataFrame(out)
    return {k: [float(B[k].quantile(.025)), float(B[k].quantile(.975))] for k in B}


def reading(s, ci):
    lo = lambda k: ci[k][0] > 0
    if lo('prho_M') and lo('prho_I') and ci['pdiff'][0] <= 0 <= ci['pdiff'][1]: return 'BOTH'
    if lo('prho_M') and ci['pdiff'][0] > 0: return 'MODIS_SIDE'
    if lo('prho_I') and ci['pdiff'][1] < 0: return 'IMAGE_SIDE'
    return 'NEITHER'


def test():
    F = pd.read_csv('out/s77_calipso.csv')
    F = F[F['error'].isna()] if 'error' in F else F
    G = pd.read_csv('out/s56_groups.csv'); G = G[G['mode'] == 'n1']
    D = F.merge(G[['region', 'date', 'year', 'resid', 'resid_a', 'group']], on=['region', 'date']).dropna(subset=['E_I', 'E_M'])
    log = open('out/s77_log.txt', 'w')
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
    res = {'n': int(len(D)), 'n_by_region': D.region.value_counts().to_dict(), 'mean_pix': float(D.n_pix.mean())}
    for lv in ('resid', 'resid_a'):
        for suf in ('', '_low', '_cad70'):
            k = f'{lv}{suf or "_all"}'
            s = stats(D, lv, suf); ci = boot(D, lv, suf)
            res[k] = dict(est=s, ci=ci, reading=reading(s, ci))
            say(k, {a: round(b, 3) for a, b in s.items()}, 'pCI M', [round(x, 3) for x in ci['prho_M']], 'pCI I', [round(x, 3) for x in ci['prho_I']],
                'pdiff', [round(x, 3) for x in ci['pdiff']], '->', res[k]['reading'])
    res['primary_reading'] = res['resid_all']['reading']
    # who the lidar sides with inside the disagreement
    side = {}
    for grp in ('all', 'high', 'low'):
        d = D if grp == 'all' else D[D.group == grp]
        w = lambda col, n: float(np.nansum(d[col] * d[n]) / max(d[n].sum(), 1))
        side[grp] = dict(n=int(len(d)), L_in_FP=w('L_FP', 'nFP'), L_in_FN=w('L_FN', 'nFN'), nFP=int(d.nFP.sum()), nFN=int(d.nFN.sum()),
                         L=float(d.L.mean()), I=float(d.I.mean()), M=float(d.M.mean()), E_I=float(d.E_I.mean()), E_M=float(d.E_M.mean()),
                         S_I=float(d.S_I.mean()), S_M=float(d.S_M.mean()))
        say('side', grp, {a: round(b, 3) if isinstance(b, float) else b for a, b in side[grp].items()})
    res['side'] = side
    reg = {}
    for rg, d in D.groupby('region'):
        s = stats(d, 'resid'); ci = boot(d, 'resid')
        reg[rg] = dict(n=int(len(d)), est=s, ci=ci, reading=reading(s, ci))
        say('region', rg, len(d), {a: round(b, 3) for a, b in s.items()}, reg[rg]['reading'])
    res['by_region'] = reg
    json.dump(res, open('out/s77_calipso.json', 'w'), indent=1); log.close()


if __name__ == '__main__':
    {'plan': plan, 'fetch': fetch, 'feats': feats, 'test': test}[sys.argv[1]]()
