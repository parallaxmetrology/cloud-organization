"""EMB2 (PROTOCOL_EMB2.json, entry 38): a second embedding model and Level-3 microphysics on the P1 rows of entry 37.
Usage: s101_emb2_test.py feats | dry | run
  feats: MOD08_D3 (s99) per box-day: liquid cloud optical thickness, liquid water path, daytime cloud-top height
         (mean, median, 90th percentile over the box's 1-degree cells with a value; retrieved fraction = mean liquid
         retrieval fraction for cot/cwp, share of cells with a value for cth) -> out/mod08_{orig,r1,n1}.csv
  dry:   outcomes replaced by noise, 12 draws
  run:   frozen test, 500 draws
Rows and comparator: the P1 rows of s98 (entry 37), additionally requiring >= 4 valid tiles for the second model.
E2: CLIP ViT-B/16 (s100) tile median, 29 PCA components fitted on SFFG Terra scenes as E.
Model and bounded rule as s98 (seed 20261111). Writes out/s101_emb2.json (or _dry) and out/s101_log.txt."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, glob, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
STAGE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY = STAGE == 'dry'; SEED = 20261111; NB = 12 if DRY else 500
import s36_seek as S
V3 = {'cot': 'Cloud_Optical_Thickness_Liquid_Mean', 'cwp': 'Cloud_Water_Path_Liquid_Mean', 'cth': 'Cloud_Top_Height_Day_Mean'}
MP3 = [f'{v}_{s}_l3' for v in ('cot', 'cwp', 'cth') for s in ('mean', 'med', 'p90', 'ret')]
G = {}


def boxes():
    from s25_fetch_markers import BOX
    from regions_n1 import BOX as BN
    return dict(BOX) | {k: tuple(v) for k, v in BN.items()}


def _read(path):
    from pyhdf.SD import SD
    f = SD(path); out = {}
    for k, n in list(V3.items()) + [('ret', 'Cloud_Retrieval_Fraction_Liquid')]:
        d = f.select(n); a = d.get().astype(float); at = d.attributes()
        a[a == at.get('_FillValue', -9999)] = np.nan
        out[k] = at.get('scale_factor', 1.0) * (a - at.get('add_offset', 0.0))
    return out


def _feat_day(job):
    path, rows = job; A = _read(path); res = []
    lat = 89.5 - np.arange(180); lon = -179.5 + np.arange(360)
    for date, region, (lo0, lo1, la0, la1) in rows:
        ri = (lat >= la0) & (lat <= la1); ci = (lon >= lo0) & (lon <= lo1)
        r = {'date': date, 'region': region}
        for v in ('cot', 'cwp', 'cth'):
            x = A[v][np.ix_(ri, ci)].ravel(); ok = np.isfinite(x)
            r[f'{v}_ret_l3'] = float(np.nanmean(A['ret'][np.ix_(ri, ci)])) if v != 'cth' else float(ok.mean())
            if ok.sum() < 10: r.update({f'{v}_{s}_l3': np.nan for s in ('mean', 'med', 'p90')}); continue
            x = x[ok]; r[f'{v}_mean_l3'], r[f'{v}_med_l3'], r[f'{v}_p90_l3'] = float(x.mean()), float(np.median(x)), float(np.percentile(x, 90))
        res.append(r)
    return res


def feats():
    B = boxes(); files = {}
    for p in glob.glob('data/mod08/MOD08_D3.A*.hdf'):
        a = os.path.basename(p).split('.')[1][1:]; d = pd.Timestamp(year=int(a[:4]), month=1, day=1) + pd.Timedelta(days=int(a[4:]) - 1)
        files[int(d.strftime('%Y%m%d'))] = p
    for m in ('orig', 'r1', 'n1'):
        M = pd.read_csv(f'out/microphys_{m}.csv', usecols=['date', 'region'])
        jobs, miss = {}, 0
        for r in M.itertuples():
            if r.date not in files: miss += 1; continue
            jobs.setdefault(files[r.date], []).append((r.date, r.region, B[r.region]))
        with mp.get_context('spawn').Pool(10) as p: R = pd.DataFrame([x for xs in p.map(_feat_day, list(jobs.items()), chunksize=8) for x in xs])
        R = M.merge(R, on=['date', 'region'], how='left'); R.to_csv(f'out/mod08_{m}.csv', index=False)
        print(m, len(R), 'days without a file', miss, 'nan share', R[MP3].isna().mean().round(3).to_dict(), flush=True)


def build():
    sys.argv = ['s98', 'dry']   # s98 reads its stage at import; only its build() is used here
    import s98_emb_test as E
    T = E.build()
    e0 = np.load('out/emb2_orig.npz'); sel = np.array([('_Terra/' in f) and (n >= 4) for f, n in zip(e0['fn'], e0['n_tiles'])])
    p2 = PCA(29, random_state=0).fit(e0['med'][sel])
    out = {}
    for m in ('orig', 'r1', 'n1'):
        b, y, yr, arms, gd, X = T[f'P1_{m}']
        e = np.load(f'out/emb2_{m}.npz'); E2 = pd.DataFrame(e['med'], index=e['fn']); nt = pd.Series(e['n_tiles'], index=e['fn'])
        ok = X.fn_img.map(nt).fillna(0).ge(4).values
        X = X[ok].reset_index(drop=True); b = {k: v[ok] for k, v in b.items()}; y = y[ok]; yr = yr[ok]
        X = X.merge(pd.read_csv(f'out/mod08_{m}.csv'), on=['date', 'region'], how='left')
        b = {k: b[k] for k in ('C0', 'CONV', 'MP', 'E')} | {'MP3': X[MP3].values.astype(float), 'E2': p2.transform(E2.loc[X.fn_img].values)}
        arms = {'B': ['C0', 'CONV'], 'B_E': ['C0', 'CONV', 'E'], 'B_E2': ['C0', 'CONV', 'E2'], 'B_MP3': ['C0', 'CONV', 'MP3'],
                'B_MP3_E': ['C0', 'CONV', 'MP3', 'E'], 'B_MP3_E2': ['C0', 'CONV', 'MP3', 'E2'], 'B_MP_MP3': ['C0', 'CONV', 'MP', 'MP3'],
                'B_MP_MP3_E': ['C0', 'CONV', 'MP', 'MP3', 'E'], 'B_E_E2': ['C0', 'CONV', 'E', 'E2']}
        gd = {'g_E_over_CONV': ('B_E', 'B'), 'g_E2_over_CONV': ('B_E2', 'B'), 'g_MP3_over_CONV': ('B_MP3', 'B'),
              'g_E_over_CONV_MP3': ('B_MP3_E', 'B_MP3'), 'g_E2_over_CONV_MP3': ('B_MP3_E2', 'B_MP3'),
              'g_E_over_CONV_MP_MP3': ('B_MP_MP3_E', 'B_MP_MP3'), 'g_E2_over_CONV_E': ('B_E_E2', 'B_E'), 'g_E_over_CONV_E2': ('B_E_E2', 'B_E2')}
        out[f'P1_{m}'] = (b, y, yr, arms, gd, X)
    return out


def r2oof(Z, y, yr, s): return S._r2(y[s], S._oof(Z[s], y[s], yr[s], S.ridge))


def gains(key, s=None):
    blocks, y, yr, arms, gdef = G[key]
    if s is None: s = np.arange(len(y))
    R = {a: r2oof(np.hstack([blocks[b] for b in bl]), y, yr, s) for a, bl in arms.items()}
    return {g: R[a] - R[b] for g, (a, b) in gdef.items()} | {'R2_' + a: v for a, v in R.items()}


def _boot(args):
    i, key = args; yr = G[key][2]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + i); Y = np.unique(yr)
    return key, gains(key, np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))]))


def _init(d): G.update(d)


def agreement(T):
    """Descriptive: Spearman between the GIBS-decoded (entry 37) and Level-3 values of each variable, per sample."""
    out = {}
    for k, (b, y, yr, arms, gd, X) in T.items():
        out[k] = {v: float(pd.Series(X[v]).corr(pd.Series(X[f'{v}_l3']), method='spearman')) for v in
                  [f'{a}_{s}' for a in ('cot', 'cwp', 'cth') for s in ('mean', 'med', 'p90', 'ret')]}
    return out


if __name__ == '__main__':
    if STAGE == 'feats': feats(); sys.exit()
    t0 = time.time(); T = build(); log = open(f"out/s101_log{'_dry' if DRY else ''}.txt", 'w')
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
    shared = {'keys': list(T)}
    for k, (b, y, yr, arms, gd, X) in T.items():
        if DRY: y = np.random.default_rng(len(k) + 7).normal(size=len(y))
        shared[k] = (b, y, yr, arms, gd)
        say('rows', k, len(y), 'years', len(np.unique(yr)), 'blocks', {n: v.shape[1] for n, v in b.items()}, 'nan share', {n: round(float(np.isnan(v).mean()), 3) for n, v in b.items()})
    G.update(shared)
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        pts = dict(zip(T, pool.map(gains, list(T))))
        bd = pool.map(_boot, [(i, k) for k in T for i in range(NB)], chunksize=1)
    res = {}
    for k in T:
        Bd = pd.DataFrame([g for kk, g in bd if kk == k]); p = pts[k]
        res[k] = {'n': int(len(T[k][1])), 'point': p, 'ci95': {g: [float(Bd[g].quantile(.025)), float(Bd[g].quantile(.975))] for g in T[k][4]}}
        res[k]['bounded'] = {g: bool(p[g] > 0 and res[k]['ci95'][g][0] > 0) for g in T[k][4]}
        say(k, {g: f"{p[g]:+.4f} [{res[k]['ci95'][g][0]:+.4f},{res[k]['ci95'][g][1]:+.4f}]{'*' if res[k]['bounded'][g] else ''}" for g in T[k][4]})
    P1 = list(T)
    nb = lambda g: sum(res[k]['bounded'][g] for k in P1)
    ret = lambda g: [res[k]['point'][g] / res[k]['point']['g_E_over_CONV'] if res[k]['point']['g_E_over_CONV'] > 0 else np.nan for k in P1]
    read = {'R7_SECOND_MODEL': 'SECOND_MODEL_REPLICATES' if nb('g_E2_over_CONV') >= 2 else 'SECOND_MODEL_DOES_NOT_REPLICATE',
            'R8_L3_CONTROL': 'E_BEYOND_L3_MICROPHYSICS' if nb('g_E_over_CONV_MP3') >= 2 else 'E_ABSORBED_BY_L3_MICROPHYSICS',
            'R8_retention': ret('g_E_over_CONV_MP3'),
            'R9_SECOND_MODEL_L3': 'E2_BEYOND_L3_MICROPHYSICS' if nb('g_E2_over_CONV_MP3') >= 2 else 'E2_ABSORBED_BY_L3_MICROPHYSICS',
            'bounded_counts': {g: nb(g) for g in T[P1[0]][4]}}
    say('READINGS', read)
    out = {'stage': STAGE, 'tasks': res, 'readings': read, 'agreement_gibs_vs_l3': agreement(T), 'seconds': round(time.time() - t0)}
    say('agreement', json.dumps(out['agreement_gibs_vs_l3']))
    json.dump(out, open(f"out/s101_emb2{'_dry' if DRY else ''}.json", 'w'), indent=1, default=float)
