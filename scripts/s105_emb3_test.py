"""EMB3 (PROTOCOL_EMB3.json, entry 39): the checks asked for by the external reviews of the paper draft.
Does the DINOv2 gain on afternoon cloud change (P1) survive viewing geometry, a fair metric arm, nonlinear cloud cover,
high cloud, and all of them together? Does the albedo gain survive geometry?
Usage: s105_emb3_test.py feats | dry | run
  feats: per box-day geometry and ice fraction from s103 (Terra and Aqua MOD08/MYD08_D3) -> out/geom_{orig,r1,n1}.csv
  dry:   outcomes replaced by noise, 12 draws
  run:   frozen test, 500 draws (seed 20261112)
Model, rows and bounded rule as s101 (P1 rows of entry 38; ridge, leave one year out, year-block bootstrap).
Writes out/s105_emb3.json (or _dry), out/s105_log.txt."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, glob, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from sklearn.decomposition import PCA
from sklearn.preprocessing import SplineTransformer
warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
STAGE = sys.argv[1] if len(sys.argv) > 1 else 'run'
A1 = STAGE in ('a1', 'a1dry')   # amendment A1: corrected splines; P1 tasks only (R13, R14)
DRY = STAGE in ('dry', 'a1dry'); SEED = 20261112; NB = 12 if DRY else 500
import s36_seek as S
GV = ['Sensor_Zenith_Mean', 'Sensor_Azimuth_Mean', 'Solar_Zenith_Mean', 'Solar_Azimuth_Mean', 'Cloud_Retrieval_Fraction_Ice']
CONVM = ['m_iorg', 'm_scai', 'm_cop', 'm_open_sky', 'm_num_obj', 'm_mean_len', 'm_max_len', 'm_mean_ecc', 'm_orientation', 'm_fractal_dim',
         'm_spec_slope', 'm_spec_aniso', 'm_spec_len_median', 'm_valid', 'm_cf']
HIGH = ['high3_share', 'high5_share', 'ice_t', 'ice_a']
G = {}
THRESH = json.load(open('out/s105_thresholds.json')) if os.path.exists('out/s105_thresholds.json') else None


# ---------------- features ----------------
def _read(path, ice_only=False):
    from pyhdf.SD import SD
    f = SD(path); out = {}
    for n in (GV[-1:] if ice_only else GV):
        d = f.select(n); a = d.get().astype(float); at = d.attributes()
        a[a == at.get('_FillValue', -9999)] = np.nan
        out[n] = at.get('scale_factor', 1.0) * (a - at.get('add_offset', 0.0))
    return out


def _geom_day(job):
    """Terra: box means of view zenith, sun zenith, relative azimuth, glint angle, view-zenith spread, ice fraction.
    Aqua: ice fraction only (NASA Harmony's variable names for MYD08_D3 angles do not match the file, so the subsetter
    returns no angles; Aqua geometry enters through the 16-day repeat-cycle phase instead, see geom_block)."""
    (pt, pa), rows = job; T, A = _read(pt), _read(pa, ice_only=True); res = []
    lat = 89.5 - np.arange(180); lon = -179.5 + np.arange(360)
    for date, region, (lo0, lo1, la0, la1) in rows:
        ix = np.ix_((lat >= la0) & (lat <= la1), (lon >= lo0) & (lon <= lo1)); r = {'date': date, 'region': region}
        vz, va, sz, sa = (T[n][ix] for n in GV[:4]); raa = np.deg2rad(va - sa)
        r['vza_t'] = float(np.nanmean(vz)); r['sza_t'] = float(np.nanmean(sz)); r['vza_sd_t'] = float(np.nanstd(vz))
        r['raa_cos_t'] = float(np.nanmean(np.cos(raa))); r['raa_sin_t'] = float(np.nanmean(np.sin(raa)))
        cg = np.cos(np.deg2rad(sz)) * np.cos(np.deg2rad(vz)) + np.sin(np.deg2rad(sz)) * np.sin(np.deg2rad(vz)) * np.cos(raa)
        r['glint_t'] = float(np.nanmean(np.rad2deg(np.arccos(np.clip(cg, -1, 1)))))
        r['ice_t'] = float(np.nanmean(T['Cloud_Retrieval_Fraction_Ice'][ix])); r['ice_a'] = float(np.nanmean(A['Cloud_Retrieval_Fraction_Ice'][ix]))
        res.append(r)
    return res


def _files(d):
    out = {}
    for p in glob.glob(f'{d}/*.hdf'):
        a = os.path.basename(p).split('.')[1][1:]
        out[int((pd.Timestamp(year=int(a[:4]), month=1, day=1) + pd.Timedelta(days=int(a[4:]) - 1)).strftime('%Y%m%d'))] = p
    return out


def feats():
    import s101_emb2_test as T1
    B = T1.boxes(); FT, FA = _files('data/geom_terra'), _files('data/geom_aqua')
    for m in ('orig', 'r1', 'n1'):
        M = pd.read_csv(f'out/microphys_{m}.csv', usecols=['date', 'region']); jobs, miss = {}, 0
        for r in M.itertuples():
            if r.date not in FT or r.date not in FA: miss += 1; continue
            jobs.setdefault((FT[r.date], FA[r.date]), []).append((r.date, r.region, B[r.region]))
        with mp.get_context('spawn').Pool(10) as p: R = pd.DataFrame([x for xs in p.map(_geom_day, list(jobs.items()), chunksize=8) for x in xs])
        R = M.merge(R, on=['date', 'region'], how='left'); R.to_csv(f'out/geom_{m}.csv', index=False)
        print(m, len(R), 'missing days', miss, 'nan share', R.drop(columns=['date', 'region']).isna().mean().round(3).to_dict(), flush=True)


GEOM_T = ['vza_t', 'sza_t', 'raa_cos_t', 'raa_sin_t', 'glint_t', 'vza_sd_t']


def geom_block(X):
    """Viewing geometry of both passes. Terra and Aqua each repeat their ground track every 16 days, so for a fixed box
    the geometry of both is fixed by the day's phase in that cycle (checked: region x phase explains R2 0.995 of Terra
    box-mean view zenith in a 1,500-row sample). Block = region x phase indicators (both passes) + Terra measured angles."""
    ph = (pd.to_datetime(X.date.astype(str)) - pd.Timestamp('2000-01-01')).dt.days % 16
    D = pd.get_dummies(X.region.astype(str) + '_' + ph.astype(str)).astype(float)
    return np.hstack([D.values, X[GEOM_T].values.astype(float)])


def splines(X):
    """Nonlinear morning cover: cubic B-splines of morning MODIS cloud fraction, image cover and their product.
    Amendment A1 (PROTOCOL_EMB3_A1.json): knots at the 5th..95th percentiles of each variable over the sample's rows
    (outcome-free), and columns with standard deviation below 1e-3 dropped. The frozen version (fixed knots on [0, 1])
    produced near-constant basis columns (cover never falls below about 0.2) that exploded under standardisation."""
    cols = []
    for v in (X.cfm_terra_common.values, X.cf_tile.values, X.cfm_terra_common.values * X.cf_tile.values):
        v = np.where(np.isfinite(v), v, np.nanmedian(v))
        if A1:
            st = SplineTransformer(n_knots=6, degree=3, knots=np.quantile(v, np.linspace(0.05, 0.95, 6))[:, None], extrapolation='linear')
        else:
            st = SplineTransformer(n_knots=6, degree=3, knots=np.linspace(0, 1, 6)[:, None], extrapolation='linear')
        Z = st.fit(v[:, None]).transform(v[:, None])
        cols.append(Z[:, Z.std(0) >= 1e-3] if A1 else Z)
    return np.hstack(cols)


# ---------------- build ----------------
def build():
    sys.argv = ['s98', 'dry']
    import s98_emb_test as E
    T98 = E.build()
    e0 = np.load('out/emb2_orig.npz'); sel = np.array([('_Terra/' in f) and (n >= 4) for f, n in zip(e0['fn'], e0['n_tiles'])])
    p2 = PCA(29, random_state=0).fit(e0['med'][sel])
    out = {}
    for m in ('orig', 'r1', 'n1'):
        b, y, yr, arms, gd, X = T98[f'P1_{m}']
        e = np.load(f'out/emb2_{m}.npz'); E2 = pd.DataFrame(e['med'], index=e['fn']); nt = pd.Series(e['n_tiles'], index=e['fn'])
        ok = X.fn_img.map(nt).fillna(0).ge(4).values
        X = X[ok].reset_index(drop=True); b = {k: v[ok] for k, v in b.items()}; y = y[ok]; yr = yr[ok]
        X = (X.merge(pd.read_csv(f'out/mod08_{m}.csv'), on=['date', 'region'], how='left')
              .merge(pd.read_csv(f'out/geom_{m}.csv'), on=['date', 'region'], how='left')
              .merge(pd.read_csv(f'out/convm_{m}.csv'), on=['date', 'region'], how='left'))
        import s101_emb2_test as T1
        bl = {k: b[k] for k in ('C0', 'CONV', 'E')} | {'E2': p2.transform(E2.loc[X.fn_img].values), 'MP3': X[T1.MP3].values.astype(float),
              'GEOM': geom_block(X), 'CONVM': X[CONVM].values.astype(float), 'SPL': splines(X), 'HIGH': X[HIGH].values.astype(float)}
        ALL = ['C0', 'CONV', 'CONVM', 'GEOM', 'SPL', 'MP3', 'HIGH']
        arms = {'C0': ['C0'], 'B': ['C0', 'CONV'], 'B_E': ['C0', 'CONV', 'E'], 'B_GEOM': ['C0', 'CONV', 'GEOM'], 'B_GEOM_E': ['C0', 'CONV', 'GEOM', 'E'],
                'M': ['C0', 'CONVM'], 'M_E': ['C0', 'CONVM', 'E'], 'B_M': ['C0', 'CONV', 'CONVM'], 'B_M_E': ['C0', 'CONV', 'CONVM', 'E'],
                'B_SPL': ['C0', 'CONV', 'SPL'], 'B_SPL_E': ['C0', 'CONV', 'SPL', 'E'], 'ALL': ALL, 'ALL_E': ALL + ['E'], 'ALL_E2': ALL + ['E2']}
        gd = {'g_E_over_CONV': ('B_E', 'B'), 'g_GEOM_over_CONV': ('B_GEOM', 'B'), 'g_E_over_CONV_GEOM': ('B_GEOM_E', 'B_GEOM'),
              'g_CONV_over_C0': ('B', 'C0'), 'g_CONVM_over_C0': ('M', 'C0'), 'g_E_over_CONVM': ('M_E', 'M'), 'g_CONVM_over_CONV': ('B_M', 'B'), 'g_E_over_CONV_CONVM': ('B_M_E', 'B_M'),
              'g_E_over_CONV_SPL': ('B_SPL_E', 'B_SPL'), 'g_ALL_over_CONV': ('ALL', 'B'), 'g_E_over_ALL': ('ALL_E', 'ALL'), 'g_E2_over_ALL': ('ALL_E2', 'ALL')}
        out[f'P1_{m}'] = (bl, y, yr, arms, gd, X)
        if THRESH:   # subsets defined by outcome-free thresholds written before freezing
            for nm, s in (('NADIR', (X.vza_t <= THRESH[m]['vza_t_median']).values),
                          ('SHALLOW', ((X.high3_share <= THRESH['high3_max']) & (X.ice_t <= THRESH['ice_max'])).values),
                          ('DEEP', ~((X.high3_share <= THRESH['high3_max']) & (X.ice_t <= THRESH['ice_max'])).values)):
                out[f'{nm}_{m}'] = ({k: v[s] for k, v in bl.items()}, y[s], yr[s], {'B': ['C0', 'CONV'], 'B_E': ['C0', 'CONV', 'E']},
                                    {'g_E_over_CONV': ('B_E', 'B')}, X[s].reset_index(drop=True))
    for m in ('orig', 'r1'):   # CERES albedo change with geometry (entry 37 rows and comparator)
        b, y, yr, arms, gd, D = T98[f'ALB_{m}']
        D = D.merge(pd.read_csv(f'out/geom_{m}.csv'), on=['date', 'region'], how='left')
        bl = {k: b[k] for k in ('BASE', 'E')} | {'GEOM': geom_block(D)}
        out[f'ALB_{m}'] = (bl, y, yr, {'B': ['BASE'], 'B_E': ['BASE', 'E'], 'BG': ['BASE', 'GEOM'], 'BG_E': ['BASE', 'GEOM', 'E']},
                           {'g_E': ('B_E', 'B'), 'g_GEOM': ('BG', 'B'), 'g_E_over_GEOM': ('BG_E', 'BG')}, D)
    return out


# ---------------- gains ----------------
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


# ---------------- secondary (reported, no reading) ----------------
def pca_in_fold(T):
    """Sample A: the embedding's PCA fitted within each outer training fold (other years' SFFG Terra scenes)."""
    from s82_h2h import emb
    b, y, yr, arms, gd, X = T['P1_orig']; E0 = emb('orig'); fr = [f for f in E0.index if '_Terra/' in f and E0.loc[f, 'n_tiles'] >= 4]
    fyear = pd.Series([int(f.split('Reflectance')[1][:4]) for f in fr], index=fr)
    base = np.hstack([b['C0'], b['CONV']]); p0 = S._oof(base, y, yr, S.ridge); p1 = np.full(len(y), np.nan)
    for t in np.unique(yr):
        tr, te = yr != t, yr == t
        P = PCA(29, random_state=0).fit(E0.loc[fyear.index[fyear != t], list(range(384))].values)
        Z = np.hstack([base, P.transform(E0.loc[X.fn_img, list(range(384))].values)])
        p1[te] = S.ridge().fit(Z[tr], y[tr]).predict(Z[te])
    return {'g_E_infold_over_CONV': S._r2(y, p1) - S._r2(y, p0)}


def hgb_job(args):
    m, arm, Z, y, yr, seed = args
    from sklearn.ensemble import HistGradientBoostingRegressor
    mk = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    return m, arm, seed, S._oof(Z, y, yr, mk)


def hgb(T):
    """Boosted trees, fixed settings, 3 seeds averaged; gain of E beyond C0+CONV+MP3; noise floor from 5 noise outcomes."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = []
    for m in ('orig', 'r1', 'n1'):
        b, y, yr, arms, gd, X = T[f'P1_{m}']; base = np.hstack([b['C0'], b['CONV'], b['MP3']]); full = np.hstack([base, b['E']])
        for k, yy in [('y', y)] + [(f'noise{j}', np.random.default_rng(100 + j).normal(size=len(y))) for j in range(5)]:
            for seed in (0, 1, 2):
                jobs += [((m, k), 'base', base, yy, yr, seed), ((m, k), 'full', full, yy, yr, seed)]
    with ProcessPoolExecutor(10) as ex: R = list(ex.map(hgb_job, jobs))
    P = {}
    for (m, k), arm, seed, p in R: P.setdefault((m, k, arm), []).append(p)
    out = {}
    for m in ('orig', 'r1', 'n1'):
        res = {}
        for k in ['y'] + [f'noise{j}' for j in range(5)]:
            yy = T[f'P1_{m}'][1] if k == 'y' else np.random.default_rng(100 + int(k[5:])).normal(size=len(T[f'P1_{m}'][1]))
            res[k] = S._r2(yy, np.mean(P[(m, k, 'full')], 0)) - S._r2(yy, np.mean(P[(m, k, 'base')], 0))
        out[m] = {'g_E_over_CONV_MP3_hgb': res['y'], 'noise_max': max(v for k, v in res.items() if k != 'y'), 'noise': [res[f'noise{j}'] for j in range(5)]}
    return out


if __name__ == '__main__':
    if STAGE == 'feats': feats(); sys.exit()
    t0 = time.time(); T = build(); SUF = ('_a1' if A1 else '') + ('_dry' if DRY else '')
    if A1: T = {k: v for k, v in T.items() if k.startswith('P1_')}
    log = open(f"out/s105_log{SUF}.txt", 'w')
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
    shared = {'keys': list(T)}
    for k, (b, y, yr, arms, gd, X) in T.items():
        if DRY: y = np.random.default_rng(len(k) + 11).normal(size=len(y))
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
    nb = lambda pre, g: sum(res[f'{pre}_{m}']['bounded'][g] for m in ('orig', 'r1', 'n1') if f'{pre}_{m}' in res)
    if A1:
        read = {'R13_COVER_SPLINES': 'SURVIVES_NONLINEAR_COVER' if nb('P1', 'g_E_over_CONV_SPL') >= 2 else 'ABSORBED_BY_NONLINEAR_COVER',
                'R14_ALL (primary)': 'SURVIVES_ALL_CONTROLS' if nb('P1', 'g_E_over_ALL') >= 2 else 'NOT_BEYOND_ALL_CONTROLS'}
        say('READINGS A1', read)
        json.dump({'stage': STAGE, 'tasks': res, 'readings': read, 'seconds': round(time.time() - t0)}, open(f'out/s105_emb3{SUF}.json', 'w'), indent=1, default=float)
        sys.exit()
    read = {'R10_GEOMETRY': 'SURVIVES_VIEW_GEOMETRY' if nb('P1', 'g_E_over_CONV_GEOM') >= 2 else 'ABSORBED_BY_VIEW_GEOMETRY',
            'R10b_NEAR_NADIR': 'HOLDS_NEAR_NADIR' if nb('NADIR', 'g_E_over_CONV') >= 2 else 'NOT_SHOWN_NEAR_NADIR',
            'R11_FAIR_METRICS': 'BEYOND_MODIS_FIELD_METRICS' if nb('P1', 'g_E_over_CONVM') >= 2 else 'NOT_BEYOND_MODIS_FIELD_METRICS',
            'R12_SHALLOW': 'HOLDS_IN_SHALLOW_SCENES' if nb('SHALLOW', 'g_E_over_CONV') >= 2 else 'NOT_SHOWN_IN_SHALLOW_SCENES',
            'R13_COVER_SPLINES': 'SURVIVES_NONLINEAR_COVER' if nb('P1', 'g_E_over_CONV_SPL') >= 2 else 'ABSORBED_BY_NONLINEAR_COVER',
            'R14_ALL (primary)': 'SURVIVES_ALL_CONTROLS' if nb('P1', 'g_E_over_ALL') >= 2 else 'NOT_BEYOND_ALL_CONTROLS',
            'R15_ALBEDO_GEOMETRY': 'ALBEDO_SURVIVES_GEOMETRY' if all(res[f'ALB_{m}']['bounded']['g_E_over_GEOM'] for m in ('orig', 'r1')) else 'ALBEDO_NOT_SHOWN_BEYOND_GEOMETRY'}
    say('READINGS', read)
    out = {'stage': STAGE, 'tasks': res, 'readings': read, 'thresholds': THRESH}
    if not DRY:
        out['secondary_pca_in_fold'] = pca_in_fold(T); say('pca in fold', out['secondary_pca_in_fold'])
        out['secondary_hgb'] = hgb(T); say('hgb', out['secondary_hgb'])
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open(f"out/s105_emb3{'_dry' if DRY else ''}.json", 'w'), indent=1, default=float)
