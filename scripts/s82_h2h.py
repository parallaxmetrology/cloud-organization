"""H2H (PROTOCOL_H2H.json): kernel vs conventional organization metrics vs DINOv2 embedding, on the line's frozen outcomes.
Usage: s82_h2h.py run | dry   (dry = outcomes replaced by noise, few draws; pipeline check only)"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S
STAGE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY = STAGE == 'dry'
SEED = 20261104
NB = 12 if DRY else 500
NNOISE = 2 if DRY else 10
CONV = ['iorg', 'scai', 'cop', 'open_sky', 'num_obj', 'mean_len', 'max_len', 'mean_ecc', 'orientation', 'fractal_dim', 'spec_slope', 'spec_aniso', 'spec_len_median']
EX = ['cimg', 'cfm', 'cimg_x_cfm', 'cimg_var', 'cfm_var', 'mcommon_frac', 'glint25', 'glint40']
ARMS = {'C0': ['C0'], 'CONV': ['C0', 'CONV'], 'K': ['C0', 'K'], 'E': ['C0', 'E'], 'CONV_K': ['C0', 'CONV', 'K'], 'CONV_E': ['C0', 'CONV', 'E'], 'CONV_E_K': ['C0', 'CONV', 'E', 'K']}
GAINS = {'g_CONV': ('CONV', 'C0'), 'g_K': ('K', 'C0'), 'g_E': ('E', 'C0'), 'g_K_over_CONV': ('CONV_K', 'CONV'), 'g_E_over_CONV': ('CONV_E', 'CONV'),
         'g_K_over_CONV_E': ('CONV_E_K', 'CONV_E'), 'g_E_over_CONV_K': ('CONV_E_K', 'CONV_K')}
G = {}


def _init(d): G.update(d)


def mdl(n): return S.ridge if n == 'ridge' else S.hgb


def gains(blocks, y, yr, mn, s=None):
    if s is None: s = np.arange(len(y))
    r2 = {a: S._r2(y[s], S._oof(np.hstack([blocks[b] for b in bl])[s], y[s], yr[s], mdl(mn))) for a, bl in ARMS.items()}
    return {g: r2[a] - r2[b] for g, (a, b) in GAINS.items()} | {'R2_' + a: v for a, v in r2.items()}


def _boot(args):
    i, key, mn = args
    blocks, y, yr = G[key]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + (0 if mn == 'ridge' else 5000) + i)
    Y = np.unique(yr); s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    return gains(blocks, y, yr, mn, s)


def _noise(args):
    i, key = args
    blocks, y, yr = G[key]
    yn = np.random.default_rng(SEED + 70000 + 100 * G['keys'].index(key) + i).normal(size=len(y))
    return {g: v for g, v in gains(blocks, yn, yr, 'hgb').items() if g.startswith('g_')}


def emb(mode, kind='med'):
    z = np.load(f'out/emb_{mode}.npz', allow_pickle=False)
    return pd.DataFrame(z[kind], index=z['fn']).assign(n_tiles=z['n_tiles'])


def tasks():
    from s34_n1_test import machinery, assemble, W, MET
    from s80_lidar_flag import assemble as lf_assemble, TR
    SRC = {'orig': ('out/features.csv', 'out/p1_outcome.csv', 'out/wind_terra_time.csv', 'out/met_terra_orig.csv', 'out/modis_outcome_orig.csv'),
           'r1': ('out/features_r1.csv', 'out/p1_outcome_r1.csv', 'out/wind_terra_time_r1.csv', 'out/met_terra_r1.csv', 'out/modis_outcome_r1.csv'),
           'n1': ('out/features_n1.csv', 'out/p1_outcome_n1.csv', 'out/wind_terra_time_n1.csv', 'out/met_terra_n1.csv', 'out/modis_outcome_n1.csv')}
    T = {}
    for m in ('orig', 'r1', 'n1'):
        g = machinery(SRC[m][0])
        _, Dm = assemble(g, SRC[m][1], pd.read_csv(SRC[m][2]), pd.read_csv(SRC[m][3]), pd.read_csv(SRC[m][4]))
        C = g['B'] + ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x', 'cfm_terra_common', 'mcommon_frac'] + W + MET
        T[f'P1_{m}'] = (Dm.rename(columns={'fn_terra': 'fn_img'}), C, g['K'], 'dCFm', m)
    for m in ('r1', 'n1'):
        g, X = S.scenes(m)
        for tag, sat in (('SK2c', 0), ('AQ', 1)):
            Xs = X[X.sat_aqua == sat].reset_index(drop=True); Xs['y'] = 2 * np.minimum(Xs.FP, Xs.FN)
            T[f'{tag}_{m}'] = (Xs.rename(columns={'fn': 'fn_img'}), g['B'] + EX, g['K'], 'y', m)
    g, X = lf_assemble()
    T['LF_n1'] = (X.rename(columns={'fn': 'fn_img'}), g['B'] + EX + TR, g['K'], 'E_P', 'n1')
    return T


if __name__ == '__main__':
    t0 = time.time(); out = {'stage': STAGE}
    E0 = emb('orig'); fit_rows = [f for f in E0.index if '_Terra/' in f and E0.loc[f, 'n_tiles'] >= 4]
    pca = {k: PCA(k, random_state=0).fit(E0.loc[fit_rows, list(range(384))].values) for k in (29, 64)}
    out['pca_var_explained'] = {k: float(p.explained_variance_ratio_.sum()) for k, p in pca.items()}
    T = tasks(); shared = {'keys': list(T)}; res = {}; sec = {}
    for key, (X, C, K, yv, m) in T.items():
        Em = emb(m); Em = Em[Em.n_tiles >= 4]
        X = X[X.fn_img.isin(Em.index)].reset_index(drop=True)
        ev = Em.loc[X.fn_img, list(range(384))].values
        y = X[yv].values.astype(float); yr = X.year.values
        if DRY: y = np.random.default_rng(len(key)).normal(size=len(y))
        C0 = [c for c in C if c not in CONV]
        blocks = {'C0': X[C0].values.astype(float), 'CONV': X[CONV].values.astype(float), 'K': X[K].values.astype(float), 'E': pca[29].transform(ev)}
        shared[key] = (blocks, y, yr)
        r = {'n': int(len(y)), 'years': int(len(np.unique(yr))), 'n_C0': len(C0)}
        for mn in ('ridge', 'hgb'): r[mn] = gains(blocks, y, yr, mn)
        res[key] = r
        # secondary: E64 and tile-mean (ridge only)
        Emn = emb(m, 'mean').loc[X.fn_img, list(range(384))].values
        s2 = {}
        for tag, Z in (('E64', pca[64].transform(ev)), ('Emean29', pca[29].transform(Emn))):
            b2 = dict(blocks, E=Z); s2[tag] = {k: v for k, v in gains(b2, y, yr, 'ridge').items() if k.startswith('g_')}
        sec[key] = s2
        print('point', key, r['n'], {mn: {g: round(r[mn][g], 4) for g in GAINS} for mn in ('ridge', 'hgb')}, round(time.time() - t0), flush=True)
    jobs = [(i, k, 'ridge') for k in T for i in range(NB)]
    njobs = [(i, k) for k in T for i in range(NNOISE)]
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        nd = pool.map(_noise, njobs, chunksize=1)
        bd = pool.map(_boot, jobs, chunksize=1)
    print('bootstrap done', round(time.time() - t0), flush=True)
    for key in T:
        D = pd.DataFrame([v for (i, k, mm), v in zip(jobs, bd) if k == key])
        D['K_minus_E'] = D.g_K - D.g_E
        r = res[key]['ridge']; r['draws'] = len(D)
        r['ci95'] = {g: [float(D[g].quantile(.025)), float(D[g].quantile(.975))] for g in list(GAINS) + ['K_minus_E']}
        r['K_minus_E'] = r['g_K'] - r['g_E']
        r['bounded'] = {g: bool(r[g] > 0 and r['ci95'][g][0] > 0) for g in GAINS}
        N = pd.DataFrame([v for (i, k), v in zip(njobs, nd) if k == key])
        h = res[key]['hgb']; h['noise_max'] = {g: float(N[g].max()) for g in GAINS}; h['noise_mean'] = {g: float(N[g].mean()) for g in GAINS}
        h['above_noise'] = {g: bool(h[g] > h['noise_max'][g]) for g in GAINS}
    cnt = {g: int(sum(res[k]['ridge']['bounded'][g] for k in T)) for g in GAINS}
    out['hgb_above_noise_counts'] = {g: int(sum(res[k]['hgb']['above_noise'][g] for k in T)) for g in GAINS}
    out.update(tasks=res, secondary=sec, bounded_counts=cnt, n_tasks=len(T),
               KERNEL_BEYOND_EMBEDDING=cnt['g_K_over_CONV_E'] >= 5, EMBEDDING_BEYOND_KERNEL=cnt['g_E_over_CONV_K'] >= 5,
               seconds=round(time.time() - t0))
    print('counts', cnt, 'K beyond E', out['KERNEL_BEYOND_EMBEDDING'], 'E beyond K', out['EMBEDDING_BEYOND_KERNEL'], flush=True)
    json.dump(out, open(f"out/s82_h2h{'_dry' if DRY else ''}.json", 'w'), indent=1)
