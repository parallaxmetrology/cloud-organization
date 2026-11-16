"""H2H follow-up (post hoc, after the frozen H2H point estimates were seen): is the embedding's advantage colour?
Same task-samples, rows (embedding with >= 4 valid tiles and a colour row), comparators and folds as s82.
Added arms: EG = DINOv2 on the greyscale image (s84, PCA 29 fitted on orig Terra), COL = 16 colour-only statistics (s85).
Ridge only; refit year-block bootstrap 200 draws, seed 20261105. Writes out/s86_h2h_colour.json."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S
from s82_h2h import CONV, tasks, emb
SEED, NB = 20261105, 200
ARMS = {'C0': ['C0'], 'K': ['C0', 'K'], 'E': ['C0', 'E'], 'EG': ['C0', 'EG'], 'COL': ['C0', 'COL'],
        'CONV_K': ['C0', 'CONV', 'K'], 'CONV_EG': ['C0', 'CONV', 'EG'], 'CONV_EG_K': ['C0', 'CONV', 'EG', 'K'],
        'CONV_K_COL': ['C0', 'CONV', 'K', 'COL'], 'CONV_K_COL_E': ['C0', 'CONV', 'K', 'COL', 'E'], 'COL_E': ['C0', 'COL', 'E']}
GAINS = {'g_K': ('K', 'C0'), 'g_E': ('E', 'C0'), 'g_EG': ('EG', 'C0'), 'g_COL': ('COL', 'C0'), 'g_E_over_COL': ('COL_E', 'COL'),
         'g_K_over_CONV_EG': ('CONV_EG_K', 'CONV_EG'), 'g_EG_over_CONV_K': ('CONV_EG_K', 'CONV_K'),
         'g_E_over_CONV_K_COL': ('CONV_K_COL_E', 'CONV_K_COL'), 'g_COL_over_CONV_K': ('CONV_K_COL', 'CONV_K')}
G = {}


def _init(d): G.update(d)


def gains(blocks, y, yr, s=None):
    if s is None: s = np.arange(len(y))
    r2 = {a: S._r2(y[s], S._oof(np.hstack([blocks[b] for b in bl])[s], y[s], yr[s], S.ridge)) for a, bl in ARMS.items()}
    return {g: r2[a] - r2[b] for g, (a, b) in GAINS.items()}


def _boot(args):
    i, key = args
    blocks, y, yr = G[key]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + i)
    Y = np.unique(yr); s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    return gains(blocks, y, yr, s)


def emb_grey(mode):
    z = np.load(f'out/emb_grey_{mode}.npz')
    return pd.DataFrame(z['med'], index=z['fn']).assign(n_tiles=z['n_tiles'])


if __name__ == '__main__':
    t0 = time.time(); out = {}
    fitp = {}
    for tag, loader in (('E', emb), ('EG', emb_grey)):
        E0 = loader('orig'); rows = [f for f in E0.index if '_Terra/' in f and E0.loc[f, 'n_tiles'] >= 4]
        fitp[tag] = PCA(29, random_state=0).fit(E0.loc[rows, list(range(384))].values)
    out['pca_var_explained'] = {k: float(p.explained_variance_ratio_.sum()) for k, p in fitp.items()}
    T = tasks(); shared = {'keys': list(T)}; res = {}
    for key, (X, C, K, yv, m) in T.items():
        Em, Eg = emb(m), emb_grey(m); Col = pd.read_csv(f'out/colour_{m}.csv').set_index('fn')
        COL = [c for c in Col.columns if c.startswith('col_')]
        ok = Em.index[(Em.n_tiles >= 4) & (Eg.n_tiles.reindex(Em.index) >= 4)]
        ok = ok[Col.reindex(ok)[COL].notna().all(axis=1).values]
        X = X[X.fn_img.isin(ok)].reset_index(drop=True)
        y = X[yv].values.astype(float); yr = X.year.values
        C0 = [c for c in C if c not in CONV]
        blocks = {'C0': X[C0].values.astype(float), 'CONV': X[CONV].values.astype(float), 'K': X[K].values.astype(float),
                  'E': fitp['E'].transform(Em.loc[X.fn_img, list(range(384))].values),
                  'EG': fitp['EG'].transform(Eg.loc[X.fn_img, list(range(384))].values),
                  'COL': Col.loc[X.fn_img, COL].values.astype(float)}
        shared[key] = (blocks, y, yr)
        res[key] = {'n': int(len(y)), 'point': gains(blocks, y, yr)}
        print('point', key, len(y), {g: round(v, 4) for g, v in res[key]['point'].items()}, round(time.time() - t0), flush=True)
    jobs = [(i, k) for k in T for i in range(NB)]
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        bd = pool.map(_boot, jobs, chunksize=1)
    for key in T:
        D = pd.DataFrame([v for (i, k), v in zip(jobs, bd) if k == key])
        res[key]['ci95'] = {g: [float(D[g].quantile(.025)), float(D[g].quantile(.975))] for g in GAINS}
        res[key]['bounded'] = {g: bool(res[key]['point'][g] > 0 and res[key]['ci95'][g][0] > 0) for g in GAINS}
    out['tasks'] = res; out['bounded_counts'] = {g: int(sum(res[k]['bounded'][g] for k in T)) for g in GAINS}
    out['seconds'] = round(time.time() - t0)
    print('counts', out['bounded_counts'], flush=True)
    json.dump(out, open('out/s86_h2h_colour.json', 'w'), indent=1)
