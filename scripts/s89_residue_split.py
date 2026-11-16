"""Exploratory follow-up to s88: split the kernel's 29 coordinates by how much of each the embedding contains
(s88, new-region rows, R2 < 0.6 = 'uncontained'), and recompute what each half adds beyond conventional metrics + embedding
on the eight entry-33 task-samples (ridge, leave-one-year-out point estimates, plus a 200-draw year bootstrap).
Writes out/s89_residue_split.json."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
from multiprocessing import get_context
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
import s36_seek as S
from s82_h2h import emb, tasks, CONV
G = {}
def init(d): G.update(d)
def r2(Z, y, yr, s): return S._r2(y[s], S._oof(Z[s], y[s], yr[s], S.ridge))
def gains(key, s=None):
    b, y, yr, KU, KC = G[key]
    if s is None: s = np.arange(len(y))
    base = np.hstack([b['C0'], b['CONV'], b['E']]); r0 = r2(base, y, yr, s)
    return {'K_all': r2(np.hstack([base, b['K']]), y, yr, s) - r0, 'K_uncontained': r2(np.hstack([base, b['K'][:, KU]]), y, yr, s) - r0,
            'K_contained': r2(np.hstack([base, b['K'][:, KC]]), y, yr, s) - r0}
def boot(a):
    i, key = a; yr = G[key][2]; rng = np.random.default_rng(20261106 + 1000 * G['keys'].index(key) + i)
    Y = np.unique(yr); s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    return key, gains(key, s)
if __name__ == '__main__':
    dic = json.load(open('out/s88_dictionary.json'))['modes']['n1']['K_from_E']
    E0 = emb('orig'); fr = [f for f in E0.index if '_Terra/' in f and E0.loc[f, 'n_tiles'] >= 4]
    pca = PCA(29, random_state=0).fit(E0.loc[fr, list(range(384))].values)
    T = tasks(); sh = {'keys': list(T)}
    for key, (X, C, K, yv, m) in T.items():
        Em = emb(m); Em = Em[Em.n_tiles >= 4]; X = X[X.fn_img.isin(Em.index)].reset_index(drop=True)
        C0 = [c for c in C if c not in CONV]
        b = {'C0': X[C0].values.astype(float), 'CONV': X[CONV].values.astype(float), 'K': X[K].values.astype(float),
             'E': pca.transform(Em.loc[X.fn_img, list(range(384))].values)}
        KU = [j for j, k in enumerate(K) if dic[k] < 0.6]; KC = [j for j, k in enumerate(K) if dic[k] >= 0.6]
        sh[key] = (b, X[yv].values.astype(float), X.year.values, KU, KC)
    G.update(sh)
    out = {'uncontained': [k for k in K if dic[k] < 0.6], 'tasks': {}}
    with get_context('spawn').Pool(10, initializer=init, initargs=(sh,)) as p:
        pts = dict(zip(T, p.map(gains, list(T))))
        bd = p.map(boot, [(i, k) for k in T for i in range(200)], chunksize=1)
    for key in T:
        D = pd.DataFrame([g for k, g in bd if k == key])
        out['tasks'][key] = {g: {'point': float(pts[key][g]), 'ci95': [float(D[g].quantile(.025)), float(D[g].quantile(.975))]} for g in pts[key]}
        print(key, {g: f"{v['point']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]" for g, v in out['tasks'][key].items()}, flush=True)
    print('uncontained', out['uncontained'])
    json.dump(out, open('out/s89_residue_split.json', 'w'), indent=1)
