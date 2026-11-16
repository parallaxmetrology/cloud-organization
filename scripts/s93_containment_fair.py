"""Exploratory (external-review check on entry 35): fairer containment measures.
 - Distinct kernel coordinates only: drop exact duplicates (tex_homogeneity_coarse, blob_density) and near-constant ones
   (modal value in more than 90% of scenes).
 - Equal-size blocks: kernel (distinct) from the first 29 embedding PCs, and those 29 PCs from the kernel (ridge, leave one year out).
 - Variance-weighted R2: share of total embedding variance (all 384 dims, standardized by the SFFG-Terra PCA scale) that the kernel
   predicts = sum_j var_j R2_j / sum_j var_j over all 384 PCs; and the kernel side with each distinct coordinate standardized.
 - Canonical correlations between the two blocks (out of fold: CCA directions fitted on other years, correlation on the held-out year).
Writes out/s93_containment_fair.json."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
from multiprocessing import get_context
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
import s36_seek as S
from s82_h2h import emb, tasks
DUP = ['k_tex_homogeneity_coarse', 'k_blob_density']


def job(a):
    name, X, y, yr = a
    ok = np.isfinite(y); return name, float(S._r2(y[ok], S._oof(X[ok], y[ok], yr[ok], S.ridge)))


def cca_oof(A, B, yr, k=5):
    from sklearn.impute import SimpleImputer
    A = SimpleImputer(strategy='median').fit_transform(A)
    out = []
    for t in np.unique(yr):
        tr, te = yr != t, yr == t
        ma, sa = A[tr].mean(0), A[tr].std(0) + 1e-12; mb, sb = B[tr].mean(0), B[tr].std(0) + 1e-12
        a, b = (A[tr] - ma) / sa, (B[tr] - mb) / sb
        qa, ra = np.linalg.qr(a); qb, rb = np.linalg.qr(b)
        u, s, vt = np.linalg.svd(qa.T @ qb)
        wa = np.linalg.solve(ra, u[:, :k]); wb = np.linalg.solve(rb, vt.T[:, :k])
        za, zb = ((A[te] - ma) / sa) @ wa, ((B[te] - mb) / sb) @ wb
        out.append((za, zb))
    za = np.vstack([o[0] for o in out]); zb = np.vstack([o[1] for o in out])
    return [float(abs(np.corrcoef(za[:, j], zb[:, j])[0, 1])) for j in range(k)]


if __name__ == '__main__':
    E0 = emb('orig'); fr = [f for f in E0.index if '_Terra/' in f and E0.loc[f, 'n_tiles'] >= 4]
    pfull = PCA(384, random_state=0).fit(E0.loc[fr, list(range(384))].values); var = pfull.explained_variance_
    T = tasks(); jobs = []; meta = {}; blocks = {}
    for m in ('orig', 'r1', 'n1'):
        X, C, K, yv, _ = T[f'P1_{m}']
        Em = emb(m); Em = Em[Em.n_tiles >= 4]; X = X[X.fn_img.isin(Em.index)].reset_index(drop=True)
        P = pfull.transform(Em.loc[X.fn_img, list(range(384))].values); yr = X.year.values
        Kd = [k for k in K if k not in DUP and X[k].value_counts(normalize=True).iloc[0] <= 0.9]
        Kv = X[Kd].values.astype(float)
        meta[m] = dict(n=len(X), K_distinct=Kd, dropped=[k for k in K if k not in Kd])
        blocks[m] = (Kv, P[:, :29], yr)
        for j, k in enumerate(Kd): jobs.append((f'{m}|K_from_E29|{k}', P[:, :29], Kv[:, j], yr))
        for j in range(384): jobs.append((f'{m}|E_from_K|{j}', Kv, P[:, j], yr))
    with get_context('spawn').Pool(10) as pool: res = dict(pool.map(job, jobs, chunksize=4))
    out = {'modes': {}}
    for m in meta:
        kr = {k.split('|')[2]: v for k, v in res.items() if k.startswith(f'{m}|K_from_E29|')}
        er = np.array([res[f'{m}|E_from_K|{j}'] for j in range(384)])
        Kv, P29, yr = blocks[m]
        d = dict(n=meta[m]['n'], dropped=meta[m]['dropped'], n_distinct=len(kr),
                 K_from_E29=kr, K_from_E29_mean=float(np.mean(list(kr.values()))), K_from_E29_median=float(np.median(list(kr.values()))),
                 E29_from_K=er[:29].tolist(), E29_from_K_mean=float(er[:29].mean()),
                 E_from_K_varweighted_384=float(np.sum(var * np.clip(er, 0, None)) / var.sum()),
                 E_from_K_varweighted_29=float(np.sum(var[:29] * np.clip(er[:29], 0, None)) / var[:29].sum()),
                 cca_oof=cca_oof(Kv, P29, yr))
        out['modes'][m] = d
        print(m, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in d.items() if a in ('n_distinct', 'dropped', 'K_from_E29_mean', 'E29_from_K_mean', 'E_from_K_varweighted_384', 'E_from_K_varweighted_29')}, 'cca', [round(x, 3) for x in d['cca_oof']], flush=True)
    json.dump(out, open('out/s93_containment_fair.json', 'w'), indent=1)
