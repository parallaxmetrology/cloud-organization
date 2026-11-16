"""Dictionary check (exploratory, not frozen; run after the line closed at entry 34).
Question: how much of each kernel coordinate does the DINOv2 embedding already contain, and how much of the
embedding do the kernel and the conventional metrics contain?
Rows: the P1 scene rows of entry 33 (one Terra scene per row), SFFG (orig), untouched years (r1), new regions (n1).
Each target is predicted out of fold, leave-one-year-out (same folds as the line). R2 is out of fold.
  K_from_E    : each of the 29 kernel coordinates from the full 384-d embedding (ridge), and from PCA-64 (boosting, orig only)
  K_from_CONV : each kernel coordinate from the 13 conventional metrics (ridge), as a reference
  CONV_from_E : each conventional metric from the embedding (ridge)
  E_from_K    : each of the first 29 embedding PCs from the kernel (ridge), from CONV, and from K + CONV
Writes out/s88_dictionary.json and out/s88_log.txt."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, pandas as pd, warnings
from multiprocessing import get_context
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S
from s82_h2h import emb, tasks, CONV


def r2_oof(X, y, yr, m):
    ok = np.isfinite(y)
    return float(S._r2(y[ok], S._oof(X[ok], y[ok], yr[ok], m)))


def job(a):
    name, X, y, yr, m = a
    return name, r2_oof(X, y, yr, S.ridge if m == 'ridge' else S.hgb)


if __name__ == '__main__':
    t0 = time.time(); log = open('out/s88_log.txt', 'w')
    def P(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
    E0 = emb('orig'); fit_rows = [f for f in E0.index if '_Terra/' in f and E0.loc[f, 'n_tiles'] >= 4]
    pca29 = PCA(29, random_state=0).fit(E0.loc[fit_rows, list(range(384))].values)
    pca64 = PCA(64, random_state=0).fit(E0.loc[fit_rows, list(range(384))].values)
    T = tasks(); out = {'modes': {}}
    jobs = []; meta = {}
    for m in ('orig', 'r1', 'n1'):
        X, C, K, yv, _ = T[f'P1_{m}']
        Em = emb(m); Em = Em[Em.n_tiles >= 4]
        X = X[X.fn_img.isin(Em.index)].reset_index(drop=True)
        ev = Em.loc[X.fn_img, list(range(384))].values; yr = X.year.values
        Kv = X[K].values.astype(float); Cv = X[CONV].values.astype(float)
        P29 = pca29.transform(ev); P64 = pca64.transform(ev)
        meta[m] = dict(n=len(X), years=int(len(np.unique(yr))), K=K)
        for j, k in enumerate(K):
            jobs.append((f'{m}|K_from_E|{k}', ev, Kv[:, j], yr, 'ridge'))
            jobs.append((f'{m}|K_from_CONV|{k}', Cv, Kv[:, j], yr, 'ridge'))
            if m == 'orig': jobs.append((f'{m}|K_from_E64_hgb|{k}', P64, Kv[:, j], yr, 'hgb'))
        for j, c in enumerate(CONV):
            jobs.append((f'{m}|CONV_from_E|{c}', ev, Cv[:, j], yr, 'ridge'))
        for j in range(29):
            jobs.append((f'{m}|E_from_K|PC{j+1}', Kv, P29[:, j], yr, 'ridge'))
            jobs.append((f'{m}|E_from_CONV|PC{j+1}', Cv, P29[:, j], yr, 'ridge'))
            jobs.append((f'{m}|E_from_KCONV|PC{j+1}', np.hstack([Kv, Cv]), P29[:, j], yr, 'ridge'))
    P('jobs', len(jobs), 'rows', {m: meta[m]['n'] for m in meta})
    with get_context('spawn').Pool(10) as pool:
        res = dict(pool.map(job, jobs, chunksize=1))
    for m in meta:
        d = {'n': meta[m]['n'], 'years': meta[m]['years']}
        for blk in ('K_from_E', 'K_from_CONV', 'K_from_E64_hgb', 'CONV_from_E', 'E_from_K', 'E_from_CONV', 'E_from_KCONV'):
            d[blk] = {k.split('|')[2]: v for k, v in res.items() if k.startswith(f'{m}|{blk}|')}
        out['modes'][m] = d
        P(m, 'n', d['n'])
        for blk in ('K_from_E', 'K_from_CONV', 'K_from_E64_hgb', 'CONV_from_E', 'E_from_K', 'E_from_CONV', 'E_from_KCONV'):
            v = np.array(list(d[blk].values()))
            if len(v): P(f'  {blk:16s} median {np.median(v):.3f}  min {v.min():.3f}  max {v.max():.3f}')
    out['pca29_var'] = float(pca29.explained_variance_ratio_.sum())
    out['pca29_var_each'] = [float(x) for x in pca29.explained_variance_ratio_]
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open('out/s88_dictionary.json', 'w'), indent=1)
    P('done', out['seconds'], 's')
