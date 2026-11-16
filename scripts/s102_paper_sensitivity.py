"""Post hoc, for the paper (not frozen; no readings): robustness and scale of the P1 embedding result on the rows of s101.
  1. absolute out-of-fold R2 of comparator, +metrics, +DINOv2, +CLIP
  2. number of DINOv2 PCA components (5, 10, 29, 64, 128, all 384) and tile mean vs median: gain beyond C0+CONV
  3. per region and per held-out year: gain of DINOv2 beyond C0+CONV within each subset of the pooled out-of-fold predictions
  4. outcome summary (mean, sd of the afternoon change)
  5. per-scene extra prediction (with DINOv2 minus without), saved for the example-scene figure
Writes out/s102_sensitivity.json and out/s102_extra_{orig,r1,n1}.csv."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
from sklearn.decomposition import PCA
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
import s36_seek as S


def oof(Z, y, yr): return S._oof(Z, y, yr, S.ridge)


def r2(y, p): return S._r2(y, p)


def pca_variants(m, X):
    from s82_h2h import emb
    E0 = emb('orig'); fr = [f for f in E0.index if '_Terra/' in f and E0.loc[f, 'n_tiles'] >= 4]
    E0m = emb('orig', 'mean'); Em = emb(m); Emm = emb(m, 'mean'); fn = X.fn_img
    out = {}
    for k in (5, 10, 29, 64, 128):
        p = PCA(k, random_state=0).fit(E0.loc[fr, list(range(384))].values); out[f'med_pca{k}'] = p.transform(Em.loc[fn, list(range(384))].values)
    out['med_all384'] = Em.loc[fn, list(range(384))].values
    p = PCA(29, random_state=0).fit(E0m.loc[fr, list(range(384))].values); out['mean_pca29'] = p.transform(Emm.loc[fn, list(range(384))].values)
    return out


def job(args):
    m, name, Z, y, yr = args
    return m, name, oof(Z, y, yr)


if __name__ == '__main__':
    import s101_emb2_test as T1
    T = T1.build(); res = {}
    jobs = []; meta = {}
    for m in ('orig', 'r1', 'n1'):
        b, y, yr, arms, gd, X = T[f'P1_{m}']; meta[m] = (y, yr, X)
        base = np.hstack([b['C0'], b['CONV']])
        jobs += [(m, 'C0', b['C0'], y, yr), (m, 'C0_CONV', base, y, yr), (m, 'C0_CONV_E', np.hstack([base, b['E']]), y, yr),
                 (m, 'C0_CONV_E2', np.hstack([base, b['E2']]), y, yr), (m, 'C0_E', np.hstack([b['C0'], b['E']]), y, yr)]
        for k, Z in pca_variants(m, X).items(): jobs.append((m, 'C0_CONV_' + k, np.hstack([base, Z]), y, yr))
    with ProcessPoolExecutor(10) as ex: P = {(m, n): p for m, n, p in ex.map(job, jobs)}
    for m in ('orig', 'r1', 'n1'):
        y, yr, X = meta[m]; g = lambda a, b, s=slice(None): r2(y[s], P[(m, a)][s]) - r2(y[s], P[(m, b)][s])
        d = {'n': int(len(y)), 'outcome_mean': float(y.mean()), 'outcome_sd': float(y.std()),
             'R2': {k: r2(y, P[(m, k)]) for k in ('C0', 'C0_CONV', 'C0_CONV_E', 'C0_CONV_E2', 'C0_E')},
             'pca': {k.replace('C0_CONV_', ''): g(k, 'C0_CONV') for (mm, k) in P if mm == m and k.startswith('C0_CONV_') and k not in ('C0_CONV_E', 'C0_CONV_E2')}}
        d['pca']['med_pca29_reference'] = g('C0_CONV_E', 'C0_CONV')
        d['by_region'] = {r: {'n': int((X.region == r).sum()), 'gain': g('C0_CONV_E', 'C0_CONV', (X.region == r).values)} for r in sorted(X.region.unique())}
        d['by_year'] = {int(t): g('C0_CONV_E', 'C0_CONV', yr == t) for t in np.unique(yr)}
        d['years_positive'] = int(sum(v > 0 for v in d['by_year'].values())); d['years'] = len(d['by_year'])
        res[m] = d
        pd.DataFrame({'fn_img': X.fn_img, 'date': X.date, 'region': X.region, 'y': y, 'p_base': P[(m, 'C0_CONV')], 'p_E': P[(m, 'C0_CONV_E')],
                      'extra': P[(m, 'C0_CONV_E')] - P[(m, 'C0_CONV')]}).to_csv(f'out/s102_extra_{m}.csv', index=False)
        print(m, json.dumps({k: d[k] for k in ('R2', 'pca', 'years_positive', 'years')}, default=float)[:900], flush=True)
        print(m, 'regions', {r: round(v['gain'], 3) for r, v in d['by_region'].items()}, flush=True)
    json.dump(res, open('out/s102_sensitivity.json', 'w'), indent=1, default=float)
