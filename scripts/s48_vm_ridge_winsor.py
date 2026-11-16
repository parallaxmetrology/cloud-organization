"""POST HOC sensitivity (two variants; this file now runs variant 2, year-blocked penalty, no clipping; variant 1 = clipping, printed in out/s48_log.txt).
Variant 1 (after the frozen VM run): VM1 and VM2 under ridge with every comparator and kernel column clipped to its
0.5th-99.5th percentile within the sample (one Region4 pass, mostly swath gap, breaks the linear fit in 2014: s47).
Point gains, refit year bootstrap 200, conditional-free. Writes out/s48_vm_yearblocked.json."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings, multiprocessing as mp; warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
import s36_seek as S
sys.argv = ['x', 'run']; import s46_vm as V
G = {}
def _init(d): G.update(d)
from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import Ridge
GRID = np.logspace(-3, 4, 15)
def _fit_yb(X, y, yr):
    """penalty chosen by inner leave-one-year-out among the training years, then refit on all of them"""
    best, ba = -np.inf, GRID[0]
    for a in GRID:
        mk = lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=a))
        r = S._r2(y, S._oof(X, y, yr, mk))
        if r > best: best, ba = r, a
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=ba)).fit(X, y)
def oof_yb(X, y, yr):
    p = np.full(len(y), np.nan)
    for t in np.unique(yr):
        tr, te = yr != t, yr == t; p[te] = _fit_yb(X[tr], y[tr], yr[tr]).predict(X[te])
    return p
def _b(a):
    i, k = a; X0, X1, y, yr = G[k]; rng = np.random.default_rng(20261105 + 1000 * G['keys'].index(k) + i)
    Y = np.unique(yr); s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    return S._r2(y[s], oof_yb(X1[s], y[s], yr[s])) - S._r2(y[s], oof_yb(X0[s], y[s], yr[s]))
if __name__ == '__main__':
    g = S.machinery('out/features_vm.csv'); F, K, B = g['F'], g['K'], g['B']
    GEN = [k for k in K if k.startswith(V.GEN_PREFIX) or k == 'k_edge_density']; DIST = [k for k in K if k not in GEN]
    O = pd.read_csv('out/vm_outcome.csv'); W = pd.read_csv('out/vm_wind.csv')
    D = O.merge(W, on=['region', 'date']).merge(F.drop(columns=['date']), on='fn')
    sh = {'keys': []}; out = {}
    for smp in 'AB':
        X = D[(D['sample'] == smp) & (D.frac >= V.MIN_FRAC) & D.D_cancel.notna()].reset_index(drop=True)
        Cv = B + V.cover_terms(X)
        y, yr = X.D_cancel.values, X.year.values
        for t, (C, A) in {'VM1': (Cv, K), 'VM2': (Cv + GEN, DIST)}.items():
            k = f'{t}_{smp}'; X0, X1 = X[C].values, X[C + A].values
            p0, p1 = oof_yb(X0, y, yr), oof_yb(X1, y, yr)
            out[k] = {'R2_C': float(S._r2(y, p0)), 'dR2': float(S._r2(y, p1) - S._r2(y, p0))}
            sh['keys'].append(k); sh[k] = (X0, X1, y, yr)
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(sh,)) as pool:
        r = pool.map(_b, [(i, k) for k in sh['keys'] for i in range(100)])
    for j, k in enumerate(sh['keys']):
        d = np.array(r[j * 100:(j + 1) * 100]); out[k]['ci95'] = [float(np.quantile(d, .025)), float(np.quantile(d, .975))]
        print(k, {a: (round(b, 4) if isinstance(b, float) else [round(x, 4) for x in b]) for a, b in out[k].items()}, flush=True)
    json.dump(out, open('out/s48_vm_yearblocked.json', 'w'), indent=1)
