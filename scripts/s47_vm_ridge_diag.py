"""POST HOC diagnostic (after the frozen VM run): why is the ridge comparator R2 negative in sample B?
Per-year out-of-fold R2 and the comparator columns with the most extreme standardized values in the worst year."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
import s36_seek as S
sys.argv = ['x', 'run']; import s46_vm as V
g = S.machinery('out/features_vm.csv'); F, K, B = g['F'], g['K'], g['B']
O = pd.read_csv('out/vm_outcome.csv'); W = pd.read_csv('out/vm_wind.csv')
D = O.merge(W, on=['region', 'date']).merge(F.drop(columns=['date']), on='fn')
X = D[(D['sample'] == 'B') & (D.frac >= V.MIN_FRAC) & D.D_cancel.notna()].reset_index(drop=True)
Cv = B + V.cover_terms(X); y, yr = X.D_cancel.values, X.year.values
p = S._oof(X[Cv].values, y, yr, S.ridge)
for t in np.unique(yr):
    m = yr == t; print(t, m.sum(), 'oof R2 %.3f' % S._r2(y[m], p[m]), 'max|err| %.3f' % np.abs(y[m] - p[m]).max())
bad = np.argmax(np.abs(y - p)); print('worst row', X.fn[bad], 'y', y[bad], 'pred', p[bad])
Z = (X[Cv] - X[Cv].median()) / (X[Cv].quantile(.75) - X[Cv].quantile(.25) + 1e-12)
print(Z.iloc[bad].abs().sort_values(ascending=False).head(8))
print('columns constant within a year / all-NaN:', [c for c in Cv if X[c].nunique() <= 1 or X[c].isna().all()])

# penalty chosen in the 2014 fold, and the fold with fixed penalties
tr = yr != 2014; m = S.ridge().fit(X[Cv].values[tr], y[tr]); print('alpha chosen (2014 fold):', m.steps[2][1].alpha_)
from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import Ridge
for a in (1, 10, 100, 1000):
    mk = lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=a))
    print('fixed alpha', a, 'comparator R2 %.3f' % S._r2(y, S._oof(X[Cv].values, y, yr, mk)))
te = yr == 2014; Xt = X[Cv].values[te]; Xr = X[Cv].values[tr]
lo, hi = np.nanmin(Xr, 0), np.nanmax(Xr, 0); out_range = [(Cv[j], float(np.nanmax(Xt[:, j]))) for j in range(len(Cv)) if np.nanmax(Xt[:, j]) > hi[j] + 0.5 * (hi[j] - lo[j])]
print('2014 columns far outside the training range:', out_range)

# drop the single high-leverage pass and recompute the declared ridge point gains in sample B
keep = X.fn != 'Region4_MAM_Aqua/Aqua_CorrectedReflectance20140502_-150--129_12-26.jpeg'; Xk = X[keep].reset_index(drop=True)
GEN = [k for k in K if k.startswith(V.GEN_PREFIX) or k == 'k_edge_density']; DIST = [k for k in K if k not in GEN]
yk, yrk = Xk.D_cancel.values, Xk.year.values
for t, (C, A) in {'VM1_B': (Cv, K), 'VM2_B': (Cv + GEN, DIST)}.items():
    p0, p1 = S._oof(Xk[C].values, yk, yrk, S.ridge), S._oof(Xk[C + A].values, yk, yrk, S.ridge)
    print(t, 'without the pass: R2_C %.3f dR2 %.4f' % (S._r2(yk, p0), S._r2(yk, p1) - S._r2(yk, p0)))

# fixed penalty alpha = 10 (best comparator-only R2 in sample B above; chosen without the kernel), both samples
mk10 = lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10))
for smp in 'AB':
    Xs = D[(D['sample'] == smp) & (D.frac >= V.MIN_FRAC) & D.D_cancel.notna()].reset_index(drop=True); Cs_ = B + V.cover_terms(Xs)
    ys, yrs = Xs.D_cancel.values, Xs.year.values
    for t, (C, A) in {'VM1': (Cs_, K), 'VM2': (Cs_ + GEN, DIST)}.items():
        p0, p1 = S._oof(Xs[C].values, ys, yrs, mk10), S._oof(Xs[C + A].values, ys, yrs, mk10)
        d = p1 - p0
        print(f'{t}_{smp} fixed alpha 10: R2_C %.3f dR2 %.4f' % (S._r2(ys, p0), S._r2(ys, p1) - S._r2(ys, p0)),
              'years with positive gain', sum(S._r2(ys[yrs == t_], p1[yrs == t_]) > S._r2(ys[yrs == t_], p0[yrs == t_]) for t_ in np.unique(yrs)), 'of', len(np.unique(yrs)))
