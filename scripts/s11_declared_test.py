"""Declared test (PROTOCOL.json). Leave-one-year-out, ridge primary, HGB secondary."""
import json, sys, numpy as np, pandas as pd, warnings
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings('ignore')
rng = np.random.default_rng(20261029)

F = pd.read_csv('out/features.csv')
F = F[F.n_windows >= 4].copy()
F['date'] = F.fn.str.extract(r'Reflectance(\d{8})_')[0].astype(int)
F['year'] = F.date // 10000
doy = pd.to_datetime(F.date.astype(str)).dt.dayofyear
F['doy_s'], F['doy_c'] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
F['rs'] = F.fn.str.extract(r'^(Region\d_\w+?)_(?:Aqua|Terra)/')[0]
for v in sorted(F.rs.unique()): F['rs_' + v] = (F.rs == v).astype(float)
RS = [c for c in F.columns if c.startswith('rs_')]
K = json.load(open('out/s09_subset.json'))['selected']
A = ['cf_tile', 'g_mean', 'g_sd', 'g_p10', 'g_p25', 'g_p50', 'g_p75', 'g_p90', 'cloud_bright', 'gap_frac', 'gap_x', 'doy_s', 'doy_c'] + RS
ORG = ['cf_w', 'iorg', 'scai', 'cop', 'open_sky', 'num_obj', 'mean_len', 'max_len', 'mean_ecc', 'orientation', 'fractal_dim', 'spec_slope', 'spec_aniso', 'spec_len_median']
B = A + ORG

def ridge(): return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30)))
def hgb(): return make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingRegressor(random_state=0))

def oof(X, y, yr, model):
    p = np.full(len(y), np.nan)
    for t in np.unique(yr):
        tr, te = yr != t, yr == t
        m = model().fit(X[tr], y[tr]); p[te] = m.predict(X[te])
    return p

def r2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)

def boot_d(y, p0, p1, yr, n=2000):
    years = np.unique(yr); idx = {t: np.nonzero(yr == t)[0] for t in years}; d = []
    for _ in range(n):
        s = np.concatenate([idx[t] for t in rng.choice(years, len(years))])
        d.append(r2(y[s], p1[s]) - r2(y[s], p0[s]))
    return [float(np.quantile(d, .025)), float(np.quantile(d, .975))]

def run(D, y, base_cols, label, extra_sets, nperm=200):
    yr = D.year.values; y = D[y].values
    X = lambda cols: D[cols].values.astype(float)
    res = {'n': int(len(D)), 'years': int(len(np.unique(yr)))}
    P = {}
    for name, cols in [('A', extra_sets['A']), ('B', base_cols), ('kernel', extra_sets['K']), ('A+kernel', extra_sets['A'] + extra_sets['K']), ('B+kernel', base_cols + extra_sets['K'])]:
        P[name] = oof(X(cols), y, yr, ridge); res[f'R2_{name}'] = float(r2(y, P[name]))
    res['dR2_ridge'] = res['R2_B+kernel'] - res['R2_B']
    res['dR2_ridge_ci95'] = boot_d(y, P['B'], P['B+kernel'], yr)
    res['dR2_A+kernel_vs_B'] = res['R2_A+kernel'] - res['R2_B']
    lo = res['dR2_ridge_ci95'][0]
    res['decision'] = ('SCOPED_CONTRIBUTION_DEMONSTRATED' if res['dR2_ridge'] >= 0.02 and lo > 0 else
                       'DETECTABLE_BELOW_WORTHWHILE' if lo > 0 else 'NOT_SUPPORTED_IN_TESTED_SCOPE')
    # null: permute kernel block within each year
    null = []
    Xb, Xk = X(base_cols), X(extra_sets['K'])
    for i in range(nperm):
        Xp = Xk.copy()
        for t in np.unique(yr):
            ii = np.nonzero(yr == t)[0]; Xp[ii] = Xk[rng.permutation(ii)]
        null.append(r2(y, oof(np.hstack([Xb, Xp]), y, yr, ridge)) - res['R2_B'])
    res['null_dR2_q95'] = float(np.quantile(null, .95)); res['null_dR2_mean'] = float(np.mean(null))
    res['real_above_null_frac'] = float(np.mean(np.array(null) < res['dR2_ridge']))
    # secondary model
    h0, h1 = oof(X(base_cols), y, yr, hgb), oof(X(base_cols + extra_sets['K']), y, yr, hgb)
    res['HGB_R2_B'], res['HGB_R2_B+kernel'] = float(r2(y, h0)), float(r2(y, h1))
    res['HGB_dR2'] = res['HGB_R2_B+kernel'] - res['HGB_R2_B']; res['HGB_dR2_ci95'] = boot_d(y, h0, h1, yr)
    # descriptive per region-season
    res['dR2_by_region_season'] = {}
    for rs in sorted(D.rs.unique()):
        m = (D.rs == rs).values
        res['dR2_by_region_season'][rs] = round(float(r2(y[m], P['B+kernel'][m]) - r2(y[m], P['B'][m])), 4)
    np.savez(f'out/oof_{label}.npz', y=y, yr=yr, **{k.replace('+', '_'): v for k, v in P.items()})
    return res

out = {'kernel_subset': K}
# ---------- P1 ----------
O = pd.read_csv('out/p1_outcome.csv')
O = O[O.common_frac >= 0.5]
T = F[F.fn.str.contains('_Terra/')].set_index('fn')
Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
D1 = O.join(T, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner')
D1 = D1[D1.aqua_n_windows >= 4]
P1x = ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']
sets = {'A': A + P1x, 'K': K}
out['P1_dCF'] = run(D1, 'dCF', B + P1x, 'P1', sets)
print('P1', json.dumps({k: v for k, v in out['P1_dCF'].items() if k != 'dR2_by_region_season'}, indent=1), flush=True)
out['P1_dGrey_secondary'] = run(D1, 'dGrey', B + P1x, 'P1grey', sets, nperm=50)
# ---------- P2 ----------
S = pd.read_csv('out/scene_disagreement.csv')[['fn', 'n_class', 'iou_mean']]
D2 = F.merge(S, on='fn'); D2 = D2[(D2.n_class >= 3) & D2.iou_mean.notna()]
sets2 = {'A': A + ['n_class'], 'K': K}
out['P2_iou'] = run(D2, 'iou_mean', B + ['n_class'], 'P2', sets2)
# secondary comparator with labelled pattern shares
a = pd.read_csv('data/labels/preprocessed_data_original_annos_full.csv', usecols=['fn', 'tool_label', 'width', 'height'])
a = a[a.tool_label.notna()]; a['area'] = a.width * a.height
sh = a.pivot_table(index='fn', columns='tool_label', values='area', aggfunc='sum').fillna(0)
sh = sh.div(sh.sum(1), axis=0).add_prefix('share_')
D2s = D2.join(sh, on='fn'); SH = list(sh.columns)
D2s[SH] = D2s[SH].fillna(0)
out['P2_iou_with_shares'] = run(D2s, 'iou_mean', B + ['n_class'] + SH, 'P2s', {'A': A + ['n_class'] + SH, 'K': K}, nperm=50)
json.dump(out, open('out/s11_results.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
