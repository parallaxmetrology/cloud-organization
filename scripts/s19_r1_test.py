"""R1 test (PROTOCOL_REPLICATION.json). Primary: the s11 P1 procedure, unchanged, within the untouched
years. Secondary: transfer from 2007-2017; per-block; wind addendum within untouched years."""
import json, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
SRC = open('scripts/s11_declared_test.py').read().split('out = {')[0]


def machinery(features_csv):
    g = {}; exec(SRC.replace("'out/features.csv'", repr(features_csv)), g); return g


def p1_set(g, outcome_csv):
    F = g['F']
    O = pd.read_csv(outcome_csv); O = O[O.common_frac >= 0.5]
    T = F[F.fn.str.contains('_Terra/')].set_index('fn')
    Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
    D = O.join(T, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner')
    return D[D.aqua_n_windows >= 4].reset_index(drop=True)


P1x = ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']
g = machinery('out/features_r1.csv')
A, B, K, run, ridge, hgb, r2 = g['A'], g['B'], g['K'], g['run'], g['ridge'], g['hgb'], g['r2']
D = p1_set(g, 'out/p1_outcome_r1.csv')
out = {'n_pairs_manifest': int(len(pd.read_csv('out/p1_outcome_r1.csv'))), 'kernel_subset': K}

# ---- primary ----
out['R1'] = run(D, 'dCF', B + P1x, 'R1', {'A': A + P1x, 'K': K})
print('R1', {k: v for k, v in out['R1'].items() if k != 'dR2_by_region_season'}, flush=True)

# ---- per block (descriptive) ----
out['R1_blocks'] = {}
for name, yrs in [('2003-2006', range(2003, 2007)), ('2018-2021', range(2018, 2022))]:
    Db = D[D.year.isin(list(yrs))]
    out['R1_blocks'][name] = run(Db, 'dCF', B + P1x, 'R1_' + name, {'A': A + P1x, 'K': K}, nperm=50)

# ---- transfer from 2007-2017 ----
g0 = machinery('out/features.csv'); D0 = p1_set(g0, 'out/p1_outcome.csv')
RS = sorted(set(c for c in D0.columns if c.startswith('rs_')) | set(c for c in D.columns if c.startswith('rs_')))
for X_ in (D0, D):
    for c in RS:
        if c not in X_: X_[c] = 0.0
cols_B = [c for c in B if not c.startswith('rs_')] + RS + P1x
y0, y = D0.dCF.values, D.dCF.values
tr = {}
for name, cols in [('B', cols_B), ('B+kernel', cols_B + K)]:
    for mname, mk in [('ridge', ridge), ('hgb', hgb)]:
        tr[(name, mname)] = mk().fit(D0[cols].values.astype(float), y0).predict(D[cols].values.astype(float))
rng = np.random.default_rng(20261029); yr = D.year.values; Y = np.unique(yr); idx = {t: np.nonzero(yr == t)[0] for t in Y}
out['R1_transfer'] = {}
for mname in ('ridge', 'hgb'):
    pB, pK = tr[('B', mname)], tr[('B+kernel', mname)]
    d = []
    for _ in range(2000):
        s = np.concatenate([idx[t] for t in rng.choice(Y, len(Y))]); d.append(r2(y[s], pK[s]) - r2(y[s], pB[s]))
    out['R1_transfer'][mname] = dict(R2_B=float(r2(y, pB)), R2_BK=float(r2(y, pK)), dR2=float(r2(y, pK) - r2(y, pB)),
                                     ci95=[float(np.quantile(d, .025)), float(np.quantile(d, .975))])

# ---- wind within untouched years ----
W = ['u10', 'v10', 'speed10', 'u100', 'v100', 'speed100', 'shear', 'speed10_sd', 'dir10_sin', 'dir10_cos']
wpath = 'out/wind_terra_time_r1.csv'
try:
    Wdf = pd.read_csv(wpath)
    Dw = D.merge(Wdf, on=['date', 'region'], how='left')
    out['R1_wind'] = run(Dw, 'dCF', B + P1x + W, 'R1W', {'A': A + P1x + W, 'K': K}, nperm=50)
    out['R1_wind']['n_wind_missing'] = int(Dw[W].isna().any(axis=1).sum())
except FileNotFoundError:
    out['R1_wind'] = 'wind file missing'
json.dump(out, open('out/s19_r1_results.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ('kernel_subset',)}, indent=1, default=str))
