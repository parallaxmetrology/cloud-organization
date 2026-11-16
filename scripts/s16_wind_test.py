"""Wind addendum W1 (PROTOCOL_WIND.json): kernel gain for P1 dCF over B + ERA5 wind at Terra time."""
import sys; sys.path.insert(0, 'scripts'); from passtime import pass_utc
import json, glob, numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')

# ---- wind features per (date, region) ----
REG_LON = {'Region1': -50.5, 'Region2': 169.5, 'Region3': -124.5}
per_point = {}
for p in sorted(glob.glob('data/wind/*.json')):
    d = json.load(open(p)); reg = p.split('/')[-1].split('_')[0]; h = d['hourly']
    t = pd.to_datetime(h['time'])
    df = pd.DataFrame({'s10': h['wind_speed_10m'], 'd10': h['wind_direction_10m'],
                       's100': h['wind_speed_100m'], 'd100': h['wind_direction_100m']}, index=t).astype(float)
    # meteorological direction = where wind comes FROM; u, v = components of the flow
    for z in ('10', '100'):
        r = np.deg2rad(df['d' + z]); df['u' + z] = -df['s' + z] * np.sin(r); df['v' + z] = -df['s' + z] * np.cos(r)
    per_point.setdefault(reg, []).append(df[['u10', 'v10', 's10', 'u100', 'v100', 's100']])
assert sum(len(v) for v in per_point.values()) == 27, 'expected 27 points'

O = pd.read_csv('out/p1_outcome.csv')
rows = []
for (date, reg), _ in O.groupby(['date', 'region']):
    t0 = pass_utc(date, reg, 'Terra')  # corrected 2026-10-30: no wrap (Region2 = D-1 23:12 UTC)
    sl = slice(t0 - pd.Timedelta(hours=1.5), t0 + pd.Timedelta(hours=1.5))
    vals = [df.loc[sl].mean() for df in per_point[reg]]
    m = pd.concat(vals, axis=1).T
    u10, v10 = m.u10.mean(), m.v10.mean()
    rows.append(dict(date=date, region=reg, u10=u10, v10=v10, speed10=m.s10.mean(), u100=m.u100.mean(), v100=m.v100.mean(),
                     speed100=m.s100.mean(), shear=m.s100.mean() - m.s10.mean(), speed10_sd=m.s10.std(),
                     dir10_sin=np.sin(np.arctan2(u10, v10)), dir10_cos=np.cos(np.arctan2(u10, v10))))
Wdf = pd.DataFrame(rows); Wdf.to_csv('out/wind_terra_time.csv', index=False)
W = ['u10', 'v10', 'speed10', 'u100', 'v100', 'speed100', 'shear', 'speed10_sd', 'dir10_sin', 'dir10_cos']

# ---- declared machinery from s11 (definitions only) ----
g = {}; exec(open('scripts/s11_declared_test.py').read().split('out = {')[0], g)
F, A, B, K, run, ridge, oof, r2 = g['F'], g['A'], g['B'], g['K'], g['run'], g['ridge'], g['oof'], g['r2']
O = O[O.common_frac >= 0.5]
T = F[F.fn.str.contains('_Terra/')].set_index('fn')
Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
D = O.join(T, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner')
D = D[D.aqua_n_windows >= 4]
D = D.merge(Wdf, on=['date', 'region'], how='left')
assert len(D) == 4663, len(D)
P1x = ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']
out = {'n_wind_missing': int(D[W].isna().any(axis=1).sum())}
out['W1'] = run(D, 'dCF', B + P1x + W, 'W1', {'A': A + P1x + W, 'K': K})
out['W1']['fraction_of_original_gain_retained'] = out['W1']['dR2_ridge'] / 0.07184430927078256
y, yr = D.dCF.values, D.year.values
X = lambda c: D[c].values.astype(float)
out['R2_B_noW'] = float(r2(y, oof(X(B + P1x), y, yr, ridge)))
out['R2_W_only'] = float(r2(y, oof(X(W), y, yr, ridge)))
# descriptive: drop-one for the orientation coordinates over B+W
full = out['W1']['R2_B+kernel']
out['drop_one_over_BW'] = {c: float(full - r2(y, oof(X(B + P1x + W + [k for k in K if k != c]), y, yr, ridge))) for c in ['k_theta', 'k_gap_theta', 'k_g4_oent']}
out['spearman_with_wind'] = {c: {w: round(float(spearmanr(D[c], D[w], nan_policy='omit')[0]), 3) for w in ['speed10', 'shear', 'speed100']} for c in ['k_theta', 'k_gap_theta', 'spec_aniso']}
json.dump(out, open('out/s16_wind_results.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'W1'}, indent=1))
print(json.dumps({k: v for k, v in out['W1'].items()}, indent=1))
