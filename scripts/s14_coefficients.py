"""Descriptive (NOT pre-declared): which kernel coordinates carry the P1 gain.
(a) standardized ridge coefficients of the B+kernel model fitted on all pairs;
(b) drop-one-coordinate loss in leave-one-year-out R2."""
import json, numpy as np, pandas as pd, sys, runpy, warnings
warnings.filterwarnings('ignore')
src = open('scripts/s11_declared_test.py').read().split('out = {')[0]  # definitions + feature table only
g = {}; exec(src, g)
F, A, B, K, ridge, oof, r2 = g['F'], g['A'], g['B'], g['K'], g['ridge'], g['oof'], g['r2']
O = pd.read_csv('out/p1_outcome.csv'); O = O[O.common_frac >= 0.5]
T = F[F.fn.str.contains('_Terra/')].set_index('fn')
Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
D = O.join(T, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner'); D = D[D.aqua_n_windows >= 4]
base = B + ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']
y, yr = D.dCF.values, D.year.values
m = ridge().fit(D[base + K].values.astype(float), y)
coef = dict(zip(base + K, m[-1].coef_))
full = r2(y, oof(D[base + K].values.astype(float), y, yr, ridge))
drop = {}
for c in K:
    cols = base + [k for k in K if k != c]
    drop[c] = full - r2(y, oof(D[cols].values.astype(float), y, yr, ridge))
out = dict(full_R2=full, alpha=float(m[-1].alpha_),
           kernel=sorted([dict(coord=c, std_coef=round(float(coef[c]), 4), drop_one_loss=round(float(drop[c]), 4)) for c in K], key=lambda r: -r['drop_one_loss']),
           top_baseline=sorted([dict(f=c, std_coef=round(float(coef[c]), 4)) for c in base], key=lambda r: -abs(r['std_coef']))[:8])
json.dump(out, open('out/s14_coefficients.json', 'w'), indent=1)
for r in out['kernel'][:10]: print(r)
print('baseline top', out['top_baseline'][:6])
