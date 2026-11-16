"""Descriptive (NOT pre-declared): does the P1 kernel gain depend on where the black swath gap sits?
Rebuilds the P1 analysis set exactly as s11 does, checks it against out/oof_P1.npz, then
reports R2(B) and R2(B+kernel) from the saved out-of-fold predictions within gap groups."""
import json, numpy as np, pandas as pd

F = pd.read_csv('out/features.csv')
F = F[F.n_windows >= 4].copy()
O = pd.read_csv('out/p1_outcome.csv')
O = O[O.common_frac >= 0.5]
T = F[F.fn.str.contains('_Terra/')].set_index('fn')
Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
D = O.join(T, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner')
D = D[D.aqua_n_windows >= 4]
z = np.load('out/oof_P1.npz')
assert len(z['y']) == len(D) and np.allclose(z['y'], D.dCF.values), 'row order mismatch'
y, pB, pK = z['y'], z['B'], z['B_kernel']


def r2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


gmax = np.maximum(D.gap_frac.values, D.aqua_gap_frac.values)
# position of the larger gap, as distance of its mean column from tile centre (0 = centre, 0.5 = edge)
gx = np.where(D.gap_frac.values >= D.aqua_gap_frac.values, D.gap_x.values, D.aqua_gap_x.values)
off = np.abs(gx - 0.5)
groups = {
    'no gap in either tile (<1%)': gmax < 0.01,
    'gap present, central (|x-0.5| < 0.2)': (gmax >= 0.01) & (off < 0.2),
    'gap present, toward edge (|x-0.5| >= 0.2)': (gmax >= 0.01) & (off >= 0.2),
    'small gap (1-10%)': (gmax >= 0.01) & (gmax < 0.10),
    'large gap (>=10%)': gmax >= 0.10,
}
out = {}
for k, m in groups.items():
    if m.sum() < 30:
        out[k] = dict(n=int(m.sum())); continue
    out[k] = dict(n=int(m.sum()), R2_B=round(float(r2(y[m], pB[m])), 4), R2_BK=round(float(r2(y[m], pK[m])), 4),
                  dR2=round(float(r2(y[m], pK[m]) - r2(y[m], pB[m])), 4))
json.dump(out, open('out/s13_gap_position.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
