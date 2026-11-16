"""Exploratory (external-review check, entry 36): entry 31's partial correlations with the track's own image-MODIS
disagreement (Dtrack) added to the controls. On a track pixel |I-M| <= |I-L| + |M-L|, so track disagreement can raise
E_I and E_M together whichever measurement is right; holding Dtrack fixed asks whether the leftover still goes with lidar
departure. Same rows, ranks, year bootstrap and reading rule as s77. Writes out/s91_lidar_dtrack.json."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'scripts')
import s77_calipso as C
SEED, NB = 20261107, 500


def stats(D, lv, suf, Zc):
    sp = lambda a, b: float(np.corrcoef(C.rank(a), C.rank(b))[0, 1])
    y = D[lv].values; Z = [D[c + suf].values for c in Zc]
    pI, pM = C.partial_rank(y, D[f'E_I{suf}'].values, Z), C.partial_rank(y, D[f'E_M{suf}'].values, Z)
    return dict(prho_I=pI, prho_M=pM, pdiff=pM - pI, rho_Dtrack=sp(y, D[f'Dtrack{suf}']))


def run(D, lv, suf, Zc):
    s = stats(D, lv, suf, Zc); rng = np.random.default_rng(SEED); Y = D.year.unique()
    idx = {y: np.nonzero(D.year.values == y)[0] for y in Y}; B = []
    for _ in range(NB):
        B.append(stats(D.iloc[np.concatenate([idx[y] for y in rng.choice(Y, len(Y))])], lv, suf, Zc))
    B = pd.DataFrame(B); ci = {k: [float(B[k].quantile(.025)), float(B[k].quantile(.975))] for k in B}
    return dict(est=s, ci=ci, reading=C.reading(s, ci))


F = pd.read_csv('out/s77_calipso.csv'); F = F[F['error'].isna()]
G = pd.read_csv('out/s56_groups.csv'); G = G[G['mode'] == 'n1']
D = F.merge(G[['region', 'date', 'year', 'resid', 'resid_a', 'group']], on=['region', 'date']).dropna(subset=['E_I', 'E_M', 'Dtrack'])
out = {'n': len(D)}
for lv in ('resid', 'resid_a'):
    for tag, Zc in (('entry31_controls', ['L', 'I', 'M']), ('plus_Dtrack', ['L', 'I', 'M', 'Dtrack'])):
        out[f'{lv}|{tag}'] = r = run(D, lv, '', Zc)
        print(lv, tag, {k: round(v, 3) for k, v in r['est'].items()}, {k: [round(x, 3) for x in v] for k, v in r['ci'].items()}, r['reading'], flush=True)
for rg, d in D.groupby('region'):
    out[f'region|{rg}'] = r = run(d, 'resid', '', ['L', 'I', 'M', 'Dtrack'])
    print(rg, {k: round(v, 3) for k, v in r['est'].items()}, r['reading'], flush=True)
json.dump(out, open('out/s91_lidar_dtrack.json', 'w'), indent=1)
