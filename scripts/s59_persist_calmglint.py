"""EXPLORATORY (follows s58): add calm-sea glint terms to the comparator and recompute the Terra-Aqua persistent leftover
and the quiet-block gain. Terms: 10 m wind at the Terra time (ERA5), 1/(wind+1), and their products with glint25 and glint40
(same wind for both passes). Writes out/s59_persist_calmglint.json."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S, s50_sweep as W, s53_aq as A
WF = {'orig': 'out/wind_terra_time.csv', 'r1': 'out/wind_terra_time_r1.csv', 'n1': 'out/wind_terra_time_n1.csv'}
CG = ['ws', 'calm', 'calm_g25', 'calm_g40', 'ws_g25', 'ws_g40']
if __name__ == '__main__':
    g0, X0 = S.scenes('orig'); ref = W.ref_windows(X0[X0.sat_aqua == 0].fn); K = g0['K']; res = {}
    for m in ('orig', 'r1', 'n1'):
        g, Xall = S.scenes(m); Wd = pd.read_csv(WF[m])[['date', 'region', 'speed10']]
        per = {}
        for sat, tag in ((0, 'terra'), (1, 'aqua')):
            X = Xall[Xall.sat_aqua == sat].merge(Wd, on=['date', 'region'], how='left').reset_index(drop=True)
            X = X.merge(W.window_feats(X.fn, ref), on='fn', how='left')
            X['ws'] = X.speed10; X['calm'] = 1 / (X.speed10 + 1)
            for gname in ('25', '40'): X[f'calm_g{gname}'] = X.calm * X[f'glint{gname}']; X[f'ws_g{gname}'] = X.ws * X[f'glint{gname}']
            y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
            C0 = g['B'] + A.EX + K; C1 = C0 + CG
            d = {}
            for nm, C in (('Cs29', C0), ('Cs29_calmglint', C1)):
                p = S._oof(X[C].values.astype(float), y, yr, A.R10); pb = S._oof(X[C + A.BLOCK].values.astype(float), y, yr, A.R10)
                d[nm] = {'R2_C': float(S._r2(y, p)), 'block_gain': float(S._r2(y, pb) - S._r2(y, p))}
                X['r_' + nm] = y - p
            per[tag] = X; res[f'{m}_{tag}'] = d
        T, Aq = per['terra'], per['aqua']
        P = T.merge(Aq, on=['date', 'region'], suffixes=('_t', '_a'))
        res[f'{m}_persist'] = {nm: float(np.corrcoef(P[f'r_{nm}_t'], P[f'r_{nm}_a'])[0, 1]) for nm in ('Cs29', 'Cs29_calmglint')}
        print(m, res[f'{m}_terra'], res[f'{m}_aqua'], 'persist', {k: round(v, 3) for k, v in res[f'{m}_persist'].items()}, flush=True)
    json.dump(res, open('out/s59_persist_calmglint.json', 'w'), indent=1)
