"""EXPLORATORY (follows s65): quiet-block (AQ, 16 columns) gain on top of Cs + 29 + calm glint, with and without the
Cox-Munk predicted-glint features of s65. Ridge 10, leave one year out, per satellite. Writes out/s66_quiet_vs_coxmunk.json."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S, s50_sweep as W, s53_aq as A
from s60_persist_ladder import WF, CG
from s65_coxmunk import CM
if __name__ == '__main__':
    g0, X0 = S.scenes('orig'); ref = W.ref_windows(X0[X0.sat_aqua == 0].fn); K = g0['K']; res = {}
    for m in ('r1', 'n1'):
        g, Xall = S.scenes(m); Wd = pd.read_csv(WF[m])[['date', 'region', 'speed10']]; C = pd.read_csv(f'out/s65_cm_{m}.csv')
        for sat, tag, p in ((0, 'terra', 't'), (1, 'aqua', 'a')):
            X = Xall[Xall.sat_aqua == sat].merge(Wd, on=['date', 'region']).merge(
                C[['date', 'region'] + [f'{c}_{p}' for c in CM]].rename(columns={f'{c}_{p}': c for c in CM}), on=['date', 'region']).dropna(subset=CM)
            X = X.merge(W.window_feats(X.fn, ref), on='fn', how='left').reset_index(drop=True)
            X['ws'] = X.speed10; X['calm'] = 1 / (X.speed10 + 1)
            for gn in ('25', '40'): X[f'calm_g{gn}'] = X.calm * X[f'glint{gn}']; X[f'ws_g{gn}'] = X.ws * X[f'glint{gn}']
            for c in CM: X['log_' + c] = np.log(X[c] + 1e-3)
            y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
            d = {'n': int(len(X))}
            for nm, Cc in (('calmglint', g['B'] + A.EX + K + CG), ('calmglint+coxmunk', g['B'] + A.EX + K + CG + CM + ['log_' + c for c in CM])):
                pr = S._oof(X[Cc].values.astype(float), y, yr, A.R10); pb = S._oof(X[Cc + A.BLOCK].values.astype(float), y, yr, A.R10)
                d[nm] = {'R2_C': float(S._r2(y, pr)), 'block_gain': float(S._r2(y, pb) - S._r2(y, pr))}
            res[f'{m}_{tag}'] = d; print(m, tag, d, flush=True)
    json.dump(res, open('out/s66_quiet_vs_coxmunk.json', 'w'), indent=1)
