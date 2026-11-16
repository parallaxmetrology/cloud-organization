"""EXPLORATORY replication of the s50 SK2c nominations (beyond comparator + 29-block, r1 residual) in the samples the sweep did not use:
untouched years (r1) and new regions (n1), Terra passes. Same residual (ridge alpha 10, leave one year out, Cs + 29), same cell rules
(cover and glint terciles within sample, season, 'all'); region cells only where the region exists. Reports, per nomination,
Spearman in each sample and whether the sign matches the discovery sign. Chance sign agreement is 0.5.
Writes out/s51_replicate.csv and out/s51_replicate.json."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S, s50_sweep as W

if __name__ == '__main__':
    N = pd.read_csv('out/s50_nominations.csv'); N = N[(N.outcome == 'SK2c') & (N.residual == 'r1')]
    g0, X0 = S.scenes('orig'); X0 = X0[X0.sat_aqua == 0]
    ref = W.ref_windows(X0.fn)
    EX = ['cimg', 'cfm', 'cimg_x_cfm', 'cimg_var', 'cfm_var', 'mcommon_frac', 'glint25', 'glint40']
    rows = []; summ = {}
    for m in ('r1', 'n1'):
        g, X = S.scenes(m); X = X[X.sat_aqua == 0].reset_index(drop=True)
        X = X.merge(W.window_feats(X.fn, ref), on='fn', how='left'); X['season'] = X.rs.str.split('_').str[1]
        y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
        r = W.resid(X, g['B'] + EX + g0['K'], y, yr)
        C = W.cells(X)
        agree = []
        for nm in N.itertuples():
            if nm.cell not in C or nm.feature not in X.columns: continue
            cm = C[nm.cell]; v = X[nm.feature].values
            ok = cm & np.isfinite(v)
            if ok.sum() < 40: continue
            rho = spearmanr(v[ok], r[ok]).statistic; same = bool(np.sign(rho) == np.sign(nm.rho_odd))
            agree.append(same)
            rows.append(dict(sample=m, feature=nm.feature, cell=nm.cell, kind=nm.kind, in_29=nm.in_29, disc_rho=(nm.rho_odd + nm.rho_even) / 2, rep_rho=rho, n=int(ok.sum()), same_sign=same))
        summ[m] = {'tested': len(agree), 'same_sign': int(sum(agree)), 'share': float(np.mean(agree)) if agree else None}
        print(m, summ[m], flush=True)
    R = pd.DataFrame(rows); R.to_csv('out/s51_replicate.csv', index=False)
    both = R.pivot_table(index=['feature', 'cell'], columns='sample', values='rep_rho').dropna()
    disc = R.groupby(['feature', 'cell']).disc_rho.first()
    both['disc'] = disc
    both['both_same_sign'] = (np.sign(both.r1) == np.sign(both['disc'])) & (np.sign(both.n1) == np.sign(both['disc']))
    summ['both_samples'] = {'tested': int(len(both)), 'same_sign_in_both': int(both.both_same_sign.sum())}
    json.dump(summ, open('out/s51_replicate.json', 'w'), indent=1)
    print(summ['both_samples'])
    print(both.sort_values('disc').round(3).to_string())
