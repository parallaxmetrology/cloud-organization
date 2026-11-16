"""EXPLORATORY (follows s62): does haze (MERRA-2 aerosol optical depth by species) or high thin cloud (MERRA-2 high-cloud
fraction and optical thickness) explain the persistent leftover? Pairs of s62 (r1 2,000, n1 1,500).
Per pass: box mean of each field over hourly means within 1.5 h of the pass (local solar 10:30 Terra, 13:30 Aqua).
Leftover: cancelling disagreement minus ridge 10 / boosting prediction, leave one year out, fitted on these pairs.
Rungs: L1 = Cs + 29 + calm glint; + haze; + high cloud; + both. Reports R2, Terra-Aqua persistence, 1-day carry-over
is not recomputed (subsample). Writes out/s63_haze.json and out/s63_haze_features.csv."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import merra2 as M
from s62_haze_fetch import VARS, pass_time
from s60_persist_ladder import WF, CG
HAZE = ['TOTEXTTAU', 'TOTSCATAU', 'TOTANGSTR', 'DUEXTTAU', 'SSEXTTAU', 'SUEXTTAU', 'OCEXTTAU', 'BCEXTTAU']
HIGH = ['CLDHGH', 'CLDMID', 'CLDLOW', 'CLDTOT', 'TAUHGH', 'TAUMID', 'TAULOW', 'TAUTOT']


def feats(reg, date, sat):
    t = pass_time(reg, date, sat); days = M.days_needed(t); base = days[0]; out = {}
    for prod in ('aer', 'rad'):
        ds = [np.load(M.path(prod, reg, d)) for d in days]
        ts = np.concatenate([((d - base) / pd.Timedelta(hours=1)) + 0.5 + np.arange(24) for d in days])
        w = np.abs(ts - (t - base) / pd.Timedelta(hours=1)) <= 1.5
        for v in VARS[prod]:
            x = np.concatenate([z[v] for z in ds])[w]; x = np.where(np.abs(x) > 1e14, np.nan, x)
            out[v] = float(np.nanmean(x))
    return out


if __name__ == '__main__':
    import s36_seek as S, s53_aq as A
    P = pd.read_csv('out/s62_pairs.csv')
    g0, _ = S.scenes('orig'); K = g0['K']; res = {}; FE = []
    for m in ('r1', 'n1'):
        g, Xall = S.scenes(m); Wd = pd.read_csv(WF[m])[['date', 'region', 'speed10']]
        keep = P[P['mode'] == m][['date', 'region']]
        per = {}
        for sat, tag in ((0, 'Terra'), (1, 'Aqua')):
            X = Xall[Xall.sat_aqua == sat].merge(keep, on=['date', 'region']).merge(Wd, on=['date', 'region'], how='left').reset_index(drop=True)
            F = pd.DataFrame([feats(r.region, r.date, tag) for r in X.itertuples()])
            X = pd.concat([X, F], axis=1)
            X['ws'] = X.speed10; X['calm'] = 1 / (X.speed10 + 1)
            for gn in ('25', '40'): X[f'calm_g{gn}'] = X.calm * X[f'glint{gn}']; X[f'ws_g{gn}'] = X.ws * X[f'glint{gn}']
            X['logAOD'] = np.log(X.TOTEXTTAU.clip(1e-3)); X['logDU'] = np.log(X.DUEXTTAU.clip(1e-4))
            y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
            L1 = g['B'] + A.EX + K + CG; HZ = HAZE + ['logAOD', 'logDU']
            rungs = {'L1': L1, 'L1+haze': L1 + HZ, 'L1+cloudlayers': L1 + HIGH, 'L1+both': L1 + HZ + HIGH}
            d = {'n': int(len(X))}
            for r, cols in rungs.items():
                for mn, mod in (('ridge', A.R10), ('hgb', S.hgb)):
                    p = S._oof(X[cols].values.astype(float), y, yr, mod)
                    d[f'{r}_{mn}_R2'] = float(S._r2(y, p)); X[f'res_{r}_{mn}'] = y - p
            d['spearman_with_L1_leftover'] = {v: float(spearmanr(X[v], X['res_L1_ridge'], nan_policy='omit').statistic) for v in HZ + HIGH}
            d['spearman_with_FP'] = {v: float(spearmanr(X[v], X.FP, nan_policy='omit').statistic) for v in HZ + HIGH}
            per[tag] = X; res[f'{m}_{tag}'] = d
            FE.append(X[['date', 'region', 'year'] + HZ + HIGH].assign(mode=m, sat=tag))
            print(m, tag, {k: round(v, 4) for k, v in d.items() if k.endswith('R2')}, flush=True)
            print('   leftover rho', {k: round(v, 3) for k, v in d['spearman_with_L1_leftover'].items()}, flush=True)
        T, Aq = per['Terra'], per['Aqua']; PP = T.merge(Aq, on=['date', 'region'], suffixes=('_t', '_a'))
        res[f'{m}_persist'] = {c[4:]: float(np.corrcoef(PP[c + '_t'], PP[c + '_a'])[0, 1]) for c in T.columns if c.startswith('res_')}
        print(m, 'persist', {k: round(v, 3) for k, v in res[f'{m}_persist'].items()}, flush=True)
    pd.concat(FE).to_csv('out/s63_haze_features.csv', index=False)
    json.dump(res, open('out/s63_haze.json', 'w'), indent=1)
