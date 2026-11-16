"""EXPLORATORY (follows s60): time structure of the leftover (residual on Cs + 29 + calm glint, ridge 10, leave one year out).
Same region at lags of 1, 2, 3, 7, 30 days and 365 days; other regions on the same date; share of variance in
year means, month-of-year means and region x year means. Writes out/s61_persist_time.json."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S, s53_aq as A
from s60_persist_ladder import WF, CG

if __name__ == '__main__':
    g0, _ = S.scenes('orig'); K = g0['K']; res = {}
    for m in ('orig', 'r1', 'n1'):
        g, Xall = S.scenes(m); Wd = pd.read_csv(WF[m])[['date', 'region', 'speed10']]; res[m] = {}
        for sat, tag in ((0, 'terra'), (1, 'aqua')):
            X = Xall[Xall.sat_aqua == sat].merge(Wd, on=['date', 'region'], how='left').reset_index(drop=True)
            X['ws'] = X.speed10; X['calm'] = 1 / (X.speed10 + 1)
            for gn in ('25', '40'): X[f'calm_g{gn}'] = X.calm * X[f'glint{gn}']; X[f'ws_g{gn}'] = X.ws * X[f'glint{gn}']
            y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
            X['r'] = y - S._oof(X[g['B'] + A.EX + K + CG].values.astype(float), y, yr, A.R10)
            X['t'] = pd.to_datetime(X.date.astype(str))
            d = {}
            for lag in (1, 2, 3, 7, 30, 365):
                Y = X[['region', 't', 'r']].assign(t=X.t + pd.Timedelta(days=lag))
                P = X[['region', 't', 'r']].merge(Y, on=['region', 't'], suffixes=('', '_lag'))
                d[f'lag{lag}'] = [float(np.corrcoef(P.r, P.r_lag)[0, 1]), int(len(P))]
            Q = X[['region', 'date', 'r']]; P = Q.merge(Q, on='date'); P = P[P.region_x < P.region_y]
            d['other_region_same_date'] = [float(np.corrcoef(P.r_x, P.r_y)[0, 1]), int(len(P))]
            v = X.r.var()
            X['month'] = X.t.dt.month
            for nm, by in (('year', ['year']), ('month', ['month']), ('region_year', ['region', 'year']), ('region_month_year', ['region', 'year', 'month'])):
                d[f'var_share_{nm}'] = float(X.groupby(by).r.transform('mean').var() / v)
            res[m][tag] = d
            print(m, tag, {k: (round(v[0], 3) if isinstance(v, list) else round(v, 3)) for k, v in d.items()}, flush=True)
    json.dump(res, open('out/s61_persist_time.json', 'w'), indent=1)
