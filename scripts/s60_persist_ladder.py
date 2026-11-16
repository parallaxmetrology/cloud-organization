"""EXPLORATORY (follows s59): what explains the scene-type persistent leftover?
Comparator ladder, each fitted per satellite (leave one year out). Reported per rung: R2 per satellite and the Terra-Aqua
correlation of residuals on the same box and day (the persistent part). Rungs:
  L1  Cs + 29 + calm glint                                  (ridge 10)  [s59 end point]
  L1h same, boosting
  Lmet L1 + MERRA-2 met at the Terra time                  (ridge, boosting)
  Lmk  L1 + MODIS markers of the same pass (thin, COT retrieved, partly cloudy, AOD, AOD retrieved; orig and r1 only)
  Lk   L1 + full kernel: all 50 window medians, 50 across-window IQRs, mix50
  Lall everything available (boosting)
Writes out/s60_persist_ladder.json."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S, s50_sweep as W, s53_aq as A
WF = {'orig': 'out/wind_terra_time.csv', 'r1': 'out/wind_terra_time_r1.csv', 'n1': 'out/wind_terra_time_n1.csv'}
MF = {'orig': 'out/met_terra_orig.csv', 'r1': 'out/met_terra_r1.csv', 'n1': 'out/met_terra_n1.csv'}
TF = {'orig': 'out/threshold_outcome_orig.csv', 'r1': 'out/threshold_outcome_r1.csv'}
CG = ['ws', 'calm', 'calm_g25', 'calm_g40', 'ws_g25', 'ws_g40']
MK = ['thin', 'cotret', 'pcl', 'aod', 'aodret']
G = {}


def _init(d): G.update(d)


def _fit(key):
    m, tag, rung, mod = key
    X, y, yr = G[(m, tag)]
    cols = G['cols'][(m, tag, rung)]
    model = S.hgb if mod == 'hgb' else A.R10
    return key, (y - S._oof(X[cols].values.astype(float), y, yr, model)).tolist()


if __name__ == '__main__':
    g0, X0 = S.scenes('orig'); ref = W.ref_windows(X0[X0.sat_aqua == 0].fn); K = g0['K']
    shared = {'cols': {}}; keys = []; meta = {}
    for m in ('orig', 'r1', 'n1'):
        g, Xall = S.scenes(m)
        Wd = pd.read_csv(WF[m])[['date', 'region', 'speed10']]
        Md = pd.read_csv(MF[m]); met = [c for c in Md.columns if c not in ('date', 'region')]
        for sat, tag, p in ((0, 'terra', 't'), (1, 'aqua', 'a')):
            X = Xall[Xall.sat_aqua == sat].merge(Wd, on=['date', 'region'], how='left').merge(Md, on=['date', 'region'], how='left')
            if m in TF:
                Td = pd.read_csv(TF[m])[['date', 'region'] + [f'{c}_{p}' for c in MK]].rename(columns={f'{c}_{p}': c for c in MK})
                X = X.merge(Td, on=['date', 'region'], how='left')
            X = X.merge(W.window_feats(X.fn, ref), on='fn', how='left').reset_index(drop=True)
            X['ws'] = X.speed10; X['calm'] = 1 / (X.speed10 + 1)
            for gn in ('25', '40'): X[f'calm_g{gn}'] = X.calm * X[f'glint{gn}']; X[f'ws_g{gn}'] = X.ws * X[f'glint{gn}']
            y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
            allk = sorted(c for c in X.columns if c.startswith('k_') and c not in K and X[c].dtype.kind == 'f')
            sp = sorted(c for c in X.columns if c.startswith('sp_k_'))
            L1 = g['B'] + A.EX + K + CG
            rungs = {'L1': L1, 'Lmet': L1 + met, 'Lk': L1 + allk + sp + ['k_mix50']}
            if m in TF: rungs['Lmk'] = L1 + MK
            rungs['Lall'] = L1 + met + allk + sp + ['k_mix50'] + (MK if m in TF else [])
            shared[(m, tag)] = (X[['date', 'region'] + sorted(set(sum(rungs.values(), [])))], y, yr)
            for r, cols in rungs.items():
                shared['cols'][(m, tag, r)] = cols
                for mod in (('ridge', 'hgb') if r != 'Lall' else ('hgb',)):
                    keys.append((m, tag, r, mod))
            meta[(m, tag)] = {'n': int(len(X)), 'n_extra_kernel': len(allk) + len(sp) + 1, 'met': met}
        print('assembled', m, flush=True)
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        out = dict(pool.map(_fit, keys))
    res = {}
    for m in ('orig', 'r1', 'n1'):
        T, Aq = shared[(m, 'terra')], shared[(m, 'aqua')]
        rows = {}
        for (mm, tag, r, mod) in keys:
            if mm != m or tag != 'terra': continue
            rt, ra = np.array(out[(m, 'terra', r, mod)]), np.array(out[(m, 'aqua', r, mod)])
            dt = T[0][['date', 'region']].assign(rt=rt); da = Aq[0][['date', 'region']].assign(ra=ra)
            P = dt.merge(da, on=['date', 'region'])
            r2 = {tag: float(1 - np.sum(np.array(out[(m, tag, r, mod)]) ** 2) / np.sum((d[1] - d[1].mean()) ** 2)) for tag, d in (('terra', T), ('aqua', Aq))}
            rows[f'{r}_{mod}'] = {'R2_terra': r2['terra'], 'R2_aqua': r2['aqua'], 'persist_corr': float(np.corrcoef(P.rt, P.ra)[0, 1]), 'pairs': int(len(P))}
        res[m] = rows
        print(m); print(pd.DataFrame(rows).T.round(3).to_string(), flush=True)
    res['meta'] = {f'{a}|{b}': v for (a, b), v in meta.items()}
    json.dump(res, open('out/s60_persist_ladder.json', 'w'), indent=1)
