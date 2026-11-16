"""LF (PROTOCOL_LF.json): does the kernel flag scenes where both passive cloud measurements depart from the lidar?
Usage: s80_lidar_flag.py run | dry   (dry = outcomes replaced by noise, few draws; pipeline check only)"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S
import s50_sweep as W
from s53_aq import BLOCK
STAGE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY = STAGE == 'dry'
SEED = 20261103
NB = {'ridge': 20, 'hgb': 10} if DRY else {'ridge': 500, 'hgb': 200}
NPERM = 10 if DRY else 200
EX = ['cimg', 'cfm', 'cimg_x_cfm', 'cimg_var', 'cfm_var', 'mcommon_frac', 'glint25', 'glint40']
TR = ['I', 'M', 'Dtrack', 'fp_share', 'fn_share', 'n_pix']
G = {}


def _init(d): G.update(d)


def mdl(n): return S.ridge if n == 'ridge' else S.hgb


def _boot(args):
    i, key, mn = args
    X0, X1, y, yr = G[key]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + (0 if mn == 'ridge' else 5000) + i)
    Y = np.unique(yr); s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    return S._r2(y[s], S._oof(X1[s], y[s], yr[s], mdl(mn))) - S._r2(y[s], S._oof(X0[s], y[s], yr[s], mdl(mn)))


def _cperm(args):
    i, key = args
    X0, Fk, Ek, y, yr, r2c = G[key + '|perm']
    rng = np.random.default_rng(SEED + 900000 + 10000 * G['keys'].index(key) + i)
    Ep = Ek.copy()
    for t in np.unique(yr):
        ii = np.nonzero(yr == t)[0]; Ep[ii] = Ek[rng.permutation(ii)]
    return S._r2(y, S._oof(np.hstack([X0, Fk + Ep]), y, yr, S.ridge)) - r2c


def assemble():
    g, X = S.scenes('n1'); X = X[X.sat_aqua == 1].reset_index(drop=True)
    F = pd.read_csv('out/s77_calipso.csv'); F = F[F['error'].isna()]
    Gp = pd.read_csv('out/s56_groups.csv'); Gp = Gp[Gp['mode'] == 'n1'][['region', 'date', 'fn_a']]
    F = F.merge(Gp, on=['region', 'date'])
    X = X.merge(F.drop(columns=['region', 'date']).rename(columns={'fn_a': 'fn'}), on='fn')
    X['fp_share'] = X.nFP / X.n_pix; X['fn_share'] = X.nFN / X.n_pix
    X['E_P'] = (X.E_I + X.E_M) / 2
    g0, X0 = S.scenes('orig'); ref = W.ref_windows(X0[X0.sat_aqua == 0].fn)
    X = X.merge(W.window_feats(X.fn, ref), on='fn', how='left')
    return g, X


if __name__ == '__main__':
    t0 = time.time(); out = {'stage': STAGE}
    g, X = assemble(); K, C = g['K'], g['B'] + EX + TR
    if DRY:
        rng = np.random.default_rng(7)
        for c in ('E_P', 'E_I', 'E_M'): X[c] = rng.normal(size=len(X))
    out['n'] = int(len(X)); out['years'] = int(X.year.nunique()); out['n_by_region'] = X.region.value_counts().to_dict() if 'region' in X else None
    out['block_missing_share'] = float(X[BLOCK].isna().any(axis=1).mean())
    print('assembled', out, round(time.time() - t0), flush=True)
    sets = {'LF_EP': ('E_P', C, K), 'LF_EI': ('E_I', C, K), 'LF_EM': ('E_M', C, K),
            'LF_EP_plusL': ('E_P', C + ['L'], K), 'LF_EP_plusAQ1': ('E_P', C, K + BLOCK)}
    from sklearn.linear_model import LinearRegression
    shared = {'keys': list(sets)}; res = {}
    for key, (yv, Cc, A) in sets.items():
        y, yr = X[yv].values, X.year.values
        X0, X1 = X[Cc].values.astype(float), X[Cc + A].values.astype(float)
        r = {'n': int(len(y))}
        for mn in ('ridge', 'hgb'):
            a0, a1 = S._oof(X0, y, yr, mdl(mn)), S._oof(X1, y, yr, mdl(mn))
            r[mn] = {'R2_C': float(S._r2(y, a0)), 'dR2': float(S._r2(y, a1) - S._r2(y, a0))}
        A_ = X[A].values.astype(float); A_ = np.where(np.isfinite(A_), A_, np.nanmedian(A_, 0))
        C_ = np.where(np.isfinite(X0), X0, np.nanmedian(X0, 0))
        Fk = LinearRegression().fit(C_, A_).predict(C_)
        shared[key] = (X0, X1, y, yr); shared[key + '|perm'] = (X0, Fk, A_ - Fk, y, yr, r['ridge']['R2_C'])
        res[key] = r
        print('point', key, {mn: round(r[mn]['dR2'], 4) for mn in ('ridge', 'hgb')}, round(time.time() - t0), flush=True)
    jobs_b = [(i, k, mn) for k in sets for mn in ('ridge', 'hgb') for i in range(NB[mn])]
    jobs_p = [(i, k) for k in sets for i in range(NPERM)]
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        bd = pool.map(_boot, jobs_b, chunksize=2); pdr = pool.map(_cperm, jobs_p, chunksize=2)
    for key in sets:
        r = res[key]
        for mn in ('ridge', 'hgb'):
            d = np.array([v for (i, k, mm), v in zip(jobs_b, bd) if k == key and mm == mn])
            r[mn].update(draws=len(d), ci95=[float(np.quantile(d, .025)), float(np.quantile(d, .975))], lower_bonferroni=float(np.quantile(d, .0125)))
        nul = np.array([v for (i, k), v in zip(jobs_p, pdr) if k == key])
        r['ridge']['cond_perm'] = {'draws': len(nul), 'null_q95': float(np.quantile(nul, .95)), 'p': float((1 + np.sum(nul >= r['ridge']['dR2'])) / (1 + len(nul)))}
        r['passes'] = bool(any(r[mn]['dR2'] > 0 and r[mn]['lower_bonferroni'] > 0 for mn in ('ridge', 'hgb')))
    out['sets'] = res
    out['reading'] = 'FLAG_SUPPORTED' if res['LF_EP']['passes'] else 'NOT_SUPPORTED_IN_TESTED_SCOPE'
    # by region (ridge, point + year bootstrap 95%)
    reg = {}
    regcol = X['rs'].str.split('_').str[0]
    for rg in sorted(regcol.unique()):
        Xs = X[regcol == rg].reset_index(drop=True); y, yr = Xs.E_P.values, Xs.year.values
        X0, X1 = Xs[C].values.astype(float), Xs[C + K].values.astype(float)
        d0 = S._r2(y, S._oof(X1, y, yr, S.ridge)) - S._r2(y, S._oof(X0, y, yr, S.ridge))
        rng = np.random.default_rng(SEED + 77); Y = np.unique(yr); bs = []
        for _ in range(NB['hgb']):
            s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
            bs.append(S._r2(y[s], S._oof(X1[s], y[s], yr[s], S.ridge)) - S._r2(y[s], S._oof(X0[s], y[s], yr[s], S.ridge)))
        reg[rg] = {'n': int(len(Xs)), 'ridge_dR2': float(d0), 'ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
        print('region', rg, reg[rg], flush=True)
    out['by_region'] = reg
    # use readout
    y, yr = X.E_P.values, X.year.values
    h0, h1 = S._oof(X[C].values, y, yr, S.hgb), S._oof(X[C + K].values, y, yr, S.hgb)
    top = y >= np.quantile(y, .9)
    out['use'] = {'precision_C': float(top[h0 >= np.quantile(h0, .9)].mean()), 'precision_C_K': float(top[h1 >= np.quantile(h1, .9)].mean()), 'base_rate': float(top.mean())}
    out['seconds'] = round(time.time() - t0)
    print('reading', out['reading'], out['use'], flush=True)
    json.dump(out, open(f"out/s80_lf{'_dry' if DRY else ''}.json", 'w'), indent=1)
