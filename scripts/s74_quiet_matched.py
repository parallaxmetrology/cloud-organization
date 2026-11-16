"""EXPLORATORY (follows s70 and the document audit): do the quiet coordinates read the resolution component?
The AQ confirmation (s53, frozen) found a small gain of the quiet-coordinate block (AQ1: 6 dropped coordinates + 10 window
spreads) on the Aqua cancelling disagreement. Entry 24 showed that smoothing the image mask towards the MODIS scale halves
the cancelling disagreement on each pass (the pass-specific resolution component). If the quiet gain reads that component,
it should shrink on the resolution-matched outcome and appear on the removed part.
Aqua passes, r1 and new regions, same design as AQ1 (comparator g['B'] + EX + 29 kernel coordinates, ridge with GCV, leave
one year out), for outcomes:
  s1            stored outcome (reproduces AQ1)
  s3..s25       outcome with the image mask smoothed s x s px before comparison (s70), cover terms recomputed
  res_s9, res_s15   the removed part: stored outcome minus the s9 / s15 matched outcome
Year-block bootstrap (200) of the ridge gain; AQ2-style sign agreement of the 69 replicated pairs with the leftover.
Also Terra passes (the SK2c discovery pass). Writes out/s74_quiet_matched.json, out/s74_log.txt."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S, s50_sweep as W
from s53_aq import EX, BLOCK, sign_share
SC = (1, 3, 5, 9, 15, 25)
NB = 200; SEED = 20261102
G = {}


def _init(d): G.update(d)


def _boot(args):
    i, key = args
    X0, X1, y, yr = G[key]
    rng = np.random.default_rng(SEED + 1000 * G['keys'].index(key) + i)
    Y = np.unique(yr); s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    return S._r2(y[s], S._oof(X1[s], y[s], yr[s], S.ridge)) - S._r2(y[s], S._oof(X0[s], y[s], yr[s], S.ridge))


if __name__ == '__main__':
    log = open('out/s74_log.txt', 'w')
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
    R = pd.read_csv('out/s51_replicate.csv')
    pairs = R.pivot_table(index=['feature', 'cell'], columns='sample', values='rep_rho').dropna().reset_index()
    pairs['disc'] = pairs.set_index(['feature', 'cell']).index.map(R.groupby(['feature', 'cell']).disc_rho.first())
    g0, X0 = S.scenes('orig'); ref = W.ref_windows(X0[X0.sat_aqua == 0].fn); K = g0['K']
    sets, meta = {}, {}
    for m in ('r1', 'n1'):
        g, Xa = S.scenes(m); Rs = pd.read_csv(f'out/s70_res_{m}.csv'); Rs = Rs[Rs['error'].isna()] if 'error' in Rs else Rs
        C = g['B'] + EX + K
        for sat, p in ((1, 'a'), (0, 't')):
            X = Xa[Xa.sat_aqua == sat].reset_index(drop=True)
            X = X.merge(W.window_feats(X.fn, ref), on='fn', how='left'); X['season'] = X.rs.str.split('_').str[1]
            X = X.merge(Rs[['date', 'region'] + [c for c in Rs.columns if c.endswith(f'_{p}')]], on=['date', 'region']).reset_index(drop=True)
            y1 = (2 * np.minimum(X[f'mFP1_{p}'], X[f'mFN1_{p}'])).values
            meta[f'{m}_{p}_check'] = float(np.abs(X[f'mFP1_{p}'] - X.FP).max())
            for k in SC:
                Xk = X.copy()
                if k > 1:
                    Xk['cimg'] = X[f'mcimg{k}_{p}']; Xk['cimg_x_cfm'] = Xk.cimg * Xk.cfm; Xk['cimg_var'] = Xk.cimg * (1 - Xk.cimg)
                yk = (2 * np.minimum(X[f'mFP{k}_{p}'], X[f'mFN{k}_{p}'])).values
                sets[f'{m}_{p}_s{k}'] = (Xk, C, yk)
                if k in (9, 15): sets[f'{m}_{p}_res_s{k}'] = (X, C, y1 - yk)
    shared = {'keys': list(sets)}; res = {'meta': meta}
    for key, (X, C, y) in sets.items():
        yr = X.year.values
        A0, A1 = X[C].values.astype(float), X[C + BLOCK].values.astype(float)
        p0 = S._oof(A0, y, yr, S.ridge); r2c = S._r2(y, p0)
        d = S._r2(y, S._oof(A1, y, yr, S.ridge)) - r2c
        shared[key] = (A0, A1, y, yr)
        r = {'n': int(len(y)), 'meanD': float(y.mean()), 'R2_C': float(r2c), 'dR2': float(d), 'rel_gain': float(d / max(1 - r2c, 1e-9))}
        if '_a_' in key:
            share, n = sign_share(X, y - p0, pairs, W.cells(X)); r['sign_share'] = share; r['pairs'] = n
        res[key] = r
        say('point', key, {a: round(b, 4) if isinstance(b, float) else b for a, b in r.items()})
    jobs = [(i, k) for k in sets for i in range(NB)]
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        bd = pool.map(_boot, jobs, chunksize=4)
    for key in sets:
        v = np.array([x for (i, k), x in zip(jobs, bd) if k == key])
        res[key]['ci95'] = [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
        say('ci', key, round(res[key]['dR2'], 4), [round(x, 4) for x in res[key]['ci95']])
    say('checks (max |mFP1 - FP|)', meta)
    json.dump(res, open('out/s74_quiet_matched.json', 'w'), indent=1); log.close()
