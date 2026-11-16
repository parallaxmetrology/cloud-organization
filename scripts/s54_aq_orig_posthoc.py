"""POST HOC (after the frozen AQ run): orig-sample AQ1 with fixed ridge penalty 10, point gain plus a 200-draw year bootstrap.
Reason: GCV ridge gave point 0.052 with a bootstrap lower bound below 0 (leverage pattern seen in entry 13). Not part of the declared reading."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np
sys.path.insert(0, 'scripts')
import s36_seek as S, s50_sweep as W, s53_aq as A
g0, X0 = S.scenes('orig'); ref = W.ref_windows(X0[X0.sat_aqua == 0].fn)
out = {}
for m in ('orig', 'r1', 'n1'):
    g, X = S.scenes(m); X = X[X.sat_aqua == 1].reset_index(drop=True)
    X = X.merge(W.window_feats(X.fn, ref), on='fn', how='left')
    y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
    C = g['B'] + A.EX + g0['K']
    X0m, X1m = X[C].values.astype(float), X[C + A.BLOCK].values.astype(float)
    pt = S._r2(y, S._oof(X1m, y, yr, A.R10)) - S._r2(y, S._oof(X0m, y, yr, A.R10))
    rng = np.random.default_rng(A.SEED + 777); Y = np.unique(yr); d = []
    for i in range(200):
        s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
        d.append(S._r2(y[s], S._oof(X1m[s], y[s], yr[s], A.R10)) - S._r2(y[s], S._oof(X0m[s], y[s], yr[s], A.R10)))
    out[m] = {'dR2_fixed10': float(pt), 'ci95': [float(np.quantile(d, .025)), float(np.quantile(d, .975))], 'q0125': float(np.quantile(d, .0125))}
    print(m, out[m], flush=True)
json.dump(out, open('out/s54_aq_posthoc.json', 'w'), indent=1)
