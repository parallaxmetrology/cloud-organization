"""Exploratory (external-review check, entry 36): can comparator misspecification alone produce the Terra-Aqua persistence
of the leftover? For each pass, a flexible map f (boosting, leave one year out) is fitted from (a) the covers only
[cimg, cfm, their product and variances, common fraction] or (b) every L1 comparator column, to the observed cancelling
disagreement. Simulated outcome: y_sim = f + e, with e drawn independently for Terra and Aqua (normal, SD of the observed
y - f). y_sim then goes through the same leftover pipeline as entries 16-27 (L1 = Cs + 29 + calm glint, ridge alpha 10,
leave one year out), and its Terra-Aqua leftover correlation is the persistence that misspecification alone produces.
20 noise draws per variant. Writes out/s94_misspec_sim.json."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
from multiprocessing import get_context
warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
import s36_seek as S, s53_aq as A, s68_cloudtype as C
from s60_persist_ladder import CG
COV = ['cimg', 'cfm', 'cimg_x_cfm', 'cimg_var', 'cfm_var', 'mcommon_frac']
ND = 20; G = {}


def init(d): G.update(d)


def fit_f(key):
    m, t, var = key
    X, y, yr, L1 = G[(m, t)]
    cols = COV if var == 'covers' else L1
    return key, S._oof(X[cols].values.astype(float), y, yr, S.hgb).tolist()


def leftover(key):
    m, var, i = key
    per = {}
    for t in ('t', 'a'):
        X, y, yr, L1 = G[(m, t)]
        f = np.array(G['f'][(m, t, var)])
        if var == 'observed': ys = y
        else:
            sd = np.std(y - f); ys = f + np.random.default_rng(20261108 + 1000 * i + (0 if t == 't' else 500) + hash(m) % 97).normal(0, sd, len(y))
        r = ys - S._oof(X[L1].values.astype(float), ys, yr, A.R10)
        per[t] = X[['date', 'region', 'year']].assign(r=r)
    p, lag, P = C.persist(per)
    return key, dict(persist=p, lag1=lag, cov=float(np.cov(P.r_t, P.r_a)[0, 1]))


if __name__ == '__main__':
    g0, _ = S.scenes('orig'); K = g0['K']; sh = {}
    for m in ('orig', 'r1', 'n1'):
        g, B = C.base(m)
        for t in ('t', 'a'):
            X = B[t]; y = (2 * np.minimum(X.FP, X.FN)).values; L1 = g['B'] + A.EX + K + CG
            sh[(m, t)] = (X, y, X.year.values, L1)
    with get_context('spawn').Pool(10, initializer=init, initargs=(sh,)) as p:
        fk = [(m, t, v) for m in ('orig', 'r1', 'n1') for t in ('t', 'a') for v in ('covers', 'L1')]
        sh['f'] = dict(p.map(fit_f, fk))
    for m in ('orig', 'r1', 'n1'):
        for t in ('t', 'a'): sh['f'][(m, t, 'observed')] = [0.0]
    with get_context('spawn').Pool(10, initializer=init, initargs=(sh,)) as p:
        keys = [(m, 'observed', 0) for m in ('orig', 'r1', 'n1')] + [(m, v, i) for m in ('orig', 'r1', 'n1') for v in ('covers', 'L1') for i in range(ND)]
        R = dict(p.map(leftover, keys))
    out = {}
    for m in ('orig', 'r1', 'n1'):
        o = {'observed': R[(m, 'observed', 0)]}
        for v in ('covers', 'L1'):
            ps = np.array([R[(m, v, i)]['persist'] for i in range(ND)]); cs = np.array([R[(m, v, i)]['cov'] for i in range(ND)])
            fr2 = {t: float(S._r2(sh[(m, t)][1], np.array(sh['f'][(m, t, v)]))) for t in ('t', 'a')}
            o[v] = dict(persist_mean=float(ps.mean()), persist_q=[float(np.quantile(ps, .025)), float(np.quantile(ps, .975))], cov_mean=float(cs.mean()), f_R2=fr2)
        out[m] = o
        print(m, 'observed', {k: round(v, 4) for k, v in o['observed'].items()}, '| covers-only map', round(o['covers']['persist_mean'], 3), [round(x, 3) for x in o['covers']['persist_q']],
              '| full-comparator map', round(o['L1']['persist_mean'], 3), [round(x, 3) for x in o['L1']['persist_q']], 'f R2', {v: {t: round(x, 3) for t, x in o[v]['f_R2'].items()} for v in ('covers', 'L1')}, flush=True)
    json.dump(out, open('out/s94_misspec_sim.json', 'w'), indent=1)
