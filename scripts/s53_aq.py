"""AQ (PROTOCOL_AQ.json): confirmation of the quiet-coordinate nominations on Aqua passes.
Usage: s53_aq.py run | dry   (dry = outcome replaced by noise, few draws; pipeline check only)"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S
import s50_sweep as W
from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import Ridge
STAGE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY = STAGE == 'dry'
SEED = 20261107
NB = {'ridge': 20, 'hgb': 10} if DRY else {'ridge': 500, 'hgb': 200}
NPERM = 10 if DRY else 200
NSHUF = 20 if DRY else 200
EX = ['cimg', 'cfm', 'cimg_x_cfm', 'cimg_var', 'cfm_var', 'mcommon_frac', 'glint25', 'glint40']
DROPPED6 = ['k_g1_centroid_turn_mean', 'k_g3_unsigned_turn_variance', 'k_gap_rv', 'k_rc_dr', 'k_sdi', 'k_tex_contrast_fine']
SPREAD10 = ['sp_k_delta_y', 'sp_k_edge_density', 'sp_k_gap_rv', 'sp_k_mu', 'sp_k_rc_dr', 'sp_k_rc_drc', 'sp_k_sdi', 'sp_k_tex_energy_fine', 'sp_k_tonal_mid', 'sp_k_x_p']
BLOCK = DROPPED6 + SPREAD10
AQ4 = DROPPED6 + ['sp_' + c for c in DROPPED6]
R10 = lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10))
G = {}


def _init(d): G.update(d)


def model(name, key=None):
    if name == 'hgb': return S.hgb
    return R10 if (key and G.get('fixed', {}).get(key)) else S.ridge


def _boot(args):
    i, key, mname = args
    X0, X1, y, yr = G[key]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + (0 if mname == 'ridge' else 5000) + i)
    Y = np.unique(yr); s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    m = model(mname, key)
    return S._r2(y[s], S._oof(X1[s], y[s], yr[s], m)) - S._r2(y[s], S._oof(X0[s], y[s], yr[s], m))


def _cperm(args):
    i, key = args
    X0, Fk, Ek, y, yr, r2c = G[key + '|perm']
    rng = np.random.default_rng(SEED + 900000 + 10000 * G['keys'].index(key) + i)
    Ep = Ek.copy()
    for t in np.unique(yr):
        ii = np.nonzero(yr == t)[0]; Ep[ii] = Ek[rng.permutation(ii)]
    return S._r2(y, S._oof(np.hstack([X0, Fk + Ep]), y, yr, model('ridge', key))) - r2c


def sign_share(X, r, pairs, C):
    same = []
    for p in pairs.itertuples():
        if p.cell not in C or p.feature not in X.columns: continue
        v = X[p.feature].values; ok = C[p.cell] & np.isfinite(v)
        if ok.sum() < 40: continue
        same.append(np.sign(spearmanr(v[ok], r[ok]).statistic) == np.sign(p.disc))
    return float(np.mean(same)) if same else np.nan, len(same)


if __name__ == '__main__':
    t0 = time.time(); out = {'stage': STAGE}
    R = pd.read_csv('out/s51_replicate.csv')
    pairs = R.pivot_table(index=['feature', 'cell'], columns='sample', values='rep_rho').dropna().reset_index()
    pairs['disc'] = pairs.set_index(['feature', 'cell']).index.map(R.groupby(['feature', 'cell']).disc_rho.first())
    out['n_pairs'] = int(len(pairs))
    g0, X0 = S.scenes('orig'); ref = W.ref_windows(X0[X0.sat_aqua == 0].fn); K = g0['K']
    data = {}
    for m in ('orig', 'r1', 'n1'):
        g, X = S.scenes(m); X = X[X.sat_aqua == 1].reset_index(drop=True)
        X = X.merge(W.window_feats(X.fn, ref), on='fn', how='left'); X['season'] = X.rs.str.split('_').str[1]
        X['y'] = 2 * np.minimum(X.FP, X.FN)
        if DRY: X['y'] = np.random.default_rng({'orig': 1, 'r1': 2, 'n1': 3}[m]).normal(size=len(X))
        data[m] = (X, g['B'] + EX + K)
        out[f'n_{m}'] = {'rows': int(len(X)), 'years': int(X.year.nunique()), 'block_missing_share': float(X[BLOCK].isna().any(axis=1).mean())}
    print('assembled', {k: v for k, v in out.items() if k.startswith('n_')}, round(time.time() - t0), flush=True)

    # ---- AQ1, AQ4 (+ AQ3 point gains) ----
    sets = {}
    for m, (X, C) in data.items():
        sets[f'AQ1_{m}'] = (X, C, BLOCK); sets[f'AQ4_{m}'] = (X, C, AQ4)
    shared = {'keys': list(sets), 'fixed': {}}; res = {}
    from sklearn.linear_model import LinearRegression
    for key, (X, C, ADD) in sets.items():
        y, yr = X.y.values, X.year.values
        X0, X1 = X[C].values.astype(float), X[C + ADD].values.astype(float)
        r = {'n': int(len(X))}
        p0 = S._oof(X0, y, yr, S.ridge); r2c = S._r2(y, p0)
        fixed = r2c < 0; shared['fixed'][key] = bool(fixed); r['ridge_rule'] = 'fixed penalty 10' if fixed else 'GCV'
        G['fixed'] = shared['fixed']
        for mn in ('ridge', 'hgb'):
            mf = model(mn, key)
            a0, a1 = S._oof(X0, y, yr, mf), S._oof(X1, y, yr, mf)
            r[mn] = {'R2_C': float(S._r2(y, a0)), 'dR2': float(S._r2(y, a1) - S._r2(y, a0))}
        A_ = np.where(np.isfinite(X[ADD].values), X[ADD].values, np.nanmedian(X[ADD].values, 0))
        C_ = np.where(np.isfinite(X0), X0, np.nanmedian(X0, 0))
        Fk = LinearRegression().fit(C_, A_).predict(C_)
        shared[key] = (X0, X1, y, yr); shared[key + '|perm'] = (X0, Fk, A_ - Fk, y, yr, r['ridge']['R2_C'])
        res[key] = r
        print('point', key, r['ridge_rule'], {mn: round(r[mn]['dR2'], 4) for mn in ('ridge', 'hgb')}, round(time.time() - t0), flush=True)
    jobs_b = [(i, k, mn) for k in sets for mn in ('ridge', 'hgb') for i in range(NB[mn])]
    jobs_p = [(i, k) for k in sets for i in range(NPERM)]
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        bd = pool.map(_boot, jobs_b, chunksize=2); pdr = pool.map(_cperm, jobs_p, chunksize=2)
    print('bootstrap done', round(time.time() - t0), flush=True)
    for key in sets:
        r = res[key]
        for mn in ('ridge', 'hgb'):
            d = np.array([v for (i, k, mm), v in zip(jobs_b, bd) if k == key and mm == mn])
            r[mn].update(draws=len(d), ci95=[float(np.quantile(d, .025)), float(np.quantile(d, .975))], lower_bonferroni=float(np.quantile(d, .0125)))
        nul = np.array([v for (i, k), v in zip(jobs_p, pdr) if k == key])
        r['ridge']['cond_perm'] = {'draws': len(nul), 'null_q95': float(np.quantile(nul, .95)), 'p': float((1 + np.sum(nul >= r['ridge']['dR2'])) / (1 + len(nul)))}
        r['passes'] = bool(any(r[mn]['dR2'] > 0 and r[mn]['lower_bonferroni'] > 0 for mn in ('ridge', 'hgb')))

    # ---- AQ2 sign agreement, AQ3 regime split, use readout ----
    rng = np.random.default_rng(SEED + 55)
    for m, (X, C) in data.items():
        y, yr = X.y.values, X.year.values
        r = y - S._oof(X[C].values.astype(float), y, yr, R10)
        Cc = W.cells(X)
        share, n = sign_share(X, r, pairs, Cc)
        null = []
        for _ in range(NSHUF):
            null.append(sign_share(X, W.shuffled(r, yr), pairs, Cc)[0])
        q99 = float(np.quantile(null, .99))
        res[f'AQ2_{m}'] = {'share_same_sign': share, 'pairs_tested': n, 'null_mean': float(np.mean(null)), 'null_q99': q99, 'passes': bool(share >= 0.75 and share > q99)}
        reg = Cc['cover_high'] | Cc['glint_low']
        for tag, sel in (('in_regime', reg), ('outside', ~reg)):
            Xs = X[sel].reset_index(drop=True); ys, yrs = Xs.y.values, Xs.year.values
            res[f'AQ3_{m}_{tag}'] = {'n': int(sel.sum()), 'ridge_dR2': float(S._r2(ys, S._oof(Xs[C + BLOCK].values, ys, yrs, R10)) - S._r2(ys, S._oof(Xs[C].values, ys, yrs, R10)))}
        top = y >= np.quantile(y, .9); prec = lambda p, mk: float(top[mk][p[mk] >= np.quantile(p[mk], .9)].mean())
        h0, h1 = S._oof(X[C].values, y, yr, S.hgb), S._oof(X[C + BLOCK].values, y, yr, S.hgb)
        allm = np.ones(len(y), bool)
        res[f'USE_{m}'] = {'precision_Cs29': prec(h0, allm), 'precision_Cs29_block': prec(h1, allm), 'regime_precision_Cs29': prec(h0, reg), 'regime_precision_Cs29_block': prec(h1, reg)}
        print('AQ2/3/use', m, res[f'AQ2_{m}'], round(time.time() - t0), flush=True)

    a1 = [m for m in data if res[f'AQ1_{m}']['passes']]; a2 = [m for m in data if res[f'AQ2_{m}']['passes']]
    both = [m for m in data if m in a1 and m in a2]
    out['reading'] = ('QUIET_COORDINATES_CONFIRMED (replicated)' if len(both) == 3 else
                      'QUIET_COORDINATES_CONFIRMED' if len(both) >= 2 else
                      'DIRECTION_CONFIRMED_ONLY' if len(a2) >= 2 else 'NOT_CONFIRMED_IN_TESTED_SCOPE')
    out['AQ1_passing'] = a1; out['AQ2_passing'] = a2
    out.update(res)
    json.dump(out, open('out/s53_aq_dry.json' if DRY else 'out/s53_aq.json', 'w'), indent=1)
    print('READING', out['reading'], round(time.time() - t0), flush=True)
