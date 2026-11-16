"""EXPLORATORY (after AQ, not declared): can the quiet-coordinate signal be amplified or read more clearly?
1. Ceiling: Terra and Aqua see the same box on the same day ~3 h apart. Correlation of their leftover cancelling
   disagreement (residual on Cs + 29) estimates the part of the leftover that belongs to the scene, not to noise.
2. Fixed index: the 16 AQ columns, rank-normalised within sample, summed with their discovery signs (no fitted weights).
3. Pooling curve: correlation between mean index and mean residual when passes are pooled in groups of k
   (random groups within region x season x year), and Terra+Aqua averaged on paired boxes.
Terra orig is the discovery sample; Aqua and Terra r1/n1 are not. Writes out/s55_amplify.json."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, re, numpy as np, pandas as pd, warnings
from scipy.stats import norm, spearmanr
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S, s50_sweep as W, s53_aq as A

SIGN = {f: (1 if f in ('k_g1_centroid_turn_mean', 'k_g3_unsigned_turn_variance', 'k_sdi', 'k_tex_contrast_fine') else -1) for f in A.BLOCK}
KS = [1, 2, 4, 8, 16, 32, 64]


def rank_norm(v):
    v = pd.Series(v); r = v.rank(pct=True) * len(v) / (len(v) + 1)
    return norm.ppf(r.fillna(0.5)).astype(float)


def box(fn):
    return re.search(r'Reflectance(\d{8})_(.*)\.jpe?g', fn).groups()


def pool_curve(idx, r, grp, rng, reps=20):
    out = {}
    for k in KS:
        cs = []
        for _ in range(reps):
            a, b = [], []
            for g in np.unique(grp):
                ii = rng.permutation(np.nonzero(grp == g)[0])
                for j in range(0, len(ii) - k + 1, k):
                    a.append(idx[ii[j:j + k]].mean()); b.append(r[ii[j:j + k]].mean())
            if len(a) >= 20: cs.append(np.corrcoef(a, b)[0, 1])
        if cs: out[k] = {'corr': float(np.mean(cs)), 'groups': len(a)}
    return out


if __name__ == '__main__':
    g0, X0 = S.scenes('orig'); ref = W.ref_windows(X0[X0.sat_aqua == 0].fn); K = g0['K']
    res = {}; rng = np.random.default_rng(A.SEED + 4242)
    for m in ('orig', 'r1', 'n1'):
        g, Xall = S.scenes(m); C = g['B'] + A.EX + K; per = {}
        for sat, tag in ((0, 'terra'), (1, 'aqua')):
            X = Xall[Xall.sat_aqua == sat].reset_index(drop=True)
            X = X.merge(W.window_feats(X.fn, ref), on='fn', how='left'); X['season'] = X.rs.str.split('_').str[1]
            y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
            p0 = S._oof(X[C].values.astype(float), y, yr, A.R10); r = y - p0
            idx = sum(SIGN[f] * rank_norm(X[f].values) for f in A.BLOCK) / np.sqrt(len(A.BLOCK))
            X['idx'] = idx
            p1 = S._oof(X[C + ['idx']].values.astype(float), y, yr, A.R10)
            p16 = S._oof(X[C + A.BLOCK].values.astype(float), y, yr, A.R10)
            r2c = S._r2(y, p0)
            d = {'n': int(len(X)), 'R2_C': float(r2c), 'resid_share_of_var': float(1 - r2c),
                 'gain_index_1col': float(S._r2(y, p1) - r2c), 'gain_block_16col': float(S._r2(y, p16) - r2c),
                 'corr_index_resid': float(np.corrcoef(idx, r)[0, 1]), 'spearman_index_resid': float(spearmanr(idx, r).statistic)}
            # year bootstrap of 1-col gain
            Y = np.unique(yr); bd = []
            for i in range(100):
                s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
                Xs = X.iloc[s]
                bd.append(S._r2(y[s], S._oof(Xs[C + ['idx']].values.astype(float), y[s], yr[s], A.R10)) - S._r2(y[s], S._oof(Xs[C].values.astype(float), y[s], yr[s], A.R10)))
            d['gain_index_ci95'] = [float(np.quantile(bd, .025)), float(np.quantile(bd, .975))]
            grp = (X.region + '_' + X.season + '_' + X.year.astype(str)).values
            d['pool'] = pool_curve(idx, r, grp, rng)
            per[tag] = (X.assign(r=r, key=[f"{a}|{b}" for a, b in map(box, X.fn)])[['key', 'r', 'idx', 'region', 'season', 'year']], d)
            print(m, tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k != 'pool'},
                  {k: round(v['corr'], 3) for k, v in d['pool'].items()}, flush=True)
            res[f'{m}_{tag}'] = d
        # ceiling from Terra-Aqua pairs
        P = per['terra'][0].merge(per['aqua'][0], on='key', suffixes=('_t', '_a'))
        ct = float(np.corrcoef(P.r_t, P.r_a)[0, 1])
        ia = float(np.corrcoef(P.idx_a, P.r_a)[0, 1]); it = float(np.corrcoef(P.idx_t, P.r_t)[0, 1])
        im = float(np.corrcoef((P.idx_t + P.idx_a) / 2, (P.r_t + P.r_a) / 2)[0, 1])
        ic = float(np.corrcoef(P.idx_a, P.r_t)[0, 1])
        Pg = (P.region_t + '_' + P.season_t + '_' + P.year_t.astype(str)).values
        pc = pool_curve(((P.idx_t + P.idx_a) / 2).values, ((P.r_t + P.r_a) / 2).values, Pg, rng)
        c = {'pairs': int(len(P)), 'corr_resid_terra_aqua': ct, 'corr_idx_terra_aqua': float(np.corrcoef(P.idx_t, P.idx_a)[0, 1]),
             'corr_index_resid_terra': it, 'corr_index_resid_aqua': ia, 'corr_index_aqua_vs_resid_terra': ic,
             'corr_meanindex_meanresid': im,
             'share_of_shared_variance_aqua': float(ia ** 2 / ct) if ct > 0 else None,
             'pool_paired_mean': pc}
        res[f'{m}_ceiling'] = c
        print(m, 'ceiling', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if k != 'pool_paired_mean'},
              {k: round(v['corr'], 3) for k, v in pc.items()}, flush=True)
    json.dump(res, open('out/s55_amplify.json', 'w'), indent=1)
