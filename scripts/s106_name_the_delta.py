"""NAME (PROTOCOL_NAME.json, entry 40): how much of the embedding's extra prediction can named measures reproduce, and
which ones?
Target delta: per scene, out-of-fold P1 prediction with DINOv2 minus without (comparator C0 + image-mask metrics CONV),
ridge, leave one year out, fitted separately in each sample (rows of entry 39).
Stage 1 (reproduction): R2 of delta predicted out of fold (leave one year out, ridge) from each named block alone and
all named blocks together; ceiling: from the embedding itself.
Stage 2 (attribution on the outcome): the embedding's gain beyond C0+CONV, and how much of it each named block absorbs
when added to C0+CONV; Shapley split of the absorbed gain over the named blocks (64 subsets).
Stage 3 (descriptive): Spearman of delta with every named variable; sign agreement across samples.
Usage: s106_name_the_delta.py dry | run.  Writes out/s106_name.json (or _dry), out/s106_log.txt."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, itertools, numpy as np, pandas as pd, warnings
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
STAGE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY = STAGE == 'dry'; SEED = 20261113; NB = 12 if DRY else 200; NNULL = 8 if DRY else 20
import s36_seek as S
NAMED = ['K', 'CONVM', 'CP', 'HIGH', 'GEOM', 'SPL']


def build():
    sys.argv = ['s105', 'a1']          # s105 helpers with the amended splines
    import s105_emb3_test as T5
    import s98_emb_test as E
    T98 = E.build(); import s101_emb2_test as T1
    out = {}
    for m in ('orig', 'r1', 'n1'):
        b, y, yr, arms, gd, X = T98[f'P1_{m}']
        e = np.load(f'out/emb2_{m}.npz'); nt = pd.Series(e['n_tiles'], index=e['fn'])
        ok = X.fn_img.map(nt).fillna(0).ge(4).values               # same rows as entries 38-39
        X = X[ok].reset_index(drop=True); b = {k: v[ok] for k, v in b.items()}; y = y[ok]; yr = yr[ok]
        X = (X.merge(pd.read_csv(f'out/mod08_{m}.csv'), on=['date', 'region'], how='left')
              .merge(pd.read_csv(f'out/geom_{m}.csv'), on=['date', 'region'], how='left')
              .merge(pd.read_csv(f'out/convm_{m}.csv'), on=['date', 'region'], how='left'))
        bl = {'C0': b['C0'], 'CONV': b['CONV'], 'E': b['E'], 'K': b['K'], 'CONVM': X[T5.CONVM].values.astype(float),
              'CP': np.hstack([X[T1.MP3].values.astype(float), b['MP']]), 'HIGH': X[T5.HIGH].values.astype(float),
              'GEOM': T5.geom_block(X), 'SPL': T5.splines(X)}
        names = {'K': [c for c in X.columns if c.startswith('k_')][:b['K'].shape[1]], 'CONVM': T5.CONVM,
                 'CP': T1.MP3 + E.MPV, 'HIGH': T5.HIGH, 'GEOM': T5.GEOM_T}
        out[m] = (bl, y, yr, X, names)
    return out


def oof(Z, y, yr): return S._oof(Z, y, yr, S.ridge)


def r2(y, p): return S._r2(y, p)


def job(args):
    key, Z, y, yr = args
    return key, oof(Z, y, yr)


def stage1_targets(T):
    """delta per sample (needs OOF predictions with and without E)."""
    jobs = []
    for m, (bl, y, yr, X, nm) in T.items():
        base = np.hstack([bl['C0'], bl['CONV']])
        jobs += [((m, 'p0'), base, y, yr), ((m, 'p1'), np.hstack([base, bl['E']]), y, yr)]
    with ProcessPoolExecutor(10) as ex: P = dict(ex.map(job, jobs))
    return {m: P[(m, 'p1')] - P[(m, 'p0')] for m in T}


def stage1(T, D, rows=None):
    """R2 of delta from each named block alone, all named, and the embedding (ceiling); rows = optional resample."""
    jobs = []
    for m, (bl, y, yr, X, nm) in T.items():
        s = np.arange(len(y)) if rows is None else rows[m]
        d = D[m][s]; Y = yr[s]
        for nmk in NAMED + ['ALLNAMED', 'E', 'C0CONV']:
            Z = (np.hstack([bl[k] for k in NAMED]) if nmk == 'ALLNAMED' else np.hstack([bl['C0'], bl['CONV']]) if nmk == 'C0CONV' else bl[nmk])[s]
            jobs.append(((m, nmk), Z, d, Y))
    with ProcessPoolExecutor(10) as ex: P = dict(ex.map(job, jobs))
    out = {}
    for m in T:
        s = np.arange(len(T[m][1])) if rows is None else rows[m]
        out[m] = {k: r2(D[m][s], P[(m, k)]) for k in NAMED + ['ALLNAMED', 'E', 'C0CONV']}
    return out


def stage2(T):
    """Outcome R2 for C0+CONV+S and C0+CONV+S+E for every subset S of the named blocks; Shapley split of absorption."""
    subsets = [c for r in range(len(NAMED) + 1) for c in itertools.combinations(NAMED, r)]
    jobs = []
    for m, (bl, y, yr, X, nm) in T.items():
        for S_ in subsets:
            Z = np.hstack([bl['C0'], bl['CONV']] + [bl[k] for k in S_])
            jobs += [((m, S_, 0), Z, y, yr), ((m, S_, 1), np.hstack([Z, bl['E']]), y, yr)]
    with ProcessPoolExecutor(10) as ex: P = dict(ex.map(job, jobs))
    out = {}
    for m, (bl, y, yr, X, nm) in T.items():
        g = {S_: r2(y, P[(m, S_, 1)]) - r2(y, P[(m, S_, 0)]) for S_ in subsets}   # embedding gain beyond C0+CONV+S
        absorb = lambda S_: g[()] - g[S_]
        n = len(NAMED); fact = np.math.factorial if hasattr(np, 'math') else __import__('math').factorial
        import math
        sh = {}
        for k in NAMED:
            v = 0.0
            for S_ in subsets:
                if k in S_: continue
                w = math.factorial(len(S_)) * math.factorial(n - len(S_) - 1) / math.factorial(n)
                v += w * (absorb(tuple(sorted(S_ + (k,), key=NAMED.index))) - absorb(S_))
            sh[k] = v
        alone = {k: absorb((k,)) for k in NAMED}
        out[m] = {'g_E_over_CONV': g[()], 'g_E_over_CONV_ALLNAMED': g[tuple(NAMED)], 'absorbed_all': absorb(tuple(NAMED)),
                  'share_absorbed': absorb(tuple(NAMED)) / g[()], 'absorbed_alone': alone, 'shapley': sh}
    return out


def stage3(T, D):
    out = {}
    for m, (bl, y, yr, X, nm) in T.items():
        d = pd.Series(D[m]); rho = {}
        for blk, cols in nm.items():
            for c in cols:
                if c in X.columns: rho[f'{blk}:{c}'] = float(d.corr(X[c].reset_index(drop=True), method='spearman'))
        out[m] = rho
    keys = set.intersection(*[set(v) for v in out.values()])
    table = sorted(((k, [out[m][k] for m in T]) for k in keys), key=lambda kv: -np.nanmean(np.abs(kv[1])))
    return {'per_sample': out, 'top20': [(k, v, bool(np.all(np.sign(v) == np.sign(v[0])))) for k, v in table[:20]]}


if __name__ == '__main__':
    t0 = time.time(); T = build(); log = open(f"out/s106_log{'_dry' if DRY else ''}.txt", 'w')
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
    if DRY:
        T = {m: (bl, np.random.default_rng(len(m) + 13).normal(size=len(y)), yr, X, nm) for m, (bl, y, yr, X, nm) in T.items()}
    for m, (bl, y, yr, X, nm) in T.items(): say('rows', m, len(y), {k: v.shape[1] for k, v in bl.items()}, 'nan', {k: round(float(np.isnan(v).mean()), 3) for k, v in bl.items()})
    D = stage1_targets(T); say('delta sd', {m: round(float(D[m].std()), 4) for m in D})
    s1 = stage1(T, D); say('stage1', json.dumps(s1))
    # year-block bootstrap of stage 1 (delta fixed; second stage refit on resampled years)
    draws = []
    for i in range(NB):
        rows = {}
        for m, (bl, y, yr, X, nm) in T.items():
            rng = np.random.default_rng(SEED + 1000 * ['orig', 'r1', 'n1'].index(m) + i); Y = np.unique(yr)
            rows[m] = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
        draws.append(stage1(T, D, rows))
    ci = {m: {k: [float(np.quantile([d[m][k] for d in draws], q)) for q in (.025, .975)] for k in s1[m]} for m in s1}
    # calibrated null: the same procedure on NNULL noise outcomes (any fitted embedding direction is partly named,
    # because the named blocks share variance with the embedding; found in the first dry run, out/s106_log_dry_v1.txt)
    nulls = []
    for j in range(NNULL):
        Tn = {m: (bl, np.random.default_rng(SEED + 500 + 37 * j + ['orig', 'r1', 'n1'].index(m)).normal(size=len(y)), yr, X, nm) for m, (bl, y, yr, X, nm) in T.items()}
        nulls.append(stage1(Tn, stage1_targets(Tn)))
    q = lambda m, k, f, qq: float(np.quantile([f(n[m]) for n in nulls], qq))
    allv = lambda r: r['ALLNAMED']; dif = lambda r: r['K'] - r['CONVM']
    null = {m: {'ALLNAMED_q95': q(m, 'ALLNAMED', allv, .95), 'ALLNAMED_mean': float(np.mean([allv(n[m]) for n in nulls])),
                'KminusCONVM_q05': q(m, None, dif, .05), 'KminusCONVM_q95': q(m, None, dif, .95), 'KminusCONVM_mean': float(np.mean([dif(n[m]) for n in nulls])),
                'blocks_mean': {k: float(np.mean([n[m][k] for n in nulls])) for k in s1[m]}} for m in s1}
    above = lambda m: s1[m]['ALLNAMED'] > null[m]['ALLNAMED_q95']
    read = {'N1_REPRODUCTION': ('NAMED_REPRODUCE_MOST' if sum(s1[m]['ALLNAMED'] >= 0.5 and above(m) for m in s1) >= 2 else
                                'NAMED_REPRODUCE_PART' if sum(s1[m]['ALLNAMED'] >= 0.2 and above(m) for m in s1) >= 2 else 'NAMED_REPRODUCE_LITTLE'),
            'N2_KERNEL_VS_METRICS': ('KERNEL_NAMES_MORE' if sum(dif(s1[m]) > 0 and dif(s1[m]) > null[m]['KminusCONVM_q95'] for m in s1) >= 2 else
                                     'METRICS_NAME_MORE' if sum(dif(s1[m]) < 0 and dif(s1[m]) < null[m]['KminusCONVM_q05'] for m in s1) >= 2 else 'NO_CLEAR_DIFFERENCE')}
    say('READINGS', read)
    out = {'stage': STAGE, 'stage1': s1, 'stage1_ci95': ci, 'null': null, 'readings': read}
    if not DRY:
        out['stage2'] = stage2(T); say('stage2', json.dumps(out['stage2'], default=float))
        out['stage3'] = stage3(T, D); say('stage3 top', json.dumps(out['stage3']['top20'][:12], default=float))
        for m in D: pd.DataFrame({'fn_img': T[m][3].fn_img, 'delta': D[m]}).to_csv(f'out/s106_delta_{m}.csv', index=False)
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open(f"out/s106_name{'_dry' if DRY else ''}.json", 'w'), indent=1, default=float)
