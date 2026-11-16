"""SK2 (PROTOCOL_SEEK2.json): is disagreement a mixture? Usage: s39_sk2.py run|dry
Uses per-window readings from s38 (out/windows_sk2), the SK1 assembly (s36_seek.scenes) and the s11 models."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from scipy import stats
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S
STAGE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY = STAGE == 'dry'
SEED = 20261102
NB = {'ridge': 20, 'hgb': 10} if DRY else {'ridge': 500, 'hgb': 200}
NPERM = 10 if DRY else 200
EXTRA = ['cimg', 'cfm', 'cimg_x_cfm', 'cimg_var', 'cfm_var', 'mcommon_frac', 'glint25', 'glint40']
MODELS = {'ridge': S.ridge, 'hgb': S.hgb}


def iqr(a): return np.nanpercentile(a, 75, axis=0) - np.nanpercentile(a, 25, axis=0)


def mix(Z):
    """mean pairwise distance between windows (rows of Z), ignoring missing entries per pair, scaled to full dimension"""
    n, d = Z.shape; out = []
    for i in range(n):
        for j in range(i + 1, n):
            m = np.isfinite(Z[i]) & np.isfinite(Z[j])
            if m.sum() >= d // 2: out.append(np.sqrt(np.sum((Z[i, m] - Z[j, m]) ** 2) * d / m.sum()))
    return float(np.mean(out)) if out else np.nan


def load_windows(fns, K):
    raw = {}
    for fn in fns:
        z = np.load(f"out/windows_sk2/{fn.replace('/', '__')}.npz")
        if 'error' in z: continue
        kc = list(z['kcols']); ki = [kc.index(k[2:]) for k in K]
        raw[fn] = (z['K'][:, ki], np.hstack([z['M'], z['T']]))
    return raw


def features(raw, K, ref):
    (kmed, kiqr), (mmed, miqr) = ref
    CS = [f'w_{c}' for c in ('cf_w iorg scai cop open_sky num_obj mean_len max_len mean_ecc orientation fractal_dim spec_slope spec_aniso spec_len_median cfw grey_mean grey_sd').split()]
    rows = []
    for fn, (Kw, Mw) in raw.items():
        r = {'fn': fn}
        for c, v in zip(K, iqr(Kw)): r['sp_' + c] = v
        for c, v in zip(CS, iqr(Mw)): r['sp_' + c] = v
        r['k_mix'] = mix((Kw - kmed) / kiqr); r['m_mix'] = mix((Mw - mmed) / miqr)
        rows.append(r)
    return pd.DataFrame(rows), ['sp_' + c for c in K], ['sp_' + c for c in CS]


G = {}


def _init(d): G.update(d)


def _boot(args):
    i, key, mname = args
    X0, X1, y, yr = G[key]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + (0 if mname == 'ridge' else 5000) + i)
    Y = np.unique(yr); s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    ys, ts = y[s], yr[s]
    return S._r2(ys, S._oof(X1[s], ys, ts, MODELS[mname])) - S._r2(ys, S._oof(X0[s], ys, ts, MODELS[mname]))


def _cperm(args):
    i, key = args
    X0, Fk, Ek, y, yr, r2c = G[key]
    rng = np.random.default_rng(SEED + 900000 + 10000 * G['keys'].index(key) + i)
    Ep = Ek.copy()
    for t in np.unique(yr):
        ii = np.nonzero(yr == t)[0]; Ep[ii] = Ek[rng.permutation(ii)]
    return S._r2(y, S._oof(np.hstack([X0, Fk + Ep]), y, yr, MODELS['ridge'])) - r2c


def boot_rho(a, b, yr, seed):
    rng = np.random.default_rng(seed); Y = np.unique(yr); bs = []
    for _ in range(2000):
        s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))]); bs.append(stats.spearmanr(a[s], b[s]).statistic)
    return [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


if __name__ == '__main__':
    t0 = time.time(); out = {'stage': STAGE}
    from sklearn.impute import SimpleImputer
    g0, S0 = S.scenes('orig'); K = g0['K']
    L = pd.read_csv('out/scene_disagreement.csv')[['fn', 'n_class', 'iou_mean']]
    Lb = g0['F'].merge(L, on='fn'); Lb = Lb[(Lb.n_class >= 3) & Lb.iou_mean.notna() & Lb.fn.str.contains('_Terra/')].reset_index(drop=True)
    Lb['dis'] = 1 - Lb.iou_mean
    # standardisation for the mixture index: pooled windows of the SFFG 2007-2017 Terra scenes (images only)
    raw0 = load_windows(sorted(set(S0.loc[S0.sat_aqua == 0, 'fn']) | set(Lb.fn)), K)
    Kall = np.vstack([v[0] for v in raw0.values()]); Mall = np.vstack([v[1] for v in raw0.values()])
    ref = ((np.nanmedian(Kall, 0), iqr(Kall) + 1e-12), (np.nanmedian(Mall, 0), iqr(Mall) + 1e-12))
    data = {}
    for mode in ('orig', 'r1', 'n1'):
        gm, X = (g0, S0) if mode == 'orig' else S.scenes(mode)
        X = X[X.sat_aqua == 0].reset_index(drop=True)
        Fw, KS, CSP = features(raw0 if mode == 'orig' else load_windows(X.fn, K), K, ref)
        X = X.merge(Fw, on='fn').reset_index(drop=True)
        X['D_cancel'] = 2 * np.minimum(X.FP, X.FN)
        if DRY: X['D_cancel'] = np.random.default_rng(1).normal(size=len(X))
        C = gm['B'] + EXTRA + K + CSP + ['m_mix']
        data[mode] = (X, C, KS + ['k_mix'], gm['B'] + EXTRA)
        out[f'n_{mode}'] = {'rows': int(len(X)), 'years': int(X.year.nunique())}
    Fl, _, _ = features(raw0, K, ref)
    Lb = Lb.merge(Fl, on='fn').reset_index(drop=True)
    if DRY: Lb['dis'] = np.random.default_rng(2).normal(size=len(Lb))
    CL = g0['B'] + ['n_class'] + K + CSP + ['m_mix']
    out['n_labelled_terra'] = int(len(Lb))
    print('assembled', {k: v for k, v in out.items() if k.startswith('n_')}, round(time.time() - t0), flush=True)

    # ---- tests: SK2a (mixture over full comparator, D_cancel), SK2b (mixture, human disagreement), SK2c (kernel medians over Cs, D_cancel) ----
    sets = {}
    for mode, (X, C, ADD, Cs) in data.items():
        sets[f'SK2a_{mode}'] = (X, C, ADD, 'D_cancel')
        sets[f'SK2c_{mode}'] = (X, Cs, K, 'D_cancel')
    sets['SK2b_orig'] = (Lb, CL, KS + ['k_mix'], 'dis')
    shared = {'keys': []}; jobs_b, jobs_p = [], []; res = {}
    for key, (X, C, ADD, yname) in sets.items():
        y, yr = X[yname].values, X.year.values
        X0 = X[C].values.astype(float); X1 = np.hstack([X0, X[ADD].values.astype(float)])
        r = {'n': int(len(X)), 'outcome': yname}
        for m, mk in MODELS.items():
            p0, p1 = S._oof(X0, y, yr, mk), S._oof(X1, y, yr, mk)
            r[m] = {'R2_C': float(S._r2(y, p0)), 'dR2': float(S._r2(y, p1) - S._r2(y, p0))}
            r['_p0_' + m], r['_p1_' + m] = p0, p1
        res[key] = r; shared['keys'].append(key); shared[key] = (X0, X1, y, yr)
        for m in MODELS: jobs_b += [(i, key, m) for i in range(NB[m])]
        if key.startswith(('SK2a', 'SK2b')):
            A_ = SimpleImputer(strategy='median').fit_transform(X[ADD].values.astype(float))
            Fk = np.column_stack([S.ridge().fit(X0, A_[:, j]).predict(X0) for j in range(A_.shape[1])])
            pk = 'perm_' + key; shared['keys'].append(pk); shared[pk] = (X0, Fk, A_ - Fk, y, yr, r['ridge']['R2_C'])
            jobs_p += [(i, pk) for i in range(NPERM)]
        print('point', key, {m: round(r[m]['dR2'], 4) for m in MODELS}, round(time.time() - t0), flush=True)
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        B_ = pool.map(_boot, jobs_b, chunksize=2); print('bootstrap done', round(time.time() - t0), flush=True)
        P_ = pool.map(_cperm, jobs_p, chunksize=2)
    bt, pt = {}, {}
    for (i, key, m), v in zip(jobs_b, B_): bt.setdefault((key, m), []).append(v)
    for (i, key), v in zip(jobs_p, P_): pt.setdefault(key, []).append(v)
    for key, r in res.items():
        X, C, ADD, yname = sets[key]; y, yr = X[yname].values, X.year.values
        for m in MODELS:
            b = np.array(bt[(key, m)])
            r[m].update(draws=len(b), ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))], lower_bonferroni=float(np.quantile(b, .0125)))
        r['passes'] = any(r[m]['dR2'] > 0 and r[m]['lower_bonferroni'] > 0 for m in MODELS)
        if 'perm_' + key in pt:
            nl = np.array(pt['perm_' + key]); r['ridge']['cond_perm'] = dict(draws=len(nl), null_q95=float(np.quantile(nl, .95)),
                                                                             p=float((1 + (nl >= r['ridge']['dR2']).sum()) / (1 + len(nl))))
            resid = y - r['_p0_ridge']
            r['direction'] = dict(spearman_kmix_vs_residual=float(stats.spearmanr(X.k_mix, resid, nan_policy='omit').statistic),
                                  ci95=boot_rho(X.k_mix.fillna(X.k_mix.median()).values, resid, yr, SEED + 7),
                                  spearman_kmix_vs_outcome_raw=float(stats.spearmanr(X.k_mix, y, nan_policy='omit').statistic),
                                  spearman_mmix_vs_residual=float(stats.spearmanr(X.m_mix, resid, nan_policy='omit').statistic))
    # ---- use readout ----
    for mode, (X, C, ADD, Cs) in data.items():
        y = X.D_cancel.values; top = y >= np.quantile(y, .9); r = res[f'SK2a_{mode}']
        u = {}
        for name, sc in (('full comparator (boosting)', r['_p0_hgb']), ('full comparator + mixture (boosting)', r['_p1_hgb']),
                         ('k_mix alone', X.k_mix.fillna(X.k_mix.median()).values), ('m_mix alone', X.m_mix.fillna(X.m_mix.median()).values)):
            f = sc >= np.quantile(sc, .9); u[name] = dict(precision=float(top[f].mean()), lift=float(top[f].mean() / top.mean()))
        q = pd.qcut(X.k_mix.rank(method='first'), 10, labels=False)
        u['D_cancel_by_kmix_decile'] = [round(float(y[q == k].mean()), 4) for k in range(10)]
        res[f'USE_{mode}'] = u
    # ---- readings (PROTOCOL_SEEK2.json) ----
    ok = lambda key: res[key]['passes'] and res[key]['direction']['ci95'][0] > 0
    inv = lambda key: res[key]['passes'] and res[key]['direction']['ci95'][1] < 0
    ia = [m for m in ('r1', 'n1') if ok(f'SK2a_{m}')]; hb = ok('SK2b_orig')
    if ia and hb: reading = 'MIXTURE_SEEN_BY_BOTH'
    elif ia: reading = 'MIXTURE_SEEN_BY_INSTRUMENTS'
    elif hb: reading = 'MIXTURE_SEEN_BY_HUMANS_ONLY'
    elif any(inv(f'SK2a_{m}') for m in ('r1', 'n1')): reading = 'INVERSE_MIXTURE'
    else: reading = 'NOT_FOUND_IN_TESTED_SCOPE'
    if ia and len(ia) == 2: reading += ' (replicated in both untouched samples)'
    out.update(reading=reading, SK2a_passing=ia, SK2b_passes=hb)
    for key, r in res.items(): out[key] = {k: v for k, v in r.items() if not k.startswith('_')}
    print('READING', reading, round(time.time() - t0), flush=True)
    json.dump(out, open('out/s39_sk2_dry.json' if DRY else 'out/s39_sk2.json', 'w'), indent=1, default=float)
    if not DRY:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        from PIL import Image
        from matplotlib.patches import Rectangle
        X = data['n1'][0].dropna(subset=['k_mix']).sort_values('k_mix'); pick = list(X.tail(6).itertuples()) + list(X.head(6).itertuples())
        fig, ax = plt.subplots(2, 6, figsize=(16, 4.4))
        for a_, r in zip(ax.ravel(), pick):
            a_.imshow(Image.open(f"data/scenes_n1/{r.fn.replace('/', '__')}"))
            for (yy, xx) in np.load(f"out/windows_sk2/{r.fn.replace('/', '__')}.npz")['xy']:
                a_.add_patch(Rectangle((xx, yy), 256, 256, fill=False, ec='#ffd166', lw=0.6))
            a_.set_xticks([]); a_.set_yticks([])
            a_.set_title(f"{r.region.replace('Region', 'R')} {r.date} mixture {r.k_mix:.1f}\ncancelling disagreement {r.D_cancel:.3f}", fontsize=7.5, loc='left')
        ax[0, 0].set_ylabel('most mixed'); ax[1, 0].set_ylabel('least mixed')
        fig.savefig('out/writeup_fig/sk2_contact.jpg', dpi=110, bbox_inches='tight', pil_kwargs={'quality': 82}); plt.close(fig)
