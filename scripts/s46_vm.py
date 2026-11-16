"""VM (PROTOCOL_VM.json): does the kernel see where MODIS Aqua and VIIRS SNPP disagree in place?
Usage: s46_vm.py run | dry   (dry = outcomes replaced by noise, few draws; pipeline check only)
Inputs: out/features_vm.csv (built here from the frozen scene readings), out/vm_outcome.csv (s44), out/vm_wind.csv (s45)."""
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
SEED = 20261104
NB = {'ridge': 20, 'hgb': 10} if DRY else {'ridge': 500, 'hgb': 200}
NPERM = 10 if DRY else 200
MODELS = {'ridge': S.ridge, 'hgb': S.hgb}
MIN_FRAC = 0.25
GEN_PREFIX = ('k_tex_', 'k_tonal_', 'k_blob_')
G = {}


def features_vm():
    parts = []
    for f in ('out/features.csv', 'out/features_r1.csv', 'out/features_n1.csv', 'out/features_n1_late.csv'):
        F = pd.read_csv(f); F = F[F.fn.str.contains('_Aqua/')]
        y = F.fn.str.extract(r'Reflectance(\d{4})')[0].astype(int)
        parts.append(F[(y >= 2012) & (y <= 2021)])
    F = pd.concat(parts, ignore_index=True).drop_duplicates('fn')
    F.to_csv('out/features_vm.csv', index=False)


def cover_terms(X, p=''):
    X[f'{p}fMxfV'] = X[f'{p}fM'] * X[f'{p}fV']; X[f'{p}fM_var'] = X[f'{p}fM'] * (1 - X[f'{p}fM']); X[f'{p}fV_var'] = X[f'{p}fV'] * (1 - X[f'{p}fV'])
    return [f'{p}{c}' for c in ('fM', 'fV', 'fMxfV', 'fM_var', 'fV_var', 'frac', 'dt', 'glint25', 'glint40')] + ['ws10_aqua']


def _init(d): G.update(d)


def _boot(args):
    i, key, mname = args
    X0, X1, y, yr = G[key]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + (0 if mname == 'ridge' else 5000) + i)
    Y = np.unique(yr); s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    return S._r2(y[s], S._oof(X1[s], y[s], yr[s], MODELS[mname])) - S._r2(y[s], S._oof(X0[s], y[s], yr[s], MODELS[mname]))


def _cperm(args):
    i, key = args
    X0, Fk, Ek, y, yr, r2c = G[key + '|perm']
    rng = np.random.default_rng(SEED + 900000 + 10000 * G['keys'].index(key) + i)
    Ep = Ek.copy()
    for t in np.unique(yr):
        ii = np.nonzero(yr == t)[0]; Ep[ii] = Ek[rng.permutation(ii)]
    return S._r2(y, S._oof(np.hstack([X0, Fk + Ep]), y, yr, S.ridge)) - r2c


def boot_rho(a, b, yr, seed):
    rng = np.random.default_rng(seed); Y = np.unique(yr); bs = []
    for _ in range(200 if DRY else 2000):
        s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))]); bs.append(stats.spearmanr(a[s], b[s]).statistic)
    return [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def kernel_lift_model():
    """VM3: SK2c ridge (image-vs-MODIS D_cancel, Terra passes, SFFG 2007-2017, Cs + kernel) fitted once.
    Lift = kernel part of the fitted linear predictor: sum over kernel coordinates of coefficient x standardised value."""
    g0, X = S.scenes('orig'); X = X[X.sat_aqua == 0].reset_index(drop=True)
    y = 2 * np.minimum(X.FP, X.FN).values
    if DRY: y = np.random.default_rng(3).normal(size=len(y))
    EX = ['cimg', 'cfm', 'cimg_x_cfm', 'cimg_var', 'cfm_var', 'mcommon_frac', 'glint25', 'glint40']
    cols = g0['B'] + EX + g0['K']
    m = S.ridge().fit(X[cols].values, y)
    imp, sc, rg = m.steps[0][1], m.steps[1][1], m.steps[2][1]
    kidx = [cols.index(k) for k in g0['K']]
    return dict(K=g0['K'], fill=imp.statistics_[kidx], mean=sc.mean_[kidx], scale=sc.scale_[kidx], coef=rg.coef_[kidx])


def lift(L, X):
    Z = X[L['K']].values.astype(float); Z = np.where(np.isfinite(Z), Z, L['fill'])
    return ((Z - L['mean']) / L['scale']) @ L['coef']


if __name__ == '__main__':
    t0 = time.time(); out = {'stage': STAGE}
    features_vm(); g = S.machinery('out/features_vm.csv'); F = g['F']; K = g['K']; B = g['B']
    GEN = [k for k in K if k.startswith(GEN_PREFIX) or k == 'k_edge_density']; DIST = [k for k in K if k not in GEN]
    O = pd.read_csv('out/vm_outcome.csv'); O = O[O['error'].isna()] if 'error' in O else O
    Wd = pd.read_csv('out/vm_wind.csv')
    D = O.merge(Wd, on=['region', 'date']).merge(F.drop(columns=['date']), on='fn')
    data = {}
    for smp in ('A', 'B'):
        X = D[(D['sample'] == smp) & (D.frac >= MIN_FRAC) & D.D_cancel.notna()].reset_index(drop=True)
        if DRY: X['D_cancel'] = np.random.default_rng(1 if smp == 'A' else 2).normal(size=len(X))
        Cv = B + cover_terms(X)
        data[smp] = (X, Cv)
        out[f'n_{smp}'] = {'rows': int(len(X)), 'years': int(X.year.nunique()), 'per_year': X.year.value_counts().sort_index().to_dict()}
    print('assembled', {k: v for k, v in out.items() if k.startswith('n_')}, round(time.time() - t0), flush=True)

    # ---- VM1, VM2 ----
    sets = {}
    for smp, (X, Cv) in data.items():
        sets[f'VM1_{smp}'] = (X, Cv, K); sets[f'VM2_{smp}'] = (X, Cv + GEN, DIST)
    shared = {'keys': list(sets)}; res = {}
    for key, (X, C, ADD) in sets.items():
        y, yr = X.D_cancel.values, X.year.values
        X0, X1 = X[C].values.astype(float), X[C + ADD].values.astype(float)
        shared[key] = (X0, X1, y, yr)
        r = {'n': int(len(X))}
        for mn, mf in MODELS.items():
            p0, p1 = S._oof(X0, y, yr, mf), S._oof(X1, y, yr, mf)
            r[mn] = {'R2_C': float(S._r2(y, p0)), 'dR2': float(S._r2(y, p1) - S._r2(y, p0))}
            if mn == 'ridge': r['_p0'] = p0
        # conditional permutation: part of the added block explained by the comparator kept, remainder permuted within year
        A_ = np.where(np.isfinite(X[ADD].values), X[ADD].values, np.nanmedian(X[ADD].values, 0))
        C_ = np.where(np.isfinite(X0), X0, np.nanmedian(X0, 0))
        from sklearn.linear_model import LinearRegression
        Fk = LinearRegression().fit(C_, A_).predict(C_)
        shared[key + '|perm'] = (X0, Fk, A_ - Fk, y, yr, r['ridge']['R2_C'])
        res[key] = r
        print('point', key, {m: round(r[m]['dR2'], 4) for m in MODELS}, round(time.time() - t0), flush=True)
    jobs_b = [(i, k, m) for k in sets for m in MODELS for i in range(NB[m])]
    jobs_p = [(i, k) for k in sets for i in range(NPERM)]
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        bd = pool.map(_boot, jobs_b, chunksize=2); pd_ = pool.map(_cperm, jobs_p, chunksize=2)
    print('bootstrap done', round(time.time() - t0), flush=True)
    for key in sets:
        r = res[key]
        for m in MODELS:
            d = np.array([v for (i, k, mm), v in zip(jobs_b, bd) if k == key and mm == m])
            r[m].update(draws=len(d), ci95=[float(np.quantile(d, .025)), float(np.quantile(d, .975))], lower_bonferroni=float(np.quantile(d, .0125)))
        nul = np.array([v for (i, k), v in zip(jobs_p, pd_) if k == key])
        r['ridge']['cond_perm'] = {'draws': len(nul), 'null_q95': float(np.quantile(nul, .95)), 'p': float((1 + np.sum(nul >= r['ridge']['dR2'])) / (1 + len(nul)))}
        r['passes'] = bool(any(r[m]['dR2'] > 0 and r[m]['lower_bonferroni'] > 0 for m in MODELS))

    # ---- VM3: transfer of the frozen SK2c kernel lift ----
    L = kernel_lift_model()
    for smp, (X, Cv) in data.items():
        y, yr = X.D_cancel.values, X.year.values
        resid = y - res[f'VM1_{smp}']['_p0']; lf = lift(L, X)
        res[f'VM3_{smp}'] = {'spearman_lift_vs_residual': float(stats.spearmanr(lf, resid).statistic),
                             'ci95': boot_rho(lf, resid, yr, SEED + 77 + (smp == 'B')),
                             'spearman_lift_vs_outcome_raw': float(stats.spearmanr(lf, y).statistic)}
        X['vm3_lift'] = lf

    # ---- VM4 (reported): D_cancel by dt bin; VM1 on 20-40 min blocks ----
    for smp in ('A', 'B'):
        Xa = D[D['sample'] == smp]
        res[f'VM4_bins_{smp}'] = {f'bin{i}': {'blocks': int(Xa[f'bin{i}_n'].sum()),
                                              'D_cancel_block_weighted': float(np.nansum(Xa[f'bin{i}_D_cancel'] * Xa[f'bin{i}_n']) / max(Xa[f'bin{i}_n'][Xa[f'bin{i}_D_cancel'].notna()].sum(), 1))}
                                  for i in range(5)}
        Xf = D[(D['sample'] == smp) & (D.far_frac >= MIN_FRAC) & D.far_D_cancel.notna()].reset_index(drop=True)
        if DRY: Xf['far_D_cancel'] = np.random.default_rng(4).normal(size=len(Xf))
        if len(Xf) > 100 and Xf.year.nunique() > 3:
            Cf = B + cover_terms(Xf, 'far_')
            y, yr = Xf.far_D_cancel.values, Xf.year.values
            res[f'VM4_far_{smp}'] = {'n': int(len(Xf)), 'ridge_dR2': float(S._r2(y, S._oof(Xf[Cf + K].values, y, yr, S.ridge)) - S._r2(y, S._oof(Xf[Cf].values, y, yr, S.ridge)))}

    # ---- readings (declared) ----
    passA, passB = res['VM1_A']['passes'], res['VM1_B']['passes']
    reading = ('PRODUCT_DISAGREEMENT_SEEN (replicated)' if passA and passB else
               'PRODUCT_DISAGREEMENT_SEEN (one sample)' if passA or passB else 'NOT_FOUND_IN_TESTED_SCOPE')
    suf = []
    if res['VM2_A']['passes'] and res['VM2_B']['passes']: suf.append('lens-specific')
    if all(res[f'VM3_{s}']['spearman_lift_vs_residual'] > 0 and res[f'VM3_{s}']['ci95'][0] > 0 for s in ('A', 'B')): suf.append('transfers')
    out['reading'] = reading + (' + ' + ', '.join(suf) if suf else '')

    # ---- use readout ----
    for smp, (X, Cv) in data.items():
        y, yr = X.D_cancel.values, X.year.values
        top = y >= np.quantile(y, .9)
        prec = lambda p: float(top[p >= np.quantile(p, .9)].mean())
        p0, p1 = S._oof(X[Cv].values, y, yr, S.ridge), S._oof(X[Cv + K].values, y, yr, S.ridge)
        dec = pd.qcut(p1 - p0, 10, labels=False, duplicates='drop')
        res[f'USE_{smp}'] = {'precision_Cv': prec(p0), 'precision_Cv_kernel': prec(p1),
                             'D_cancel_by_kernel_lift_decile': [float(y[dec == q].mean()) for q in range(10)]}
        X['use_lift'] = p1 - p0

    for k in res:
        res[k].pop('_p0', None)
    out.update(res)
    json.dump(out, open('out/s46_vm_dry.json' if DRY else 'out/s46_vm.json', 'w'), indent=1)

    if not DRY:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        from PIL import Image
        Xb = data['B'][0].sort_values('use_lift'); pick = list(Xb.tail(6).itertuples()) + list(Xb.head(6).itertuples())
        fig, ax = plt.subplots(4, 6, figsize=(16, 9))
        for j, r in enumerate(pick):
            row = 0 if j < 6 else 2; c = j % 6
            img = [p for p in ('data/scenes_n1', 'data/scenes_n1_late') if os.path.exists(f"{p}/{r.fn.replace('/', '__')}")][0]
            ax[row, c].imshow(Image.open(f"{img}/{r.fn.replace('/', '__')}"))
            cm = np.array(Image.open(f'data/vm/masks/{r.region}_{r.date}_M.png').convert('RGBA'))[..., 3] > 0
            cvv = np.array(Image.open(f'data/vm/masks/{r.region}_{r.date}_V.png').convert('RGBA'))[..., 3] > 0
            ax[row + 1, c].imshow(cm.astype(int) - cvv.astype(int), cmap='bwr', vmin=-1, vmax=1)
            ax[row, c].set_title(f"{r.region.replace('Region', 'R')} {r.date} lift {r.use_lift:+.3f}\nD_cancel {r.D_cancel:.3f} dt {r.dt:.0f} min", fontsize=7.5, loc='left')
            for a_ in (ax[row, c], ax[row + 1, c]): a_.set_xticks([]); a_.set_yticks([])
        ax[0, 0].set_ylabel('kernel: more'); ax[1, 0].set_ylabel('MODIS only (red)\nVIIRS only (blue)'); ax[2, 0].set_ylabel('kernel: less'); ax[3, 0].set_ylabel('MODIS only (red)\nVIIRS only (blue)')
        fig.savefig('out/writeup_fig/vm_contact.jpg', dpi=100, bbox_inches='tight', pil_kwargs={'quality': 82}); plt.close(fig)
    print('READING', out['reading'], round(time.time() - t0), flush=True)
