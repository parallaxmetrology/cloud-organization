"""SK1 (PROTOCOL_SEEK.json): does the kernel see ambiguity?
Usage: s36_seek.py prep        compute the per-pass instrument disagreement for the new regions (outcome table only)
       s36_seek.py run         run SK1a-d and the use readout
       s36_seek.py dry         same as run with the outcome replaced by noise and few draws (pipeline check only)"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from types import SimpleNamespace
from scipy import stats
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
STAGE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY = STAGE == 'dry'
SEED = 20261101
NB = {'ridge': 20, 'hgb': 10} if DRY else {'ridge': 500, 'hgb': 200}
NPERM = 10 if DRY else 200
BOX_ORIG = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}
EXTRA = ['cimg', 'cfm', 'cimg_x_cfm', 'cimg_var', 'cfm_var', 'mcommon_frac', 'glint25', 'glint40', 'sat_aqua']


# ---------------- prep: instrument disagreement per pass, new regions (as s26.one, without the marker layers) ----------------
def inst_n1(r):
    import scene, glint, regions_n1 as N
    from s34_n1_test import decode
    r = SimpleNamespace(**r); out = dict(date=r.date, region=r.region)
    try:
        g = {s: scene.load_gray(f"data/scenes_n1/{fn.replace('/', '__')}") for s, fn in (('Terra', r.fn_terra), ('Aqua', r.fn_aqua))}
        v = {s: scene.valid_mask(g[s]) for s in g}
        c = {s: scene.cloud_mask(g[s], v[s]) for s in g}
        block = (v['Terra'] & v['Aqua']).reshape(700, 2, 1050, 2).all(axis=(1, 3))
        cf = {s: decode(f'data/modis_cf/{r.region}_{s}_{r.date}.png') for s in g}
        mc = block & np.isfinite(cf['Terra']) & np.isfinite(cf['Aqua'])
        if not mc.any(): raise ValueError('no mc')
        blk = lambda x: x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))
        for s, p in (('Terra', 't'), ('Aqua', 'a')):
            ci = blk(c[s].astype(float))
            out[f'cimg_{p}'] = float(ci[mc].mean()); out[f'cfm_{p}'] = float(cf[s][mc].mean())
            out[f'FP_{p}'] = float(np.maximum(ci - cf[s], 0)[mc].mean()); out[f'FN_{p}'] = float(np.maximum(cf[s] - ci, 0)[mc].mean())
            ga, _, _ = glint.glint_angle(~scene.gap_mask(g[s]), N.BOX[r.region], s, r.date)
            out[f'glint25_{p}'] = float(np.nanmean(blk((ga < 25).astype(float))[mc])) if np.isfinite(ga).any() else np.nan
            out[f'glint40_{p}'] = float(np.nanmean(blk((ga < 40).astype(float))[mc])) if np.isfinite(ga).any() else np.nan
    except Exception as e:
        out['error'] = str(e)[:120]
    return out


def prep():
    M = pd.read_csv('out/modis_outcome_n1.csv'); M = M[M.mcommon_frac >= 0.5]
    O = pd.read_csv('out/p1_outcome_n1.csv'); O = O[O.common_frac >= 0.5].merge(M[['date', 'region']], on=['date', 'region'])
    with mp.get_context('spawn').Pool(10) as p:
        T = pd.DataFrame(p.map(inst_n1, O.to_dict('records'), chunksize=8))
    T.to_csv('out/inst_outcome_n1.csv', index=False)
    print('pairs', len(T), 'errors', int(T['error'].notna().sum()) if 'error' in T else 0)   # counts only; no values printed


# ---------------- assembly: one row per pass (Terra and Aqua scenes of each pair) ----------------
def machinery(feat):
    from s34_n1_test import machinery as m
    return m(feat)


def scenes(mode):
    feat, outc, inst = {'orig': ('out/features.csv', 'out/p1_outcome.csv', 'out/threshold_outcome_orig.csv'),
                        'r1': ('out/features_r1.csv', 'out/p1_outcome_r1.csv', 'out/threshold_outcome_r1.csv'),
                        'n1': ('out/features_n1.csv', 'out/p1_outcome_n1.csv', 'out/inst_outcome_n1.csv')}[mode]
    g = machinery(feat); F = g['F']
    M = pd.read_csv(f'out/modis_outcome_{mode}.csv'); M = M[M.mcommon_frac >= 0.5]
    O = pd.read_csv(outc); O = O[O.common_frac >= 0.5].merge(M[['date', 'region', 'mcommon_frac']], on=['date', 'region'])
    T = pd.read_csv(inst); T = T[T['error'].isna()] if 'error' in T else T
    O = O.merge(T, on=['date', 'region'])
    rows = []
    for s, p in (('Terra', 't'), ('Aqua', 'a')):
        x = O[['date', 'region', 'mcommon_frac', f'fn_{s.lower()}']].rename(columns={f'fn_{s.lower()}': 'fn'})
        for c in ('cimg', 'cfm', 'FP', 'FN', 'glint25', 'glint40'): x[c] = O[f'{c}_{p}'].values
        x['sat_aqua'] = float(s == 'Aqua'); rows.append(x)
    S = pd.concat(rows, ignore_index=True)
    S = S.merge(F.drop(columns=['date']), on='fn')
    S['D_inst'] = S.FP + S.FN
    S['cimg_x_cfm'] = S.cimg * S.cfm; S['cimg_var'] = S.cimg * (1 - S.cimg); S['cfm_var'] = S.cfm * (1 - S.cfm)
    S = S[S.D_inst.notna()].reset_index(drop=True)
    return g, S


# ---------------- workers ----------------
G = {}


def _init(d):
    G.update(d)


def _oof(X, y, yr, model):
    p = np.full(len(y), np.nan)
    for t in np.unique(yr):
        tr, te = yr != t, yr == t
        p[te] = model().fit(X[tr], y[tr]).predict(X[te])
    return p


def ridge():
    from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import RidgeCV
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30)))


def hgb():
    from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer
    from sklearn.ensemble import HistGradientBoostingRegressor
    return make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingRegressor(random_state=0))


def _r2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def _boot(args):
    i, key, mname = args
    X0, X1, y, yr = G[key]
    model = G['models'][mname]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + (0 if mname == 'ridge' else 5000) + i)
    Y = np.unique(yr)
    s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    ys, ts = y[s], yr[s]
    return _r2(ys, _oof(X1[s], ys, ts, model)) - _r2(ys, _oof(X0[s], ys, ts, model))


def _cperm(args):
    i, key = args
    X0, Fk, Ek, y, yr, r2c = G[key]
    rng = np.random.default_rng(SEED + 900000 + 10000 * G['keys'].index(key) + i)
    Ep = Ek.copy()
    for t in np.unique(yr):
        ii = np.nonzero(yr == t)[0]; Ep[ii] = Ek[rng.permutation(ii)]
    return _r2(y, _oof(np.hstack([X0, Fk + Ep]), y, yr, G['models']['ridge'])) - r2c


if __name__ == '__main__':
    if STAGE == 'prep':
        prep(); sys.exit()
    t0 = time.time(); out = {'stage': STAGE}
    g0, S0 = scenes('orig')
    r2, oof = _r2, _oof   # same definitions as s11 (ridge, hgb above are s11's, defined at module level so workers can load them)
    K, B = g0['K'], g0['B']
    Gen = [k for k in K if k.startswith(('k_tex_', 'k_tonal_', 'k_blob_')) or k == 'k_edge_density']; Dist = [k for k in K if k not in Gen]
    # ---- the ambiguity scorer: fitted once on labelled scenes (2007-2017, SFFG regions), kernel only, then frozen ----
    F0 = g0['F']; L = pd.read_csv('out/scene_disagreement.csv')[['fn', 'n_class', 'iou_mean']]
    Lb = F0.merge(L, on='fn'); Lb = Lb[(Lb.n_class >= 3) & Lb.iou_mean.notna()].reset_index(drop=True)
    Lb['dis'] = 1 - Lb.iou_mean
    scorer = hgb().fit(Lb[K].values.astype(float), Lb.dis.values)
    out['scorer'] = {'n_train': int(len(Lb)), 'target': '1 - iou_mean', 'inputs': 'kernel subset only (29)', 'model': 'HGB(random_state=0), fitted once'}
    data = {}
    for mode in ('orig', 'r1', 'n1'):
        gm, S = (g0, S0) if mode == 'orig' else scenes(mode)
        S['amb'] = scorer.predict(S[K].values.astype(float))
        if DRY: S['D_inst'] = np.random.default_rng(0).normal(size=len(S))
        Cs = gm['B'] + EXTRA   # this sample's own comparator (its own region-season dummies)
        data[mode] = (S, Cs)
        out[f'n_{mode}'] = {'rows': int(len(S)), 'years': int(S.year.nunique()), 'regions': S.region.value_counts().to_dict()}
    print('assembled', {m: out[f'n_{m}'] for m in data}, round(time.time() - t0), flush=True)

    # ---- point estimates and the work list for the pool ----
    MODELS = {'ridge': ridge, 'hgb': hgb}; shared = {'models': MODELS, 'keys': []}; jobs_b, jobs_p = [], []
    res = {}
    for mode, (S, Cs) in data.items():
        y, yr = S.D_inst.values, S.year.values
        XC = S[Cs].values.astype(float)
        for test, add in (('SK1a', ['amb']), ('SK1b', K)):
            key = f'{test}_{mode}'
            X1 = np.hstack([XC, S[add].values.astype(float)])
            r = {}
            for m, mk in MODELS.items():
                p0, p1 = oof(XC, y, yr, mk), oof(X1, y, yr, mk)
                r[m] = {'R2_C': float(r2(y, p0)), 'dR2': float(r2(y, p1) - r2(y, p0))}
                if m == 'ridge': r['_p0_ridge'] = p0
                if m == 'hgb': r['_p1_hgb'] = p1; r['_p0_hgb'] = p0
            res[key] = r; shared['keys'].append(key); shared[key] = (XC, X1, y, yr)
            for m in MODELS:
                jobs_b += [(i, key, m) for i in range(NB[m])]
        # conditional permutation for SK1b (ridge): kernel split into the part the comparator explains and the remainder
        from sklearn.impute import SimpleImputer
        Kf = SimpleImputer(strategy='median').fit_transform(S[K].values.astype(float))
        Fk = np.column_stack([ridge().fit(XC, Kf[:, j]).predict(XC) for j in range(Kf.shape[1])])
        pk = f'perm_{mode}'; shared['keys'].append(pk); shared[pk] = (XC, Fk, Kf - Fk, y, yr, res[f'SK1b_{mode}']['ridge']['R2_C'])
        jobs_p += [(i, pk) for i in range(NPERM)]
        print('points', mode, {t: {m: round(res[f'{t}_{mode}'][m]['dR2'], 4) for m in MODELS} for t in ('SK1a', 'SK1b')}, round(time.time() - t0), flush=True)

    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        B_ = pool.map(_boot, jobs_b, chunksize=2)
        print('bootstrap done', round(time.time() - t0), flush=True)
        P_ = pool.map(_cperm, jobs_p, chunksize=2)
    bt = {}
    for (i, key, m), v in zip(jobs_b, B_): bt.setdefault((key, m), []).append(v)
    pt = {}
    for (i, key), v in zip(jobs_p, P_): pt.setdefault(key, []).append(v)

    for key, r in res.items():
        for m in MODELS:
            b = np.array(bt[(key, m)])
            r[m].update(draws=len(b), ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                        lower_bonferroni=float(np.quantile(b, .0125)), boot_mean=float(b.mean()))
        r['passes'] = any(r[m]['dR2'] > 0 and r[m]['lower_bonferroni'] > 0 for m in MODELS)
    for mode in data:
        nl = np.array(pt[f'perm_{mode}']); real = res[f'SK1b_{mode}']['ridge']['dR2']
        res[f'SK1b_{mode}']['ridge']['cond_perm'] = dict(draws=len(nl), null_mean=float(nl.mean()), null_q95=float(np.quantile(nl, .95)),
                                                         p=float((1 + (nl >= real).sum()) / (1 + len(nl))))

    # ---- direction of SK1a: does more kernel-read human ambiguity go with more instrument disagreement? ----
    for mode, (S, Cs) in data.items():
        r = res[f'SK1a_{mode}']; y, yr = S.D_inst.values, S.year.values
        resid = y - r['_p0_ridge']
        rho = stats.spearmanr(S.amb.values, resid).statistic
        rng = np.random.default_rng(SEED + 7); Y = np.unique(yr); bs = []
        for _ in range(2000):
            s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
            bs.append(stats.spearmanr(S.amb.values[s], resid[s]).statistic)
        r['direction'] = dict(spearman_amb_vs_residual=float(rho), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                              spearman_amb_vs_Dinst_raw=float(stats.spearmanr(S.amb.values, y).statistic))

    # ---- use readout: flag the 10% of scenes predicted hardest to call; how many are truly in the hardest 10%? ----
    for mode, (S, Cs) in data.items():
        y = S.D_inst.values; top = y >= np.quantile(y, .9)
        a, b_ = res[f'SK1a_{mode}'], res[f'SK1b_{mode}']
        flags = {'comparator (boosting)': a['_p0_hgb'], 'comparator + ambiguity score (boosting)': a['_p1_hgb'],
                 'comparator + kernel (boosting)': b_['_p1_hgb'], 'ambiguity score alone': S.amb.values}
        u = {}
        for name, sc in flags.items():
            f = sc >= np.quantile(sc, .9)
            u[name] = dict(precision=float(top[f].mean()), lift=float(top[f].mean() / top.mean()),
                           mean_Dinst_flagged=float(y[f].mean()), mean_Dinst_all=float(y.mean()))
        q = pd.qcut(S.amb, 10, labels=False)
        u['Dinst_by_ambiguity_decile'] = [round(float(y[q == k].mean()), 4) for k in range(10)]
        u['by_region_precision'] = {}
        for reg in sorted(S.region.unique()):
            m = (S.region == reg).values; yy = y[m]; tt = yy >= np.quantile(yy, .9)
            u['by_region_precision'][reg] = {n: float(tt[sc[m] >= np.quantile(sc[m], .9)].mean()) for n, sc in flags.items()}
        res[f'USE_{mode}'] = u

    # ---- SK1c: do humans and instruments disagree about the same scenes? (labelled scenes, original regions) ----
    S, Cs = data['orig']
    J = S.merge(L, on='fn'); J = J[(J.n_class >= 3) & J.iou_mean.notna()].reset_index(drop=True); J['dis'] = 1 - J.iou_mean
    yrj = J.year.values
    rh = oof(J[[c for c in B if c in J.columns] + ['n_class']].values.astype(float), J.dis.values, yrj, ridge)
    ri = oof(J[Cs].values.astype(float), J.D_inst.values, yrj, ridge)
    e_h, e_i = J.dis.values - rh, J.D_inst.values - ri
    rng = np.random.default_rng(SEED + 11); Y = np.unique(yrj); raw, part = [], []
    for _ in range(2000):
        s = np.concatenate([np.nonzero(yrj == t)[0] for t in rng.choice(Y, len(Y))])
        raw.append(stats.spearmanr(J.dis.values[s], J.D_inst.values[s]).statistic); part.append(stats.spearmanr(e_h[s], e_i[s]).statistic)
    res['SK1c'] = dict(n=int(len(J)), raw=float(stats.spearmanr(J.dis, J.D_inst).statistic), raw_ci95=[float(np.quantile(raw, .025)), float(np.quantile(raw, .975))],
                       partial=float(stats.spearmanr(e_h, e_i).statistic), partial_ci95=[float(np.quantile(part, .025)), float(np.quantile(part, .975))])

    # ---- SK1d (exploratory): which kernel groups carry the human-disagreement gain (boosting, LOYO, over B + n_class) ----
    yl, yrl = Lb.dis.values, Lb.year.values; BL = [c for c in B if c in Lb.columns] + ['n_class']
    h0 = r2(yl, oof(Lb[BL].values.astype(float), yl, yrl, hgb))
    res['SK1d'] = {'note': 'exploratory; labelled scenes already seen in P2', 'R2_B': float(h0)}
    for name, add in (('all', K), ('Gen', Gen), ('Dist', Dist)):
        res['SK1d'][f'dR2_{name}'] = float(r2(yl, oof(Lb[BL + add].values.astype(float), yl, yrl, hgb)) - h0)

    # ---- readings (PROTOCOL_SEEK.json) ----
    def a_ok(mode): r = res[f'SK1a_{mode}']; return r['passes'] and r['direction']['ci95'][0] > 0
    def a_inv(mode): r = res[f'SK1a_{mode}']; return r['passes'] and r['direction']['ci95'][1] < 0
    ua = [m for m in ('r1', 'n1') if a_ok(m)]; ub = [m for m in ('r1', 'n1') if res[f'SK1b_{m}']['passes']]
    c_null = res['SK1c']['partial_ci95'][0] <= 0 <= res['SK1c']['partial_ci95'][1]
    if len(ua) == 2: reading = 'SEES_AMBIGUITY_REPLICATED'
    elif len(ua) == 1: reading = 'SEES_AMBIGUITY'
    elif any(a_inv(m) for m in ('r1', 'n1')): reading = 'INVERSE_AMBIGUITY'
    elif ub: reading = 'DIRECT_ONLY'
    elif c_null: reading = 'DIFFERENT_AMBIGUITIES'
    else: reading = 'NOT_FOUND_IN_TESTED_SCOPE'
    out['reading'] = reading; out['SK1a_passing_samples'] = ua; out['SK1b_passing_samples'] = ub
    for key, r in res.items():
        out[key] = {k: v for k, v in r.items() if not k.startswith('_')}
    print('READING', reading, ua, ub, round(time.time() - t0), flush=True)
    json.dump(out, open('out/s36_seek_dry.json' if DRY else 'out/s36_seek.json', 'w'), indent=1)
    if not DRY:
        # contact sheet for looking (SK1d): new-region scenes the score ranks most and least ambiguous
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        from PIL import Image
        S = data['n1'][0].sort_values('amb'); pick = list(S.tail(6).itertuples()) + list(S.head(6).itertuples())
        fig, ax = plt.subplots(2, 6, figsize=(16, 4.4))
        for a_, r in zip(ax.ravel(), pick):
            a_.imshow(Image.open(f"data/scenes_n1/{r.fn.replace('/', '__')}")); a_.set_xticks([]); a_.set_yticks([])
            a_.set_title(f"{r.region.replace('Region', 'R')} {r.date} amb {r.amb:.2f}\ninstrument disagreement {r.D_inst:.2f}", fontsize=7.5, loc='left')
        ax[0, 0].set_ylabel('most ambiguous'); ax[1, 0].set_ylabel('least ambiguous')
        os.makedirs('out/writeup_fig', exist_ok=True)
        fig.savefig('out/writeup_fig/sk1_contact.jpg', dpi=110, bbox_inches='tight', pil_kwargs={'quality': 82}); plt.close(fig)
