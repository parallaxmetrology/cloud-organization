"""EMB (PROTOCOL_EMB.json): what the general-purpose embedding carries, after the external reviews of entries 1-35.
Usage: s98_emb_test.py feats | dry | run
  feats: morning Terra MODIS cloud properties per box-day (optical thickness, water path, cloud-top height; mean, median,
         90th percentile and retrieved fraction over the box) -> out/microphys_{orig,r1,n1}.csv
  dry:   every outcome replaced by noise, 12 draws (pipeline check only)
  run:   frozen test
All gains: ridge (RidgeCV, as s82), leave one year out, refit year-block bootstrap (500 draws, seed 20261110); a gain is
BOUNDED when its point estimate and 2.5% quantile are above zero. Embedding blocks: 29 PCA components fitted on SFFG Terra
scenes (E: s81 tile median, as entry 33; EK: s97 kernel windows, median; EW: s97 whole scene). EK384: all 384 dims of EK.
Writes out/s98_emb.json (or _dry) and out/s98_log.txt."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
import s36_seek as S
STAGE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY = STAGE == 'dry'; SEED = 20261110; NB = 12 if DRY else 500
from s82_h2h import CONV
MPV = [f'{v}_{s}' for v in ('cot', 'cwp', 'cth') for s in ('mean', 'med', 'p90', 'ret')]
LAYER_XML = {'cot': 'scripts/MODIS_VIIRS_Cloud_Optical_Thickness.xml', 'cwp': 'scripts/MODIS_Cloud_Water_Path.xml', 'cth': 'scripts/MODIS_VIIRS_Cloud_Top_Height.xml'}
G = {}


def _decoder():
    src = open('scripts/s26_threshold_test.py').read()
    g = {}; exec(src[:src.find('L_CF =')] + src[src.find('def decode'):src.find('def blk')], g); return g


def _mp_one(job):
    m, region, date = job; g = G['dec']; r = {'date': date, 'region': region}
    for v in ('cot', 'cwp', 'cth'):
        p = f'data/markers/{v}_{region}_Terra_{date}.png'
        if not os.path.exists(p): r.update({f'{v}_{s}': np.nan for s in ('mean', 'med', 'p90', 'ret')}); continue
        a = g['decode'](p, G['L'][v]); ok = np.isfinite(a)
        r[f'{v}_ret'] = float(ok.mean())
        if ok.sum() < 50: r.update({f'{v}_{s}': np.nan for s in ('mean', 'med', 'p90')}); continue
        x = a[ok]; r[f'{v}_mean'], r[f'{v}_med'], r[f'{v}_p90'] = float(x.mean()), float(np.median(x)), float(np.percentile(x, 90))
    return r


def _mp_init():
    g = _decoder(); G['dec'] = g; G['L'] = {v: g['lut'](g['binned_map'](x)) for v, x in LAYER_XML.items()}


def feats():
    for m in ('orig', 'r1', 'n1'):
        M = pd.read_csv(f'out/modis_outcome_{m}.csv'); M = M[M.mcommon_frac >= 0.5]
        jobs = [(m, r.region, int(r.date)) for r in M.itertuples()]
        with mp.get_context('spawn').Pool(10, initializer=_mp_init) as p: R = pd.DataFrame(p.map(_mp_one, jobs, chunksize=16))
        R.to_csv(f'out/microphys_{m}.csv', index=False)
        print(m, len(R), 'missing cot/cwp/cth files', {v: int(R[f'{v}_ret'].isna().sum()) for v in ('cot', 'cwp', 'cth')}, flush=True)


# ---------------- test machinery ----------------
def r2oof(Z, y, yr, s):
    return S._r2(y[s], S._oof(Z[s], y[s], yr[s], S.ridge))


def gains(key, s=None):
    blocks, y, yr, arms, gdef = G[key]
    if s is None: s = np.arange(len(y))
    R = {a: r2oof(np.hstack([blocks[b] for b in bl]), y, yr, s) for a, bl in arms.items()}
    return {g: R[a] - R[b] for g, (a, b) in gdef.items()} | {'R2_' + a: v for a, v in R.items()}


def _boot(args):
    i, key = args; yr = G[key][2]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + i); Y = np.unique(yr)
    return key, gains(key, np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))]))


def _init(d): G.update(d)


def embeds():
    from s82_h2h import emb
    E0 = emb('orig'); fr = [f for f in E0.index if '_Terra/' in f and E0.loc[f, 'n_tiles'] >= 4]
    pE = PCA(29, random_state=0).fit(E0.loc[fr, list(range(384))].values)
    W0 = np.load('out/embw_orig.npz'); i0 = pd.Index(W0['fn']); sel = np.array([('_Terra/' in f) and (n >= 4) for f, n in zip(W0['fn'], W0['n_win'])])
    pK = PCA(29, random_state=0).fit(W0['ek_med'][sel]); pW = PCA(29, random_state=0).fit(W0['ew'][sel])
    out = {}
    for m in ('orig', 'r1', 'n1'):
        Em = emb(m); W = np.load(f'out/embw_{m}.npz')
        df = pd.DataFrame({'fn': W['fn'], 'n_win': W['n_win']}).set_index('fn')
        out[m] = dict(E=Em, pE=pE, EK=pd.DataFrame(W['ek_med'], index=W['fn']), EW=pd.DataFrame(W['ew'], index=W['fn']), nwin=df.n_win, pK=pK, pW=pW)
    return out


def labels_shares():
    a = pd.read_csv('data/labels/preprocessed_data_original_annos_full.csv', usecols=['fn', 'tool_label', 'width', 'height'])  # no user columns read
    n_box = a[a.tool_label.notna()].groupby('fn').size()
    a = a[a.tool_label.notna()]; a['area'] = a.width * a.height
    sh = a.pivot_table(index='fn', columns='tool_label', values='area', aggfunc='sum').fillna(0)
    sh = sh.div(sh.sum(1), axis=0).add_prefix('share_'); sh['n_boxes'] = n_box
    return sh


def build():
    from s82_h2h import tasks
    T = tasks(); EM = embeds(); out = {}
    def eblk(m, fns):
        d = EM[m]
        return dict(E=d['pE'].transform(d['E'].loc[fns, list(range(384))].values), EK=d['pK'].transform(d['EK'].loc[fns].values),
                    EK384=d['EK'].loc[fns].values, EW=d['pW'].transform(d['EW'].loc[fns].values))
    def keep(m, X):
        d = EM[m]; ok = X.fn_img.isin(d['E'][d['E'].n_tiles >= 4].index) & X.fn_img.map(d['nwin']).fillna(0).ge(4)
        return X[ok.values].reset_index(drop=True)
    # A. P1: microphysics control, whole-scene scale, labels (orig)
    LB = labels_shares(); SH = [c for c in LB.columns if c.startswith('share_')] + ['n_boxes']
    for m in ('orig', 'r1', 'n1'):
        X, C, K, yv, _ = T[f'P1_{m}']
        X = keep(m, X).merge(pd.read_csv(f'out/microphys_{m}.csv'), on=['date', 'region'], how='left')
        C0 = [c for c in C if c not in CONV]
        b = dict(C0=X[C0].values.astype(float), CONV=X[CONV].values.astype(float), MP=X[MPV].values.astype(float), K=X[K].values.astype(float)) | eblk(m, X.fn_img)
        arms = {'B': ['C0', 'CONV'], 'B_MP': ['C0', 'CONV', 'MP'], 'B_E': ['C0', 'CONV', 'E'], 'B_MP_E': ['C0', 'CONV', 'MP', 'E'],
                'B_EW': ['C0', 'CONV', 'EW'], 'B_E_EW': ['C0', 'CONV', 'E', 'EW']}
        gd = {'g_E_over_CONV': ('B_E', 'B'), 'g_MP_over_CONV': ('B_MP', 'B'), 'g_E_over_CONV_MP': ('B_MP_E', 'B_MP'), 'g_MP_over_CONV_E': ('B_MP_E', 'B_E'),
              'g_EW_over_CONV': ('B_EW', 'B'), 'g_EW_over_CONV_E': ('B_E_EW', 'B_E'), 'g_E_over_CONV_EW': ('B_E_EW', 'B_EW')}
        if m == 'orig':
            L = X[['fn_img']].join(LB, on='fn_img'); b['LAB'] = L[SH].fillna(0).values.astype(float)
            arms |= {'B_LAB': ['C0', 'CONV', 'LAB'], 'B_E_LAB': ['C0', 'CONV', 'E', 'LAB']}
            gd |= {'g_LAB_over_CONV': ('B_LAB', 'B'), 'g_LAB_over_CONV_E': ('B_E_LAB', 'B_E'), 'g_E_over_CONV_LAB': ('B_E_LAB', 'B_LAB')}
        out[f'P1_{m}'] = (b, X[yv].values.astype(float), X.year.values, arms, gd, X)
    # B. window-matched kernel residue on the eight entry-33 task-samples
    for key, (X, C, K, yv, m) in T.items():
        if key.startswith('P1_'): continue
        X = keep(m, X); C0 = [c for c in C if c not in CONV]
        b = dict(C0=X[C0].values.astype(float), CONV=X[CONV].values.astype(float), K=X[K].values.astype(float)) | eblk(m, X.fn_img)
        arms = {'B_E': ['C0', 'CONV', 'E'], 'B_E_K': ['C0', 'CONV', 'E', 'K'], 'B_EK': ['C0', 'CONV', 'EK'], 'B_EK_K': ['C0', 'CONV', 'EK', 'K'],
                'B_EK384': ['C0', 'CONV', 'EK384'], 'B_EK384_K': ['C0', 'CONV', 'EK384', 'K']}
        gd = {'g_K_over_CONV_E': ('B_E_K', 'B_E'), 'g_K_over_CONV_EK': ('B_EK_K', 'B_EK'), 'g_K_over_CONV_EK384': ('B_EK384_K', 'B_EK384')}
        out[f'WM_{key}'] = (b, X[yv].values.astype(float), X.year.values, arms, gd, X)
    for k in ('P1_orig', 'P1_r1', 'P1_n1'):   # the P1 window-match rows come from block A
        b, y, yr, arms, gd, X = out[k]
        out[f'WM_{k}'] = (b, y, yr, {'B_E': ['C0', 'CONV', 'E'], 'B_E_K': ['C0', 'CONV', 'E', 'K'], 'B_EK': ['C0', 'CONV', 'EK'], 'B_EK_K': ['C0', 'CONV', 'EK', 'K'],
                                     'B_EK384': ['C0', 'CONV', 'EK384'], 'B_EK384_K': ['C0', 'CONV', 'EK384', 'K']},
                          {'g_K_over_CONV_E': ('B_E_K', 'B_E'), 'g_K_over_CONV_EK': ('B_EK_K', 'B_EK'), 'g_K_over_CONV_EK384': ('B_EK384_K', 'B_EK384')}, X)
    # C. CERES albedo change (entry 5 rows and comparator) and D. labeller disagreement P2 (entry 2 rows and comparator)
    for m in ('orig', 'r1'):
        feat_csv, oc = ('out/features.csv', 'out/p1_outcome.csv') if m == 'orig' else ('out/features_r1.csv', 'out/p1_outcome_r1.csv')
        g = {}; exec(open('scripts/s11_declared_test.py').read().split('out = {')[0].replace("'out/features.csv'", repr(feat_csv)), g)
        F, A, B, K = g['F'], g['A'], g['B'], g['K']
        O = pd.read_csv(oc); O = O[O.common_frac >= 0.5]
        Tt = F[F.fn.str.contains('_Terra/')].set_index('fn'); Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
        D = O.join(Tt, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner'); D = D[D.aqua_n_windows >= 4]
        D = D.merge(pd.read_csv(f'out/ceres_outcome_{m}.csv'), on=['date', 'region'], how='inner')
        D = D[(D.ceres_common_frac >= 0.3) & D.dAlb.notna()].reset_index(drop=True)
        P1x = ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']
        Cc = ['alb_terra_common', 'clr_alb_terra_common', 'cfc_terra_common', 'low_terra_common', 'mu0_terra', 'mu0_aqua', 'd_mu0', 'ceres_common_frac']
        D = keep(m, D.assign(fn_img=D.fn_terra))
        b = dict(BASE=D[B + P1x + Cc].values.astype(float), K=D[K].values.astype(float)) | eblk(m, D.fn_img)
        out[f'ALB_{m}'] = (b, D.dAlb.values.astype(float), D.year.values, {'B': ['BASE'], 'B_K': ['BASE', 'K'], 'B_E': ['BASE', 'E'], 'B_E_K': ['BASE', 'E', 'K']},
                           {'g_K': ('B_K', 'B'), 'g_E': ('B_E', 'B'), 'g_E_over_K': ('B_E_K', 'B_K'), 'g_K_over_E': ('B_E_K', 'B_E')}, D)
        if m == 'orig':
            Sd = pd.read_csv('out/scene_disagreement.csv')[['fn', 'n_class', 'iou_mean']]
            D2 = F.merge(Sd, on='fn'); D2 = D2[(D2.n_class >= 3) & D2.iou_mean.notna()]
            D2 = keep(m, D2.assign(fn_img=D2.fn))
            b = dict(BASE=D2[B + ['n_class']].values.astype(float), K=D2[K].values.astype(float)) | eblk(m, D2.fn_img)
            out['P2_orig'] = (b, D2.iou_mean.values.astype(float), D2.year.values, {'B': ['BASE'], 'B_K': ['BASE', 'K'], 'B_E': ['BASE', 'E'], 'B_E_K': ['BASE', 'E', 'K']},
                              {'g_K': ('B_K', 'B'), 'g_E': ('B_E', 'B'), 'g_E_over_K': ('B_E_K', 'B_K'), 'g_K_over_E': ('B_E_K', 'B_E')}, D2)
    return out


def describe(T):
    """Descriptive (no reading): what the embedding's extra prediction on P1 lines up with. p_E = OOF prediction with E minus
    without (C0+CONV base); Spearman with each microphysics variable, met variable, kernel coordinate and label share."""
    from s34_n1_test import MET
    res = {}
    for m in ('orig', 'r1', 'n1'):
        b, y, yr, arms, gd, X = T[f'P1_{m}']; s = np.arange(len(y))
        p0 = S._oof(np.hstack([b['C0'], b['CONV']]), y, yr, S.ridge); p1 = S._oof(np.hstack([b['C0'], b['CONV'], b['E']]), y, yr, S.ridge)
        pe = pd.Series(p1 - p0)
        cand = [c for c in MPV + MET + [c for c in X.columns if c.startswith('k_')] + ['cimg', 'cfm', 'cf_terra_common', 'speed10'] if c in X.columns]
        rho = {c: float(pe.corr(X[c].reset_index(drop=True), method='spearman')) for c in cand}
        if m == 'orig':
            L = X[['fn_img']].join(labels_shares(), on='fn_img').fillna(0)
            rho |= {c: float(pe.corr(L[c].reset_index(drop=True), method='spearman')) for c in L.columns if c.startswith('share_')}
        top = dict(sorted(rho.items(), key=lambda kv: -abs(kv[1] if np.isfinite(kv[1]) else 0))[:15])
        res[m] = {'sd_pE': float(pe.std()), 'top15_spearman': top}
    return res


if __name__ == '__main__':
    if STAGE == 'feats': feats(); sys.exit()
    t0 = time.time(); T = build(); log = open(f"out/s98_log{'_dry' if DRY else ''}.txt", 'w')
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
    shared = {'keys': list(T)}
    for k, (b, y, yr, arms, gd, X) in T.items():
        if DRY: y = np.random.default_rng(len(k)).normal(size=len(y))
        shared[k] = (b, y, yr, arms, gd)
        say('rows', k, len(y), 'years', len(np.unique(yr)), 'blocks', {n: v.shape[1] for n, v in b.items()}, 'nan share', {n: round(float(np.isnan(v).mean()), 3) for n, v in b.items()})
    G.update(shared)
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        pts = dict(zip(T, pool.map(gains, list(T))))
        bd = pool.map(_boot, [(i, k) for k in T for i in range(NB)], chunksize=1)
    res = {}
    for k in T:
        Bd = pd.DataFrame([g for kk, g in bd if kk == k]); p = pts[k]
        res[k] = {'n': int(len(T[k][1])), 'point': p, 'ci95': {g: [float(Bd[g].quantile(.025)), float(Bd[g].quantile(.975))] for g in T[k][4]}}
        res[k]['bounded'] = {g: bool(p[g] > 0 and res[k]['ci95'][g][0] > 0) for g in T[k][4]}
        say(k, {g: f"{p[g]:+.4f} [{res[k]['ci95'][g][0]:+.4f},{res[k]['ci95'][g][1]:+.4f}]{'*' if res[k]['bounded'][g] else ''}" for g in T[k][4]})
    P1 = ['P1_orig', 'P1_r1', 'P1_n1']
    ret = [res[k]['point']['g_E_over_CONV_MP'] / res[k]['point']['g_E_over_CONV'] if res[k]['point']['g_E_over_CONV'] > 0 else np.nan for k in P1]
    nb = sum(res[k]['bounded']['g_E_over_CONV_MP'] for k in P1)
    read = {'R1_MICROPHYSICS': ('SURVIVES' if nb >= 2 and np.nanmedian(ret) >= 0.5 else 'PARTLY_ABSORBED' if nb >= 2 else 'ABSORBED'),
            'R1_retention': ret, 'R1_bounded': int(nb),
            'R2_WINDOW_MATCH': ('KERNEL_RESIDUE_SURVIVES' if all(res[f'WM_{k}']['bounded']['g_K_over_CONV_EK'] for k in ('SK2c_n1', 'AQ_n1')) else 'RESIDUE_EXPLAINED_BY_READING'),
            'R3_SCALE': ('WHOLE_SCENE_ADDS' if sum(res[k]['bounded']['g_EW_over_CONV_E'] for k in P1) >= 2 else 'WHOLE_SCENE_DOES_NOT_ADD'),
            'R4_ALBEDO': ('E_ON_ALBEDO' if all(res[f'ALB_{m}']['bounded']['g_E'] for m in ('orig', 'r1')) else 'NOT_SUPPORTED'),
            'R5_P2': ('E_ON_LABELLER_DISAGREEMENT' if res['P2_orig']['bounded']['g_E'] else 'NOT_SUPPORTED'),
            'R6_LABELS': ('LABELS_ADD' if res['P1_orig']['bounded']['g_LAB_over_CONV'] else 'LABELS_DO_NOT_ADD'),
            'R6_LABELS_BEYOND_E': ('LABELS_BEYOND_E' if res['P1_orig']['bounded']['g_LAB_over_CONV_E'] else 'NOT_BEYOND_E')}
    say('READINGS', read)
    out = {'stage': STAGE, 'tasks': res, 'readings': read, 'seconds': round(time.time() - t0)}
    if not DRY: out['describe_P1'] = describe(T); say('describe', json.dumps(out['describe_P1'])[:3000])
    json.dump(out, open(f"out/s98_emb{'_dry' if DRY else ''}.json", 'w'), indent=1, default=float)
