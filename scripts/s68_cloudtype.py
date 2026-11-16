"""EXPLORATORY (follows s67): does the persistent shared leftover sit with a particular cloud type or local cloud context?
Two arms, same design as the glint mask (s67): the MODIS common area is cut to blocks in (only_k) or outside (drop_k) a
context, the same area for Terra and Aqua (a block is in the context if it is on either pass); box-days with kept < 0.2 are
dropped; persistence etc. are compared with the unmasked outcome on the SAME box-days.
Arm B, image context (orig, r1, n1). Per pass, on the 2-px block grid; neighbourhood = 9 x 9 blocks (~20 km):
  sparse    neighbourhood image cover 0.02-0.35       broken  0.35-0.80        overcast >= 0.80
  smallfield  >= half the neighbourhood cloud area lies in objects of <= 25 px (~25 km2): small-cumulus fields
  thin      >= half the neighbourhood cloud pixels are faint (contrast over background 30-45 grey levels, threshold 30)
Arm A, human cloud type (orig only; labels drawn separately on the Terra and Aqua images): a block is pattern P where at
least half of that scene's labelers marked P; 'unlab' = no pattern on either pass.
Also composition predictors (image only, never MODIS, so they do not leak the outcome): per-pass area shares of each context,
small/large-object cloud cover, faint share, edge density; and for orig the labelers' mean area per pattern.
Usage: s68_cloudtype.py feats | test.  Writes out/s68_ctx_{mode}.csv, out/s68_cloudtype.json, out/s68_log.txt."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
IMG = {'orig': 'data/scenes', 'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}
CTX = ['sparse', 'broken', 'overcast', 'smallfield', 'thin']
PAT = ['Sugar', 'Flower', 'Fish', 'Gravel']
COMP = ['a_clear', 'a_sparse', 'a_broken', 'a_overcast', 'a_smallfield', 'a_thin', 'cf_small', 'cf_large', 'faint_share', 'edge_density']
LAB = 'data/labels/preprocessed_data_original_annos_full.csv'


def blk(x): return x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))


def contrast(g, valid):          # scene.cloud_mask, returning the contrast as well (mask = valid & contrast > 30)
    from scipy.ndimage import gaussian_filter, percentile_filter, zoom
    vs = valid[::4, ::4].astype(float); small = g[::4, ::4] * vs
    fill = gaussian_filter(small, 10) / np.maximum(gaussian_filter(vs, 10), 1e-6)
    small = np.where(vs > 0, small, fill)
    bg = percentile_filter(small, 10, size=151 // 4)
    bg = zoom(bg, (g.shape[0] / small.shape[0], g.shape[1] / small.shape[1]), order=1)[:g.shape[0], :g.shape[1]]
    return g - bg


def labmap(rows):                # fraction of labelers marking each pattern, 140 x 210 grid -> block grid (factor 5)
    if rows is None or len(rows) == 0: return None
    S, GW, GH = 10, 210, 140; cls = {}
    for r in rows:
        cid, lab, x, y, w, h = r
        if lab not in PAT: cls.setdefault(cid, np.zeros((4, GH, GW), bool)); continue
        m = cls.setdefault(cid, np.zeros((4, GH, GW), bool)); k = PAT.index(lab)
        x0, y0 = max(0, int(x // S)), max(0, int(y // S)); x1, y1 = min(GW, int(np.ceil((x + w) / S))), min(GH, int(np.ceil((y + h) / S)))
        m[k, y0:y1, x0:x1] = True
    P = np.mean(np.stack(list(cls.values())).astype(float), axis=0)
    return P.repeat(5, axis=1).repeat(5, axis=2), len(cls)


def one(job):
    import scene
    from scipy.ndimage import label, uniform_filter
    from s34_n1_test import decode
    mode, region, date, ft, fa, lt, la = job; out = dict(date=date, region=region)
    try:
        g = {s: scene.load_gray(f"{IMG[mode]}/{fn.replace('/', '__')}") for s, fn in (('Terra', ft), ('Aqua', fa))}
        v = {s: scene.valid_mask(g[s]) for s in g}
        block = (v['Terra'] & v['Aqua']).reshape(700, 2, 1050, 2).all(axis=(1, 3))
        cf = {s: decode(f'data/modis_cf/{region}_{s}_{date}.png') for s in g}
        mc = block & np.isfinite(cf['Terra']) & np.isfinite(cf['Aqua'])
        if mc.sum() < 1000: raise ValueError('small common area')
        ci, ctx = {}, {}
        for s, p in (('Terra', 't'), ('Aqua', 'a')):
            con = contrast(g[s], v[s]); cm = v[s] & (con > 30)
            lab, n = label(cm, structure=np.ones((3, 3)))
            size = np.bincount(lab.ravel()); size[0] = 0; psz = size[lab]
            c = blk(cm.astype(float)); ci[s] = c
            sm, lg, fa_ = blk((cm & (psz <= 25)).astype(float)), blk((cm & (psz > 500)).astype(float)), blk((cm & (con <= 45)).astype(float))
            edge = cm & ~(np.roll(cm, 1, 0) & np.roll(cm, -1, 0) & np.roll(cm, 1, 1) & np.roll(cm, -1, 1))
            w = mc.astype(float); W = np.maximum(uniform_filter(w, 9), 1e-9)
            nb = lambda x: uniform_filter(x * w, 9) / W
            nc, ns, nf = nb(c), nb(sm), nb(fa_)
            k = {'sparse': (nc >= 0.02) & (nc < 0.35), 'broken': (nc >= 0.35) & (nc < 0.8), 'overcast': nc >= 0.8,
                 'smallfield': (nc >= 0.02) & (ns >= 0.5 * nc), 'thin': (nc >= 0.02) & (nf >= 0.5 * nc)}
            ctx[s] = k; A = mc.sum()
            out[f'a_clear_{p}'] = float(((nc < 0.02) & mc).sum() / A)
            for kk in CTX: out[f'a_{kk}_{p}'] = float((k[kk] & mc).sum() / A)
            cc = max(c[mc].sum(), 1e-9)
            out[f'cf_small_{p}'] = float(sm[mc].mean()); out[f'cf_large_{p}'] = float(lg[mc].mean())
            out[f'faint_share_{p}'] = float(fa_[mc].sum() / cc); out[f'edge_density_{p}'] = float(blk(edge.astype(float))[mc].mean())
        U = {kk: ctx['Terra'][kk] | ctx['Aqua'][kk] for kk in CTX}
        keep = {'none': mc}
        for kk in CTX: keep[f'drop_{kk}'] = mc & ~U[kk]; keep[f'only_{kk}'] = mc & U[kk]
        if lt is not None and la is not None:
            Lm = {s: labmap(r) for s, r in (('Terra', lt), ('Aqua', la))}
            if Lm['Terra'] is not None and Lm['Aqua'] is not None:
                anyp = np.zeros_like(mc)
                for i, P in enumerate(PAT):
                    UP = (Lm['Terra'][0][i] >= 0.5) | (Lm['Aqua'][0][i] >= 0.5); anyp |= UP
                    keep[f'only_{P}'] = mc & UP; keep[f'drop_{P}'] = mc & ~UP
                    for s, p in (('Terra', 't'), ('Aqua', 'a')): out[f'lab_{P}_{p}'] = float(Lm[s][0][i][mc].mean())
                keep['only_unlab'] = mc & ~anyp
                for s, p in (('Terra', 't'), ('Aqua', 'a')): out[f'nlab_{p}'] = Lm[s][1]
        for kk, m in keep.items():
            out[f'kept_{kk}'] = float(m.sum() / mc.sum())
            if m.sum() == 0: continue
            for s, p in (('Terra', 't'), ('Aqua', 'a')):
                d = ci[s] - cf[s]
                out[f'cimg_{kk}_{p}'] = float(ci[s][m].mean()); out[f'cfm_{kk}_{p}'] = float(cf[s][m].mean())
                out[f'FP_{kk}_{p}'] = float(np.maximum(d, 0)[m].mean()); out[f'FN_{kk}_{p}'] = float(np.maximum(-d, 0)[m].mean())
                # share of the pass's whole-box FP that falls in this area (descriptive only)
                out[f'FPshare_{kk}_{p}'] = float(np.maximum(d, 0)[m].sum() / max(np.maximum(d, 0)[mc].sum(), 1e-9))
    except Exception as e:
        out['error'] = str(e)[:100]
    return out


def pairs(m):
    import s36_seek as S
    _, X = S.scenes(m)
    T, A = X[X.sat_aqua == 0][['date', 'region', 'fn']], X[X.sat_aqua == 1][['date', 'region', 'fn']]
    return T.merge(A, on=['date', 'region'], suffixes=('_t', '_a'))


def labels():
    a = pd.read_csv(LAB, usecols=['fn', 'classification_id', 'tool_label', 'x', 'y', 'width', 'height'], low_memory=False)
    return {fn: list(zip(z.classification_id, z.tool_label, z.x, z.y, z.width, z.height)) for fn, z in a.groupby('fn')}


def base(m):
    """Per-pass design matrices (L1 predictors) for the pairs of mode m, as s64.leftover, without the outcome."""
    import s36_seek as S
    from s60_persist_ladder import WF
    g, Xall = S.scenes(m); Wd = pd.read_csv(WF[m])[['date', 'region', 'speed10']]; out = {}
    for sat, tag in ((0, 't'), (1, 'a')):
        X = Xall[Xall.sat_aqua == sat].merge(Wd, on=['date', 'region'], how='left').reset_index(drop=True)
        X['ws'] = X.speed10; X['calm'] = 1 / (X.speed10 + 1)
        for gn in ('25', '40'): X[f'calm_g{gn}'] = X.calm * X[f'glint{gn}']; X[f'ws_g{gn}'] = X.ws * X[f'glint{gn}']
        out[tag] = X
    return g, out


def persist(per):
    T, Aq = per['t'], per['a']; P = T.merge(Aq, on=['date', 'region', 'year'], suffixes=('_t', '_a'))
    r = float(np.corrcoef(P.r_t, P.r_a)[0, 1])
    T2 = T.assign(t=pd.to_datetime(T.date.astype(str))); Y = T2.assign(t=T2.t + pd.Timedelta(days=1))
    P1 = T2.merge(Y, on=['region', 't'], suffixes=('', '_l'))
    return r, float(np.corrcoef(P1.r, P1.r_l)[0, 1]) if len(P1) > 30 else np.nan, P


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'feats':
        LB = labels()
        for m in ('orig', 'r1', 'n1'):
            P = pairs(m)
            jobs = [(m, r.region, r.date, r.fn_t, r.fn_a, LB.get(r.fn_t) if m == 'orig' else None, LB.get(r.fn_a) if m == 'orig' else None) for r in P.itertuples()]
            with mp.get_context('spawn').Pool(10) as p: R = pd.DataFrame(p.map(one, jobs, chunksize=8))
            R.to_csv(f'out/s68_ctx_{m}.csv', index=False)
            print(m, len(R), 'errors', int(R['error'].notna().sum()) if 'error' in R else 0, flush=True)
    else:
        import s36_seek as S, s53_aq as A, s64_sequences as Q
        from s60_persist_ladder import CG
        g0, _ = S.scenes('orig'); K = g0['K']; res = {}; log = open('out/s68_log.txt', 'w')
        def say(*a):
            s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
        for m in ('orig', 'r1', 'n1'):
            g, B = base(m); C0 = g['B'] + A.EX + K + CG
            Ck = pd.read_csv(f'out/s68_ctx_{m}.csv'); Ck = Ck[Ck['error'].isna()] if 'error' in Ck else Ck
            D = {tag: B[tag].merge(Ck, on=['date', 'region']).reset_index(drop=True) for tag in ('t', 'a')}
            R = {'n_boxdays': int(len(D['t']))}
            # check: recomputed whole-box outcome reproduces the stored one
            R['check_FP_maxabs'] = max(float((D[t].FP - D[t][f'FP_none_{t}']).abs().max()) for t in ('t', 'a'))
            R['check_cfm_maxabs'] = max(float((D[t].cfm - D[t][f'cfm_none_{t}']).abs().max()) for t in ('t', 'a'))
            say(m, 'boxdays', R['n_boxdays'], 'check FP', round(R['check_FP_maxabs'], 6), 'cfm', round(R['check_cfm_maxabs'], 6))
            def fit(variant, sel, extra=()):
                per = {}; out = {}
                for t in ('t', 'a'):
                    X = D[t][sel].reset_index(drop=True).copy()
                    if variant != 'whole':
                        X['cimg'], X['cfm'], X['FP'], X['FN'] = X[f'cimg_{variant}_{t}'], X[f'cfm_{variant}_{t}'], X[f'FP_{variant}_{t}'], X[f'FN_{variant}_{t}']
                        X['cimg_x_cfm'] = X.cimg * X.cfm; X['cimg_var'] = X.cimg * (1 - X.cimg); X['cfm_var'] = X.cfm * (1 - X.cfm); X['kept'] = X[f'kept_{variant}']
                    for c in extra: X[c] = X[f'{c}_{t}']
                    y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
                    C = C0 + (['kept'] if variant != 'whole' else []) + list(extra)
                    p = S._oof(X[C].values.astype(float), y, yr, A.R10)
                    out[f'R2_{t}'] = float(S._r2(y, p)); out[f'meanD_{t}'] = float(y.mean())
                    per[t] = X[['date', 'region', 'year']].assign(r=y - p)
                out['persist'], out['lag1'], P = persist(per)
                return out, P
            # Arm B / A masks: paired against the unmasked outcome on the same box-days
            variants = [f'{w}_{k}' for k in CTX for w in ('drop', 'only')]
            if m == 'orig': variants += [f'{w}_{k}' for k in PAT for w in ('drop', 'only')] + ['only_unlab']
            R['masks'] = {}
            for v in variants:
                if f'kept_{v}' not in D['t']: continue
                sel = (D['t'][f'kept_{v}'] >= 0.2).values & D['t'][f'FP_{v}_t'].notna().values & D['t'][f'FP_{v}_a'].notna().values
                if sel.sum() < 300: R['masks'][v] = {'n': int(sel.sum()), 'skipped': True}; continue
                ref, _ = fit('none', sel); res_v, _ = fit(v, sel)
                share = float(np.nanmean(np.r_[D['t'][sel][f'FPshare_{v}_t'], D['t'][sel][f'FPshare_{v}_a']]))
                R['masks'][v] = dict(n=int(sel.sum()), kept_mean=float(D['t'][sel][f'kept_{v}'].mean()), FP_share=share,
                                     persist_none=ref['persist'], persist_masked=res_v['persist'], lag1_none=ref['lag1'], lag1_masked=res_v['lag1'],
                                     R2_none=(ref['R2_t'] + ref['R2_a']) / 2, R2_masked=(res_v['R2_t'] + res_v['R2_a']) / 2)
                say(m, v, {a: round(b, 3) if isinstance(b, float) else b for a, b in R['masks'][v].items()})
            # composition rungs (whole box, all box-days)
            allsel = np.ones(len(D['t']), bool)
            w0, P0 = fit('whole', allsel); R['rung_L1'] = w0
            w1, P1 = fit('whole', allsel, COMP); R['rung_L1+context'] = w1
            say(m, 'rung L1', {a: round(b, 4) for a, b in w0.items()}); say(m, 'rung L1+context', {a: round(b, 4) for a, b in w1.items()})
            if m == 'orig':
                ls = D['t'][[f'lab_{P}_t' for P in PAT] + [f'lab_{P}_a' for P in PAT]].notna().all(axis=1).values
                LABC = [f'lab_{P}' for P in PAT]
                a0, _ = fit('whole', ls); a1, _ = fit('whole', ls, LABC); a2, _ = fit('whole', ls, COMP + LABC)
                R['labels'] = {'n': int(ls.sum()), 'L1': a0, 'L1+labels': a1, 'L1+context+labels': a2}
                say(m, 'labels n', int(ls.sum()), 'L1', {a: round(b, 4) for a, b in a0.items()}, '| +labels', {a: round(b, 4) for a, b in a1.items()}, '| +context+labels', {a: round(b, 4) for a, b in a2.items()})
                # mean L1 leftover (box-day mean of both passes) by the box's dominant labelled pattern
                Pd = P0.merge(D['t'][['date', 'region'] + [f'lab_{P}_t' for P in PAT] + [f'lab_{P}_a' for P in PAT]], on=['date', 'region'])
                for P in PAT: Pd[P] = (Pd[f'lab_{P}_t'] + Pd[f'lab_{P}_a']) / 2
                Pd = Pd.dropna(subset=PAT); Pd['dom'] = Pd[PAT].idxmax(axis=1); Pd['rb'] = (Pd.r_t + Pd.r_a) / 2
                R['leftover_by_dominant_pattern'] = {k: dict(n=int(len(z)), mean_rb=float(z.rb.mean()), persist=float(np.corrcoef(z.r_t, z.r_a)[0, 1]))
                                                     for k, z in Pd.groupby('dom')}
                say(m, 'by dominant pattern', {k: {a: round(b, 4) for a, b in v.items()} for k, v in R['leftover_by_dominant_pattern'].items()})
            res[m] = R
        json.dump(res, open('out/s68_cloudtype.json', 'w'), indent=1); log.close()
