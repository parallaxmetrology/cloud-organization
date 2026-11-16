"""EXPLORATORY (follows s64-s66): mask the sunglint zone out of the outcome and re-measure.
Per box-day, the MODIS common area is cut to pixels outside glint for BOTH passes (same area for Terra and Aqua):
  g40  glint angle >= 40 deg on both passes
  cm05 Cox-Munk predicted glint reflectance <= 0.05 on both passes (s65 model, box wind at the Terra time)
On the kept area: image block cover (cimg), MODIS cloud fraction (cfm), FP, FN, and kept fraction. Box-days with kept < 0.2
are dropped. Then, against the unmasked outcome on the same box-days: R2 of Cs + 29 + calm glint, Terra-Aqua persistence,
1-day carry-over, high-run count vs shuffles, and the quiet-block (AQ) gain.
Usage: s67_glintmask.py feats | test.  Writes out/s67_mask_{mode}.csv, out/s67_glintmask.json."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
IMG = {'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}
MASKS = ('none', 'g40', 'cm05')


def blk(x): return x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))


def one(job):
    import scene, glint, regions_n1 as N
    from s34_n1_test import decode
    BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}; BOX.update(N.BOX)
    mode, region, date, ft, fa, W = job; out = dict(date=date, region=region)
    try:
        g = {s: scene.load_gray(f"{IMG[mode]}/{fn.replace('/', '__')}") for s, fn in (('Terra', ft), ('Aqua', fa))}
        v = {s: scene.valid_mask(g[s]) for s in g}
        c = {s: blk(scene.cloud_mask(g[s], v[s]).astype(float)) for s in g}
        block = (v['Terra'] & v['Aqua']).reshape(700, 2, 1050, 2).all(axis=(1, 3))
        cf = {s: decode(f'data/modis_cf/{region}_{s}_{date}.png') for s in g}
        mc = block & np.isfinite(cf['Terra']) & np.isfinite(cf['Aqua'])
        s2 = 0.003 + 0.00512 * W; ga, rho = {}, {}
        for s in g:
            a, sza, vza = glint.glint_angle(~scene.gap_mask(g[s]), BOX[region], s, date)
            b = np.deg2rad(np.nan_to_num(a, nan=180.0) / 2)
            r = np.pi * 0.02 * np.exp(-np.tan(np.minimum(b, 1.5)) ** 2 / s2) / (np.pi * s2) / (4 * np.cos(np.deg2rad(sza)) * np.cos(np.deg2rad(np.nan_to_num(vza, nan=0))) * np.cos(b) ** 4)
            ga[s] = blk(np.nan_to_num(a, nan=999.0)); rho[s] = blk(np.where(np.isfinite(a), np.clip(r, 0, 5), 0))
        keep = {'none': mc, 'g40': mc & (ga['Terra'] >= 40) & (ga['Aqua'] >= 40), 'cm05': mc & (rho['Terra'] <= 0.05) & (rho['Aqua'] <= 0.05)}
        for k, m in keep.items():
            out[f'kept_{k}'] = float(m.sum() / max(mc.sum(), 1))
            for s, p in (('Terra', 't'), ('Aqua', 'a')):
                if m.sum() == 0: continue
                d = c[s] - cf[s]
                out[f'cimg_{k}_{p}'] = float(c[s][m].mean()); out[f'cfm_{k}_{p}'] = float(cf[s][m].mean())
                out[f'FP_{k}_{p}'] = float(np.maximum(d, 0)[m].mean()); out[f'FN_{k}_{p}'] = float(np.maximum(-d, 0)[m].mean())
    except Exception as e:
        out['error'] = str(e)[:100]
    return out


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'feats':
        L = pd.read_csv('out/s64_leftover.csv')
        for m in ('r1', 'n1'):
            D = L[L['mode'] == m]
            jobs = [(m, r.region, r.date, r.fn_t, r.fn_a, float(r.speed10_t)) for r in D.itertuples() if np.isfinite(r.speed10_t)]
            with mp.get_context('spawn').Pool(10) as p: R = pd.DataFrame(p.map(one, jobs, chunksize=8))
            R.to_csv(f'out/s67_mask_{m}.csv', index=False); print(m, len(R), 'errors', int(R['error'].notna().sum()) if 'error' in R else 0, flush=True)
    else:
        import s36_seek as S, s50_sweep as W, s53_aq as A, s64_sequences as Q
        from s60_persist_ladder import WF, CG
        g0, X0 = S.scenes('orig'); ref = W.ref_windows(X0[X0.sat_aqua == 0].fn); K = g0['K']; res = {}
        for m in ('r1', 'n1'):
            g, Xall = S.scenes(m); Wd = pd.read_csv(WF[m])[['date', 'region', 'speed10']]; Mk = pd.read_csv(f'out/s67_mask_{m}.csv')
            Mk = Mk[(Mk.kept_g40 >= 0.2) & (Mk.kept_cm05 >= 0.2)]          # same box-days for every variant
            res[m] = {'n_boxdays': int(len(Mk)), 'kept_mean': {k: float(Mk[f'kept_{k}'].mean()) for k in MASKS}}
            base = {}
            for sat, tag, p in ((0, 'Terra', 't'), (1, 'Aqua', 'a')):
                X = Xall[Xall.sat_aqua == sat].merge(Wd, on=['date', 'region']).merge(Mk, on=['date', 'region']).reset_index(drop=True)
                X = X.merge(W.window_feats(X.fn, ref), on='fn', how='left').reset_index(drop=True)
                X['ws'] = X.speed10; X['calm'] = 1 / (X.speed10 + 1)
                for gn in ('25', '40'): X[f'calm_g{gn}'] = X.calm * X[f'glint{gn}']; X[f'ws_g{gn}'] = X.ws * X[f'glint{gn}']
                base[tag] = X
            per = {}
            for k in MASKS:
                rr = {}
                for tag, p in (('Terra', 't'), ('Aqua', 'a')):
                    X = base[tag].copy()
                    X['cimg'], X['cfm'], X['FP'], X['FN'] = X[f'cimg_{k}_{p}'], X[f'cfm_{k}_{p}'], X[f'FP_{k}_{p}'], X[f'FN_{k}_{p}']
                    X['cimg_x_cfm'] = X.cimg * X.cfm; X['cimg_var'] = X.cimg * (1 - X.cimg); X['cfm_var'] = X.cfm * (1 - X.cfm); X['kept'] = X[f'kept_{k}']
                    y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values; C = g['B'] + A.EX + K + CG + ['kept']
                    pr = S._oof(X[C].values.astype(float), y, yr, A.R10); pb = S._oof(X[C + A.BLOCK].values.astype(float), y, yr, A.R10)
                    ph = S._oof(X[C].values.astype(float), y, yr, S.hgb)
                    rr[tag] = dict(mean_D=float(y.mean()), mean_FP=float(X.FP.mean()), R2=float(S._r2(y, pr)), quiet_gain=float(S._r2(y, pb) - S._r2(y, pr)))
                    per[(k, tag)] = X[['date', 'region', 'year']].assign(r=y - pr, rh=y - ph)
                T, Aq = per[(k, 'Terra')], per[(k, 'Aqua')]; P = T.merge(Aq, on=['date', 'region', 'year'], suffixes=('_t', '_a'))
                rr['persist_ridge'] = float(np.corrcoef(P.r_t, P.r_a)[0, 1]); rr['persist_hgb'] = float(np.corrcoef(P.rh_t, P.rh_a)[0, 1])
                T2 = T.assign(t=pd.to_datetime(T.date.astype(str))); Y = T2.assign(t=T2.t + pd.Timedelta(days=1))
                P1 = T2.merge(Y, on=['region', 't'], suffixes=('', '_l')); rr['lag1_terra'] = float(np.corrcoef(P1.r, P1.r_l)[0, 1])
                Lk = P.assign(mode=m, rb=(P.r_t + P.r_a) / 2)
                Q.MODES = (m,); obs = int((Q.runs(Lk).kind == 'high').sum()) if len(Q.runs(Lk)) else 0
                rng = np.random.default_rng(20261101); nl = []
                for i in range(100):
                    Lp = Lk.copy(); Lp['rb'] = Lp.groupby(['region', 'year']).rb.transform(lambda v: rng.permutation(v.values)); Rp = Q.runs(Lp)
                    nl.append(int((Rp.kind == 'high').sum()) if len(Rp) else 0)
                rr['high_runs'] = obs; rr['high_runs_shuffled_mean'] = float(np.mean(nl)); rr['high_runs_shuffled_q99'] = float(np.quantile(nl, 0.99))
                res[m][k] = rr
                print(m, k, {a: ({b: round(c, 4) for b, c in v.items()} if isinstance(v, dict) else round(v, 4)) for a, v in rr.items()}, flush=True)
        json.dump(res, open('out/s67_glintmask.json', 'w'), indent=1)
