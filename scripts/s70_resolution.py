"""EXPLORATORY (follows s69): is the cancelling disagreement, and its shared Terra-Aqua part, a resolution mismatch between
the 1.1-km image mask and the 5-km MOD06 cloud fraction?
Per pass, the full-resolution image cloud mask is smoothed with a moving mean of s x s pixels (s = 3, 5, 9, 15, 25; about 3, 6,
10, 17, 28 km; valid pixels only) and averaged to the 2-px block grid (ci_s; s = 1 is the unsmoothed ci of the outcome).
  Effective scale   correlation of the MODIS fraction with ci_s over the common area (descriptive)
  Image-only predictors   Dsim_s = mean |ci - ci_s| and 2 min(FP, FN) of ci against ci_s: the cancelling disagreement the image
                    would show against a blurred copy of itself; no MODIS input
  Matched outcome   the cancelling disagreement of ci_s against MODIS (image blurred before comparison)
All r1 and new-region box-days. Usage: s70_resolution.py feats | test. Writes out/s70_res_{mode}.csv, out/s70_resolution.json."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
SC = (1, 3, 5, 9, 15, 25)
DS = [f'dabs{s}' for s in SC[1:]]


def one(job):
    import scene
    from scipy.ndimage import uniform_filter
    from s69_subpixel import common
    mode, region, date, ft, fa = job; out = dict(date=date, region=region)
    try:
        g, v, cf, mc = common(region, date, ft, fa, mode)
        for s, p in (('Terra', 't'), ('Aqua', 'a')):
            cm = scene.cloud_mask(g[s], v[s]); vf = v[s].astype(float)
            ci = cm.reshape(700, 2, 1050, 2).mean(axis=(1, 3)); c1 = ci[mc]; m = cf[s][mc]
            for k in SC:
                if k == 1: cs = ci
                else:
                    sm = uniform_filter(cm * vf, k) / np.maximum(uniform_filter(vf, k), 1e-9)
                    cs = sm.reshape(700, 2, 1050, 2).mean(axis=(1, 3))
                x = cs[mc]
                out[f'corr{k}_{p}'] = float(np.corrcoef(x, m)[0, 1]) if x.std() > 0 and m.std() > 0 else np.nan
                d = x - m; out[f'mFP{k}_{p}'] = float(np.maximum(d, 0).mean()); out[f'mFN{k}_{p}'] = float(np.maximum(-d, 0).mean())
                out[f'mcimg{k}_{p}'] = float(x.mean())
                if k > 1:
                    e = c1 - x
                    out[f'dabs{k}_{p}'] = float(np.abs(e).mean()); out[f'dcan{k}_{p}'] = float(2 * min(np.maximum(e, 0).mean(), np.maximum(-e, 0).mean()))
    except Exception as ex:
        out['error'] = str(ex)[:100]
    return out


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'feats':
        L = pd.read_csv('out/s64_leftover.csv')
        for m in ('r1', 'n1'):
            D = L[L['mode'] == m]
            jobs = [(m, r.region, int(r.date), r.fn_t, r.fn_a) for r in D.itertuples()]
            with mp.get_context('spawn').Pool(10) as p: R = pd.DataFrame(p.map(one, jobs, chunksize=8))
            R.to_csv(f'out/s70_res_{m}.csv', index=False)
            print(m, len(R), 'errors', int(R['error'].notna().sum()) if 'error' in R else 0, flush=True)
    else:
        import s36_seek as S, s53_aq as A, s68_cloudtype as C
        from s60_persist_ladder import CG
        g0, _ = S.scenes('orig'); K = g0['K']; res = {}; log = open('out/s70_log.txt', 'w')
        def say(*a):
            s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
        for m in ('r1', 'n1'):
            g, B = C.base(m); Ck = pd.read_csv(f'out/s68_ctx_{m}.csv'); Rs = pd.read_csv(f'out/s70_res_{m}.csv')
            Rs = Rs[Rs['error'].isna()] if 'error' in Rs else Rs
            D = {t: B[t].merge(Ck, on=['date', 'region']).merge(Rs, on=['date', 'region']).reset_index(drop=True) for t in ('t', 'a')}
            R = {'n': int(len(D['t']))}
            R['check_FP_maxabs'] = max(float((D[t].FP - D[t][f'mFP1_{t}']).abs().max()) for t in ('t', 'a'))
            R['corr_by_scale'] = {f'{k}': [float(D['t'][f'corr{k}_t'].mean()), float(D['a'][f'corr{k}_a'].mean())] for k in SC}
            def run(name, outcome_k=1, extra=(), comp=True):
                per, o = {}, {}
                for t in ('t', 'a'):
                    X = D[t].copy()
                    for c in C.COMP: X[c] = X[f'{c}_{t}']
                    for c in extra: X[c] = X[f'{c}_{t}']
                    if outcome_k != 1:
                        X['cimg'] = X[f'mcimg{outcome_k}_{t}']; X['cimg_x_cfm'] = X.cimg * X.cfm; X['cimg_var'] = X.cimg * (1 - X.cimg)
                    FP, FN = X[f'mFP{outcome_k}_{t}'], X[f'mFN{outcome_k}_{t}']
                    y, yr = (2 * np.minimum(FP, FN)).values, X.year.values
                    cols = g['B'] + A.EX + K + CG + (C.COMP if comp else []) + list(extra)
                    p = S._oof(X[cols].values.astype(float), y, yr, A.R10)
                    o[f'meanD_{t}'] = float(y.mean()); o[f'R2_{t}'] = float(S._r2(y, p))
                    per[t] = X[['date', 'region', 'year']].assign(r=y - p)
                o['persist'], o['lag1'], _ = C.persist(per)
                say(m, name, {a: round(b, 4) for a, b in o.items()})
                return o
            R['L1'] = run('L1', comp=False)
            R['L1+context'] = run('L1+context')
            R['L1+context+blur'] = run('L1+context+blur', extra=DS)
            R['L1+blur'] = run('L1+blur', extra=DS, comp=False)
            for k in SC[1:]:
                R[f'matched_s{k}'] = run(f'matched outcome s{k} (L1+context)', outcome_k=k)
            say(m, 'corr by scale', {a: [round(x, 3) for x in b] for a, b in R['corr_by_scale'].items()}, 'check FP', R['check_FP_maxabs'])
            res[m] = R
        json.dump(res, open('out/s70_resolution.json', 'w'), indent=1); log.close()
