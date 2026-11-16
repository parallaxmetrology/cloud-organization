"""EXPLORATORY (follows s70): is the shared Terra-Aqua part of the cancelling disagreement cloud lying near the detection
threshold of either mask?
Per pass, on the MODIS common area, from the image contrast c = grey - background (the scene rule calls cloud at c > 30):
  Matched outcomes   the cancelling disagreement with the image threshold moved to T = 20, 25, 35, 40, 50 (T = 30 is the
                    stored outcome); leftover after L1 + context and its Terra-Aqua persistence
  Image-only predictors   share of valid pixels with c in 15-30, 30-45, 45-60, >= 60; mean contrast of cloud pixels
  Descriptive (uses MODIS)   contrast in FP blocks (image cloud > MODIS fraction + 0.25) and FN blocks (MODIS > image + 0.25);
                    r1 only: MODIS cloud optical thickness (COT) in FP and FN blocks
All r1 and new-region box-days. Usage: s71_threshold.py feats | test. Writes out/s71_thr_{mode}.csv, out/s71_threshold.json."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
TH = (20, 25, 30, 35, 40, 50)
NB = ['nb15_30', 'nb30_45', 'nb45_60', 'nb60p', 'ccl']
DESC = ['fp_c', 'fp_near', 'fn_c', 'fn_near', 'fp_cot', 'fn_cot', 'fn_thin', 'fn_cotret', 'fp_cotret']


def one(job):
    from s69_subpixel import common
    from s68_cloudtype import contrast
    mode, region, date, ft, fa = job; out = dict(date=date, region=region)
    try:
        g, v, cf, mc = common(region, date, ft, fa, mode)
        if mode == 'r1':
            from s26_threshold_test import decode, L_COT
        for s, p in (('Terra', 't'), ('Aqua', 'a')):
            c = contrast(g[s], v[s]); vv = v[s]
            mp_ = np.repeat(np.repeat(mc, 2, 0), 2, 1) & vv; cv = c[mp_]; m = cf[s][mc]
            for lo, hi, k in ((15, 30, 'nb15_30'), (30, 45, 'nb30_45'), (45, 60, 'nb45_60'), (60, 1e9, 'nb60p')):
                out[f'{k}_{p}'] = float(((cv > lo) & (cv <= hi)).mean())
            out[f'ccl_{p}'] = float(cv[cv > 30].mean()) if (cv > 30).any() else 0.0
            for T in TH:
                ci = (vv & (c > T)).reshape(700, 2, 1050, 2).mean(axis=(1, 3))
                x = ci[mc]; d = x - m
                out[f'mFP{T}_{p}'] = float(np.maximum(d, 0).mean()); out[f'mFN{T}_{p}'] = float(np.maximum(-d, 0).mean()); out[f'mcimg{T}_{p}'] = float(x.mean())
                if T == 30: ci30 = ci
            cb = np.where(vv, c, np.nan).reshape(700, 2, 1050, 2)
            fpb = mc & (ci30 - cf[s] > 0.25); fnb = mc & (cf[s] - ci30 > 0.25)
            pf = cb.transpose(0, 2, 1, 3)[fpb].ravel(); pf = pf[np.isfinite(pf)]; pfc = pf[pf > 30]
            nf = cb.transpose(0, 2, 1, 3)[fnb].ravel(); nf = nf[np.isfinite(nf)]
            out[f'fp_c_{p}'] = float(pfc.mean()) if len(pfc) else np.nan
            out[f'fp_near_{p}'] = float((pfc <= 45).mean()) if len(pfc) else np.nan
            out[f'fn_c_{p}'] = float(nf.mean()) if len(nf) else np.nan
            out[f'fn_near_{p}'] = float(((nf > 15) & (nf <= 30)).mean()) if len(nf) else np.nan
            out[f'nfp_{p}'] = int(fpb.sum()); out[f'nfn_{p}'] = int(fnb.sum())
            if mode == 'r1':
                cot = decode(f'data/markers/cot_{region}_{s}_{date}.png', L_COT)
                for b, k in ((fpb, 'fp'), (fnb, 'fn')):
                    z = cot[b]; f = np.isfinite(z)
                    out[f'{k}_cotret_{p}'] = float(f.mean()) if b.any() else np.nan
                    out[f'{k}_cot_{p}'] = float(np.median(z[f])) if f.any() else np.nan
                    if k == 'fn': out[f'fn_thin_{p}'] = float((z[f] < 3.6).mean()) if f.any() else np.nan
    except Exception as ex:
        out['error'] = str(ex)[:100]
    return out


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'feats':
        L = pd.read_csv('out/s64_leftover.csv')
        modes = [a for a in sys.argv[2:] if a != 'smoke'] or ['r1', 'n1']
        for m in modes:
            D = L[L['mode'] == m]
            if 'smoke' in sys.argv: D = D.head(3)
            jobs = [(m, r.region, int(r.date), r.fn_t, r.fn_a) for r in D.itertuples()]
            with mp.get_context('spawn').Pool(10) as p: R = pd.DataFrame(p.map(one, jobs, chunksize=8))
            R.to_csv(f'out/s71_thr_{m}' + ('_smoke' if 'smoke' in sys.argv else '') + '.csv', index=False)
            print(m, len(R), 'errors', int(R['error'].notna().sum()) if 'error' in R else 0, flush=True)
    else:
        from scipy.stats import spearmanr
        import s36_seek as S, s53_aq as A, s68_cloudtype as C
        from s60_persist_ladder import CG
        g0, _ = S.scenes('orig'); K = g0['K']; res = {}; log = open('out/s71_log.txt', 'w')
        def say(*a):
            s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
        for m in ('r1', 'n1'):
            g, B = C.base(m); Ck = pd.read_csv(f'out/s68_ctx_{m}.csv'); Rs = pd.read_csv(f'out/s71_thr_{m}.csv')
            Rs = Rs[Rs['error'].isna()] if 'error' in Rs else Rs
            D = {t: B[t].merge(Ck, on=['date', 'region']).merge(Rs, on=['date', 'region']).reset_index(drop=True) for t in ('t', 'a')}
            R = {'n': int(len(D['t']))}
            R['check_FP_maxabs'] = max(float((D[t].FP - D[t][f'mFP30_{t}']).abs().max()) for t in ('t', 'a'))
            def run(name, T=30, extra=()):
                per, o = {}, {}
                for t in ('t', 'a'):
                    X = D[t].copy()
                    for c in C.COMP + list(extra): X[c] = X[f'{c}_{t}']
                    if T != 30:
                        X['cimg'] = X[f'mcimg{T}_{t}']; X['cimg_x_cfm'] = X.cimg * X.cfm; X['cimg_var'] = X.cimg * (1 - X.cimg)
                    y, yr = (2 * np.minimum(X[f'mFP{T}_{t}'], X[f'mFN{T}_{t}'])).values, X.year.values
                    p = S._oof(X[g['B'] + A.EX + K + CG + C.COMP + list(extra)].values.astype(float), y, yr, A.R10)
                    o[f'meanD_{t}'] = float(y.mean()); o[f'R2_{t}'] = float(S._r2(y, p)); o[f'cimg_{t}'] = float(X.cimg.mean())
                    per[t] = X[['date', 'region', 'year']].assign(r=y - p)
                o['persist'], o['lag1'], _ = C.persist(per)
                say(m, name, {a: round(b, 4) for a, b in o.items()})
                return o, per
            R['T30'], per = run('L1+context, T=30')
            R['T30+bands'], _ = run('L1+context+bands, T=30', extra=NB)
            for T in TH:
                if T != 30: R[f'T{T}'], _ = run(f'L1+context, T={T}', T=T)
            Z = per['t'].rename(columns={'r': 'r_t'}).merge(per['a'][['date', 'region', 'r']].rename(columns={'r': 'r_a'}), on=['date', 'region'])
            Z = Z.merge(D['t'][['date', 'region'] + [c for c in D['t'].columns if any(c.startswith(k + '_') for k in NB + DESC)]], on=['date', 'region'])
            Z['rb'] = (Z.r_t + Z.r_a) / 2; hi, lo = Z.rb >= Z.rb.quantile(0.85), Z.rb <= Z.rb.quantile(0.15)
            R['desc'] = {}
            for c in NB + DESC:
                if f'{c}_t' not in Z or Z[f'{c}_t'].notna().sum() < 100: continue
                q = (Z[f'{c}_t'] + Z[f'{c}_a']) / 2; ok = q.notna()
                R['desc'][c] = dict(mean=float(q.mean()), ta_corr=float(Z[f'{c}_t'].corr(Z[f'{c}_a'])),
                                    spearman_rb=float(spearmanr(q[ok], Z.rb[ok]).statistic), hi=float(q[hi].mean()), lo=float(q[lo].mean()))
                say(m, 'desc', c, {a: round(b, 4) for a, b in R['desc'][c].items()})
            say(m, 'check FP', R['check_FP_maxabs'])
            res[m] = R
        json.dump(res, open('out/s71_threshold.json', 'w'), indent=1); log.close()
