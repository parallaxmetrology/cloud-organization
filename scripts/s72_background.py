"""EXPLORATORY (follows s71): is the shared Terra-Aqua part of the cancelling disagreement a regime-dependent bias of the image
mask's background estimate?
The scene rule calls cloud where grey - bg > 30, bg = 10th percentile of grey over 151 px (~166 km; computed on a 1/4 grid).
In open scenes bg sits on clear sea; where most of a window is cloud it is raised, so the mask under-calls cloud there.
Per pass, on the MODIS common area:
  Alternative backgrounds (same threshold 30): p5 = 5th percentile, 151 px; w75 = 10th percentile, 75 px; w301 = 10th
                    percentile, 301 px; clear = a single scene-wide clear-sea level (2nd percentile of valid grey).
                    Matched outcome for each; leftover after L1 + context; Terra-Aqua persistence.
  Image-only predictors (default bg): mean bg elevation above the clear-sea level, its SD, elevation under image cloud,
                    share of pixels with elevation > 15, clear-sea level itself.
All r1 and new-region box-days. Usage: s72_background.py feats [r1|n1] [smoke] | test. Writes out/s72_bg_{mode}.csv, out/s72_background.json."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
VAR = {'p5': (5, 151, 4), 'w75': (10, 75, 4), 'w301': (10, 301, 8)}   # w301 on a 1/8 grid for speed
BGP = ['bg_elev', 'bg_sd', 'bg_elev_cl', 'bg_hi', 'clear_lvl']


def bgmap(g, valid, pct, size, step=4):  # scene.cloud_mask background, with percentile, window and grid step as parameters (step 4 = scene rule)
    from scipy.ndimage import gaussian_filter, percentile_filter, zoom
    vs = valid[::step, ::step].astype(float); small = g[::step, ::step] * vs
    fill = gaussian_filter(small, 40 / step) / np.maximum(gaussian_filter(vs, 40 / step), 1e-6)
    small = np.where(vs > 0, small, fill)
    bg = percentile_filter(small, pct, size=size // step)
    return zoom(bg, (g.shape[0] / small.shape[0], g.shape[1] / small.shape[1]), order=1)[:g.shape[0], :g.shape[1]]


def one(job):
    from s69_subpixel import common
    mode, region, date, ft, fa = job; out = dict(date=date, region=region)
    try:
        g, v, cf, mc = common(region, date, ft, fa, mode)
        for s, p in (('Terra', 't'), ('Aqua', 'a')):
            G, vv = g[s].astype(float), v[s]; m = cf[s][mc]
            clear = float(np.percentile(G[vv], 2)); out[f'clear_lvl_{p}'] = clear
            bgs = {'base': bgmap(G, vv, 10, 151), 'clear': np.full(G.shape, clear)}
            for k, (pc, sz, st) in VAR.items(): bgs[k] = bgmap(G, vv, pc, sz, st)
            mp_ = np.repeat(np.repeat(mc, 2, 0), 2, 1) & vv
            for k, bg in bgs.items():
                ci = (vv & ((G - bg) > 30)).reshape(700, 2, 1050, 2).mean(axis=(1, 3))
                x = ci[mc]; d = x - m
                out[f'mFP_{k}_{p}'] = float(np.maximum(d, 0).mean()); out[f'mFN_{k}_{p}'] = float(np.maximum(-d, 0).mean()); out[f'mcimg_{k}_{p}'] = float(x.mean())
            e = (bgs['base'] - clear)[mp_]; cl = ((G - bgs['base']) > 30)[mp_]
            out[f'bg_elev_{p}'] = float(e.mean()); out[f'bg_sd_{p}'] = float(e.std())
            out[f'bg_elev_cl_{p}'] = float(e[cl].mean()) if cl.any() else float(e.mean())
            out[f'bg_hi_{p}'] = float((e > 15).mean())
    except Exception as ex:
        out['error'] = str(ex)[:100]
    return out


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'feats':
        L = pd.read_csv('out/s64_leftover.csv'); smoke = 'smoke' in sys.argv
        for m in [a for a in sys.argv[2:] if a != 'smoke'] or ['r1', 'n1']:
            D = L[L['mode'] == m].head(3) if smoke else L[L['mode'] == m]
            jobs = [(m, r.region, int(r.date), r.fn_t, r.fn_a) for r in D.itertuples()]
            with mp.get_context('spawn').Pool(10) as p: R = pd.DataFrame(p.map(one, jobs, chunksize=8))
            R.to_csv(f'out/s72_bg_{m}' + ('_smoke' if smoke else '') + '.csv', index=False)
            print(m, len(R), 'errors', int(R['error'].notna().sum()) if 'error' in R else 0, flush=True)
    else:
        from scipy.stats import spearmanr
        import s36_seek as S, s53_aq as A, s68_cloudtype as C
        from s60_persist_ladder import CG
        g0, _ = S.scenes('orig'); K = g0['K']; res = {}; log = open('out/s72_log.txt', 'w')
        def say(*a):
            s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
        for m in ('r1', 'n1'):
            g, B = C.base(m); Ck = pd.read_csv(f'out/s68_ctx_{m}.csv'); Rs = pd.read_csv(f'out/s72_bg_{m}.csv')
            Rs = Rs[Rs['error'].isna()] if 'error' in Rs else Rs
            D = {t: B[t].merge(Ck, on=['date', 'region']).merge(Rs, on=['date', 'region']).reset_index(drop=True) for t in ('t', 'a')}
            R = {'n': int(len(D['t']))}
            R['check_FP_maxabs'] = max(float((D[t].FP - D[t][f'mFP_base_{t}']).abs().max()) for t in ('t', 'a'))
            def run(name, k='base', extra=()):
                per, o = {}, {}
                for t in ('t', 'a'):
                    X = D[t].copy()
                    for c in C.COMP + list(extra): X[c] = X[f'{c}_{t}']
                    if k != 'base':
                        X['cimg'] = X[f'mcimg_{k}_{t}']; X['cimg_x_cfm'] = X.cimg * X.cfm; X['cimg_var'] = X.cimg * (1 - X.cimg)
                    y, yr = (2 * np.minimum(X[f'mFP_{k}_{t}'], X[f'mFN_{k}_{t}'])).values, X.year.values
                    p = S._oof(X[g['B'] + A.EX + K + CG + C.COMP + list(extra)].values.astype(float), y, yr, A.R10)
                    o[f'meanD_{t}'] = float(y.mean()); o[f'R2_{t}'] = float(S._r2(y, p)); o[f'cimg_{t}'] = float(X.cimg.mean())
                    per[t] = X[['date', 'region', 'year']].assign(r=y - p)
                o['persist'], o['lag1'], _ = C.persist(per)
                say(m, name, {a: round(b, 4) for a, b in o.items()})
                return o, per
            R['base'], per = run('L1+context, scene background')
            R['base+bgp'], _ = run('L1+context + background predictors', extra=BGP)
            for k in ('p5', 'w75', 'w301', 'clear'): R[k], _ = run(f'L1+context, background {k}', k=k)
            Z = per['t'].rename(columns={'r': 'r_t'}).merge(per['a'][['date', 'region', 'r']].rename(columns={'r': 'r_a'}), on=['date', 'region'])
            Z = Z.merge(D['t'][['date', 'region'] + [f'{c}_{t}' for c in BGP for t in ('t', 'a')]], on=['date', 'region'])
            Z['rb'] = (Z.r_t + Z.r_a) / 2; hi, lo = Z.rb >= Z.rb.quantile(0.85), Z.rb <= Z.rb.quantile(0.15)
            R['desc'] = {}
            for c in BGP:
                q = (Z[f'{c}_t'] + Z[f'{c}_a']) / 2
                R['desc'][c] = dict(mean=float(q.mean()), ta_corr=float(Z[f'{c}_t'].corr(Z[f'{c}_a'])), spearman_rb=float(spearmanr(q, Z.rb).statistic),
                                    hi=float(q[hi].mean()), lo=float(q[lo].mean()))
                say(m, 'desc', c, {a: round(b, 4) for a, b in R['desc'][c].items()})
            say(m, 'check FP', R['check_FP_maxabs'])
            res[m] = R
        json.dump(res, open('out/s72_background.json', 'w'), indent=1); log.close()
