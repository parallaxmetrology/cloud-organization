"""EXPLORATORY (follows s72): is the shared Terra-Aqua part of the cancelling disagreement specific to the MODIS cloud
processing? Swap the Aqua-time reference from MODIS to VIIRS SNPP and see whether the shared part survives.
Data from the VM preparation (s43): GIBS Cloud_Top_Height_Day snapshots for MODIS Aqua (MYD06) and VIIRS SNPP (CLDPROP,
continuity algorithm) on the box grid (cloudy = height retrieved), CMR granule times per pixel. VIIRS overpasses drift
relative to Aqua, so only blocks where the two are close in time are used.
Per box-day (r1 and new-region box-days with VM data), on the MODIS common area restricted to blocks where VIIRS and MODIS
Aqua are both covered and within 40 min (n40) or 20 min (n20) of each other:
  Terra outcome   image (Terra) against the MODIS Terra cloud fraction (stored reference), on the same area
  Aqua outcomes   image (Aqua) against: cf = MODIS Aqua cloud fraction (stored reference, control); M = MODIS Aqua height mask;
                  V = VIIRS SNPP height mask; M3, V3 = the same masks smoothed 3 x 3 grid pixels (about 7 km)
Leftover after L1 + context (cover terms recomputed on the area; mean time offset added), Terra-Aqua persistence per Aqua reference,
and the Terra-Aqua covariance of the leftovers (independent noise added by a reference lowers the correlation but not the covariance).
Usage: s73_viirs_swap.py feats [r1|n1] [smoke] | test. Writes out/s73_vs_{mode}.csv, out/s73_viirs_swap.json."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
REFS = ('cf', 'M', 'V', 'M3', 'V3')
SUBS = {'n40': 40, 'n20': 20}


def up5(x): return np.repeat(np.repeat(x, 5, 0), 5, 1)


def one(job):
    from s69_subpixel import common
    import scene, passtime, regions_n1 as N
    import s44_vm_outcome as VM
    from s43_fetch_vm import BOX
    from scipy.ndimage import binary_erosion, uniform_filter
    N.install()
    mode, region, date, ft, fa = job; out = dict(date=date, region=region)
    try:
        g, v, cf, mc = common(region, date, ft, fa, mode)
        rec = json.load(open(f'data/vm/cmr/{region}_{date}.json'))
        box = BOX[region]; centre = (box[0] + box[1]) / 2; pts = VM.grid(box)
        expect = passtime.pass_utc(date, region, 'Aqua')
        TM, TV = VM.time_map(rec['M'], pts, centre, expect), VM.time_map(rec['V'], pts, centre, expect)
        cM = VM.cloud(f'data/vm/masks/{region}_{date}_M.png').astype(float); cV = VM.cloud(f'data/vm/masks/{region}_{date}_V.png').astype(float)
        cov = binary_erosion(np.isfinite(TM) & np.isfinite(TV), iterations=10)
        full = up5(VM.blk(cov).all(axis=(1, 3)))
        dtb = up5(np.abs(np.nanmean(VM.blk(np.where(cov, TM - TV, np.nan)), axis=(1, 3))))
        ci = {s: scene.cloud_mask(g[s], v[s]).reshape(700, 2, 1050, 2).mean(axis=(1, 3)) for s in ('Terra', 'Aqua')}
        ref_a = {'cf': cf['Aqua'], 'M': cM, 'V': cV, 'M3': uniform_filter(cM, 3), 'V3': uniform_filter(cV, 3)}
        for sub, lim in SUBS.items():
            sel = mc & full & (dtb <= lim)
            out[f'frac_{sub}'] = float(sel.sum() / max(mc.sum(), 1)); out[f'n_{sub}'] = int(sel.sum())
            if sel.sum() < 50: continue
            out[f'dt_{sub}'] = float(dtb[sel].mean())
            pairs = [('t', 'cf', ci['Terra'], cf['Terra'])] + [('a', k, ci['Aqua'], r) for k, r in ref_a.items()]
            for p, k, x, r in pairs:
                d = x[sel] - r[sel]
                out[f'FP_{sub}_{p}_{k}'] = float(np.maximum(d, 0).mean()); out[f'FN_{sub}_{p}_{k}'] = float(np.maximum(-d, 0).mean())
                out[f'ref_{sub}_{p}_{k}'] = float(r[sel].mean()); out[f'cimg_{sub}_{p}'] = float(x[sel].mean())
    except Exception as ex:
        out['error'] = str(ex)[:100]
    return out


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'feats':
        L = pd.read_csv('out/s64_leftover.csv'); P = pd.read_csv('data/vm/PASSES.csv')[['region', 'date']]
        P = P[[os.path.exists(f'data/vm/cmr/{r.region}_{r.date}.json') and os.path.exists(f'data/vm/masks/{r.region}_{r.date}_V.png') for r in P.itertuples()]]
        L = L.merge(P, on=['region', 'date']); smoke = 'smoke' in sys.argv
        for m in [a for a in sys.argv[2:] if a != 'smoke'] or ['r1', 'n1']:
            D = L[L['mode'] == m]; D = D.sample(4, random_state=1) if smoke else D
            jobs = [(m, r.region, int(r.date), r.fn_t, r.fn_a) for r in D.itertuples()]
            with mp.get_context('spawn').Pool(10) as p: R = pd.DataFrame(p.map(one, jobs, chunksize=4))
            R.to_csv(f'out/s73_vs_{m}' + ('_smoke' if smoke else '') + '.csv', index=False)
            print(m, len(R), 'errors', int(R['error'].notna().sum()) if 'error' in R else 0, flush=True)
    else:
        from scipy.stats import spearmanr
        import s36_seek as S, s53_aq as A, s68_cloudtype as C
        from s60_persist_ladder import CG
        g0, _ = S.scenes('orig'); K = g0['K']; res = {}; log = open('out/s73_log.txt', 'w')
        def say(*a):
            s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
        for m in ('r1', 'n1'):
            g, B = C.base(m); Ck = pd.read_csv(f'out/s68_ctx_{m}.csv'); Rs = pd.read_csv(f'out/s73_vs_{m}.csv')
            Rs = Rs[Rs['error'].isna()] if 'error' in Rs else Rs
            res[m] = {}
            for sub in SUBS:
                Rq = Rs[(Rs[f'frac_{sub}'] >= 0.1) & Rs[f'FP_{sub}_a_V'].notna()]
                D = {t: B[t].merge(Ck, on=['date', 'region']).merge(Rq, on=['date', 'region']).reset_index(drop=True) for t in ('t', 'a')}
                R = {'n': int(len(D['t'])), 'frac': float(D['t'][f'frac_{sub}'].mean()), 'dt': float(D['t'][f'dt_{sub}'].mean())}
                def run(name, ref, stored=False):
                    per, o = {}, {}
                    for t in ('t', 'a'):
                        X = D[t].copy()
                        for c in C.COMP: X[c] = X[f'{c}_{t}']
                        k = 'cf' if t == 't' else ref
                        if stored:
                            y = (2 * np.minimum(X.FP, X.FN)).values; cols = g['B'] + A.EX + K + CG + C.COMP
                        else:
                            X['cimg'] = X[f'cimg_{sub}_{t}']; X['cfm'] = X[f'ref_{sub}_{t}_{k}']
                            X['cimg_x_cfm'] = X.cimg * X.cfm; X['cimg_var'] = X.cimg * (1 - X.cimg); X['cfm_var'] = X.cfm * (1 - X.cfm)
                            X['mcommon_frac'] = X[f'frac_{sub}']; X['dtv'] = X[f'dt_{sub}']
                            y = (2 * np.minimum(X[f'FP_{sub}_{t}_{k}'], X[f'FN_{sub}_{t}_{k}'])).values; cols = g['B'] + A.EX + K + CG + C.COMP + ['dtv']
                        p = S._oof(X[cols].values.astype(float), y, X.year.values, A.R10)
                        o[f'meanD_{t}'] = float(y.mean()); o[f'R2_{t}'] = float(S._r2(y, p)); o[f'ref_{t}'] = float(X.cfm.mean())
                        per[t] = X[['date', 'region', 'year']].assign(r=y - p)
                    o['persist'], o['lag1'], PP = C.persist(per)
                    o['cov'] = float(np.cov(PP.r_t, PP.r_a)[0, 1]); o['sd_t'] = float(PP.r_t.std()); o['sd_a'] = float(PP.r_a.std())
                    say(m, sub, name, {a: round(b, 4) for a, b in o.items()})
                    return o, per
                R['stored'], _ = run('stored outcome (full common area), same box-days', None, stored=True)
                pers = {}
                for ref in REFS:
                    R[ref], pers[ref] = run(f'area outcome, Aqua reference {ref}', ref)
                Pm = {k: pers[k]['t'].merge(pers[k]['a'][['date', 'region', 'r']], on=['date', 'region'], suffixes=('_t', '_a')) for k in REFS}
                rng = np.random.default_rng(20261101); n = len(Pm['cf']); bs = {k: [] for k in REFS[1:]}
                for _ in range(1000):
                    i = rng.integers(0, n, n); c0 = np.cov(Pm['cf'].r_t.values[i], Pm['cf'].r_a.values[i])[0, 1]
                    for k in REFS[1:]: bs[k].append(np.cov(Pm[k].r_t.values[i], Pm[k].r_a.values[i])[0, 1] / c0)
                R['cov_ratio'] = {k: dict(est=R[k]['cov'] / R['cf']['cov'], lo=float(np.percentile(bs[k], 2.5)), hi=float(np.percentile(bs[k], 97.5))) for k in REFS[1:]}
                say(m, sub, 'shared covariance relative to cf reference (95% bootstrap)', {k: [round(v['est'], 2), round(v['lo'], 2), round(v['hi'], 2)] for k, v in R['cov_ratio'].items()})
                R['aqua_leftover_corr'] = {f'cf_{k}': float(np.corrcoef(pers['cf']['a'].r, pers[k]['a'].r)[0, 1]) for k in REFS[1:]}
                say(m, sub, 'Aqua leftover correlation with cf reference', {a: round(b, 3) for a, b in R['aqua_leftover_corr'].items()})
                Z = pers['cf']['t'].rename(columns={'r': 'r_t'}).merge(pers['cf']['a'][['date', 'region', 'r']].rename(columns={'r': 'r_a'}), on=['date', 'region'])
                Z = Z.merge(D['a'][['date', 'region', f'ref_{sub}_a_M', f'ref_{sub}_a_V', f'ref_{sub}_a_cf', f'dt_{sub}']], on=['date', 'region'])
                Z['rb'] = (Z.r_t + Z.r_a) / 2; hi, lo = Z.rb >= Z.rb.quantile(0.85), Z.rb <= Z.rb.quantile(0.15)
                Z['M_minus_V'] = Z[f'ref_{sub}_a_M'] - Z[f'ref_{sub}_a_V']; Z['cf_minus_V'] = Z[f'ref_{sub}_a_cf'] - Z[f'ref_{sub}_a_V']
                R['desc'] = {}
                for c in ('M_minus_V', 'cf_minus_V', f'ref_{sub}_a_V', f'dt_{sub}'):
                    R['desc'][c] = dict(mean=float(Z[c].mean()), spearman_rb=float(spearmanr(Z[c], Z.rb).statistic), hi=float(Z[c][hi].mean()), lo=float(Z[c][lo].mean()))
                    say(m, sub, 'desc', c, {a: round(b, 4) for a, b in R['desc'][c].items()})
                res[m][sub] = R
        json.dump(res, open('out/s73_viirs_swap.json', 'w'), indent=1); log.close()
