"""EXPLORATORY (follows s68): sub-pixel cumulus. Is the shared Terra-Aqua leftover made by small cumulus that the 1.1-km
image and the MODIS product resolve differently?
Sample: random 600 r1 and 600 new-region box-days (seed 20261102). Per box-day, 6 patches of 1.5 x 1.5 deg (75 x 75 MODIS
blocks) at random block-aligned positions with >= 50% MODIS common area, the same positions on both passes, fetched from the
Worldview snapshot service at native 250 m (MODIS_{sat}_CorrectedReflectance_TrueColor, 600 x 600 px; alignment with the
1.1-km scene checked: r = 0.91 at zero offset, lower at every 1-px shift). Cached in data/hires/.
250 m cloud: same rule as the scene mask (grey minus the 1.1-km scene background > 30). Per 2-px block (8 x 8 subpixels):
  ci  1.1-km image cover (the outcome's image side)      f250  250-m cover      s250  cover in elements <= 16 px (<= 1 km2)
  cf  MODIS cloud fraction (outcome side only; never a predictor)
Image-only predictors (per pass, over patch blocks in the common area): f250, sub (mean s250), small share, ci_p, ci_p - f250,
spread of f250. Control: ci_p alone (patch cover at 1.1 km).
FP decomposition on FP blocks (ci > cf): sum(ci - cf) = sum(ci - f250) [1.1-km image over-calls] + sum(f250 - cf) [MODIS
misses 250-m cloud]; FN likewise.
Usage: s69_subpixel.py plan | fetch | feats | test."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, json, time, urllib.request, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
IMG = {'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}
NP, PB, SEED = 6, 75, 20261102
HR = 'data/hires'
SUBF = ['f250', 'sub', 'small_share', 'ci_p', 'over', 'f250_sd']


def boxes():
    import regions_n1 as N
    B = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}; B.update(N.BOX); return B


def common(region, date, ft, fa, mode):
    import scene
    from s34_n1_test import decode
    g = {s: scene.load_gray(f"{IMG[mode]}/{fn.replace('/', '__')}") for s, fn in (('Terra', ft), ('Aqua', fa))}
    v = {s: scene.valid_mask(g[s]) for s in g}
    block = (v['Terra'] & v['Aqua']).reshape(700, 2, 1050, 2).all(axis=(1, 3))
    cf = {s: decode(f'data/modis_cf/{region}_{s}_{date}.png') for s in g}
    return g, v, cf, block & np.isfinite(cf['Terra']) & np.isfinite(cf['Aqua'])


def plan_one(job):
    mode, region, date, ft, fa, seed = job
    try:
        _, _, _, mc = common(region, date, ft, fa, mode)
        rng = np.random.default_rng(seed); P = []
        for _ in range(400):
            r0, c0 = int(rng.integers(0, 700 - PB)), int(rng.integers(0, 1050 - PB))
            if mc[r0:r0 + PB, c0:c0 + PB].mean() >= 0.5 and all(abs(r0 - a) >= PB or abs(c0 - b) >= PB for a, b in P): P.append((r0, c0))
            if len(P) == NP: break
        return dict(mode=mode, region=region, date=date, fn_t=ft, fn_a=fa, patches=';'.join(f'{a},{b}' for a, b in P))
    except Exception as e:
        return dict(mode=mode, region=region, date=date, fn_t=ft, fn_a=fa, patches='', error=str(e)[:80])


def path(region, date, sat, r0, c0): return f'{HR}/{region}_{date}_{sat}_{r0}_{c0}.jpg'


def url(region, date, sat, r0, c0):
    lo0, lo1, la0, la1 = boxes()[region]; d = str(date)
    La1 = la1 - 0.02 * r0; La0 = La1 - 0.02 * PB; Lo0 = lo0 + 0.02 * c0; Lo1 = Lo0 + 0.02 * PB
    return ('https://wvs.earthdata.nasa.gov/api/v1/snapshot?REQUEST=GetSnapshot'
            f'&LAYERS=MODIS_{sat}_CorrectedReflectance_TrueColor&CRS=EPSG:4326&TIME={d[:4]}-{d[4:6]}-{d[6:]}'
            f'&BBOX={La0:.4f},{Lo0:.4f},{La1:.4f},{Lo1:.4f}&FORMAT=image/jpeg&WIDTH=600&HEIGHT=600')


def get(job):
    from PIL import Image
    p = path(*job)
    def ok(q):
        try: im = Image.open(q); im.load(); return im.size == (600, 600)
        except Exception: return False
    if os.path.exists(p) and ok(p): return 'have'
    for a in range(5):
        try:
            urllib.request.urlretrieve(url(*job), p + '.part')
            if ok(p + '.part'): os.replace(p + '.part', p); return 'ok'
        except Exception:
            pass
        time.sleep(5 * (a + 1))
    return 'fail'


def feat_one(job):
    from PIL import Image
    from scipy.ndimage import label
    from s68_cloudtype import contrast
    mode, region, date, ft, fa, patches = job; out = dict(date=date, region=region)
    try:
        g, v, cf, mc = common(region, date, ft, fa, mode)
        P = [tuple(map(int, s.split(','))) for s in patches.split(';')]
        acc = {}
        for s, p in (('Terra', 't'), ('Aqua', 'a')):
            con = contrast(g[s], v[s]); bg = g[s] - con
            cm = v[s] & (con > 30); ci = cm.reshape(700, 2, 1050, 2).mean(axis=(1, 3))
            L = {k: [] for k in ('ci', 'cf', 'f250', 's250')}
            for r0, c0 in P:
                h = np.asarray(Image.open(path(region, date, s, r0, c0)).convert('L'), float)
                b = bg[2 * r0:2 * r0 + 2 * PB, 2 * c0:2 * c0 + 2 * PB].repeat(4, 0).repeat(4, 1)
                vv = v[s][2 * r0:2 * r0 + 2 * PB, 2 * c0:2 * c0 + 2 * PB].repeat(4, 0).repeat(4, 1)
                c250 = vv & (h - b > 30)
                lab, _ = label(c250, structure=np.ones((3, 3))); size = np.bincount(lab.ravel()); size[0] = 0
                small = c250 & (size[lab] <= 16)
                m = mc[r0:r0 + PB, c0:c0 + PB]
                L['ci'].append(ci[r0:r0 + PB, c0:c0 + PB][m]); L['cf'].append(cf[s][r0:r0 + PB, c0:c0 + PB][m])
                L['f250'].append(c250.reshape(PB, 8, PB, 8).mean(axis=(1, 3))[m]); L['s250'].append(small.reshape(PB, 8, PB, 8).mean(axis=(1, 3))[m])
            A = {k: np.concatenate(x) for k, x in L.items()}; acc[p] = A
            out[f'nblk_{p}'] = int(len(A['ci']))
            out[f'f250_{p}'] = float(A['f250'].mean()); out[f'sub_{p}'] = float(A['s250'].mean())
            out[f'small_share_{p}'] = float(A['s250'].sum() / max(A['f250'].sum(), 1e-9)); out[f'ci_p_{p}'] = float(A['ci'].mean())
            out[f'over_{p}'] = out[f'ci_p_{p}'] - out[f'f250_{p}']; out[f'f250_sd_{p}'] = float(A['f250'].std())
            d = A['ci'] - A['cf']; fp, fn = d > 0, d < 0
            out[f'FP_p_{p}'] = float(np.maximum(d, 0).mean()); out[f'FN_p_{p}'] = float(np.maximum(-d, 0).mean())
            # decompositions (sums over FP / FN blocks, per block of the patch area)
            n = len(d)
            out[f'FP_over_{p}'] = float((A['ci'] - A['f250'])[fp].sum() / n); out[f'FP_miss_{p}'] = float((A['f250'] - A['cf'])[fp].sum() / n)
            out[f'FN_under_{p}'] = float((A['f250'] - A['ci'])[fn].sum() / n); out[f'FN_extra_{p}'] = float((A['cf'] - A['f250'])[fn].sum() / n)
            # FP blocks: mean 250-m cover and small-element share
            out[f'FPblk_f250_{p}'] = float(A['f250'][fp & (d > 0.25)].mean()) if (fp & (d > 0.25)).any() else np.nan
            out[f'FPblk_ci_{p}'] = float(A['ci'][fp & (d > 0.25)].mean()) if (fp & (d > 0.25)).any() else np.nan
            out[f'FPblk_small_{p}'] = float(A['s250'][fp & (d > 0.25)].sum() / max(A['f250'][fp & (d > 0.25)].sum(), 1e-9)) if (fp & (d > 0.25)).any() else np.nan
            out[f'clearM_f250_{p}'] = float(A['f250'][A['cf'] <= 0.1].mean()) if (A['cf'] <= 0.1).any() else np.nan
    except Exception as e:
        out['error'] = str(e)[:100]
    return out


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'plan':
        L = pd.read_csv('out/s64_leftover.csv'); rng = np.random.default_rng(SEED); jobs = []
        for m in ('r1', 'n1'):
            D = L[L['mode'] == m].sample(600, random_state=SEED)
            jobs += [(m, r.region, int(r.date), r.fn_t, r.fn_a, int(rng.integers(1e9))) for r in D.itertuples()]
        with mp.get_context('spawn').Pool(10) as p: R = pd.DataFrame(p.map(plan_one, jobs, chunksize=8))
        R.to_csv('out/s69_plan.csv', index=False)
        print('pairs', len(R), 'with 6 patches', int((R.patches.str.count(';') == NP - 1).sum()), flush=True)
    elif stage == 'fetch':
        os.makedirs(HR, exist_ok=True)
        R = pd.read_csv('out/s69_plan.csv').dropna(subset=['patches']); R = R[R.patches.str.count(';') == NP - 1]
        J = [(r.region, int(r.date), s, *map(int, q.split(','))) for r in R.itertuples() for s in ('Terra', 'Aqua') for q in r.patches.split(';')]
        from concurrent.futures import ThreadPoolExecutor
        res = []; t0 = time.time(); print('requests', len(J), flush=True)
        with ThreadPoolExecutor(6) as ex:
            for i, s in enumerate(ex.map(get, J)):
                res.append(s)
                if i % 1000 == 0: print(i, pd.Series(res).value_counts().to_dict(), round(time.time() - t0), flush=True)
        print('done', pd.Series(res).value_counts().to_dict(), round(time.time() - t0), flush=True)
    elif stage == 'feats':
        R = pd.read_csv('out/s69_plan.csv').dropna(subset=['patches']); R = R[R.patches.str.count(';') == NP - 1]
        jobs = [(r.mode, r.region, int(r.date), r.fn_t, r.fn_a, r.patches) for r in R.itertuples()]
        with mp.get_context('spawn').Pool(10) as p: F = pd.DataFrame(p.map(feat_one, jobs, chunksize=4))
        F = F.merge(R[['mode', 'region', 'date']], on=['region', 'date'])
        F.to_csv('out/s69_feats.csv', index=False)
        print('rows', len(F), 'errors', int(F['error'].notna().sum()) if 'error' in F else 0, flush=True)
    else:
        import s36_seek as S, s53_aq as A, s68_cloudtype as C
        from s60_persist_ladder import CG
        from scipy.stats import spearmanr
        g0, _ = S.scenes('orig'); K = g0['K']; F = pd.read_csv('out/s69_feats.csv')
        F = F[F['error'].isna()] if 'error' in F else F
        res = {}; log = open('out/s69_log.txt', 'w')
        def say(*a):
            s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')
        for m in ('r1', 'n1'):
            g, B = C.base(m); Ck = pd.read_csv(f'out/s68_ctx_{m}.csv')
            per = {}
            for t in ('t', 'a'):
                X = B[t].merge(Ck, on=['date', 'region']).reset_index(drop=True)
                for c in C.COMP: X[c] = X[f'{c}_{t}']
                y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
                X['rL1'] = y - S._oof(X[g['B'] + A.EX + K + CG].values.astype(float), y, yr, A.R10)
                X['rCX'] = y - S._oof(X[g['B'] + A.EX + K + CG + C.COMP].values.astype(float), y, yr, A.R10)
                per[t] = X[['date', 'region', 'year', 'rL1', 'rCX']]
            P = per['t'].merge(per['a'], on=['date', 'region', 'year'], suffixes=('_t', '_a'))
            Z = P.merge(F[F['mode'] == m], on=['date', 'region']).reset_index(drop=True)
            R = {'n': int(len(Z)), 'full_sample_persist': {k: float(np.corrcoef(P[f'{k}_t'], P[f'{k}_a'])[0, 1]) for k in ('rL1', 'rCX')}}
            # descriptive
            for p in ('t', 'a'):
                fpo, fpm = Z[f'FP_over_{p}'].sum(), Z[f'FP_miss_{p}'].sum(); fnu, fne = Z[f'FN_under_{p}'].sum(), Z[f'FN_extra_{p}'].sum()
                R[f'decomp_{p}'] = dict(FP_image_overcalls=float(fpo / (fpo + fpm)), FP_modis_misses_250m=float(fpm / (fpo + fpm)),
                                        FN_image_undercalls=float(fnu / (fnu + fne)), FN_modis_beyond_250m=float(fne / (fnu + fne)),
                                        FPblk_ci=float(Z[f'FPblk_ci_{p}'].mean()), FPblk_f250=float(Z[f'FPblk_f250_{p}'].mean()),
                                        FPblk_small_share=float(Z[f'FPblk_small_{p}'].mean()), small_share_all=float(Z[f'small_share_{p}'].mean()),
                                        clearMODIS_f250=float(Z[f'clearM_f250_{p}'].mean()), f250=float(Z[f'f250_{p}'].mean()), ci_p=float(Z[f'ci_p_{p}'].mean()))
            R['terra_aqua_corr'] = {c: float(np.corrcoef(Z[f'{c}_t'], Z[f'{c}_a'])[0, 1]) for c in SUBF}
            Z['rb'] = (Z.rCX_t + Z.rCX_a) / 2
            R['spearman_rb'] = {c: float(spearmanr((Z[f'{c}_t'] + Z[f'{c}_a']) / 2, Z.rb).statistic) for c in SUBF}
            hi, lo = Z.rb >= Z.rb.quantile(0.85), Z.rb <= Z.rb.quantile(0.15)
            R['high_vs_low'] = {c: [float(((Z[f'{c}_t'] + Z[f'{c}_a']) / 2)[hi].mean()), float(((Z[f'{c}_t'] + Z[f'{c}_a']) / 2)[lo].mean())]
                                for c in SUBF + ['FP_over', 'FP_miss']}
            # persistence on the subsample, before and after removing what per-pass sub-pixel features explain
            R['persist'] = {}
            for base_r in ('rL1', 'rCX'):
                d = {'none': float(np.corrcoef(Z[f'{base_r}_t'], Z[f'{base_r}_a'])[0, 1])}
                for nm, cols in (('control_ci_p', ['ci_p']), ('subpixel', SUBF)):
                    rr = {}
                    for t in ('t', 'a'):
                        y = Z[f'{base_r}_{t}'].values
                        rr[t] = y - S._oof(Z[[f'{c}_{t}' for c in cols]].values.astype(float), y, Z.year.values, S.ridge)
                    d[nm] = float(np.corrcoef(rr['t'], rr['a'])[0, 1])
                    yb = Z[f'{base_r}_t'].values
                    d[f'{nm}_R2_t'] = float(S._r2(yb, yb - rr['t']))
                R['persist'][base_r] = d
            res[m] = R
            say(m, json.dumps(R, indent=None, default=float))
        json.dump(res, open('out/s69_subpixel.json', 'w'), indent=1); log.close()
