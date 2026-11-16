"""EXPLORATORY (follows s64): predicted sunglint brightness from physics, no image content beyond the swath-gap mask.
Per pass: glint angle, solar and view zenith from glint.py; ERA5 10 m wind (box mean, Terra time) sets the Cox-Munk
slope variance s2 = 0.003 + 0.00512 W; facet tilt b = glint angle / 2; predicted glint reflectance
rho = pi * 0.02 * exp(-tan(b)^2 / s2) / (pi s2) / (4 cos(sza) cos(vza) cos(b)^4).
Box features on the MODIS common area: mean rho, mean rho on the MODIS-clear part (rho x (1 - MODIS cloud fraction)),
90th percentile, area with rho > 0.05 and > 0.15. Then: does adding them to Cs + 29 + calm glint lower the Terra-Aqua
persistence of the leftover and the 1-day carry-over?
Usage: s65_coxmunk.py feats | test.  Writes out/s65_cm_{mode}.csv, out/s65_coxmunk.json."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
IMG = {'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}
CM = ['cm_mean', 'cm_clear', 'cm_q90', 'cm_a05', 'cm_a15']


def blk(x): return x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))


def one(job):
    import scene, glint, regions_n1 as N
    from s34_n1_test import decode
    BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}; BOX.update(N.BOX)
    mode, region, date, ft, fa, W = job; out = dict(date=date, region=region)
    try:
        g = {s: scene.load_gray(f"{IMG[mode]}/{fn.replace('/', '__')}") for s, fn in (('Terra', ft), ('Aqua', fa))}
        v = {s: scene.valid_mask(g[s]) for s in g}
        block = (v['Terra'] & v['Aqua']).reshape(700, 2, 1050, 2).all(axis=(1, 3))
        cf = {s: decode(f'data/modis_cf/{region}_{s}_{date}.png') for s in g}
        mc = block & np.isfinite(cf['Terra']) & np.isfinite(cf['Aqua'])
        s2 = 0.003 + 0.00512 * W
        for s, p in (('Terra', 't'), ('Aqua', 'a')):
            ga, sza, vza = glint.glint_angle(~scene.gap_mask(g[s]), BOX[region], s, date)
            b = np.deg2rad(np.nan_to_num(ga, nan=180.0) / 2)
            rho = np.pi * 0.02 * np.exp(-np.tan(np.minimum(b, 1.5)) ** 2 / s2) / (np.pi * s2) / (
                4 * np.cos(np.deg2rad(sza)) * np.cos(np.deg2rad(np.nan_to_num(vza, nan=0))) * np.cos(b) ** 4)
            rho = np.where(np.isfinite(ga), np.clip(rho, 0, 5), 0); rb = blk(rho)[mc]
            out[f'cm_mean_{p}'] = float(rb.mean()); out[f'cm_clear_{p}'] = float((rb * (1 - cf[s][mc])).mean())
            out[f'cm_q90_{p}'] = float(np.quantile(rb, 0.9)); out[f'cm_a05_{p}'] = float((rb > 0.05).mean()); out[f'cm_a15_{p}'] = float((rb > 0.15).mean())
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
            R.to_csv(f'out/s65_cm_{m}.csv', index=False); print(m, len(R), 'errors', int(R.get('error', pd.Series(dtype=str)).notna().sum()), flush=True)
    else:
        import s36_seek as S, s53_aq as A
        from s60_persist_ladder import WF, CG
        g0, _ = S.scenes('orig'); K = g0['K']; res = {}
        for m in ('r1', 'n1'):
            g, Xall = S.scenes(m); Wd = pd.read_csv(WF[m])[['date', 'region', 'speed10']]; C = pd.read_csv(f'out/s65_cm_{m}.csv')
            per = {}; res[m] = {}
            for sat, tag, p in ((0, 'Terra', 't'), (1, 'Aqua', 'a')):
                X = Xall[Xall.sat_aqua == sat].merge(Wd, on=['date', 'region']).merge(
                    C[['date', 'region'] + [f'{c}_{p}' for c in CM]].rename(columns={f'{c}_{p}': c for c in CM}), on=['date', 'region']).dropna(subset=CM).reset_index(drop=True)
                X['ws'] = X.speed10; X['calm'] = 1 / (X.speed10 + 1)
                for gn in ('25', '40'): X[f'calm_g{gn}'] = X.calm * X[f'glint{gn}']; X[f'ws_g{gn}'] = X.ws * X[f'glint{gn}']
                for c in CM: X['log_' + c] = np.log(X[c] + 1e-3)
                CMF = CM + ['log_' + c for c in CM]
                y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values; L1 = g['B'] + A.EX + K + CG
                d = {'n': int(len(X))}
                for rn, cols in (('L1', L1), ('L1+coxmunk', L1 + CMF)):
                    for mn, mod in (('ridge', A.R10), ('hgb', S.hgb)):
                        pr = S._oof(X[cols].values.astype(float), y, yr, mod)
                        d[f'{rn}_{mn}_R2'] = float(S._r2(y, pr)); X[f'res_{rn}_{mn}'] = y - pr
                from scipy.stats import spearmanr
                d['rho_leftover'] = {c: float(spearmanr(X[c], X.res_L1_ridge).statistic) for c in CM}
                d['rho_FP'] = {c: float(spearmanr(X[c], X.FP).statistic) for c in CM}
                per[tag] = X; res[m][tag] = d
                print(m, tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if not k.startswith('rho')}, flush=True)
                print('  rho leftover', {k: round(v, 3) for k, v in d['rho_leftover'].items()}, ' rho FP', {k: round(v, 3) for k, v in d['rho_FP'].items()}, flush=True)
            T, Aq = per['Terra'], per['Aqua']; PP = T.merge(Aq, on=['date', 'region'], suffixes=('_t', '_a'))
            rc = [c for c in T.columns if c.startswith('res_')]
            res[m]['persist'] = {c[4:]: float(np.corrcoef(PP[c + '_t'], PP[c + '_a'])[0, 1]) for c in rc}
            T = T.assign(t=pd.to_datetime(T.date.astype(str)))
            Y = T.assign(t=T.t + pd.Timedelta(days=1)); P1 = T.merge(Y, on=['region', 't'], suffixes=('', '_lag'))
            res[m]['lag1_terra'] = {c[4:]: float(np.corrcoef(P1[c], P1[c + '_lag'])[0, 1]) for c in rc}
            print(m, 'persist', {k: round(v, 3) for k, v in res[m]['persist'].items()}, 'lag1', {k: round(v, 3) for k, v in res[m]['lag1_terra'].items()}, flush=True)
        json.dump(res, open('out/s65_coxmunk.json', 'w'), indent=1)
