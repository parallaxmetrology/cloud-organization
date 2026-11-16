"""CERES addendum C1 (PROTOCOL_CERES.json).
Usage: s22_ceres_test.py orig   -> alignment (2007 levels only), outcomes, declared test on 2007-2017
       s22_ceres_test.py r1     -> same test within the untouched years (uses frozen alignment)"""
import sys, os, json, datetime as dt, numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
MODE = sys.argv[1] if len(sys.argv) > 1 else 'orig'
LONC = {'Region1': -50.5, 'Region2': 169.5, 'Region3': -124.5}
LOCAL = {'Terra': 10.5, 'Aqua': 13.5}
_cache = {}


def load(sat, d):
    k = (sat, d)
    if k not in _cache:
        p = f'data/ceres/{sat}_{d:%Y%m%d}.npz'
        _cache[k] = dict(np.load(p)) if os.path.exists(p) else None
        if len(_cache) > 400: _cache.pop(next(iter(_cache)))
    return _cache[k]


def pass_cells(reg, sat, date, k):
    """Per-cell footprint-weighted means for one pass; dict of (14,21) arrays or None."""
    D = dt.datetime.strptime(str(date), '%Y%m%d') + dt.timedelta(days=k)
    T = D + dt.timedelta(hours=(LOCAL[sat] - LONC[reg] / 15) % 24)
    acc = None
    for day in sorted({(T - dt.timedelta(hours=3)).date(), (T + dt.timedelta(hours=3)).date()}):
        z = load(sat, day)
        if z is None: continue
        for i in range(24):
            c = dt.datetime.combine(day, dt.time()) + dt.timedelta(hours=i + 0.5)
            if abs((c - T).total_seconds()) > 3 * 3600: continue
            n = z[f'{reg}_nfp'][i]; sza = z[f'{reg}_sza'][i]
            w = np.where(np.isfinite(n) & np.isfinite(sza) & (sza < 80) & np.isfinite(z[f'{reg}_alb'][i]), n, 0.0)
            if not (w > 0).any(): continue
            v = {'alb': z[f'{reg}_alb'][i], 'clr_alb': z[f'{reg}_clr_alb'][i], 'cfc': z[f'{reg}_cld_total'][i] / 100,
                 'low': z[f'{reg}_cld_low'][i] / 100, 'mu0': np.cos(np.deg2rad(sza)), 'eis': z[f'{reg}_eis'][i]}
            if acc is None: acc = {kk: np.zeros_like(w, dtype=float) for kk in v} | {kk + '_w': np.zeros_like(w, dtype=float) for kk in v}
            for kk, a in v.items():
                ok = (w > 0) & np.isfinite(a)
                acc[kk][ok] += w[ok] * a[ok]; acc[kk + '_w'][ok] += w[ok]
    if acc is None: return None
    return {kk: np.where(acc[kk + '_w'] > 0, acc[kk] / np.where(acc[kk + '_w'] > 0, acc[kk + '_w'], 1), np.nan) for kk in ['alb', 'clr_alb', 'cfc', 'low', 'mu0', 'eis']}


def box_mean(c, m=None):
    return {k: float(np.nanmean(v[m] if m is not None else v)) if np.isfinite(v if m is None else v[m]).any() else np.nan for k, v in c.items()}


feat_csv, out_csv = ('out/features.csv', 'out/p1_outcome.csv') if MODE == 'orig' else ('out/features_r1.csv', 'out/p1_outcome_r1.csv')
F = pd.read_csv(feat_csv)
O = pd.read_csv(out_csv)

# ---------------- alignment (orig only; 2007 levels) ----------------
if MODE == 'orig':
    al = {}
    cf = F.set_index('fn').cf_tile
    for reg in LONC:
        for sat in LOCAL:
            sub = O[(O.region == reg) & (O.date // 10000 == 2007)]
            res = {}
            for k in (-1, 0, 1):
                xs, ys = [], []
                for r in sub.itertuples():
                    c = pass_cells(reg, sat, r.date, k)
                    fn = r.fn_terra if sat == 'Terra' else r.fn_aqua
                    if c is None or fn not in cf.index: continue
                    xs.append(cf[fn]); ys.append(box_mean(c)['cfc'])
                res[k] = dict(n=len(xs), rho=float(spearmanr(xs, ys, nan_policy='omit')[0]) if len(xs) > 10 else float('nan'))
            best = max(res, key=lambda k: res[k]['rho'] if res[k]['rho'] == res[k]['rho'] else -9)
            al[f'{reg}_{sat}'] = dict(offset=int(best), by_offset=res)
            print(reg, sat, res, '->', best, flush=True)
    json.dump(al, open('out/ceres_alignment.json', 'w'), indent=1)
al = json.load(open('out/ceres_alignment.json'))

# ---------------- outcomes ----------------
rows = []
for r in O.itertuples():
    ct = pass_cells(r.region, 'Terra', r.date, al[f'{r.region}_Terra']['offset'])
    ca = pass_cells(r.region, 'Aqua', r.date, al[f'{r.region}_Aqua']['offset'])
    if ct is None or ca is None:
        rows.append(dict(date=r.date, region=r.region, ceres_common_frac=0.0)); continue
    m = np.isfinite(ct['alb']) & np.isfinite(ca['alb'])
    t, a = box_mean(ct, m), box_mean(ca, m)
    rows.append(dict(date=r.date, region=r.region, ceres_common_frac=float(m.mean()),
                     alb_terra_common=t['alb'], clr_alb_terra_common=t['clr_alb'], cfc_terra_common=t['cfc'], low_terra_common=t['low'],
                     mu0_terra=t['mu0'], mu0_aqua=a['mu0'], d_mu0=a['mu0'] - t['mu0'], eis_terra=t['eis'],
                     dAlb=a['alb'] - t['alb'], dCFc=a['cfc'] - t['cfc'], dLowc=a['low'] - t['low']))
C = pd.DataFrame(rows)
C.to_csv(f'out/ceres_outcome_{MODE}.csv', index=False)
print('CERES rows', len(C), 'with common >= 30%:', int((C.ceres_common_frac >= 0.3).sum()), flush=True)

# ---------------- declared machinery ----------------
g = {}; exec(open('scripts/s11_declared_test.py').read().split('out = {')[0].replace("'out/features.csv'", repr(feat_csv)), g)
F, A, B, K, run = g['F'], g['A'], g['B'], g['K'], g['run']
O2 = O[O.common_frac >= 0.5]
T = F[F.fn.str.contains('_Terra/')].set_index('fn')
Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
D = O2.join(T, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner')
D = D[D.aqua_n_windows >= 4]
n_p1 = len(D)
D = D.merge(C, on=['date', 'region'], how='inner')
D = D[(D.ceres_common_frac >= 0.3) & D.dAlb.notna()].reset_index(drop=True)
P1x = ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']
Cc = ['alb_terra_common', 'clr_alb_terra_common', 'cfc_terra_common', 'low_terra_common', 'mu0_terra', 'mu0_aqua', 'd_mu0', 'ceres_common_frac']
out = {'mode': MODE, 'n_p1_set': int(n_p1), 'n_ceres': int(len(D))}
out['validity_spearman'] = {f'image_dCF_vs_{k}': round(float(spearmanr(D.dCF, D[k])[0]), 3) for k in ['dCFc', 'dAlb', 'dLowc']}
out['validity_spearman']['image_cf_terra_vs_cfc_terra'] = round(float(spearmanr(D.cf_terra_common, D.cfc_terra_common)[0]), 3)
print(out, flush=True)
base = B + P1x + Cc
out['C1_dAlb'] = run(D, 'dAlb', base, f'C1_{MODE}', {'A': A + P1x + Cc, 'K': K})
print('C1', {k: v for k, v in out['C1_dAlb'].items() if k != 'dR2_by_region_season'}, flush=True)
out['C1_dCFc'] = run(D, 'dCFc', base, f'C1c_{MODE}', {'A': A + P1x + Cc, 'K': K}, nperm=50)
out['C1_dLowc'] = run(D, 'dLowc', base, f'C1l_{MODE}', {'A': A + P1x + Cc, 'K': K}, nperm=50)
wcsv = 'out/wind_terra_time.csv' if MODE == 'orig' else 'out/wind_terra_time_r1.csv'
if os.path.exists(wcsv):
    W = ['u10', 'v10', 'speed10', 'u100', 'v100', 'speed100', 'shear', 'speed10_sd', 'dir10_sin', 'dir10_cos']
    Dw = D.merge(pd.read_csv(wcsv), on=['date', 'region'], how='left')
    out['C1_dAlb_wind_eis'] = run(Dw, 'dAlb', base + W + ['eis_terra'], f'C1w_{MODE}', {'A': A + P1x + Cc + W + ['eis_terra'], 'K': K}, nperm=50)
json.dump(out, open(f'out/s22_ceres_{MODE}.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
