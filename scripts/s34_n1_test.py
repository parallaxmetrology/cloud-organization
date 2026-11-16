"""N1 (PROTOCOL_NEWREGIONS.json): confirmation in three new regions. Outcomes per pair (MODIS cloud change dCFm,
same definition as M1), wind and MERRA-2 meteorology at the Terra pass, then the declared machinery."""
import os, sys, re, json, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from types import SimpleNamespace
from PIL import Image
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); import scene, merra2, passtime, regions_n1 as N
N.install()
IMG = 'data/scenes_n1'
W = ['u10', 'v10', 'speed10', 'u100', 'v100', 'speed100', 'shear', 'speed10_sd', 'dir10_sin', 'dir10_cos']
MET = merra2.MET
_cm = {tuple(map(int, m[0].split(','))): int(m[1]) for m in re.findall(r'rgb="([^"]+)"[^>]*value="(\d+)"', open('scripts/MODIS_Cloud_Fraction.xml').read())}
KEYS = np.array(sorted(k[0] * 65536 + k[1] * 256 + k[2] for k in _cm))
VALS = np.array([_cm[(k // 65536, (k // 256) % 256, k % 256)] for k in KEYS], dtype=float)


def decode(p):   # identical to s24
    a = np.array(Image.open(p).convert('RGBA'))
    key = a[..., 0].astype(np.int64) * 65536 + a[..., 1].astype(np.int64) * 256 + a[..., 2]
    i = np.clip(np.searchsorted(KEYS, key), 0, len(KEYS) - 1)
    v = np.where((KEYS[i] == key) & (a[..., 3] > 0), VALS[i], np.nan)
    v[v > 100] = np.nan
    return v / 100.0


def m1(r):       # M1 outcome, as s24 (without the CERES-cell outcomes)
    r = SimpleNamespace(**r); out = dict(date=r.date, region=r.region)
    try:
        gt, ga = scene.load_gray(f"{IMG}/{r.fn_terra.replace('/', '__')}"), scene.load_gray(f"{IMG}/{r.fn_aqua.replace('/', '__')}")
        common = scene.valid_mask(gt) & scene.valid_mask(ga)
        mt, ma = decode(f'data/modis_cf/{r.region}_Terra_{r.date}.png'), decode(f'data/modis_cf/{r.region}_Aqua_{r.date}.png')
        block = common.reshape(700, 2, 1050, 2).all(axis=(1, 3))
        mc = block & np.isfinite(mt) & np.isfinite(ma)
        out.update(mcommon_frac=float(mc.sum() / max(block.sum(), 1)), cfm_terra_common=float(mt[mc].mean()) if mc.any() else np.nan,
                   dCFm=float(ma[mc].mean() - mt[mc].mean()) if mc.any() else np.nan)
    except Exception as e:
        out['error'] = str(e)[:120]
    return out


def met_row(dr):
    d, r = dr
    try: return dict(date=d, region=r, **merra2.features(r, passtime.pass_utc(d, r)))
    except Exception as e: return dict(date=d, region=r, met_error=str(e)[:100])


def machinery(feat):
    g = {}; exec(open('scripts/s11_declared_test.py').read().split('out = {')[0].replace("'out/features.csv'", repr(feat)), g); return g


def assemble(g, outc, wind, met, m1df):
    F = g['F']; O = pd.read_csv(outc); O = O[O.common_frac >= 0.5]
    T = F[F.fn.str.contains('_Terra/')].set_index('fn')
    Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
    D = O.join(T, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner')
    D = D[D.aqua_n_windows >= 4]
    D = D.merge(wind, on=['date', 'region'], how='left').merge(met[['date', 'region'] + MET], on=['date', 'region'], how='left')
    D = D.reset_index(drop=True)
    Dm = D.merge(m1df[['date', 'region', 'dCFm', 'cfm_terra_common', 'mcommon_frac']], on=['date', 'region'])
    Dm = Dm[(Dm.mcommon_frac >= 0.5) & Dm.dCFm.notna()].reset_index(drop=True)
    return D, Dm


if __name__ == '__main__':
    O = pd.read_csv('out/p1_outcome_n1.csv'); Oc = O[O.common_frac >= 0.5]
    with Pool(10) as p:
        M1 = pd.DataFrame(p.map(m1, Oc.to_dict('records'), chunksize=8))
        Mt = pd.DataFrame(p.map(met_row, list(O[['date', 'region']].drop_duplicates().itertuples(index=False, name=None)), chunksize=16))
    M1.to_csv('out/modis_outcome_n1.csv', index=False); Mt.to_csv('out/met_terra_n1.csv', index=False)
    err = lambda X, c: int(X[c].notna().sum()) if c in X else 0
    g = machinery('out/features_n1.csv')
    A, B, K, run, ridge, hgb, r2 = g['A'], g['B'], g['K'], g['run'], g['ridge'], g['hgb'], g['r2']
    D, Dm = assemble(g, 'out/p1_outcome_n1.csv', pd.read_csv('out/wind_terra_time_n1.csv'), Mt, M1)
    P1x = ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']; Mc = ['cfm_terra_common', 'mcommon_frac']
    out = {'n_pairs_manifest': int(len(O)), 'n_common': int(len(Oc)), 'n_P1': int(len(D)), 'n_M1': int(len(Dm)),
           'm1_errors': err(M1, 'error'), 'met_errors': err(Mt, 'met_error'),
           'met_missing_rows_M1': int(Dm[MET].isna().any(axis=1).sum()), 'wind_missing_rows_M1': int(Dm[W].isna().any(axis=1).sum()),
           'n_by_region': Dm.region.value_counts().to_dict(), 'kernel_subset': K,
           'describe': {c: [round(float(Dm[c].mean()), 4), round(float(Dm[c].std()), 4)] for c in ['dCFm', 'dCF', 'cfm_terra_common', 'cf_terra_common']},
           'spearman_dCF_dCFm': round(float(Dm[['dCF', 'dCFm']].corr(method='spearman').iloc[0, 1]), 3)}
    print(out, flush=True)
    full = B + P1x + Mc + W + MET
    out['N1'] = run(Dm, 'dCFm', full, 'N1', {'A': A + P1x + Mc + W + MET, 'K': K}, nperm=200)
    print('N1', {k: v for k, v in out['N1'].items() if k != 'dR2_by_region_season'}, flush=True)
    out['N1_ref'] = run(Dm, 'dCFm', B + P1x + Mc, 'N1ref', {'A': A + P1x + Mc, 'K': K}, nperm=50)
    out['N1_P1'] = run(D, 'dCF', B + P1x, 'N1P1', {'A': A + P1x, 'K': K}, nperm=50)
    out['N1_P1_met'] = run(D, 'dCF', B + P1x + W + MET, 'N1P1met', {'A': A + P1x + W + MET, 'K': K}, nperm=50)
    for k in ('N1_ref', 'N1_P1', 'N1_P1_met'):
        print(k, round(out[k]['dR2_ridge'], 4), out[k]['dR2_ridge_ci95'], out[k]['decision'], flush=True)
    # ---- transfer: fitted on the original regions 2007-2017 (same comparator, no region dummies), applied unchanged ----
    g0 = machinery('out/features.csv')
    D0, Dm0 = assemble(g0, 'out/p1_outcome.csv', pd.read_csv('out/wind_terra_time.csv'), pd.read_csv('out/met_terra_orig.csv'), pd.read_csv('out/modis_outcome_orig.csv'))
    noRS = [c for c in B if not c.startswith('rs_')] + P1x + Mc + W + MET
    y0, y = Dm0.dCFm.values, Dm.dCFm.values
    rng = np.random.default_rng(20261030); yr = Dm.year.values; Y = np.unique(yr); idx = {t: np.nonzero(yr == t)[0] for t in Y}
    out['N1_transfer'] = {'n_train': int(len(Dm0))}
    for mname, mk in (('ridge', ridge), ('hgb', hgb)):
        pB = mk().fit(Dm0[noRS].values.astype(float), y0).predict(Dm[noRS].values.astype(float))
        pK = mk().fit(Dm0[noRS + K].values.astype(float), y0).predict(Dm[noRS + K].values.astype(float))
        d = []
        for _ in range(2000):
            s = np.concatenate([idx[t] for t in rng.choice(Y, len(Y))]); d.append(r2(y[s], pK[s]) - r2(y[s], pB[s]))
        out['N1_transfer'][mname] = dict(R2_B=float(r2(y, pB)), R2_BK=float(r2(y, pK)), dR2=float(r2(y, pK) - r2(y, pB)),
                                         ci95=[float(np.quantile(d, .025)), float(np.quantile(d, .975))])
    print('transfer', out['N1_transfer'], flush=True)
    json.dump(out, open('out/s34_n1_results.json', 'w'), indent=1)
