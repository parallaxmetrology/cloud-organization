"""MET1 (PROTOCOL_MET.json): kernel gain on MODIS cloud change (and on P1) over B + wind + MERRA-2 meteorology
at the Terra pass. Usage: s28_met_test.py orig|r1"""
import sys, json, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); import merra2
from passtime import pass_utc
MODE = sys.argv[1] if len(sys.argv) > 1 else 'orig'
OUTC = 'out/p1_outcome.csv' if MODE == 'orig' else 'out/p1_outcome_r1.csv'
FEAT = 'out/features.csv' if MODE == 'orig' else 'out/features_r1.csv'
WIND = 'out/wind_terra_time.csv' if MODE == 'orig' else 'out/wind_terra_time_r1.csv'
W = ['u10', 'v10', 'speed10', 'u100', 'v100', 'speed100', 'shear', 'speed10_sd', 'dir10_sin', 'dir10_cos']
MET = merra2.MET


def met_row(dr):
    d, r = dr
    try: return dict(date=d, region=r, **merra2.features(r, pass_utc(d, r)))
    except Exception as e: return dict(date=d, region=r, met_error=str(e)[:100])


if __name__ == '__main__':
    O = pd.read_csv(OUTC)
    keys = list(O[['date', 'region']].drop_duplicates().itertuples(index=False, name=None))
    with Pool(10) as p: Mt = pd.DataFrame(p.map(met_row, keys, chunksize=16))
    Mt.to_csv(f'out/met_terra_{MODE}.csv', index=False)
    nerr = int(Mt['met_error'].notna().sum()) if 'met_error' in Mt else 0
    print('met rows', len(Mt), 'errors', nerr, flush=True)

    g = {}; exec(open('scripts/s11_declared_test.py').read().split('out = {')[0].replace("'out/features.csv'", repr(FEAT)), g)
    F, A, B, K, run = g['F'], g['A'], g['B'], g['K'], g['run']
    O = O[O.common_frac >= 0.5]
    T = F[F.fn.str.contains('_Terra/')].set_index('fn')
    Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
    D = O.join(T, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner')
    D = D[D.aqua_n_windows >= 4]
    D = D.merge(pd.read_csv(WIND), on=['date', 'region'], how='left').merge(Mt[['date', 'region'] + MET], on=['date', 'region'], how='left')
    M1 = pd.read_csv(f'out/modis_outcome_{MODE}.csv')
    Dm = D.merge(M1[['date', 'region', 'dCFm', 'cfm_terra_common', 'mcommon_frac']], on=['date', 'region'])
    Dm = Dm[(Dm.mcommon_frac >= 0.5) & Dm.dCFm.notna()].reset_index(drop=True)
    D = D.reset_index(drop=True)
    P1x = ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']; Mc = ['cfm_terra_common', 'mcommon_frac']
    out = {'mode': MODE, 'n_P1': int(len(D)), 'n_M1': int(len(Dm)), 'met_errors': nerr,
           'met_missing_rows_M1': int(Dm[MET].isna().any(axis=1).sum()), 'wind_missing_rows_M1': int(Dm[W].isna().any(axis=1).sum()),
           'met_describe': {c: [round(float(Dm[c].mean()), 3), round(float(Dm[c].std()), 3)] for c in MET},
           'spearman_dCFm_met': {c: round(float(Dm[[c, 'dCFm']].corr(method='spearman').iloc[0, 1]), 3) for c in MET}}
    print({k: v for k, v in out.items() if k not in ('met_describe',)}, flush=True)
    nperm = 200 if MODE == 'orig' else 50
    out['MET1_ref'] = run(Dm, 'dCFm', B + P1x + Mc, f'MET1ref_{MODE}', {'A': A + P1x + Mc, 'K': K}, nperm=50)
    out['MET1_wind'] = run(Dm, 'dCFm', B + P1x + Mc + W, f'MET1w_{MODE}', {'A': A + P1x + Mc + W, 'K': K}, nperm=50)
    out['MET1'] = run(Dm, 'dCFm', B + P1x + Mc + W + MET, f'MET1_{MODE}', {'A': A + P1x + Mc + W + MET, 'K': K}, nperm=nperm)
    for k in ('MET1_wind', 'MET1'):
        out[k]['retained_fraction'] = out[k]['dR2_ridge'] / out['MET1_ref']['dR2_ridge']
        print(k, round(out[k]['dR2_ridge'], 4), out[k]['dR2_ridge_ci95'], out[k]['decision'], round(out[k]['retained_fraction'], 3), flush=True)
    out['MET2_ref'] = run(D, 'dCF', B + P1x, f'MET2ref_{MODE}', {'A': A + P1x, 'K': K}, nperm=50)
    out['MET2_wind'] = run(D, 'dCF', B + P1x + W, f'MET2w_{MODE}', {'A': A + P1x + W, 'K': K}, nperm=50)
    out['MET2'] = run(D, 'dCF', B + P1x + W + MET, f'MET2_{MODE}', {'A': A + P1x + W + MET, 'K': K}, nperm=50)
    for k in ('MET2_wind', 'MET2'):
        out[k]['retained_fraction'] = out[k]['dR2_ridge'] / out['MET2_ref']['dR2_ridge']
        print(k, round(out[k]['dR2_ridge'], 4), out[k]['dR2_ridge_ci95'], out[k]['decision'], round(out[k]['retained_fraction'], 3), flush=True)
    json.dump(out, open(f'out/s28_met_{MODE}.json', 'w'), indent=1)
