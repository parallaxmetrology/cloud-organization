"""M1 (PROTOCOL_MODIS_CF.json). Usage: s24_modis_cf_test.py orig|r1
Outcomes per pair: dCFm (MODIS cloud fraction change on the P1 common area), S1 (image dCF on CERES
common 1-degree cells), S2 (dCFm on CERES common cells). Then the declared machinery."""
import sys, os, re, json, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from PIL import Image
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
MODE = sys.argv[1] if len(sys.argv) > 1 else 'orig'
sys.path.insert(0, 'scripts'); import scene
IMG = 'data/scenes' if MODE == 'orig' else 'data/scenes_r1'
OUTC = 'out/p1_outcome.csv' if MODE == 'orig' else 'out/p1_outcome_r1.csv'
FEAT = 'out/features.csv' if MODE == 'orig' else 'out/features_r1.csv'
g22 = {}; exec(open('scripts/s22_ceres_test.py').read().split('feat_csv, out_csv')[0].replace("MODE = sys.argv[1] if len(sys.argv) > 1 else 'orig'", "MODE = 'x'"), g22)
pass_cells = g22['pass_cells']
AL = json.load(open('out/ceres_alignment.json'))

_cm = {tuple(map(int, m[0].split(','))): int(m[1]) for m in re.findall(r'rgb="([^"]+)"[^>]*value="(\d+)"', open('scripts/MODIS_Cloud_Fraction.xml').read())}
KEYS = np.array(sorted(k[0] * 65536 + k[1] * 256 + k[2] for k in _cm))
VALS = np.array([_cm[(k // 65536, (k // 256) % 256, k % 256)] for k in KEYS], dtype=float)


def decode(p):
    a = np.array(Image.open(p).convert('RGBA'))
    key = a[..., 0].astype(np.int64) * 65536 + a[..., 1].astype(np.int64) * 256 + a[..., 2]
    i = np.clip(np.searchsorted(KEYS, key), 0, len(KEYS) - 1)
    v = np.where((KEYS[i] == key) & (a[..., 3] > 0), VALS[i], np.nan)
    v[v > 100] = np.nan
    return v / 100.0


def one(r):
    from types import SimpleNamespace; r = SimpleNamespace(**r)
    out = dict(date=r.date, region=r.region)
    try:
        gt, ga = scene.load_gray(f"{IMG}/{r.fn_terra.replace('/', '__')}"), scene.load_gray(f"{IMG}/{r.fn_aqua.replace('/', '__')}")
        vt, va = scene.valid_mask(gt), scene.valid_mask(ga)
        ct, ca = scene.cloud_mask(gt, vt), scene.cloud_mask(ga, va)
        common = vt & va
        mt, ma = decode(f'data/modis_cf/{r.region}_Terra_{r.date}.png'), decode(f'data/modis_cf/{r.region}_Aqua_{r.date}.png')
        block = common.reshape(700, 2, 1050, 2).all(axis=(1, 3))
        mc = block & np.isfinite(mt) & np.isfinite(ma)
        out.update(mcommon_frac=float(mc.sum() / max(block.sum(), 1)),
                   cfm_terra_common=float(mt[mc].mean()) if mc.any() else np.nan,
                   dCFm=float(ma[mc].mean() - mt[mc].mean()) if mc.any() else np.nan)
        cT = pass_cells(r.region, 'Terra', r.date, AL[f'{r.region}_Terra']['offset'])
        cA = pass_cells(r.region, 'Aqua', r.date, AL[f'{r.region}_Aqua']['offset'])
        if cT is not None and cA is not None:
            cells = np.isfinite(cT['alb']) & np.isfinite(cA['alb'])          # (14, 21)
            ci = np.kron(cells, np.ones((100, 100), bool)); cm = np.kron(cells, np.ones((50, 50), bool))
            s1 = common & ci; s2 = mc & cm
            out.update(S1=float(ca[s1].mean() - ct[s1].mean()) if s1.any() else np.nan,
                       S2=float(ma[s2].mean() - mt[s2].mean()) if s2.any() else np.nan,
                       s1_frac=float(s1.mean()), s2_frac=float(s2.mean()))
    except Exception as e:
        out['error'] = str(e)[:120]
    return out


if __name__ == '__main__':
    O = pd.read_csv(OUTC); O = O[O.common_frac >= 0.5]
    with Pool(10) as p:
        M = pd.DataFrame(p.map(one, O.to_dict('records'), chunksize=8))
    M.to_csv(f'out/modis_outcome_{MODE}.csv', index=False)
    print('pairs', len(M), 'errors', int(M.get('error', pd.Series(dtype=str)).notna().sum()), flush=True)

    g = {}; exec(open('scripts/s11_declared_test.py').read().split('out = {')[0].replace("'out/features.csv'", repr(FEAT)), g)
    F, A, B, K, run = g['F'], g['A'], g['B'], g['K'], g['run']
    T = F[F.fn.str.contains('_Terra/')].set_index('fn')
    Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
    D = O.join(T, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner')
    D = D[D.aqua_n_windows >= 4]
    n_p1 = len(D)
    D = D.merge(M.drop(columns=[c for c in ['error'] if c in M]), on=['date', 'region'], how='left')
    C = pd.read_csv(f'out/ceres_outcome_{MODE}.csv')
    D = D.merge(C, on=['date', 'region'], how='left')
    P1x = ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']
    Mc = ['cfm_terra_common', 'mcommon_frac']
    Cc = ['alb_terra_common', 'clr_alb_terra_common', 'cfc_terra_common', 'low_terra_common', 'mu0_terra', 'mu0_aqua', 'd_mu0', 'ceres_common_frac']
    out = {'mode': MODE, 'n_p1_set': int(n_p1)}
    Dm = D[(D.mcommon_frac >= 0.5) & D.dCFm.notna()].reset_index(drop=True)
    Ds = D[(D.ceres_common_frac >= 0.3) & D.S1.notna() & D.S2.notna() & D.dCFc.notna()].reset_index(drop=True)
    sp = lambda X, a, b: round(float(spearmanr(X[a], X[b])[0]), 3)
    out['n_dCFm'], out['n_S'] = int(len(Dm)), int(len(Ds))
    out['validity_spearman'] = {'P1_dCF_vs_dCFm': sp(Dm, 'dCF', 'dCFm'), 'cf_terra_vs_cfm_terra': sp(Dm, 'cf_terra_common', 'cfm_terra_common'),
                                'S1_vs_S2': sp(Ds, 'S1', 'S2'), 'S2_vs_dCFc': sp(Ds, 'S2', 'dCFc'), 'S1_vs_dCFc': sp(Ds, 'S1', 'dCFc'),
                                'P1_dCF_vs_S1': sp(Ds, 'dCF', 'S1')}
    print(out, flush=True)
    nperm = 200 if MODE == 'orig' else 50
    out['M1_dCFm'] = run(Dm, 'dCFm', B + P1x + Mc, f'M1_{MODE}', {'A': A + P1x + Mc, 'K': K}, nperm=nperm)
    print('M1', {k: v for k, v in out['M1_dCFm'].items() if k != 'dR2_by_region_season'}, flush=True)
    sb = B + P1x + Mc + Cc
    for y in ('S1', 'S2', 'dCF', 'dCFc'):
        out[f'S_{y}'] = run(Ds, y, sb, f'M1{y}_{MODE}', {'A': A + P1x + Mc + Cc, 'K': K}, nperm=50)
        print(y, {k: v for k, v in out[f'S_{y}'].items() if k != 'dR2_by_region_season'}, flush=True)
    json.dump(out, open(f'out/s24_modis_{MODE}.json', 'w'), indent=1)
