"""T1 (PROTOCOL_THRESHOLD.json). Usage: s26_threshold_test.py orig|r1"""
import sys, os, re, json, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
from types import SimpleNamespace
from PIL import Image
warnings.filterwarnings('ignore')
MODE = sys.argv[1] if len(sys.argv) > 1 else 'orig'
sys.path.insert(0, 'scripts'); import scene, glint
IMG = 'data/scenes' if MODE == 'orig' else 'data/scenes_r1'
OUTC = 'out/p1_outcome.csv' if MODE == 'orig' else 'out/p1_outcome_r1.csv'
FEAT = 'out/features.csv' if MODE == 'orig' else 'out/features_r1.csv'
BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}


def exact_map(f):
    m = {tuple(map(int, a.split(','))): float(b) for a, b in re.findall(r'rgb="([^"]+)"[^>]*value="(\d+)"', open(f).read())}
    return m


def binned_map(f):
    s = re.sub(r'<Legend.*?</Legend>', '', open(f).read(), flags=re.S)
    m = {}
    for rgb, val in re.findall(r'<ColorMapEntry rgb="([^"]+)"[^>]*?value="([^"]+)"', s):
        m[tuple(map(int, rgb.split(',')))] = float(np.mean([float(x) for x in re.findall(r'[-\d.]+', val)]))
    return m


def lut(m):
    keys = np.array(sorted(k[0] * 65536 + k[1] * 256 + k[2] for k in m))
    vals = np.array([m[(k // 65536, (k // 256) % 256, k % 256)] for k in keys], dtype=float)
    return keys, vals


L_CF = lut(exact_map('scripts/MODIS_Cloud_Fraction.xml'))
L_COT = lut(binned_map('scripts/MODIS_VIIRS_Cloud_Optical_Thickness.xml'))
L_AOD = lut(binned_map('scripts/MODIS_VIIRS_AOD.xml'))


def decode(p, L):
    keys, vals = L
    a = np.array(Image.open(p).convert('RGBA'))
    key = a[..., 0].astype(np.int64) * 65536 + a[..., 1].astype(np.int64) * 256 + a[..., 2]
    i = np.clip(np.searchsorted(keys, key), 0, len(keys) - 1)
    return np.where((keys[i] == key) & (a[..., 3] > 0), vals[i], np.nan)


def blk(x): return x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))


def one(r):
    r = SimpleNamespace(**r)
    out = dict(date=r.date, region=r.region)
    try:
        g = {s: scene.load_gray(f"{IMG}/{fn.replace('/', '__')}") for s, fn in (('Terra', r.fn_terra), ('Aqua', r.fn_aqua))}
        v = {s: scene.valid_mask(g[s]) for s in g}
        c = {s: scene.cloud_mask(g[s], v[s]) for s in g}
        block = (v['Terra'] & v['Aqua']).reshape(700, 2, 1050, 2).all(axis=(1, 3))
        cf = {s: decode(f'data/modis_cf/{r.region}_{s}_{r.date}.png', L_CF) for s in g}
        for s in cf: cf[s][cf[s] > 100] = np.nan; cf[s] = cf[s] / 100
        mc = block & np.isfinite(cf['Terra']) & np.isfinite(cf['Aqua'])
        if not mc.any(): raise ValueError('no mc')
        ci = {s: blk(c[s].astype(float)) for s in g}
        for s, p in (('Terra', 't'), ('Aqua', 'a')):
            out[f'cimg_{p}'] = float(ci[s][mc].mean()); out[f'cfm_{p}'] = float(cf[s][mc].mean())
            out[f'FP_{p}'] = float(np.maximum(ci[s] - cf[s], 0)[mc].mean()); out[f'FN_{p}'] = float(np.maximum(cf[s] - ci[s], 0)[mc].mean())
            ga, _, _ = glint.glint_angle(~scene.gap_mask(g[s]), BOX[r.region], s, r.date)
            out[f'glint25_{p}'] = float(np.nanmean(blk((ga < 25).astype(float))[mc])) if np.isfinite(ga).any() else np.nan
            out[f'glint40_{p}'] = float(np.nanmean(blk((ga < 40).astype(float))[mc])) if np.isfinite(ga).any() else np.nan
            cot = decode(f'data/markers/cot_{r.region}_{s}_{r.date}.png', L_COT)
            pcl = decode(f'data/markers/pcl_{r.region}_{s}_{r.date}.png', L_COT)
            aod = decode(f'data/markers/aod_{r.region}_{s}_{r.date}.png', L_AOD)
            out[f'thin_{p}'] = float((np.isfinite(cot) & (cot < 3.6))[mc].mean()); out[f'cotret_{p}'] = float(np.isfinite(cot)[mc].mean())
            out[f'pcl_{p}'] = float(np.isfinite(pcl)[mc].mean())
            am = mc & np.isfinite(aod)
            out[f'aod_{p}'] = float(aod[am].mean()) if am.any() else np.nan; out[f'aodret_{p}'] = float(am.sum() / mc.sum())
        out['dCF_mc'] = out['cimg_a'] - out['cimg_t']; out['dCFm_mc'] = out['cfm_a'] - out['cfm_t']
        out['Tthr'] = out['dCF_mc'] - out['dCFm_mc']; out['dFP'] = out['FP_a'] - out['FP_t']; out['dFN'] = out['FN_a'] - out['FN_t']
    except Exception as e:
        out['error'] = str(e)[:120]
    return out


BLOCKS = {'glint': ['glint25', 'glint40'], 'thin': ['thin', 'cotret'], 'broken': ['pcl'], 'haze': ['aod', 'aodret']}


def cols(block):
    out = []
    for b in BLOCKS[block]: out += [f'{b}_t', f'{b}_a', f'd_{b}']
    return out


if __name__ == '__main__':
    M1 = pd.read_csv(f'out/modis_outcome_{MODE}.csv'); M1 = M1[M1.mcommon_frac >= 0.5]
    O = pd.read_csv(OUTC).merge(M1[['date', 'region']], on=['date', 'region'])
    with Pool(10) as p:
        T = pd.DataFrame(p.map(one, O.to_dict('records'), chunksize=8))
    for b in sum(BLOCKS.values(), []): T[f'd_{b}'] = T[f'{b}_a'] - T[f'{b}_t']
    T.to_csv(f'out/threshold_outcome_{MODE}.csv', index=False)
    print('pairs', len(T), 'errors', int(T['error'].notna().sum()) if 'error' in T else 0, flush=True)

    g = {}; exec(open('scripts/s11_declared_test.py').read().split('out = {')[0].replace("'out/features.csv'", repr(FEAT)), g)
    F, A, B, K, run = g['F'], g['A'], g['B'], g['K'], g['run']
    Tt = F[F.fn.str.contains('_Terra/')].set_index('fn')
    Aq = F[F.fn.str.contains('_Aqua/')].set_index('fn')[['gap_frac', 'gap_x', 'n_windows']].add_prefix('aqua_')
    D = O.join(Tt, on='fn_terra', how='inner', rsuffix='_t').join(Aq, on='fn_aqua', how='inner')
    D = D[D.aqua_n_windows >= 4]
    D = D.merge(M1[['date', 'region', 'cfm_terra_common', 'mcommon_frac']], on=['date', 'region']).merge(T.drop(columns=[c for c in ['error'] if c in T]), on=['date', 'region'])
    D = D[D.Tthr.notna()].reset_index(drop=True)
    P1x = ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']; Mc = ['cfm_terra_common', 'mcommon_frac']
    base = B + P1x + Mc; ex = lambda extra: {'A': A + P1x + Mc + extra, 'K': K}
    out = {'mode': MODE, 'n': int(len(D)),
           'describe': {k: [round(float(D[k].mean()), 4), round(float(D[k].std()), 4)] for k in ['Tthr', 'dFP', 'dFN', 'dCF_mc', 'dCFm_mc'] + sum([cols(b) for b in BLOCKS], [])},
           'corr_Tthr_with_markers': {c: round(float(D[[c, 'Tthr']].corr(method='spearman').iloc[0, 1]), 3) for c in sum([cols(b) for b in BLOCKS], [])}}
    print(out['describe']['Tthr'], out['corr_Tthr_with_markers'], flush=True)
    nperm = 200 if MODE == 'orig' else 50
    out['T1'] = run(D, 'Tthr', base, f'T1_{MODE}', ex([]), nperm=nperm)
    print('T1', {k: v for k, v in out['T1'].items() if k != 'dR2_by_region_season'}, flush=True)
    for y in ('dFP', 'dFN'):
        out[f'T2_{y}'] = run(D, y, base, f'T2{y}_{MODE}', ex([]), nperm=50)
    allm = sum([cols(b) for b in BLOCKS], [])
    for b in list(BLOCKS) + ['all']:
        extra = allm if b == 'all' else cols(b)
        r = run(D, 'Tthr', base + extra, f'T3{b}_{MODE}', ex(extra), nperm=50)
        r['retained_fraction'] = r['dR2_ridge'] / out['T1']['dR2_ridge'] if out['T1']['dR2_ridge'] else None
        out[f'T3_{b}'] = r
        print('T3', b, round(r['dR2_ridge'], 4), r['dR2_ridge_ci95'], r['retained_fraction'], flush=True)
    out['T4_ref'] = run(D, 'dCF', B + P1x, f'T4ref_{MODE}', {'A': A + P1x, 'K': K}, nperm=50)
    for b, extra in (('glint', cols('glint')), ('all', allm)):
        r = run(D, 'dCF', B + P1x + extra, f'T4{b}_{MODE}', {'A': A + P1x + extra, 'K': K}, nperm=50)
        r['retained_fraction'] = r['dR2_ridge'] / out['T4_ref']['dR2_ridge']
        out[f'T4_{b}'] = r
        print('T4', b, round(r['dR2_ridge'], 4), r['dR2_ridge_ci95'], r['retained_fraction'], flush=True)
    json.dump(out, open(f'out/s26_threshold_{MODE}.json', 'w'), indent=1)
