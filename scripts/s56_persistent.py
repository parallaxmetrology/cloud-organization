"""EXPLORATORY: what is the persistent leftover? (follows s55)
Leftover = cancelling disagreement minus ridge (penalty 10, leave one year out) prediction from Cs + 29, per satellite.
Paired boxes: Terra and Aqua on the same box and day. Groups per sample: 'high' = both residuals in their top quartile,
'low' = both in bottom quartile, 'mid' = a random 150 of the rest.
A. Profile: standardized difference of every scene variable, high vs rest.
B. Maps (2x2 blocks, as s26/s36): where the disagreement sits (cloud edges, partial MODIS pixels, patch size),
   and whether it stays in the same place between Terra and Aqua, and at fixed places in the region.
Writes out/s56_persistent.json, out/s56_groups.csv, out/persist_maps/*.npz, out/writeup_fig/persist_contact.jpg."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, re, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from scipy import ndimage
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
IMG = {'orig': 'data/scenes', 'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}
MAPS = 'out/persist_maps'


def blk(x): return x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))


def make_map(job):
    """job = (mode, region, date, fn_terra, fn_aqua). Saves D = image block cover - MODIS cf per satellite (nan off common area)."""
    import scene
    from s34_n1_test import decode
    mode, region, date, ft, fa = job
    out = f"{MAPS}/{mode}_{region}_{date}.npz"
    if os.path.exists(out): return out
    try:
        g = {s: scene.load_gray(f"{IMG[mode]}/{fn.replace('/', '__')}") for s, fn in (('Terra', ft), ('Aqua', fa))}
        v = {s: scene.valid_mask(g[s]) for s in g}
        c = {s: scene.cloud_mask(g[s], v[s]) for s in g}
        block = (v['Terra'] & v['Aqua']).reshape(700, 2, 1050, 2).all(axis=(1, 3))
        cf = {s: decode(f'data/modis_cf/{region}_{s}_{date}.png') for s in g}
        mc = block & np.isfinite(cf['Terra']) & np.isfinite(cf['Aqua'])
        d = {}
        for s in g:
            ci = blk(c[s].astype(float))
            d['ci_' + s] = np.where(mc, ci, np.nan).astype(np.float16)
            d['cf_' + s] = np.where(mc, cf[s], np.nan).astype(np.float16)
        np.savez_compressed(out, **d)
    except Exception as e:
        return 'error ' + str(e)[:80]
    return out


def map_metrics(p):
    z = np.load(p); r = {}
    D = {}
    for s in ('Terra', 'Aqua'):
        ci = z['ci_' + s].astype(float); cf = z['cf_' + s].astype(float); ok = np.isfinite(ci) & np.isfinite(cf)
        d = ci - cf; D[s] = d; a = np.abs(d)
        cm = ci > 0.5
        edge = ndimage.binary_dilation(cm, iterations=3) & ~ndimage.binary_erosion(cm, iterations=3)
        part = (cf > 0.02) & (cf < 0.98)
        tot = np.nansum(a[ok]) + 1e-9
        r[s] = {'edge_area': float(edge[ok].mean()), 'edge_mass': float(np.nansum(a[ok & edge]) / tot),
                'partial_area': float(part[ok].mean()), 'partial_mass': float(np.nansum(a[ok & part]) / tot),
                'fp_mass': float(np.nansum(np.maximum(d, 0)[ok]) / tot)}
        # patch scale: correlation of d with itself shifted by 5 and 25 blocks (about 5 and 25 km at 2x2 blocks of ~0.5 km... see note)
        for sh in (5, 25):
            a1, a2 = d[:, :-sh], d[:, sh:]; m = np.isfinite(a1) & np.isfinite(a2)
            r[s][f'ac{sh}'] = float(np.corrcoef(a1[m], a2[m])[0, 1]) if m.sum() > 100 else np.nan
    m = np.isfinite(D['Terra']) & np.isfinite(D['Aqua'])
    r['place_corr_TA'] = float(np.corrcoef(D['Terra'][m], D['Aqua'][m])[0, 1]) if m.sum() > 100 else np.nan
    return r, D


if __name__ == '__main__':
    import s36_seek as S, s50_sweep as W, s53_aq as A
    g0, X0 = S.scenes('orig'); K = g0['K']
    rng = np.random.default_rng(20261108)
    res = {'profile': {}}; G = []
    for m in ('orig', 'r1', 'n1'):
        g, Xall = S.scenes(m); C = g['B'] + A.EX + K; per = {}
        for sat, tag in ((0, 'terra'), (1, 'aqua')):
            X = Xall[Xall.sat_aqua == sat].reset_index(drop=True)
            y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
            X['resid'] = y - S._oof(X[C].values.astype(float), y, yr, A.R10)
            X['D_cancel'] = y; X['fp_share'] = X.FP / (X.FP + X.FN + 1e-9)
            per[tag] = X
        T, Aq = per['terra'], per['aqua']
        T['k'] = T.region + '|' + T.date.astype(str); Aq['k'] = Aq.region + '|' + Aq.date.astype(str)
        P = T.merge(Aq[['k', 'fn', 'resid', 'D_cancel', 'fp_share']], on='k', suffixes=('', '_a'))
        qt, qa = P.resid.quantile([.25, .75]).values, P.resid_a.quantile([.25, .75]).values
        P['group'] = 'rest'
        P.loc[(P.resid > qt[1]) & (P.resid_a > qa[1]), 'group'] = 'high'
        P.loc[(P.resid < qt[0]) & (P.resid_a < qa[0]), 'group'] = 'low'
        P['mode'] = m
        # profile: every numeric scene variable (Terra pass), high vs rest
        num = [c for c in P.columns if P[c].dtype.kind in 'fi' and c not in ('resid', 'resid_a', 'year', 'sat_aqua')]
        hi = P.group == 'high'
        prof = {c: float((P.loc[hi, c].mean() - P.loc[~hi, c].mean()) / (P[c].std() + 1e-12)) for c in num}
        res['profile'][m] = prof
        res[f'groups_{m}'] = P.group.value_counts().to_dict()
        res[f'region_share_high_{m}'] = (P[hi].region.value_counts() / P.region.value_counts()).round(3).to_dict()
        res[f'season_share_high_{m}'] = (P[hi].rs.str.split('_').str[1].value_counts() / P.rs.str.split('_').str[1].value_counts()).round(3).to_dict()
        mid = P[P.group == 'rest'].sample(min(150, (P.group == 'rest').sum()), random_state=1).index
        P.loc[mid, 'group'] = 'mid'
        G.append(P[['mode', 'region', 'date', 'year', 'rs', 'fn', 'fn_a', 'resid', 'resid_a', 'D_cancel', 'D_cancel_a', 'cf_tile', 'group']])
        print(m, res[f'groups_{m}'], flush=True)
    G = pd.concat(G, ignore_index=True); G.to_csv('out/s56_groups.csv', index=False)

    # consistent profile differences
    pr = pd.DataFrame(res['profile'])
    pr['mean_r1n1'] = pr[['r1', 'n1']].mean(axis=1)
    pr['same_sign_all3'] = (np.sign(pr.orig) == np.sign(pr.r1)) & (np.sign(pr.r1) == np.sign(pr.n1))
    top = pr[pr.same_sign_all3].reindex(pr[pr.same_sign_all3].mean_r1n1.abs().sort_values(ascending=False).index).head(25)
    res['profile_top'] = top.round(3).reset_index().rename(columns={'index': 'var'}).to_dict('records')
    print(top.round(2).to_string(), flush=True)

    # maps for high / low / mid
    os.makedirs(MAPS, exist_ok=True)
    sel = G[G.group.isin(['high', 'low', 'mid'])]
    sel = pd.concat([d.sample(min(len(d), 150), random_state=2) for _, d in sel.groupby(['mode', 'group'])])
    jobs = [(r.mode, r.region, r.date, r.fn, r.fn_a) for r in sel.itertuples()]
    with mp.get_context('spawn').Pool(10) as pool:
        paths = pool.map(make_map, jobs, chunksize=2)
    sel = sel.assign(path=paths); bad = sel.path.str.startswith('error'); print('maps', len(sel), 'errors', int(bad.sum()), flush=True)
    sel = sel[~bad]
    # regional mean disagreement maps (fixed places) from the mid group of each mode/region
    rows = []; regmean = {}
    for (mode, region), d in sel.groupby(['mode', 'region']):
        acc = np.zeros((700, 1050)); cnt = np.zeros((700, 1050))
        for p in d.path:
            z = np.load(p)
            for s in ('Terra', 'Aqua'):
                x = z['ci_' + s].astype(float) - z['cf_' + s].astype(float); ok = np.isfinite(x)
                acc[ok] += x[ok]; cnt[ok] += 1
        regmean[(mode, region)] = np.where(cnt >= 20, acc / np.maximum(cnt, 1), np.nan)
    for r in sel.itertuples():
        mm, D = map_metrics(r.path)
        rm = regmean[(r.mode, r.region)]
        row = dict(mode=r.mode, region=r.region, date=r.date, group=r.group, place_corr_TA=mm['place_corr_TA'])
        for s in ('Terra', 'Aqua'):
            for k, v in mm[s].items(): row[f'{k}_{s[0]}'] = v
            ok = np.isfinite(D[s]) & np.isfinite(rm)
            row[f'fixed_corr_{s[0]}'] = float(np.corrcoef(D[s][ok], rm[ok])[0, 1]) if ok.sum() > 100 else np.nan
        rows.append(row)
    M = pd.DataFrame(rows); M.to_csv('out/s56_map_metrics.csv', index=False)
    agg = M.drop(columns=['region', 'date']).groupby(['mode', 'group']).median().round(3)
    res['map_medians'] = {f'{a}|{b}': v for (a, b), v in agg.to_dict('index').items()}
    print(agg.to_string(), flush=True)
    json.dump(res, open('out/s56_persistent.json', 'w'), indent=1, default=str)
