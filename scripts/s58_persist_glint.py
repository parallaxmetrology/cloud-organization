"""EXPLORATORY (follows s56/s57): does the persistent leftover sit in sunglint beyond the controlled angles?
For each mapped box (s56 groups high / low / mid), per satellite: share of image-cloud-MODIS-clear disagreement (FP) and of
MODIS-cloud-image-clear disagreement (FN) falling in glint-angle bins, and the area in each bin.
The comparator controls the area with glint angle < 25 and < 40 deg. Writes out/s58_persist_glint.csv / .json."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
IMG = {'orig': 'data/scenes', 'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}
BINS = [0, 25, 40, 50, 60, 90, 181]


def blk(x): return x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))


def one(r):
    import scene, glint, regions_n1 as N
    BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}; BOX.update(N.BOX)
    mode, region, date, group, ft, fa = r
    z = np.load(f"out/persist_maps/{mode}_{region}_{date}.npz"); out = []
    for s, fn in (('Terra', ft), ('Aqua', fa)):
        g = scene.load_gray(f"{IMG[mode]}/{fn.replace('/', '__')}")
        ga, _, _ = glint.glint_angle(~scene.gap_mask(g), BOX[region], s, date)
        gb = blk(np.nan_to_num(ga, nan=999.0))
        d = z['ci_' + s].astype(float) - z['cf_' + s].astype(float); ok = np.isfinite(d)
        fp, fn_ = np.where(ok, np.maximum(d, 0), 0), np.where(ok, np.maximum(-d, 0), 0)
        row = dict(mode=mode, region=region, date=date, group=group, sat=s)
        for a, b in zip(BINS[:-1], BINS[1:]):
            m = ok & (gb >= a) & (gb < b)
            row[f'area_{a}_{b}'] = float(m.sum() / max(ok.sum(), 1))
            row[f'fp_{a}_{b}'] = float(fp[m].sum() / max(ok.sum(), 1)); row[f'fn_{a}_{b}'] = float(fn_[m].sum() / max(ok.sum(), 1))
        out.append(row)
    return out


if __name__ == '__main__':
    G = pd.read_csv('out/s56_groups.csv'); M = pd.read_csv('out/s56_map_metrics.csv')[['mode', 'region', 'date', 'group']]
    J = M.merge(G[['mode', 'region', 'date', 'fn', 'fn_a']], on=['mode', 'region', 'date'])
    jobs = [tuple(x) for x in J[['mode', 'region', 'date', 'group', 'fn', 'fn_a']].values]
    with mp.get_context('spawn').Pool(10) as p:
        R = pd.DataFrame([row for rows in p.map(one, jobs, chunksize=2) for row in rows])
    R.to_csv('out/s58_persist_glint.csv', index=False)
    cols = [c for c in R.columns if c.startswith(('area_', 'fp_', 'fn_'))]
    T = R.groupby(['mode', 'group'])[cols].mean()
    # contributions to D_cancel scale: FP and FN per bin, mean over boxes and both satellites
    out = {f'{a}|{b}': v for (a, b), v in T.round(4).to_dict('index').items()}
    json.dump(out, open('out/s58_persist_glint.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    for kind in ('area', 'fp', 'fn'):
        print(kind); print(T[[c for c in cols if c.startswith(kind + '_')]].round(3).to_string())
