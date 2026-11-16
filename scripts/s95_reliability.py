"""Exploratory (external-review check, entry 36): repeat-reading reliability of the final scene representation.
Each sampled scene is read three times with the same rules (scene.read_scene, W = 256, median over up to 16 windows) and
only the window-grid origin moved: (0,0) as stored, (64,64), (128,128). Per coordinate (kernel and the 13 conventional
metrics): Spearman and Pearson correlation across scenes between readings, and ICC(3,1) over the three readings.
Sample: 300 new-region and 200 untouched-year Terra scenes from the P1 rows (seed 20261109). Check: offset (0,0) must equal
the stored features. Writes out/s95_reliability.json and out/s95_readings.csv."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, numpy as np, pandas as pd, warnings
from multiprocessing import get_context
warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
IMG = {'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}
OFF = [(0, 0), (64, 64), (128, 128)]


def one(a):
    import cv2; cv2.setNumThreads(1)
    import scene
    m, fn = a; g = scene.load_gray(f"{IMG[m]}/{fn.replace('/', '__')}"); rows = []
    for oy, ox in OFF:
        r = scene.read_scene(g, 256, oy, ox); r.update(mode=m, fn=fn, off=oy); rows.append(r)
    return rows


def icc31(Y):  # Y: n x k
    Y = Y[np.isfinite(Y).all(1)]; n, k = Y.shape
    gm = Y.mean(); ms_r = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    ss_e = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum(); ms_e = ss_e / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) / (ms_r + (k - 1) * ms_e))


if __name__ == '__main__':
    from s82_h2h import tasks, CONV
    T = tasks(); rng = np.random.default_rng(20261109); jobs = []; stored = {}
    for m, n in (('n1', 300), ('r1', 200)):
        X = T[f'P1_{m}'][0]; K = T[f'P1_{m}'][2]
        pick = X.iloc[rng.choice(len(X), n, replace=False)]
        jobs += [(m, fn) for fn in pick.fn_img]; stored[m] = pick.set_index('fn_img')[K + CONV]
    with get_context('spawn').Pool(10) as p: R = pd.DataFrame([r for rows in p.map(one, jobs, chunksize=2) for r in rows])
    R.to_csv('out/s95_readings.csv', index=False)
    cols = K + CONV; out = {'n': {m: int((R[R.off == 0]['mode'] == m).sum()) for m in IMG}, 'coords': {}}
    chk = []
    for m in IMG:
        r0 = R[(R.off == 0) & (R['mode'] == m)].set_index('fn')[cols]; s = stored[m].loc[r0.index]
        chk.append(float(np.nanmax(np.abs(r0.values - s.values))))
    out['max_abs_diff_vs_stored'] = max(chk)
    for c in cols:
        W = R.pivot_table(index='fn', columns='off', values=c)
        d = {'spearman_0_128': float(W[0].corr(W[128], method='spearman')), 'pearson_0_64': float(W[0].corr(W[64])), 'pearson_0_128': float(W[0].corr(W[128])), 'icc31': icc31(W[[0, 64, 128]].values)}
        out['coords'][c] = d
    print('max abs diff vs stored', out['max_abs_diff_vs_stored'])
    for c, d in sorted(out['coords'].items(), key=lambda x: x[1]['icc31']): print(f"{c:28s}", {k: round(v, 3) for k, v in d.items()})
    json.dump(out, open('out/s95_reliability.json', 'w'), indent=1)
