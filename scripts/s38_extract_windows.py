"""SK2 representation (images only, no outcomes). Per-window readings for Terra scenes of the SK2 sets:
the 29-coordinate kernel subset, the 14 cloudmetrics window metrics, and per-window cloud fraction, grey mean, grey SD.
Windows exactly as scene.read_scene (W = 256, up to 16). Cache: out/windows_sk2/<fn>.npz
Usage: s38_extract_windows.py [list|extract]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, numpy as np, pandas as pd
import multiprocessing as mp
sys.path.insert(0, 'scripts')
OUT = 'out/windows_sk2'
DIRS = {'orig': 'data/scenes', 'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}


def todo_list():
    import s36_seek as S
    rows = []
    for mode in ('orig', 'r1', 'n1'):
        _, X = S.scenes(mode)
        rows += [(mode, fn) for fn in X.loc[X.sat_aqua == 0, 'fn']]
    L = pd.read_csv('out/scene_disagreement.csv')
    L = L[(L.n_class >= 3) & L.iou_mean.notna() & L.fn.str.contains('_Terra/')]
    rows += [('orig', fn) for fn in L.fn]
    return sorted(set(rows))


def cache(fn): return f"{OUT}/{fn.replace('/', '__')}.npz"


def one(arg):
    import cv2; cv2.setNumThreads(1)
    import scene
    mode, fn = arg
    if os.path.exists(cache(fn)): return 0
    try:
        g = scene.load_gray(f"{DIRS[mode]}/{fn.replace('/', '__')}")
        v = scene.valid_mask(g); c = scene.cloud_mask(g, v); ws = scene.windows(v, 256)
        K = np.array([scene.kernel_reading(g[y:y + 256, x:x + 256]) for y, x in ws], dtype=float)
        M = [scene.window_metrics(g[y:y + 256, x:x + 256], c[y:y + 256, x:x + 256]) for y, x in ws]
        Mm = np.array([[d[k] for k in scene.WIN_METRICS] for d in M], dtype=float)
        T = np.array([[c[y:y + 256, x:x + 256].mean(), g[y:y + 256, x:x + 256].mean(), g[y:y + 256, x:x + 256].std()] for y, x in ws], dtype=float)
        np.savez(cache(fn), K=K, M=Mm, T=T, kcols=np.array(scene.COORDS), mcols=np.array(scene.WIN_METRICS), xy=np.array(ws))
        return 1
    except Exception as e:
        np.savez(cache(fn), error=np.array(str(e)[:200])); return -1


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    rows = todo_list()
    print('scenes', len(rows), {m: sum(r[0] == m for r in rows) for m in DIRS}, flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == 'list': sys.exit()
    with mp.get_context('spawn').Pool(10) as pool:
        n = 0
        for i, r in enumerate(pool.imap_unordered(one, rows, chunksize=4)):
            n += r == -1
            if i % 500 == 0: print(i, 'errors', n, flush=True)
    print('done errors', n, flush=True)
