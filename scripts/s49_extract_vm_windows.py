"""Sweep prep (images only, no outcomes): per-window readings (all 50 kernel coordinates, 14 window metrics,
window cover / grey mean / grey SD) for the Aqua passes of the VM samples, exactly as s38 (W = 256, up to 16 windows).
Cache: out/windows_sk2/<fn>.npz (same cache and format as s38)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, numpy as np, pandas as pd, multiprocessing as mp
sys.path.insert(0, 'scripts')
OUT = 'out/windows_sk2'


def cache(fn): return f"{OUT}/{fn.replace('/', '__')}.npz"


def one(arg):
    import cv2; cv2.setNumThreads(1)
    import scene
    img_dir, fn = arg
    if os.path.exists(cache(fn)): return 0
    try:
        g = scene.load_gray(f"{img_dir}/{fn.replace('/', '__')}")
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
    O = pd.read_csv('out/vm_outcome.csv'); P = pd.read_csv('data/vm/PASSES.csv')[['region', 'date', 'img_dir']]
    O = O.merge(P, on=['region', 'date'])
    O = O[(O.frac >= 0.25) & O.D_cancel.notna()]
    rows = sorted(set(zip(O.img_dir, O.fn)))
    print('scenes', len(rows), flush=True)
    with mp.get_context('spawn').Pool(10) as pool:
        n = 0
        for i, r in enumerate(pool.imap_unordered(one, rows, chunksize=4)):
            n += r == -1
            if i % 250 == 0: print(i, 'errors', n, flush=True)
    print('done errors', n, flush=True)
