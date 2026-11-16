"""Extract scene readings (kernel + comparator) for every downloaded scene. Images only.
Per-scene cache in out/features_scenes/; re-run to pick up newly downloaded scenes.
Writes out/features.csv when every scene is present."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # one thread per worker; verified identical readings
import sys, json
import cv2; cv2.setNumThreads(1)
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, 'scripts'); import scene

W = 256
os.makedirs('out/features_scenes', exist_ok=True)
df = pd.read_csv('out/scene_disagreement.csv')

def cache(fn): return f"out/features_scenes/{fn.replace('/', '__')}.json"

def one(fn):
    p = f"data/scenes/{fn.replace('/', '__')}"
    try:
        r = scene.read_scene(scene.load_gray(p), W)
    except Exception as e:
        r = dict(error=str(e)[:200])
    r['fn'] = fn
    json.dump(r, open(cache(fn), 'w'), default=float)
    return fn

if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    todo = [fn for fn in df.fn if not os.path.exists(cache(fn))
            and os.path.exists(f"data/scenes/{fn.replace('/', '__')}")]
    print('to extract', len(todo), flush=True)
    with Pool(nproc) as pool:
        for i, _ in enumerate(pool.imap_unordered(one, todo, chunksize=2)):
            if i % 250 == 0: print(i, flush=True)
    have = [fn for fn in df.fn if os.path.exists(cache(fn))]
    print('cached', len(have), 'of', len(df))
    if len(have) == len(df):
        pd.DataFrame([json.load(open(cache(fn))) for fn in df.fn]).to_csv('out/features.csv', index=False)
        print('wrote out/features.csv')
