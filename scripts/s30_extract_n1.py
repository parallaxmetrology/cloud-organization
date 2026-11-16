"""N1: frozen scene readings + P1 outcome for the new-region images (same code as s08/s10).
Re-runnable: extracts whatever is downloaded and not cached. Writes out/features_n1.csv and
out/p1_outcome_n1.csv once every manifest image is cached."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json
import cv2; cv2.setNumThreads(1)
import pandas as pd
from multiprocessing import Pool
sys.path.insert(0, 'scripts'); import scene

W = 256
IMG = 'data/scenes_n1'
os.makedirs('out/features_n1', exist_ok=True)
M = pd.read_csv(f'{IMG}/MANIFEST.csv')


def path(fn): return f"{IMG}/{fn.replace('/', '__')}"
def cache(fn): return f"out/features_n1/{fn.replace('/', '__')}.json"


def one(fn):
    try:
        r = scene.read_scene(scene.load_gray(path(fn)), W)
    except Exception as e:
        r = dict(error=str(e)[:200])
    r['fn'] = fn
    json.dump(r, open(cache(fn), 'w'), default=float)
    return fn


def pair(r):
    try:
        gt, ga = scene.load_gray(path(r['Terra'])), scene.load_gray(path(r['Aqua']))
        vt, va = scene.valid_mask(gt), scene.valid_mask(ga)
        ct, ca = scene.cloud_mask(gt, vt), scene.cloud_mask(ga, va)
        common = vt & va
        return dict(date=r['date'], region=r['region'], season=r['season'], fn_terra=r['Terra'], fn_aqua=r['Aqua'],
                    common_frac=float(common.mean()), cf_terra_common=float(ct[common].mean()) if common.any() else float('nan'),
                    cf_aqua_common=float(ca[common].mean()) if common.any() else float('nan'),
                    dCF=float(ca[common].mean() - ct[common].mean()) if common.any() else float('nan'),
                    dGrey=float(ga[common].mean() - gt[common].mean()) if common.any() else float('nan'))
    except Exception as e:
        return dict(date=r['date'], region=r['region'], season=r['season'], fn_terra=r['Terra'], fn_aqua=r['Aqua'],
                    common_frac=float('nan'), error=str(e)[:120])


if __name__ == '__main__':
    todo = [fn for fn in M.fn if not os.path.exists(cache(fn)) and os.path.exists(path(fn))]
    print('to extract', len(todo), flush=True)
    with Pool(10) as pool:
        for i, _ in enumerate(pool.imap_unordered(one, todo, chunksize=2)):
            if i % 250 == 0: print(i, flush=True)
    have = [fn for fn in M.fn if os.path.exists(cache(fn))]
    print('cached', len(have), 'of', len(M), flush=True)
    M = M[M.fn.isin(have)]   # images that failed to download are left out (counted in the log)
    print('missing images', int((~pd.read_csv(f'{IMG}/MANIFEST.csv').fn.isin(have)).sum()), flush=True)
    if len(have) == len([fn for fn in pd.read_csv(f'{IMG}/MANIFEST.csv').fn if os.path.exists(path(fn))]):
        pd.DataFrame([json.load(open(cache(fn))) for fn in M.fn]).to_csv('out/features_n1.csv', index=False)
        piv = M.pivot_table(index=['date', 'region', 'season'], columns='sat', values='fn', aggfunc='first').dropna().reset_index()
        with Pool(10) as p:
            out = p.map(pair, [r for _, r in piv.iterrows()], chunksize=8)
        pd.DataFrame(out).to_csv('out/p1_outcome_n1.csv', index=False)
        print('wrote features_n1.csv and p1_outcome_n1.csv', len(out))
