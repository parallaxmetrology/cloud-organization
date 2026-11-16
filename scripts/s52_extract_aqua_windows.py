"""AQ prep (images only, no outcomes): per-window readings for every Aqua pass of the SK1 sets, as s38/s49.
Cache: out/windows_sk2/<fn>.npz."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, multiprocessing as mp
sys.path.insert(0, 'scripts')
from s49_extract_vm_windows import one

DIRS = {'orig': 'data/scenes', 'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}

if __name__ == '__main__':
    import s36_seek as S
    rows = []
    for mode in DIRS:
        _, X = S.scenes(mode)
        rows += [(DIRS[mode], fn) for fn in X.loc[X.sat_aqua == 1, 'fn']]
    rows = sorted(set(rows)); print('scenes', len(rows), flush=True)
    with mp.get_context('spawn').Pool(10) as pool:
        n = 0
        for i, r in enumerate(pool.imap_unordered(one, rows, chunksize=4)):
            n += r == -1
            if i % 500 == 0: print(i, 'errors', n, flush=True)
    print('done errors', n, flush=True)
