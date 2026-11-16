"""Exploratory (external-review check, entry 36): entries 24-26 reported only the Terra-Aqua CORRELATION of leftovers
(persistence). Re-runs the analysis stage of s70 (resolution), s71 (threshold) and s72 (background) unchanged, with the
shared persist() wrapped to also record the covariance of the paired leftovers and each pass's SD. Output files of the
original scripts are not touched (their writes are redirected to out/s92_scratch/). Writes out/s92_covariance.json."""
import sys, os, json, runpy, builtins, numpy as np
sys.path.insert(0, 'scripts')
import s68_cloudtype as C
os.makedirs('out/s92_scratch', exist_ok=True)
REC = []; orig_persist = C.persist; orig_open = builtins.open


def persist(per):
    r, lag, P = orig_persist(per)
    REC.append(dict(corr=r, cov=float(np.cov(P.r_t, P.r_a)[0, 1]), sd_t=float(P.r_t.std()), sd_a=float(P.r_a.std()), pairs=int(len(P))))
    return r, lag, P


def guarded_open(f, mode='r', *a, **k):
    if isinstance(f, str) and ('w' in mode or 'a' in mode) and f.startswith('out/'):
        f = 'out/s92_scratch/' + os.path.basename(f)
    return orig_open(f, mode, *a, **k)


C.persist = persist; builtins.open = guarded_open
out = {}
for script in ('s70_resolution', 's71_threshold', 's72_background'):
    REC.clear(); lines = []
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sys.argv = [script, 'test']; runpy.run_path(f'scripts/{script}.py', run_name='__main__')
    names = [l.split('{')[0].strip() for l in buf.getvalue().splitlines() if "'persist'" in l]
    out[script] = [dict(name=n, **r) for n, r in zip(names, REC)]
    for d in out[script]: print(script, d['name'], {k: round(v, 5) if isinstance(v, float) else v for k, v in d.items() if k != 'name'}, flush=True)
builtins.open = orig_open
json.dump(out, open('out/s92_covariance.json', 'w'), indent=1)
