"""Check fast_props reproduces cloudmetrics' own window metrics on 48 windows from 12 scenes."""
import sys, glob, time, json, numpy as np
sys.path.insert(0, 'scripts'); import scene, fast_props
files = sorted(glob.glob('data/scenes/*'))[::800][:12]
wins = []
for f in files:
    g = scene.load_gray(f); v = scene.valid_mask(g); c = scene.cloud_mask(g, v)
    for y, x in scene.windows(v, 256)[::4]:
        wins.append((g[y:y+256, x:x+256], c[y:y+256, x:x+256]))
t = time.time(); ref = [scene.window_metrics(a, b) for a, b in wins]; t_ref = time.time() - t
fast_props.install()
t = time.time(); new = [scene.window_metrics(a, b) for a, b in wins]; t_new = time.time() - t
worst = {}
for k in ref[0]:
    d = [abs(r[k] - n[k]) / max(abs(r[k]), 1e-12) for r, n in zip(ref, new) if np.isfinite(r[k]) or np.isfinite(n[k])]
    worst[k] = float(np.nanmax(d)) if d else 0.0
    nan_mismatch = sum(np.isfinite(r[k]) != np.isfinite(n[k]) for r, n in zip(ref, new))
    if nan_mismatch: worst[k + '_nan_mismatch'] = nan_mismatch
res = dict(windows=len(wins), t_ref=round(t_ref, 1), t_fast=round(t_new, 1), max_rel_diff=worst)
print(json.dumps(res, indent=1)); json.dump(res, open('out/s12_fast_props_check.json', 'w'), indent=1)
