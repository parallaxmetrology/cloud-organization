"""Apply the declared kernel-subset rule. Images only: uses the 12-tile controls (s06) and
the SD of each coordinate over all Terra base scenes in out/features.csv. No outcomes read."""
import json, numpy as np, pandas as pd
R = json.load(open('out/s06_scene_readings.json'))['256']
F = pd.read_csv('out/features.csv')
F = F[F.n_windows >= 4]
terra = F[F.fn.str.contains('_Terra/')]
kcols = [c for c in F.columns if c.startswith('k_')]
rows = {}
for c in kcols:
    sd = terra[c].std()
    miss = F[c].isna().mean()
    ratios = {}
    for cond in ['jpeg_q40', 'worldview', 'grid_shift']:
        d = [abs(R[t][cond].get(c, np.nan) - R[t]['base'].get(c, np.nan)) / sd for t in R] if sd > 0 else [np.nan]
        ratios[cond] = float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan
    keep = sd > 0 and miss <= 0.05 and all(np.isfinite(v) and v < 0.5 for v in ratios.values())
    rows[c] = dict(sd_terra=float(sd), missing=float(miss), **ratios, keep=bool(keep))
sel = [c for c, r in rows.items() if r['keep']]
json.dump(dict(selected=sel, table=rows), open('out/s09_subset.json', 'w'), indent=1)
print(len(sel), 'selected:', sel)
