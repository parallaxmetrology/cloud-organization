"""Describe the human-label endpoint only. No instrument readings are touched here.

Per scene (subject), from all classifications on it:
  - pairwise per-pattern box-mask IoU (Rasp et al. 2020 convention: pairs where
    neither user marks the pattern are skipped; pairs where one marks it and the
    other does not score 0)
  - pixel disagreement D: for each pattern, p = fraction of the scene's labelers
    marking that pixel; D = mean over pixels and patterns of 4 p (1-p), over
    pixels at least one labeler marked (0 = all agree, 1 = maximal split)
Masks on a 1/10 grid (210 x 140) of the 2100 x 1400 images the labelers saw.
"""
import re, json, itertools, sys
import numpy as np, pandas as pd

LAB = 'data/labels/preprocessed_data_original_annos_full.csv'
PATTERNS = ['Sugar', 'Flower', 'Fish', 'Gravel']
GW, GH, S = 210, 140, 10

a = pd.read_csv(LAB, index_col=0, low_memory=False)
a['date'] = a.fn.str.extract(r'CorrectedReflectance(\d{8})_')[0]
a['region'] = a.subject_set.str.extract(r'(Region\d)')[0]
a['season'] = a.subject_set.str.extract(r'Region\d_(\w+)_')[0]
a['sat'] = a.subject_set.str.extract(r'_(Aqua|Terra)$')[0]

def masks(rows):
    m = np.zeros((4, GH, GW), bool)
    for r in rows.itertuples():
        if r.tool_label not in PATTERNS:
            continue
        k = PATTERNS.index(r.tool_label)
        x0, y0 = max(0, int(r.x // S)), max(0, int(r.y // S))
        x1, y1 = min(GW, int(np.ceil((r.x + r.width) / S))), min(GH, int(np.ceil((r.y + r.height) / S)))
        m[k, y0:y1, x0:x1] = True
    return m

out = []
for sid, g in a.groupby('subject_ids'):
    cl = [masks(gg) for _, gg in g.groupby('classification_id')]
    n = len(cl)
    rec = dict(subject=sid, fn=g.fn.iloc[0], date=g.date.iloc[0], region=g.region.iloc[0],
               season=g.season.iloc[0], sat=g.sat.iloc[0], n_class=n,
               users=';'.join(sorted(set(map(str, g.user_id)))))
    if n >= 2:
        ious = {p: [] for p in PATTERNS}
        for A, B in itertools.combinations(cl, 2):
            for k, p in enumerate(PATTERNS):
                ua, ub = A[k].any(), B[k].any()
                if not ua and not ub:
                    continue
                ious[p].append((A[k] & B[k]).sum() / (A[k] | B[k]).sum())
        allp = [v for p in PATTERNS for v in ious[p]]
        rec['iou_mean'] = float(np.mean(allp)) if allp else np.nan
        for p in PATTERNS:
            rec[f'iou_{p}'] = float(np.mean(ious[p])) if ious[p] else np.nan
        P = np.mean(np.stack(cl).astype(float), axis=0)  # (4,H,W) fraction marking
        touched = P.max(axis=0) > 0
        rec['D_pixel'] = float((4 * P * (1 - P))[:, touched].mean()) if touched.any() else np.nan
        rec['touched_frac'] = float(touched.mean())
    out.append(rec)

df = pd.DataFrame(out)
df.to_csv('out/scene_disagreement.csv', index=False)

ge3 = df[df.n_class >= 3]
units = df.drop_duplicates(['date', 'region'])
summary = dict(
    scenes=len(df), classifications=int(df.n_class.sum()),
    scenes_ge2=int((df.n_class >= 2).sum()), scenes_ge3=len(ge3), scenes_ge4=int((df.n_class >= 4).sum()),
    day_region_units_all=len(units),
    day_region_units_ge3=int(ge3.drop_duplicates(['date', 'region']).shape[0]),
    days=int(df.date.nunique()), years=sorted(df.date.str[:4].unique().tolist()),
    by_region_season=df.groupby(['region', 'season']).size().to_dict().__repr__(),
    iou_overall_mean_of_pairs=None,
    ge3_iou_mean_median=float(ge3.iou_mean.median()),
    ge3_iou_mean_IQR=[float(ge3.iou_mean.quantile(.25)), float(ge3.iou_mean.quantile(.75))],
    ge3_D_median=float(ge3.D_pixel.median()),
    ge3_D_IQR=[float(ge3.D_pixel.quantile(.25)), float(ge3.D_pixel.quantile(.75))],
    ge3_D_nan=int(ge3.D_pixel.isna().sum()),
    pattern_iou_median_ge3={p: float(ge3[f'iou_{p}'].median()) for p in PATTERNS},
)
# Same field seen twice: Terra (~10:30) vs Aqua (~13:30) on the same date and region
pair = df[df.n_class >= 3].pivot_table(index=['date', 'region', 'season'], columns='sat', values='D_pixel')
pair = pair.dropna()
summary['terra_aqua_pairs_ge3'] = len(pair)
summary['terra_aqua_D_spearman'] = float(pair.Aqua.corr(pair.Terra, method='spearman')) if len(pair) > 10 else None
print(json.dumps(summary, indent=1))
json.dump(summary, open('out/s01_summary.json', 'w'), indent=1)
