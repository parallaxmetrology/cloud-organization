"""Reliability ceiling of the scene-disagreement endpoint (labels only, no readings).
Terra and Aqua tiles of the same date+region show the same cloud field ~3 h apart.
If disagreement were a stable scene property, the two should correlate."""
import json, numpy as np, pandas as pd
rng = np.random.default_rng(0)
df = pd.read_csv('out/scene_disagreement.csv')
res = {}
def boot(x, y, n=2000):
    i = np.arange(len(x)); r = []
    for _ in range(n):
        j = rng.choice(i, len(i)); r.append(pd.Series(x[j]).corr(pd.Series(y[j]), method='spearman'))
    return [float(np.quantile(r, .025)), float(np.quantile(r, .975))]
for metric in ['D_pixel', 'iou_mean', 'touched_frac']:
    for nmin in [3, 4]:
        d = df[df.n_class >= nmin]
        p = d.pivot_table(index=['date', 'region', 'season'], columns='sat', values=metric).dropna()
        rho = p.Aqua.corr(p.Terra, method='spearman')
        res[f'{metric}_n>={nmin}'] = dict(pairs=len(p), spearman=round(float(rho), 3), ci95=[round(v, 3) for v in boot(p.Aqua.values, p.Terra.values)])
# Dominant pattern share per scene: does the CONTENT (what pattern) replicate across satellites?
a = pd.read_csv('data/labels/preprocessed_data_original_annos_full.csv', index_col=0, low_memory=False, usecols=['subject_ids','tool_label','width','height','subject_set','fn'])
a = a[a.tool_label.notna()].copy(); a['area'] = a.width * a.height
share = a.pivot_table(index='subject_ids', columns='tool_label', values='area', aggfunc='sum').fillna(0)
share = share.div(share.sum(1), axis=0)
df2 = df.set_index('subject').join(share)
for pat in ['Sugar', 'Flower', 'Fish', 'Gravel']:
    p = df2[df2.n_class >= 3].pivot_table(index=['date', 'region', 'season'], columns='sat', values=pat).dropna()
    res[f'pattern_share_{pat}'] = dict(pairs=len(p), spearman=round(float(p.Aqua.corr(p.Terra, method='spearman')), 3))
# Does disagreement depend on how many labelers / who? (nuisance)
d = df[df.n_class >= 3]
res['D_by_nclass'] = d.groupby('n_class').D_pixel.median().round(3).to_dict()
print(json.dumps(res, indent=1)); json.dump(res, open('out/s02_reliability.json', 'w'), indent=1)
