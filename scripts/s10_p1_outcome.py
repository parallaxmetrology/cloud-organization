"""P1 outcome (declared): dCF = CF(Aqua) - CF(Terra) over pixels valid in both tiles.
Also: Terra CF on common pixels (comparator), common valid fraction (exclusion),
d mean grey on common pixels (secondary outcome)."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, 'scripts'); import scene
df = pd.read_csv('out/scene_disagreement.csv')
piv = df.pivot_table(index=['date', 'region', 'season'], columns='sat', values='fn', aggfunc='first').dropna().reset_index()

def one(r):
    try:
        return _one(r)
    except Exception as e:  # truncated JPEGs: pair has no readings and drops out at the join
        return dict(date=r['date'], region=r['region'], season=r['season'], fn_terra=r['Terra'], fn_aqua=r['Aqua'], common_frac=float('nan'), error=str(e)[:120])

def _one(r):
    gt = scene.load_gray(f"data/scenes/{r['Terra'].replace('/', '__')}")
    ga = scene.load_gray(f"data/scenes/{r['Aqua'].replace('/', '__')}")
    vt, va = scene.valid_mask(gt), scene.valid_mask(ga)
    ct, ca = scene.cloud_mask(gt, vt), scene.cloud_mask(ga, va)
    common = vt & va
    return dict(date=r['date'], region=r['region'], season=r['season'], fn_terra=r['Terra'], fn_aqua=r['Aqua'],
                common_frac=float(common.mean()),
                cf_terra_common=float(ct[common].mean()), cf_aqua_common=float(ca[common].mean()),
                dCF=float(ca[common].mean() - ct[common].mean()),
                dGrey=float(ga[common].mean() - gt[common].mean()))

if __name__ == '__main__':
    with Pool(10) as p:
        out = p.map(one, [r for _, r in piv.iterrows()], chunksize=8)
    pd.DataFrame(out).to_csv('out/p1_outcome.csv', index=False)
    print(len(out))
