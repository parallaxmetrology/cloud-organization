"""EXPLORATORY contact sheet for s56: Terra and Aqua images of boxes whose leftover cancelling disagreement is high on both
passes (top rows) and low on both (bottom rows), samples r1 and n1, with the disagreement drawn over the image:
red = image cloud where MODIS reports clear (image > MODIS), blue = MODIS cloud where the image is clear.
Writes out/writeup_fig/persist_contact.jpg."""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
IMG = {'orig': 'data/scenes', 'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}


def overlay(fn, mode, ci, cf):
    im = np.asarray(Image.open(f"{IMG[mode]}/{fn.replace('/', '__')}").convert('RGB').resize((1050, 700))).astype(float) / 255
    im = 0.55 * im + 0.15
    d = np.nan_to_num(ci - cf); a = np.clip(np.abs(d) * 1.6, 0, 0.85)[..., None]
    col = np.where((d > 0)[..., None], np.array([0.95, 0.15, 0.1]), np.array([0.1, 0.35, 0.95]))
    out = im * (1 - a) + col * a
    out[~np.isfinite(ci)] *= 0.35
    return np.clip(out, 0, 1)


if __name__ == '__main__':
    G = pd.read_csv('out/s56_groups.csv'); G = G[G['mode'].isin(['r1', 'n1'])]
    G['both'] = G[['resid', 'resid_a']].min(axis=1); G['both_lo'] = G[['resid', 'resid_a']].max(axis=1)
    hi = G[G.group == 'high'].sort_values('both', ascending=False)
    lo = G[G.group == 'low'].sort_values('both_lo')
    pick = []
    for d in (hi, lo):
        got = []
        for r in d.itertuples():
            p = f"out/persist_maps/{r.mode}_{r.region}_{r.date}.npz"
            try: z = np.load(p)
            except Exception: continue
            if r.region in [g.region for g in got] and len(got) < 2: continue   # spread regions a little
            got.append(r)
            if len(got) == 3: break
        pick += got
    fig, ax = plt.subplots(len(pick), 2, figsize=(12, 2.75 * len(pick)))
    for i, r in enumerate(pick):
        z = np.load(f"out/persist_maps/{r.mode}_{r.region}_{r.date}.npz")
        for j, (s, fn, res) in enumerate((('Terra', r.fn, r.resid), ('Aqua', r.fn_a, r.resid_a))):
            a_ = ax[i, j]
            a_.imshow(overlay(fn, r.mode, z['ci_' + s].astype(float), z['cf_' + s].astype(float))); a_.set_xticks([]); a_.set_yticks([])
            a_.set_title(f"{r.mode} {r.region} {r.date} {s}  leftover {res:+.3f}", fontsize=8, loc='left')
        ax[i, 0].set_ylabel('both high' if r.group == 'high' else 'both low', fontsize=9)
    fig.suptitle('red: image cloud, MODIS clear   blue: MODIS cloud, image clear', fontsize=9, y=1.0)
    fig.savefig('out/writeup_fig/persist_contact.jpg', dpi=95, bbox_inches='tight', pil_kwargs={'quality': 80}); plt.close(fig)
    print('saved', [(r.mode, r.region, r.date, r.group) for r in pick])
