"""ILLUSTRATION ONLY (no analysis): what the persistent shared leftover looks like outside sunglint.
Picks box-days whose leftover cancelling disagreement is high on BOTH passes (s56 'high' group, untouched years and new
regions) and that have almost no glint (>= 70% of the common area at glint angle >= 40 deg on both passes, s67), plus
low-group days for contrast. For each, the 300 x 200 map-pixel window (600 x 400 image px, about 660 x 440 km) with the
most two-way disagreement outside glint is shown at full image resolution for Terra and Aqua (about 3 h apart):
true colour, and the same with red = image cloud where MODIS is clear, blue = MODIS cloud where the image is clear.
Writes out/writeup_fig/leftover_gallery.jpg (+ one file per day in out/writeup_fig/leftover_*.jpg)."""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, 'scripts')
import scene, glint, regions_n1 as N
IMG = {'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}
BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}; BOX.update(N.BOX)
WH, WW = 200, 300


def blk(x): return x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))


def window(z, ga):
    """Window maximising the two-way (cancelling) disagreement summed over both passes, outside glint."""
    score = np.zeros((700, 1050))
    for s in ('Terra', 'Aqua'):
        d = np.nan_to_num(z['ci_' + s].astype(float) - z['cf_' + s].astype(float))
        ok = ga[s] >= 40
        fp, fn = np.where(ok, np.clip(d, 0, None), 0), np.where(ok, np.clip(-d, 0, None), 0)
        score += np.minimum(box_sum(fp), box_sum(fn))
    valid = box_sum(np.isfinite(z['ci_Terra'].astype(float)) & np.isfinite(z['cf_Terra'].astype(float)) & (ga['Terra'] >= 40) & (ga['Aqua'] >= 40))
    score[valid < 0.9 * WH * WW] = -1
    i, j = np.unravel_index(np.argmax(score), score.shape)
    return i, j


def box_sum(a):
    c = np.pad(np.cumsum(np.cumsum(a.astype(float), 0), 1), ((1, 0), (1, 0)))
    out = np.full((700, 1050), 0.0)
    H, W = 700 - WH + 1, 1050 - WW + 1
    out[:H, :W] = c[WH:, WW:] - c[:H, WW:] - c[WH:, :W] + c[:H, :W]
    return out


def panels(r):
    z = np.load(f"out/persist_maps/{r.mode}_{r.region}_{r.date}.npz")
    rgb, ga = {}, {}
    for s, fn in (('Terra', r.fn), ('Aqua', r.fn_a)):
        p = f"{IMG[r.mode]}/{fn.replace('/', '__')}"
        rgb[s] = np.asarray(Image.open(p).convert('RGB').resize((2100, 1400))).astype(float) / 255
        g = scene.load_gray(p)
        a, _, _ = glint.glint_angle(~scene.gap_mask(g), BOX[r.region], s, r.date)
        ga[s] = blk(np.nan_to_num(a, nan=999.0))
    i, j = window(z, ga)
    out = []
    for s in ('Terra', 'Aqua'):
        im = rgb[s][2 * i:2 * (i + WH), 2 * j:2 * (j + WW)]
        d = np.nan_to_num(z['ci_' + s].astype(float) - z['cf_' + s].astype(float))[i:i + WH, j:j + WW]
        d = np.kron(d, np.ones((2, 2)))
        a = np.clip(np.abs(d) * 1.4, 0, 0.75)[..., None]
        col = np.where((d > 0)[..., None], np.array([0.95, 0.15, 0.1]), np.array([0.1, 0.4, 1.0]))
        ov = np.clip((0.6 * im + 0.1) * (1 - a) + col * a, 0, 1)
        out.append((s, im, ov))
    return out, (i, j)


if __name__ == '__main__':
    G = pd.read_csv('out/s56_groups.csv'); G = G[G['mode'].isin(['r1', 'n1'])]
    M = pd.concat([pd.read_csv(f'out/s67_mask_{m}.csv').assign(mode=m) for m in ('r1', 'n1')])
    G = G.merge(M[['mode', 'region', 'date', 'kept_g40']], on=['mode', 'region', 'date'])
    G = G[G.kept_g40 >= 0.7]
    G = G[[__import__('os').path.exists(f"out/persist_maps/{r.mode}_{r.region}_{r.date}.npz") for r in G.itertuples()]]
    G['both'] = G[['resid', 'resid_a']].min(axis=1); G['both_lo'] = G[['resid', 'resid_a']].max(axis=1)
    hi = G[G.group == 'high'].sort_values('both', ascending=False)
    lo = G[G.group == 'low'].sort_values('both_lo')
    pick, seen = [], set()
    for r in hi.itertuples():
        if r.region in seen: continue
        seen.add(r.region); pick.append(r)
        if len(pick) == 4: break
    pick.append(next(lo.itertuples()))
    print('high glint-free candidates', len(hi), 'low', len(lo))
    fig, ax = plt.subplots(len(pick) * 2, 2, figsize=(12, 4.2 * len(pick)))
    for k, r in enumerate(pick):
        P, (i, j) = panels(r)
        tag = 'HIGH on both passes' if r.group == 'high' else 'LOW on both passes (contrast)'
        for q, (s, im, ov) in enumerate(P):
            res = r.resid if s == 'Terra' else r.resid_a
            ax[2 * k + q, 0].imshow(im); ax[2 * k + q, 1].imshow(ov)
            for a_ in ax[2 * k + q]: a_.set_xticks([]); a_.set_yticks([])
            ax[2 * k + q, 0].set_title(f"{tag}: {r.mode} {r.region} {r.date} {s} (~{'10:30' if s == 'Terra' else '13:30'})  leftover {res:+.3f}", fontsize=8.5, loc='left')
            ax[2 * k + q, 1].set_title('red: image cloud, MODIS clear   blue: MODIS cloud, image clear', fontsize=8, loc='left')
        sub, sa = plt.subplots(2, 2, figsize=(13, 8.8))
        for q, (s, im, ov) in enumerate(P):
            sa[q, 0].imshow(im); sa[q, 1].imshow(ov)
            for a_ in sa[q]: a_.set_xticks([]); a_.set_yticks([])
            sa[q, 0].set_title(f"{r.mode} {r.region} {r.date} {s}  leftover {(r.resid if s == 'Terra' else r.resid_a):+.3f}  ({tag})", fontsize=9, loc='left')
            sa[q, 1].set_title('red: image cloud, MODIS clear   blue: MODIS cloud, image clear', fontsize=9, loc='left')
        sub.savefig(f"out/writeup_fig/leftover_{r.group}_{r.mode}_{r.region}_{r.date}.jpg", dpi=100, bbox_inches='tight', pil_kwargs={'quality': 85}); plt.close(sub)
        print(r.group, r.mode, r.region, r.date, round(r.resid, 3), round(r.resid_a, 3), 'window', i, j, 'kept_g40', round(r.kept_g40, 2))
    fig.savefig('out/writeup_fig/leftover_gallery.jpg', dpi=80, bbox_inches='tight', pil_kwargs={'quality': 80}); plt.close(fig)
