"""ILLUSTRATION ONLY (no analysis): the CALIPSO lidar track over one high-leftover day (n1 Region4 2008-12-14,
also in the s76 gallery). Left: Aqua true colour with the track (valid map pixels only, glint angle >= 40 deg).
Right: a close-up of the 120-pixel stretch with the most two-way image/MODIS disagreement, and below it the image
mask I, MODIS cloud fraction M and lidar cloud fraction L per map pixel (2.2 km) along that stretch as grey strips.
Writes out/writeup_fig/fig_calipso_track.jpg."""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, 'scripts')
import scene, glint
from s34_n1_test import decode
from s77_calipso import DIR, IMG, box, blk, lidar_cloud

REGION, DATE = 'Region4', 20081214

G = pd.read_csv('out/s56_groups.csv'); r = G[(G['mode'] == 'n1') & (G.region == REGION) & (G.date == DATE)].iloc[0]
P = pd.read_csv(f'{DIR}/plan.csv'); titles = P[(P.region == REGION) & (P.date == DATE)].title.str.replace('.hdf', '', regex=False)
Z = [dict(np.load(f'{DIR}/{t}.npz')) for t in titles]
z = {k: np.concatenate([q[k] for q in Z]) for k in Z[0]}
day = z['Day_Night_Flag'][:, 0] == 0; z = {k: v[day] for k, v in z.items()}
lo0, lo1, la0, la1 = box()[REGION]
lat, lon = z['Latitude'][:, 0], z['Longitude'][:, 0]
rr = np.floor((la1 - lat) * 50).astype(int); cc = np.floor((lon - lo0) * 50).astype(int)
ok = (rr >= 0) & (rr < 700) & (cc >= 0) & (cc < 1050)
pa = f"{IMG}/{r.fn_a.replace('/', '__')}"; pt = f"{IMG}/{r.fn.replace('/', '__')}"
g = {'Aqua': scene.load_gray(pa), 'Terra': scene.load_gray(pt)}
v = {s: scene.valid_mask(g[s]) for s in g}
I = blk(scene.cloud_mask(g['Aqua'], v['Aqua']).astype(float))
cf = {s: decode(f'data/modis_cf/{REGION}_{s}_{DATE}.png') for s in g}
block = (v['Terra'] & v['Aqua']).reshape(700, 2, 1050, 2).all(axis=(1, 3))
mc = block & np.isfinite(cf['Terra']) & np.isfinite(cf['Aqua'])
a, _, _ = glint.glint_angle(~scene.gap_mask(g['Aqua']), box()[REGION], 'Aqua', DATE)
keep = mc & (blk(np.nan_to_num(a, nan=999.0)) >= 40)
cl = lidar_cloud(z)[ok].astype(float); pix = rr[ok] * 1050 + cc[ok]
cnt = np.bincount(pix, minlength=700 * 1050); sm = np.bincount(pix, weights=cl, minlength=700 * 1050)
p = np.nonzero((cnt >= 3) & keep.ravel())[0]
pr, pc = p // 1050, p % 1050
o = np.argsort(-pr); pr, pc, p = pr[o], pc[o], p[o]         # south to north
L = sm[p] / cnt[p]; Ii = I.ravel()[p]; Mi = cf['Aqua'].ravel()[p]
plat = la1 - (pr + 0.5) / 50
print('track pixels', len(p), 'means L I M', L.mean().round(3), Ii.mean().round(3), Mi.mean().round(3))

rgb = np.asarray(Image.open(pa).convert('RGB'))      # 1400 x 2100 image px
o2 = np.lexsort((pc, -pr)); pr, pc, L, Ii, Mi, plat = pr[o2], pc[o2], L[o2], Ii[o2], Mi[o2], plat[o2]
# zoom: the 120-pixel stretch with the most two-way image/MODIS disagreement
d = Ii - Mi; W = 120
sc = [min((d[k:k + W] >= 0.5).sum(), (d[k:k + W] <= -0.5).sum()) for k in range(len(d) - W)]
k0 = int(np.argmax(sc)); zs = slice(k0, k0 + W)
fig = plt.figure(figsize=(14, 8.4))
gs = fig.add_gridspec(4, 2, width_ratios=[1.25, 1], height_ratios=[1, 0.33, 0.33, 0.33], hspace=0.55, wspace=0.12)
a0 = fig.add_subplot(gs[:, 0])
a0.imshow(rgb, extent=(lo0, lo1, la0, la1))
a0.plot(lo0 + (pc + 0.5) / 50, plat, '.', ms=1.4, color='#CC79A7')
a0.plot(lo0 + (pc[zs] + 0.5) / 50, plat[zs], '.', ms=3, color='#E69F00')
a0.set_title(f'n1 {REGION} {DATE} Aqua (13:30). CALIPSO track ~73 s later (pink; valid pixels, glint angle >= 40); orange = close-up stretch', fontsize=8.5, loc='left')
a0.set_xlabel('longitude'); a0.set_ylabel('latitude')
# close-up of the image along the stretch
y0, y1 = pr[zs].min(), pr[zs].max(); x0, x1 = pc[zs].min(), pc[zs].max()
pad = 25
ys, ye = max(0, 2 * (y0 - pad)), min(1400, 2 * (y1 + pad)); xs, xe = max(0, 2 * (x0 - pad)), min(2100, 2 * (x1 + pad))
a1 = fig.add_subplot(gs[0, 1])
a1.imshow(rgb[ys:ye, xs:xe], extent=(xs / 2, xe / 2, ye / 2, ys / 2))
a1.plot(pc[zs] + 0.5, pr[zs] + 0.5, '.', ms=1.2, color='#E69F00')
a1.set_xticks([]); a1.set_yticks([])
a1.set_title(f'close-up: {W} track pixels (~{W * 2.2:.0f} km), latitude {plat[zs].min():.1f} to {plat[zs].max():.1f}', fontsize=8.5, loc='left')
for q, (name, x) in enumerate((('image mask I', Ii), ('MODIS cloud fraction M', Mi), ('lidar cloud fraction L', L))):
    ax = fig.add_subplot(gs[q + 1, 1])
    ax.imshow(x[zs][None, :], aspect='auto', cmap='gray', vmin=0, vmax=1, extent=(plat[zs].min(), plat[zs].max(), 0, 1))
    ax.set_yticks([]); ax.set_title(f'{name}  (stretch mean {x[zs].mean():.2f}; whole track {x.mean():.2f})', fontsize=8.5, loc='left')
    if q < 2: ax.set_xticks([])
    else: ax.set_xlabel('latitude along the stretch (black = clear, white = cloud)')
fig.savefig('out/writeup_fig/fig_calipso_track.jpg', dpi=100, bbox_inches='tight', pil_kwargs={'quality': 85})
print('stretch two-way', sc[k0], 'means I M L', Ii[zs].mean().round(2), Mi[zs].mean().round(2), L[zs].mean().round(2))
