"""ILLUSTRATION ONLY (no analysis): figures for lab book entries 21-29, drawn on one high-leftover scene where possible.
Main scene: r1 Region1 2020-12-18 (high on both passes, outside glint; s76 window rows 4-204, cols 282-582 of the 700 x 1050
map grid, about 660 x 440 km). Every panel reuses the code of the entry it illustrates (scene.cloud_mask, s68 contrast and
context rules, s70 smoothing, s72 background, s73 VIIRS masks, s75 GOES assembly). The 250 m figure uses a different day
(the main scene has no 250 m patches). Writes out/writeup_fig/fig_*.jpg."""
import os, sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Patch
from PIL import Image
sys.path.insert(0, 'scripts')
import scene, glint
from s34_n1_test import decode
from s68_cloudtype import contrast
from s72_background import bgmap
from scipy.ndimage import uniform_filter

MODE, REGION, DATE = 'r1', 'Region1', 20201218
R0, C0, WH, WW = 4, 282, 200, 300
BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}
OUTD = 'out/writeup_fig'
RED, BLUE = np.array([0.95, 0.15, 0.1]), np.array([0.1, 0.4, 1.0])
CTX_COL = ['#0072B2', '#E69F00', '#CC79A7', '#009E73', '#56B4E9']   # validated (dataviz), legend carries identity


def blk(x): return x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))
def crop(m): return m[R0:R0 + WH, C0:C0 + WW]
def cropi(im): return im[2 * R0:2 * (R0 + WH), 2 * C0:2 * (C0 + WW)]


def load():
    G = pd.read_csv('out/s56_groups.csv')
    r = G[(G['mode'] == MODE) & (G.region == REGION) & (G.date == DATE)].iloc[0]
    S = {}
    for s, fn in (('Terra', r.fn), ('Aqua', r.fn_a)):
        p = f"data/scenes_r1/{fn.replace('/', '__')}"
        S[s] = dict(rgb=np.asarray(Image.open(p).convert('RGB').resize((2100, 1400))).astype(float) / 255, g=scene.load_gray(p))
        S[s]['v'] = scene.valid_mask(S[s]['g'])
        S[s]['cf'] = decode(f'data/modis_cf/{REGION}_{s}_{DATE}.png')
    block = (S['Terra']['v'] & S['Aqua']['v']).reshape(700, 2, 1050, 2).all(axis=(1, 3))
    mc = block & np.isfinite(S['Terra']['cf']) & np.isfinite(S['Aqua']['cf'])
    return r, S, mc


def diffrgb(rgb, d):
    d = np.kron(np.nan_to_num(d), np.ones((2, 2))) if d.shape != rgb.shape[:2] else np.nan_to_num(d)
    a = np.clip(np.abs(d) * 1.4, 0, 0.8)[..., None]
    col = np.where((d > 0)[..., None], RED, BLUE)
    return np.clip((0.55 * rgb + 0.1) * (1 - a) + col * a, 0, 1)


def frac_panel(ax, m, title, valid=None):
    x = m.astype(float).copy()
    if valid is not None: x[~valid] = np.nan
    cm = plt.get_cmap('gray').copy(); cm.set_bad('#7a2b2b')
    ax.imshow(x, cmap=cm, vmin=0, vmax=1, interpolation='nearest')
    ax.set_title(title, fontsize=9, loc='left'); ax.set_xticks([]); ax.set_yticks([])


def img_panel(ax, im, title):
    ax.imshow(im); ax.set_title(title, fontsize=9, loc='left'); ax.set_xticks([]); ax.set_yticks([])


def save(fig, name, sup):
    import textwrap
    fig.suptitle(textwrap.fill(sup, 150), fontsize=9.5, x=0.01, ha='left', y=1.02)
    fig.savefig(f'{OUTD}/{name}.jpg', dpi=90, bbox_inches='tight', pil_kwargs={'quality': 82}); plt.close(fig)
    print('wrote', name)


def fig_box(r, S, mc):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.9))
    for k, s in enumerate(('Terra', 'Aqua')):
        a, _, _ = glint.glint_angle(~scene.gap_mask(S[s]['g']), BOX[REGION], s, DATE)
        gz = np.nan_to_num(a, nan=999) < 40
        im = S[s]['rgb'] * 0.85
        im[gz] = im[gz] * 0.55 + np.array([1.0, 0.85, 0.3]) * 0.45
        ax[k].imshow(im); ax[k].add_patch(Rectangle((2 * C0, 2 * R0), 2 * WW, 2 * WH, fill=False, ec='white', lw=1.6))
        ax[k].set_xticks([]); ax[k].set_yticks([])
        ax[k].set_title(f"{s} ({'~10:30' if s == 'Terra' else '~13:30'} local), leftover {r.resid if s == 'Terra' else r.resid_a:+.3f}", fontsize=9, loc='left')
    save(fig, 'fig_box', f'Example scene used in entries 21-29: {REGION}, 18 Dec 2020, the full 21 x 14 degree box. Yellow wash: sunglint zone (glint angle < 40 deg), removed in entry 21. White frame: the 660 x 440 km window shown in the following figures.')


def fig_context(S, mc):
    s = 'Aqua'; g, v = S[s]['g'], S[s]['v']
    con = contrast(g, v); cm = v & (con > 30)
    from scipy.ndimage import label
    lab, n = label(cm, structure=np.ones((3, 3))); size = np.bincount(lab.ravel()); size[0] = 0; psz = size[lab]
    c = blk(cm.astype(float)); sm = blk((cm & (psz <= 25)).astype(float)); fa = blk((cm & (con <= 45)).astype(float))
    w = mc.astype(float); W = np.maximum(uniform_filter(w, 9), 1e-9); nb = lambda x: uniform_filter(x * w, 9) / W
    nc, ns, nf = nb(c), nb(sm), nb(fa)
    cls = np.full(c.shape, np.nan)   # priority: overcast, thin, small-cumulus field, broken, sparse
    cls[(nc >= 0.02) & (nc < 0.35)] = 0; cls[(nc >= 0.35) & (nc < 0.8)] = 1
    cls[(nc >= 0.02) & (ns >= 0.5 * nc)] = 2; cls[(nc >= 0.02) & (nf >= 0.5 * nc)] = 3; cls[nc >= 0.8] = 4
    cls[~mc] = np.nan
    names = ['sparse', 'broken', 'small-cumulus field', 'thin', 'overcast']
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.9))
    img_panel(ax[0], cropi(S[s]['rgb']), 'Aqua true colour')
    cmap = ListedColormap(CTX_COL); cmap.set_bad('#20242a')
    ax[1].imshow(crop(cls), cmap=cmap, vmin=-0.5, vmax=4.5, interpolation='nearest'); ax[1].set_xticks([]); ax[1].set_yticks([])
    ax[1].set_title('cloud context per ~20 km neighbourhood (dark: clear)', fontsize=9, loc='left')
    ax[1].legend(handles=[Patch(color=CTX_COL[i], label=names[i]) for i in range(5)], fontsize=7.5, loc='lower left', framealpha=0.9)
    img_panel(ax[2], diffrgb(cropi(S[s]['rgb']), crop(blk(cm.astype(float)) - S[s]['cf'])), 'red: image cloud, MODIS clear   blue: MODIS cloud, image clear')
    save(fig, 'fig_context', 'Entry 22: image-measured cloud context (s68 rules) on the example window. The disagreement spreads across the small-cumulus field and broken areas, not only at overcast edges.')


def fig_resolution(S, mc):
    s = 'Aqua'; g, v, cf = S[s]['g'], S[s]['v'], S[s]['cf']
    cmk = scene.cloud_mask(g, v); vf = v.astype(float)
    ci = {1: blk(cmk.astype(float))}
    for k in (9, 15):
        ci[k] = blk(uniform_filter(cmk * vf, k) / np.maximum(uniform_filter(vf, k), 1e-9))
    corr = {k: np.corrcoef(ci[k][mc], cf[mc])[0, 1] for k in ci}
    fig, ax = plt.subplots(2, 3, figsize=(16, 7.6))
    img_panel(ax[0, 0], cropi(S[s]['rgb']), 'Aqua true colour')
    frac_panel(ax[0, 1], crop(ci[1]), f'image mask, as stored (box correlation with MODIS {corr[1]:.2f})')
    frac_panel(ax[0, 2], crop(cf), 'MODIS cloud fraction (GIBS)', crop(np.isfinite(cf)))
    frac_panel(ax[1, 0], crop(ci[15]), f'image mask smoothed 15 x 15 px, ~17 km (correlation {corr[15]:.2f})')
    img_panel(ax[1, 1], diffrgb(cropi(S[s]['rgb']), crop(ci[1] - cf)), 'disagreement, stored mask')
    img_panel(ax[1, 2], diffrgb(cropi(S[s]['rgb']), crop(ci[15] - cf)), 'disagreement, smoothed mask')
    save(fig, 'fig_resolution', 'Entry 24: matching the image mask to the MODIS scale. Smoothing over ~17 km raises the box correlation with MODIS from 0.71 to 0.84; over all box-days it halves each pass\'s cancelling disagreement but leaves the part shared by the two passes nearly unchanged. Red: image > MODIS; blue: MODIS > image.')


def fig_threshold(S, mc):
    s = 'Aqua'; g, v, cf = S[s]['g'], S[s]['v'], S[s]['cf']
    con = contrast(g, v)
    fig, ax = plt.subplots(2, 3, figsize=(16, 7.6))
    img_panel(ax[0, 0], cropi(S[s]['rgb']), 'Aqua true colour')
    x = np.where(cropi(v), cropi(con), np.nan)
    ax[0, 1].imshow(x, cmap='magma', vmin=0, vmax=90); ax[0, 1].set_xticks([]); ax[0, 1].set_yticks([])
    ax[0, 1].set_title('brightness above the local background (grey levels, 0-90)', fontsize=9, loc='left')
    frac_panel(ax[0, 2], crop(cf), 'MODIS cloud fraction', crop(np.isfinite(cf)))
    for k, t in enumerate((20, 30, 50)):
        m = blk((v & (con > t)).astype(float))
        frac_panel(ax[1, k], crop(m), f'image mask, threshold {t}{" (stored)" if t == 30 else ""}: cover {crop(m)[crop(mc)].mean():.2f}')
    save(fig, 'fig_threshold', 'Entry 25: the image detection threshold moved from 20 to 50. Cover in this window falls by about a quarter; the same cloudlets are kept or dropped together. Over all box-days the shared leftover stays at 0.32-0.40.')


def fig_background(S, mc):
    s = 'Aqua'; g, v, cf = S[s]['g'], S[s]['v'], S[s]['cf']
    clear = float(np.percentile(g[v], 2)); bg = bgmap(g, v, 10, 151)
    m0, m1 = blk((v & ((g - bg) > 30)).astype(float)), blk((v & ((g - clear) > 30)).astype(float))
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.6))
    img_panel(ax[0, 0], S[s]['rgb'], 'Aqua true colour, full box')
    e = np.where(v, bg - clear, np.nan)
    im = ax[0, 1].imshow(e, cmap='viridis', vmin=0, vmax=60); ax[0, 1].set_xticks([]); ax[0, 1].set_yticks([])
    ax[0, 1].set_title(f'background estimate above clear sea (grey levels; box mean {np.nanmean(e):.0f})', fontsize=9, loc='left')
    fig.colorbar(im, ax=ax[0, 1], fraction=0.03, pad=0.01)
    frac_panel(ax[1, 0], m0, f'mask, stored background: cover {m0[mc].mean():.2f}')
    frac_panel(ax[1, 1], m1, f'mask, flat clear-sea background: cover {m1[mc].mean():.2f}')
    save(fig, 'fig_background', 'Entry 26: the image mask\'s background estimate (10th percentile over ~166 km) sits above clear sea and rises under dense cloud (bright band), so the stored mask under-calls cloud there. A flat clear-sea background calls more cloud; over all box-days no background tested removes the shared leftover (persistence 0.34-0.46).')


def fig_lenses(S, mc):
    import s44_vm_outcome as VM
    from s75_goes import tmaps
    s = 'Aqua'; g, v, cf = S[s]['g'], S[s]['v'], S[s]['cf']
    ci = blk(scene.cloud_mask(g, v).astype(float))
    cM = VM.cloud(f'data/vm/masks/{REGION}_{DATE}_M.png').astype(float); cV = VM.cloud(f'data/vm/masks/{REGION}_{DATE}_V.png').astype(float)
    plan = pd.read_csv('data/goes/plan.csv'); plan = plan[(plan.region == REGION) & (plan.date == DATE) & (plan.p == 'a')]
    tm = tmaps(REGION, DATE)['a'][1]; Gp = np.full((700, 1050), 255, np.uint8); dt = []
    for q in plan.itertuples():
        sel = tm == q.g
        if sel.any():
            Gp[sel] = np.load(f"data/goes/sub/{os.path.basename(q.key)[:-3]}_{REGION}.npz")['b'][sel]; dt.append(abs(q.dt))
    gv = Gp <= 1
    fig, ax = plt.subplots(2, 3, figsize=(16, 7.6))
    img_panel(ax[0, 0], cropi(S[s]['rgb']), 'Aqua true colour (MODIS, 1.1 km)')
    frac_panel(ax[0, 1], crop(ci), f'image mask (brightness rule): cover {crop(ci)[crop(mc)].mean():.2f}')
    frac_panel(ax[0, 2], crop(cf), f'MODIS cloud fraction (5 km product): {np.nanmean(crop(cf)):.2f}', crop(np.isfinite(cf)))
    frac_panel(ax[1, 0], crop(cM), f'MODIS height mask (entry 27): {crop(cM).mean():.2f}')
    frac_panel(ax[1, 1], crop(cV), f'VIIRS SNPP height mask (entry 27): {crop(cV).mean():.2f}')
    frac_panel(ax[1, 2], crop(Gp.astype(float)), f'GOES-16 clear-sky mask, nearest scan (entry 29): {crop(Gp.astype(float))[crop(gv)].mean():.2f}', crop(gv))
    save(fig, 'fig_lenses', 'Entries 27 and 29: the same window at Aqua time through every cloud reference used. White = cloud. Each draws the small-cumulus field differently; the leftover asks which differences repeat on both passes. Dark red: no data.')


def fig_hires():
    P = pd.read_csv('out/s69_plan.csv') if os.path.exists('out/s69_plan.csv') else None
    G = pd.read_csv('out/s56_groups.csv'); G = G[G['mode'].isin(['r1', 'n1']) & (G.group == 'high')]
    files = sorted(os.listdir('data/hires'))
    have = {}
    for f in files:
        rg, d, sat, r0, c0 = f[:-4].split('_'); have.setdefault((rg, int(d), sat), []).append((int(r0), int(c0)))
    G['both'] = G[['resid', 'resid_a']].min(axis=1)
    for r in G.sort_values('both', ascending=False).itertuples():
        if (r.region, r.date, 'Aqua') in have and draw_hires(r, have) is not False: return
    print('no hires high day')


def draw_hires(r, have):
    IMG = {'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}[r.mode]
    p = f"{IMG}/{r.fn_a.replace('/', '__')}"
    g = scene.load_gray(p); v = scene.valid_mask(g); rgb = np.asarray(Image.open(p).convert('RGB').resize((2100, 1400))).astype(float) / 255
    cf = decode(f'data/modis_cf/{r.region}_Aqua_{r.date}.png'); ci = blk(scene.cloud_mask(g, v).astype(float))
    BX = dict(BOX); import regions_n1 as N; BX.update(N.BOX)
    a, _, _ = glint.glint_angle(~scene.gap_mask(g), BX[r.region], 'Aqua', r.date); ga = blk(np.nan_to_num(a, nan=999.0))
    cands = [rc for rc in have[(r.region, r.date, 'Aqua')] if ga[rc[0]:rc[0] + 75, rc[1]:rc[1] + 75].min() >= 40]
    if not cands: return False
    r0, c0 = max(cands, key=lambda rc: np.nan_to_num(ci - cf)[rc[0]:rc[0] + 75, rc[1]:rc[1] + 75].clip(0).mean())
    hi = np.asarray(Image.open(f'data/hires/{r.region}_{r.date}_Aqua_{r0}_{c0}.jpg').convert('RGB')).astype(float) / 255
    sl = (slice(r0, r0 + 75), slice(c0, c0 + 75)); sli = (slice(2 * r0, 2 * r0 + 150), slice(2 * c0, 2 * c0 + 150))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
    img_panel(ax[0], hi, 'Worldview true colour at 250 m')
    img_panel(ax[1], rgb[sli], 'the image the kernel reads (1.1 km)')
    frac_panel(ax[2], ci[sl], f'image mask: cover {ci[sl].mean():.2f}')
    frac_panel(ax[3], cf[sl], f'MODIS cloud fraction: {np.nanmean(cf[sl]):.2f}', np.isfinite(cf[sl]))
    save(fig, 'fig_hires', f'Entry 23: one 165 x 165 km patch outside glint on a high-leftover day ({r.mode} {r.region} {r.date}, Aqua), chosen for the most "image cloud, MODIS clear". At 250 m those blocks hold cloud (over all patches about 70% cloudy), so much of that disagreement is MODIS under-reporting small cumulus; sub-kilometre cumulus itself is a few percent of cloud and does not explain the shared leftover.')


if __name__ == '__main__':
    os.chdir('/Users/russellparrish/Documents/russell/cloud-organization')
    r, S, mc = load()
    for f in (lambda: fig_box(r, S, mc), lambda: fig_context(S, mc), lambda: fig_resolution(S, mc), lambda: fig_threshold(S, mc),
              lambda: fig_background(S, mc), lambda: fig_lenses(S, mc), fig_hires):
        f()
