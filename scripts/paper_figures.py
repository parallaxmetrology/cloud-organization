"""Figures for paper/main.tex, read from saved results only (s82, s98, s101). Writes paper/fig/*.pdf.
Colours: reference categorical palette slots 1-3 (blue, orange, aqua), fixed by role; text in ink colours."""
import os, sys, glob, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
sys.path.insert(0, 'scripts')
from regions_n1 import BOX as NBOX
OUT = 'paper/fig'; os.makedirs(OUT, exist_ok=True)
ORIG = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
C_CONV, C_E, C_E2, C_MP = '#2a78d6', '#eb6834', '#1baf7a', '#6250d6'
SAMP = [('orig', 'A: 2007-2017'), ('r1', 'B: additional years'), ('n1', 'C: new regions')]
plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
H = json.load(open('out/s82_h2h.json'))['tasks']
E37 = json.load(open('out/s98_emb.json'))
E38 = json.load(open('out/s101_emb2.json')) if os.path.exists('out/s101_emb2.json') else None


def ci(d, g, src='h2h'):
    if src == 'h2h': r = d['ridge']; return r[g], r['ci95'][g][0], r['ci95'][g][1]
    return d['point'][g], d['ci95'][g][0], d['ci95'][g][1]


def dots(ax, rows, labels, title, markers=None):
    """rows: list of (label, colour, [(p, lo, hi) per sample])."""
    n = len(rows); w = 0.8 / max(n, 3)
    for i, (lab, col, vals) in enumerate(rows):
        for j, (p, lo, hi) in enumerate(vals):
            y = j + (i - (n - 1) / 2) * w
            ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle='round')
            ax.plot(p, y, (markers[i] if markers else 'o'), ms=5, color=col, mec='white', mew=0.8, label=lab if j == 0 else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    if not ax.yaxis_inverted(): ax.invert_yaxis()
    ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_title(title, loc='left', fontsize=9)
    ax.tick_params(axis='y', length=0)


def fig1():
    bm = np.asarray(Image.open('out/writeup_fig/_bluemarble.jpg'))
    fig = plt.figure(figsize=(7.0, 4.6))
    ax = fig.add_axes([0.0, 0.47, 1.0, 0.53])
    ax.imshow(bm, extent=(-180, 180, -60, 60)); ax.set_xlim(-180, 180); ax.set_ylim(-40, 40)
    for regs, col, ls in ((ORIG, '#ffd166', '-'), (NBOX, '#ffffff', '--')):
        for r, (lo0, lo1, la0, la1) in regs.items():
            ax.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, ec=col, lw=1.4, ls=ls))
            ax.text(lo0 + 0.6, la1 + 1.5, r.replace('Region', 'R'), color=col, fontsize=8, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(-178, -37, 'solid: regions 1-3 (samples A, B)   dashed: regions 4-6 (sample C)', color='white', fontsize=7.5)
    ex = [('Region1', 20100120, 'data/scenes', 'A')]
    d, reg = 20070225, 'Region1'
    for k, sat in enumerate(('Terra', 'Aqua')):
        p = sorted(glob.glob(f'data/scenes/{reg}_*_{sat}__{sat}_CorrectedReflectance{d}_*.jpeg'))
        a2 = fig.add_axes([0.02 + k * 0.49, 0.0, 0.47, 0.44])
        if p: a2.imshow(Image.open(p[0]))
        a2.set_xticks([]); a2.set_yticks([])
        a2.set_title(f"{'Terra, about 10:30' if sat == 'Terra' else 'Aqua, about 13:30'} local time", fontsize=8, loc='left')
    fig.savefig(f'{OUT}/fig1_regions.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig1_regions.png', bbox_inches='tight', dpi=170); plt.close(fig)


def fig2():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    labs = [s for _, s in SAMP]
    dots(axs[0], [('Organization metrics (13)', C_CONV, [ci(H[f'P1_{m}'], 'g_CONV') for m, _ in SAMP]),
                  ('DINOv2 embedding (29)', C_E, [ci(H[f'P1_{m}'], 'g_E') for m, _ in SAMP])], labs, 'a  Gain over the comparator')
    rows = [('DINOv2 embedding (29)', C_E, [ci(H[f'P1_{m}'], 'g_E_over_CONV') for m, _ in SAMP])]
    if E38: rows.append(('CLIP embedding (29)', C_E2, [ci(E38['tasks'][f'P1_{m}'], 'g_E2_over_CONV', 's') for m, _ in SAMP]))
    dots(axs[1], rows, labs, 'b  Gain beyond the organization metrics')
    for a in axs: a.set_xlabel('out-of-sample $R^2$ gain')
    h = [l for a in axs for l in a.get_legend_handles_labels()[0]]; t = [l for a in axs for l in a.get_legend_handles_labels()[1]]
    seen = {}; [seen.setdefault(b, a) for a, b in zip(h, t)]
    fig.legend(seen.values(), seen.keys(), loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.2))
    fig.savefig(f'{OUT}/fig2_main.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig2_main.svg', bbox_inches='tight'); plt.close(fig)


def fig3():
    E39 = json.load(open('out/s105_emb3.json'))['tasks']; A1 = json.load(open('out/s105_emb3_a1.json'))['tasks']; T2 = E38['tasks']
    rows = [('metrics only', C_E, [ci(H[f'P1_{m}'], 'g_E_over_CONV') for m, _ in SAMP]),
            ('+ viewing geometry', '#a8a7a2', [ci(E39[f'P1_{m}'], 'g_E_over_CONV_GEOM', 's') for m, _ in SAMP]),
            ('+ metrics on MODIS field', '#8a8984', [ci(E39[f'P1_{m}'], 'g_E_over_CONV_CONVM', 's') for m, _ in SAMP]),
            ('+ nonlinear cover', '#6e6d69', [ci(A1[f'P1_{m}'], 'g_E_over_CONV_SPL', 's') for m, _ in SAMP]),
            ('+ cloud properties (Level-3)', '#52514e', [ci(T2[f'P1_{m}'], 'g_E_over_CONV_MP3', 's') for m, _ in SAMP]),
            ('+ all controls', '#0b0b0b', [ci(A1[f'P1_{m}'], 'g_E_over_ALL', 's') for m, _ in SAMP])]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    dots(ax, rows, [s for _, s in SAMP], 'DINOv2 gain beyond the comparator, metrics and ...', markers=['o', 'v', 's', 'P', '^', 'D'])
    ax.set_xlabel('out-of-sample $R^2$ gain'); ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=7.5)
    fig.savefig(f'{OUT}/fig3_microphysics.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig3_microphysics.svg', bbox_inches='tight'); plt.close(fig)


NAMES = {'cth_mean': 'cloud-top height, mean', 'cth_p90': 'cloud-top height, 90th pct', 'cth_med': 'cloud-top height, median',
         'cot_med': 'optical thickness, median', 'cot_mean': 'optical thickness, mean', 'cot_p90': 'optical thickness, 90th pct',
         'cwp_med': 'water path, median', 'share_Flower': 'Flower label share', 'share_Fish': 'Fish label share'}


def fig4():
    D = E37['describe_P1']; keys = [k for k in NAMES if any(k in D[m]['top15_spearman'] for m, _ in SAMP)]
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for j, (m, lab) in enumerate(SAMP):
        col = (C_CONV, C_E, C_E2)[j]
        for i, k in enumerate(keys):
            v = D[m]['top15_spearman'].get(k)
            if v is not None: ax.plot(v, i + (j - 1) * 0.22, 'o', ms=4.5, color=col, mec='white', mew=0.6, label=lab if i == 0 or k == keys[0] else None)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(range(len(keys))); ax.set_yticklabels([NAMES[k] for k in keys]); ax.invert_yaxis()
    ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Spearman with the embedding\'s extra prediction')
    h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h)); ax.legend(u.values(), u.keys(), frameon=False, fontsize=7, loc='upper left')
    fig.savefig(f'{OUT}/fig4_describe.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig4_describe.svg', bbox_inches='tight'); plt.close(fig)


def _nodata(fn):
    a = np.asarray(Image.open(f"data/scenes/{fn.replace('/', '__')}").convert('RGB').resize((420, 280)))
    blk = a.max(axis=2) < 12; flat = (a.min(axis=2) > 235)
    return float((blk | flat).mean())


def fig5():
    X = pd.read_csv('out/s102_extra_orig.csv')
    def pick(D):
        out = []
        for row in D.itertuples():
            if _nodata(row.fn_img) < 0.02: out.append(row)
            if len(out) == 3: break
        return out
    hi, lo = pick(X.sort_values('extra', ascending=False)), pick(X.sort_values('extra'))
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 3.9))
    for r, (D, lab) in enumerate(((hi, 'raised'), (lo, 'lowered'))):
        for c, row in enumerate(D):
            a = axs[r, c]; a.imshow(Image.open(f"data/scenes/{row.fn_img.replace('/', '__')}")); a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{row.region.replace('Region', 'Region ')}, {str(row.date)[:4]}-{str(row.date)[4:6]}-{str(row.date)[6:]}\nobserved change {row.y:+.2f}; embedding adds {row.extra:+.2f}", fontsize=6.5, loc='left')
        axs[r, 0].set_ylabel(f'prediction {lab}', fontsize=7.5)
    fig.subplots_adjust(wspace=0.05, hspace=0.32)
    fig.savefig(f'{OUT}/fig5_examples.pdf', bbox_inches='tight', dpi=200); plt.close(fig)


if __name__ == '__main__':
    fig1(); fig2(); fig3(); fig4(); print('figures', sorted(os.listdir(OUT)))
