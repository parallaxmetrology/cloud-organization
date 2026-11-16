"""Figure 5 of the paper revision: the further embeddings, read from out/s109_emb4_p1.json and out/s109_emb4_p2.json only.
Style as from_original/scripts/paper_figures.py (dots with 95% year-bootstrap intervals, one row group per sample).
Writes paper_rev/fig/fig5_further.pdf and .svg. New code, 2026-11-15."""
import os, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f'{HERE}/paper_rev/fig'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
C_E, C_DOM, C_SAT, C_WEB = '#eb6834', '#2a78d6', '#0b0b0b', '#8a8984'   # DINOv2 keeps its colour from Figures 2 and 3
SAMP = [('orig', 'A: 2007-2017'), ('r1', 'B: additional years'), ('n1', 'C: new regions')]
plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
P1 = json.load(open(f'{HERE}/out/s109_emb4_p1.json'))['tasks']; P2 = json.load(open(f'{HERE}/out/s109_emb4_p2.json'))['tasks']


def ci(T, g): return [(T[f'P1_{m}']['point'][g], *T[f'P1_{m}']['ci95'][g]) for m, _ in SAMP]


def dots(ax, rows, labels, title, markers):
    n = len(rows); w = 0.8 / max(n, 3)
    for i, (lab, col, vals) in enumerate(rows):
        for j, (p, lo, hi) in enumerate(vals):
            y = j + (i - (n - 1) / 2) * w
            ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle='round')
            ax.plot(p, y, markers[i], ms=5, color=col, mec='white', mew=0.8, label=lab if j == 0 else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    if not ax.yaxis_inverted(): ax.invert_yaxis()
    ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_title(title, loc='left', fontsize=9)
    ax.tick_params(axis='y', length=0)


fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
labs = [s for _, s in SAMP]; mk = ['s', 'o', '^', 'D']
dots(axs[0], [('Cloud-trained (convml-tt)', C_DOM, ci(P1, 'g_E3_over_CONV')), ('DINOv2 ViT-S/14 (web)', C_E, ci(P1, 'g_E_over_CONV')),
              ('DINOv3 ViT-L/16 (web twin)', C_WEB, ci(P2, 'g_E5_over_CONV')), ('DINOv3 ViT-L/16 (satellite)', C_SAT, ci(P2, 'g_E4_over_CONV'))],
     labs, 'a  Gain beyond the organization metrics', mk)
dots(axs[1], [('Cloud-trained (convml-tt)', C_DOM, ci(P1, 'g_E3_over_ALL')), ('DINOv2 ViT-S/14 (web)', C_E, ci(P1, 'g_E_over_ALL')),
              ('DINOv3 ViT-L/16 (web twin)', C_WEB, ci(P2, 'g_E5_over_ALL')), ('DINOv3 ViT-L/16 (satellite)', C_SAT, ci(P2, 'g_E4_over_ALL'))],
     labs, 'b  Gain beyond all controls', mk)
for a in axs: a.set_xlabel('out-of-sample $R^2$ gain')
h, t = axs[0].get_legend_handles_labels()
fig.legend(h, t, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12), fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
fig.savefig(f'{OUT}/fig5_further.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig5_further.svg', bbox_inches='tight'); fig.savefig(f'{HERE}/out/fig5_further_preview.png', bbox_inches='tight', dpi=170)
print('wrote fig5_further')
