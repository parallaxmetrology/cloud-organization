"""Figure for entry 35 (drawing only; numbers from out/s88_dictionary.json, new-region rows).
Left: out-of-fold R2 of each kernel coordinate predicted from the DINOv2 embedding and from the 13 conventional metrics.
Right: out-of-fold R2 of each of the first 29 embedding components predicted from the kernel, with each component's share of
embedding variance. Writes out/writeup_fig/fig_dictionary.jpg."""
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = json.load(open('out/s88_dictionary.json')); m = d['modes']['n1']
dup = {'k_tex_homogeneity_coarse', 'k_blob_density'}
ks = sorted([k for k in m['K_from_E'] if k not in dup], key=lambda k: m['K_from_E'][k])
y = np.arange(len(ks))
fig, ax = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
ax[0].axvspan(-0.05, 0.6, color='#f2f2f2', zorder=0)
ax[0].plot([m['K_from_CONV'][k] for k in ks], y, 'o', color='#0072B2', ms=7, mec='white', mew=1.2, label='from conventional metrics (13)')
ax[0].plot([m['K_from_E'][k] for k in ks], y, 'o', color='#009E73', ms=8, mec='white', mew=1.2, label='from DINOv2 embedding (384)')
ax[0].set_yticks(y); ax[0].set_yticklabels([k[2:] for k in ks], fontsize=8.5); ax[0].set_xlim(-0.05, 1)
ax[0].set_xlabel('R² (out of fold, leave one year out)'); ax[0].set_title('How much of each kernel coordinate others contain', fontsize=10, loc='left')
ax[0].text(0.27, len(ks) - 0.6, 'below 0.6: "uncontained"', fontsize=8, color='#555', ha='center')
ax[0].legend(fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
pc = np.arange(1, 30); v = np.array(d['pca29_var_each'])
ax[1].bar(pc, v / v.max(), color='#dddddd', width=0.7, label='share of embedding variance (scaled, top = %.0f%%)' % (100 * v.max()))
ax[1].plot(pc, [m['E_from_K'][f'PC{i}'] for i in pc], 'o-', color='#E69F00', lw=2, ms=6, mec='white', mew=1, label='R² from the kernel (29)')
ax[1].plot(pc, [m['E_from_CONV'][f'PC{i}'] for i in pc], 'o-', color='#0072B2', lw=1.5, ms=5, mec='white', mew=1, label='R² from conventional metrics')
ax[1].set_xlabel('embedding component (ordered by variance)'); ax[1].set_ylim(0, 1); ax[1].set_xlim(0.3, 29.7)
ax[1].set_title('How much of each embedding component the kernel names', fontsize=10, loc='left')
ax[1].legend(fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False)
for a in ax:
    for s in ('top', 'right'): a.spines[s].set_visible(False)
    a.grid(axis='x' if a is ax[0] else 'y', color='#ddd', lw=0.6); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig('out/writeup_fig/fig_dictionary.jpg', dpi=110, bbox_inches='tight', pil_kwargs={'quality': 88})
