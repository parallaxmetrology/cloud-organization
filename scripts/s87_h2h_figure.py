"""Figure for entry 33/34 and WRITEUP section 9 (drawing only; numbers from out/s82_h2h.json and out/s86_h2h_colour.json).
Left: ridge R2 gain of each block over the task comparator without conventional metrics (C0), with year-bootstrap 95%
intervals: conventional metrics (CONV), kernel (K), DINOv2 embedding (E); grey-image embedding (EG, post hoc) as an open
marker. Right: what each adds beyond the other two (K beyond CONV + E; E beyond CONV + K), with 95% intervals.
Writes out/writeup_fig/fig_h2h.jpg."""
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

H = json.load(open('out/s82_h2h.json'))['tasks']; C = json.load(open('out/s86_h2h_colour.json'))['tasks']
LAB = {'P1_orig': 'Afternoon cloud change, SFFG', 'P1_r1': 'Afternoon cloud change, untouched yrs', 'P1_n1': 'Afternoon cloud change, new regions',
       'SK2c_r1': 'Disagreement Terra, untouched yrs', 'SK2c_n1': 'Disagreement Terra, new regions',
       'AQ_r1': 'Disagreement Aqua, untouched yrs', 'AQ_n1': 'Disagreement Aqua, new regions', 'LF_n1': 'Departure from lidar, new regions'}
COL = {'CONV': '#0072B2', 'K': '#E69F00', 'E': '#009E73'}
keys = list(LAB)[::-1]; y = np.arange(len(keys))
fig, ax = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True, gridspec_kw=dict(width_ratios=[1.3, 1]))
for j, (g, name, off) in enumerate((('g_CONV', 'CONV', 0.22), ('g_K', 'K', 0), ('g_E', 'E', -0.22))):
    v = np.array([H[k]['ridge'][g] for k in keys]); lo = np.array([H[k]['ridge']['ci95'][g][0] for k in keys]); hi = np.array([H[k]['ridge']['ci95'][g][1] for k in keys])
    ax[0].hlines(y + off, lo, hi, color=COL[name], lw=2)
    ax[0].plot(v, y + off, 'o', color=COL[name], ms=8, mec='white', mew=1.5,
               label={'CONV': 'conventional metrics (13)', 'K': 'kernel (29)', 'E': 'DINOv2 embedding (29 comp.)'}[name])
ax[0].plot([C[k]['point']['g_EG'] for k in keys], y - 0.22, 'o', mfc='none', mec='#009E73', ms=10, mew=1.5, label='DINOv2, greyscale image (post hoc)')
ax[0].axvline(0, color='#888', lw=1); ax[0].set_yticks(y); ax[0].set_yticklabels([LAB[k] for k in keys], fontsize=9)
ax[0].set_xlabel('R² gain over comparator C0 (ridge; bars = 95% year bootstrap)')
ax[0].set_title('Each block alone', fontsize=10, loc='left'); ax[0].legend(fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
for g, name, off in (('g_K_over_CONV_E', 'K', 0.12), ('g_E_over_CONV_K', 'E', -0.12)):
    v = np.array([H[k]['ridge'][g] for k in keys]); lo = np.array([H[k]['ridge']['ci95'][g][0] for k in keys]); hi = np.array([H[k]['ridge']['ci95'][g][1] for k in keys])
    hi = np.minimum(hi, 0.12); lo = np.maximum(lo, -0.03)
    ax[1].hlines(y + off, lo, hi, color=COL[name], lw=2)
    ax[1].plot(v, y + off, 'o', color=COL[name], ms=8, mec='white', mew=1.5,
               label={'K': 'kernel beyond conventional + embedding', 'E': 'embedding beyond conventional + kernel'}[name])
ax[1].axvline(0, color='#888', lw=1); ax[1].set_xlim(-0.03, 0.12)
ax[1].set_xlabel('R² added beyond the other two (bars clipped at axis)')
ax[1].set_title('What each adds beyond the other', fontsize=10, loc='left'); ax[1].legend(fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False)
for a in ax:
    for s in ('top', 'right'): a.spines[s].set_visible(False)
    a.grid(axis='x', color='#ddd', lw=0.6); a.set_axisbelow(True)
fig.tight_layout()
fig.savefig('out/writeup_fig/fig_h2h.jpg', dpi=110, bbox_inches='tight', pil_kwargs={'quality': 88})
