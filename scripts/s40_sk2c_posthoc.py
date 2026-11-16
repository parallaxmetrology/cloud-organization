"""POST HOC (after the frozen SK2 run, not declared): what carries SK2c, the window-median kernel's gain on
spatially cancelling disagreement (D_cancel) beyond cover? Attribution generic vs distinctive, per-coordinate
gains and signs, a use readout, and a contact sheet. Same assembly and models as s39 / s36. Output out/s40_sk2c_posthoc.json"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from scipy import stats
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S
SEED = 20261103
NB = 200
EXTRA = ['cimg', 'cfm', 'cimg_x_cfm', 'cimg_var', 'cfm_var', 'mcommon_frac', 'glint25', 'glint40']
GEN_PREFIX = ('k_tex_', 'k_tonal_', 'k_blob_')
G = {}


def _init(d): G.update(d)


def _boot(args):
    i, key = args
    X0, X1, y, yr = G[key]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + i)
    Y = np.unique(yr); s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    return S._r2(y[s], S._oof(X1[s], y[s], yr[s], S.ridge)) - S._r2(y[s], S._oof(X0[s], y[s], yr[s], S.ridge))


def gain(X, base, add, y, yr):
    p0 = S._oof(X[base].values, y, yr, S.ridge); p1 = S._oof(X[base + add].values, y, yr, S.ridge)
    return S._r2(y, p1) - S._r2(y, p0), p0, p1


if __name__ == '__main__':
    t0 = time.time(); out = {'stage': 'post hoc, after frozen SK2'}
    data = {}
    for mode in ('orig', 'r1', 'n1'):
        gm, X = S.scenes(mode)
        X = X[X.sat_aqua == 0].reset_index(drop=True)
        X['D_cancel'] = 2 * np.minimum(X.FP, X.FN)
        K = gm['K']; Cs = gm['B'] + EXTRA
        data[mode] = (X, K, Cs)
    K = data['n1'][1]
    GEN = [k for k in K if k.startswith(GEN_PREFIX) or k == 'k_edge_density']; DIST = [k for k in K if k not in GEN]
    out['generic'] = GEN; out['distinctive'] = DIST

    # 1. attribution with refit year bootstrap (ridge)
    sets = {}
    for mode, (X, K, Cs) in data.items():
        sets[f'{mode}|gen_over_Cs'] = (X, Cs, GEN); sets[f'{mode}|dist_over_Cs'] = (X, Cs, DIST)
        sets[f'{mode}|dist_over_Cs_gen'] = (X, Cs + GEN, DIST); sets[f'{mode}|gen_over_Cs_dist'] = (X, Cs + DIST, GEN)
    shared = {'keys': list(sets)}
    for key, (X, base, add) in sets.items():
        shared[key] = (X[base].values, X[base + add].values, X.D_cancel.values, X.year.values)
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        draws = pool.map(_boot, [(i, k) for k in sets for i in range(NB)])
    for j, (key, (X, base, add)) in enumerate(sets.items()):
        g, _, _ = gain(X, base, add, X.D_cancel.values, X.year.values)
        d = np.array(draws[j * NB:(j + 1) * NB])
        out[key] = {'dR2': float(g), 'ci95': [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
        print(key, round(g, 4), out[key]['ci95'], round(time.time() - t0), flush=True)

    # 2. per coordinate: gain alone over Cs, and Spearman with the Cs residual (sign)
    for mode, (X, K, Cs) in data.items():
        y, yr = X.D_cancel.values, X.year.values
        _, p0, p1 = gain(X, Cs, K, y, yr)
        res = y - p0
        per = {}
        for k in K:
            gk, _, _ = gain(X, Cs, [k], y, yr)
            ok = np.isfinite(X[k].values)
            per[k] = {'dR2': float(gk), 'rho_resid': float(stats.spearmanr(X[k].values[ok], res[ok]).statistic)}
        out[f'{mode}|per_coord'] = per

        # 3. use readout: top-10% precision for D_cancel, Cs vs Cs + kernel (ridge, out of fold); D_cancel by kernel-lift decile
        top = y >= np.quantile(y, .9)
        prec = lambda p: float(top[p >= np.quantile(p, .9)].mean())
        lift = p1 - p0
        dec = pd.qcut(lift, 10, labels=False)
        out[f'{mode}|use'] = {'precision_Cs': prec(p0), 'precision_Cs_kernel': prec(p1),
                              'D_cancel_by_kernel_lift_decile': [float(y[dec == q].mean()) for q in range(10)],
                              'Cs_residual_by_kernel_lift_decile': [float(res[dec == q].mean()) for q in range(10)]}
        X['lift'] = lift
        print(mode, 'per-coord and use done', round(time.time() - t0), flush=True)

    # agreement of per-coordinate signs between untouched samples
    a = np.array([out['r1|per_coord'][k]['rho_resid'] for k in K]); b = np.array([out['n1|per_coord'][k]['rho_resid'] for k in K])
    out['sign_agreement_r1_n1'] = {'same_sign': int(np.sum(np.sign(a) == np.sign(b))), 'of': len(K), 'spearman_of_rhos': float(stats.spearmanr(a, b).statistic)}

    # 4. contact sheet: new-region passes where the kernel adds most and least cancelling disagreement beyond cover
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from PIL import Image
    Xn = data['n1'][0].sort_values('lift'); pick = list(Xn.tail(6).itertuples()) + list(Xn.head(6).itertuples())
    fig, ax = plt.subplots(2, 6, figsize=(16, 4.4))
    for a_, r in zip(ax.ravel(), pick):
        a_.imshow(Image.open(f"data/scenes_n1/{r.fn.replace('/', '__')}")); a_.set_xticks([]); a_.set_yticks([])
        a_.set_title(f"{r.region.replace('Region', 'R')} {r.date} kernel lift {r.lift:+.3f}\ncancelling disagreement {r.D_cancel:.2f}", fontsize=7.5, loc='left')
    ax[0, 0].set_ylabel('kernel: more'); ax[1, 0].set_ylabel('kernel: less')
    fig.savefig('out/writeup_fig/sk2c_contact.jpg', dpi=110, bbox_inches='tight', pil_kwargs={'quality': 82}); plt.close(fig)
    json.dump(out, open('out/s40_sk2c_posthoc.json', 'w'), indent=1)
    print('done', round(time.time() - t0), flush=True)
