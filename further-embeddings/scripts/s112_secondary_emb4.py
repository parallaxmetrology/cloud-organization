"""Post hoc, for the paper revision (NOT frozen; no readings): robustness of the satellite-trained result on the rows of
EMB4, in the form of the original s102_paper_sensitivity.py (Appendix C of the paper).
  1. per region and per held-out year: gain beyond C0+CONV of E4 (DINOv3 SAT-493M), E5 (web twin) and E (DINOv2),
     within each subset of the pooled out-of-fold predictions
  2. number of E4 and E5 PCA components (5, 10, 29, 64, 128, all 1,024): gain beyond C0+CONV
  3. outcome-free: for DINOv2, the share of scenes whose nearest scene (beyond 5 days in the same region) is from the
     same region, as scripts/s110_neighbour_check.py computes for the new embeddings
New code, 2026-11-15. Run with the original project's Python after both parts of EMB4 were run. Imports
s109_emb4_test.build() (which imports the original modules in place, read only). Writes out/s112_secondary.json."""
import os, sys, json, re, datetime as dt
os.environ.setdefault('OMP_NUM_THREADS', '8')
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{HERE}/scripts')
_argv = sys.argv; sys.argv = ['s112', 'p2', 'run']
import s109_emb4_test as T4
import numpy as np
from sklearn.decomposition import PCA
S = T4.S


def nn_region_share(fn, M, nmin_ok):
    fn = fn[nmin_ok]; M = M[nmin_ok].astype(np.float64); Z = (M - M.mean(0)) / (M.std(0) + 1e-12); U = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    reg = np.array([x.split('_')[0] for x in fn]); day = np.array([dt.date(int(d[:4]), int(d[4:6]), int(d[6:])).toordinal() for d in (re.search(r'(\d{8})_', x).group(1) for x in fn)])
    Sx = U @ U.T; Sx[(reg[:, None] == reg[None, :]) & (np.abs(day[:, None] - day[None, :]) <= 5)] = -np.inf
    return float((reg[Sx.argmax(1)] == reg).mean()), int(len(fn))


if __name__ == '__main__':
    T, info, raw = T4.build(); sys.argv = _argv
    oof = lambda Z, y, yr: S._oof(Z, y, yr, S.ridge)
    res = {'note': 'post hoc, not frozen, no readings', 'rows': info}
    fit = {}
    for arm, tag in (('E4', 'emb4'), ('E5', 'emb5')):
        M, nt = T4.load(tag, 'orig'); fit[arm] = M.values[(nt >= 4).values]
    for m in ('orig', 'r1', 'n1'):
        b, y, yr, arms, gd, X = T[f'P1_{m}']; base = np.hstack([b['C0'], b['CONV']]); P = {'B': oof(base, y, yr)}
        for a in ('E', 'E4', 'E5'): P[a] = oof(np.hstack([base, b[a]]), y, yr)
        for arm in ('E4', 'E5'):
            for k in (5, 10, 64, 128):
                P[f'{arm}_pca{k}'] = oof(np.hstack([base, PCA(k, random_state=0).fit(fit[arm]).transform(raw[(m, arm)])]), y, yr)
            P[f'{arm}_all'] = oof(np.hstack([base, raw[(m, arm)]]), y, yr)
        g = lambda a, s=slice(None): float(S._r2(y[s], P[a][s]) - S._r2(y[s], P['B'][s]))
        d = {'n': int(len(y)), 'pca': {a: g(a) for a in P if a != 'B'}}
        for a in ('E', 'E4', 'E5'):
            by = {int(t): g(a, yr == t) for t in np.unique(yr)}
            d[a] = {'gain': g(a), 'by_year': by, 'years_positive': int(sum(v > 0 for v in by.values())), 'years': len(by),
                    'by_region': {r: {'n': int((X.region == r).sum()), 'gain': g(a, (X.region == r).values)} for r in sorted(X.region.unique())}}
        d['years_E4_above_E'] = int(sum(d['E4']['by_year'][t] > d['E']['by_year'][t] for t in d['E']['by_year']))
        res[m] = d
        print(m, {a: (round(d[a]['gain'], 4), f"{d[a]['years_positive']}/{d[a]['years']}", {r: round(v['gain'], 3) for r, v in d[a]['by_region'].items()}) for a in ('E', 'E4', 'E5')}, flush=True)
        print(m, 'pca', {k: round(v, 4) for k, v in d['pca'].items()}, flush=True)
    e = np.load(f'{T4.ORIG}/out/emb_orig.npz', allow_pickle=True)   # DINOv2 tile-median embedding of the original project (read only)
    terra = np.array(['_Terra/' in f for f in e['fn']])
    share, n = nn_region_share(e['fn'][terra], e['med'][terra], e['n_tiles'][terra] >= 4)
    res['outcome_free_nearest_scene_same_region_DINOv2_sampleA'] = {'share': share, 'scenes': n}; print('DINOv2 nearest same region', share, n)
    json.dump(res, open(f'{HERE}/out/s112_secondary.json', 'w'), indent=1, default=float)
