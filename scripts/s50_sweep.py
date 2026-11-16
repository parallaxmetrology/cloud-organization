"""EXPLORATORY SWEEP (not a declared test). Discovery data only; the new-region VM sample (B) is held back for confirmation.
Outcomes:  SK2c  = image-vs-MODIS cancelling disagreement, Terra passes, SFFG regions 2007-2017 (seen before, entry 12)
           VMc   = MODIS-VIIRS in-place disagreement (D_cancel_VM), sample A (seen in entry 13)
           VMo   = MODIS-VIIRS one-way offset fM - fV on near-coincident blocks, sample A (new as an outcome)
Features:  all 50 kernel coordinates (window medians, incl. the 21 dropped by the s09 processing rule),
           their across-window IQR (50) and k_mix50 (mean pairwise window distance over the 50, standardised on SFFG Terra windows).
Residual:  r0 = outcome minus ridge (alpha 10, leave one year out) on the comparator; r1 = the same with the 29-coordinate block added.
Cells:     all; image-cover tercile; season; region; glint-area tercile (low / high).
Filter:    Spearman(feature, residual) computed separately in odd and even years; a cell nominates when both halves have n >= 40,
           the same sign, and |rho| >= 0.15 in both.  Chance: the same count with the residual shuffled within year (40 draws).
Writes out/s50_sweep.json and out/s50_nominations.csv."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
from scipy.stats import rankdata
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import s36_seek as S
from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import Ridge
R10 = lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10))
THR, NMIN, NNULL = 0.15, 40, 40
rng = np.random.default_rng(20261106)


def iqr(a): return np.nanpercentile(a, 75, axis=0) - np.nanpercentile(a, 25, axis=0)


def mix(Z):
    n, d = Z.shape; out = []
    for i in range(n):
        for j in range(i + 1, n):
            m = np.isfinite(Z[i]) & np.isfinite(Z[j])
            if m.sum() >= d // 2: out.append(np.sqrt(np.sum((Z[i, m] - Z[j, m]) ** 2) * d / m.sum()))
    return float(np.mean(out)) if out else np.nan


def window_feats(fns, ref):
    med, sc = ref; rows = []
    for fn in fns:
        p = f"out/windows_sk2/{fn.replace('/', '__')}.npz"; r = {'fn': fn}
        if os.path.exists(p):
            z = np.load(p)
            if 'error' not in z and len(z['K']) >= 4:
                Kw = z['K']; cols = list(z['kcols'])
                for c, v in zip(cols, iqr(Kw)): r['sp_k_' + c] = v
                r['k_mix50'] = mix((Kw - med) / sc)
        rows.append(r)
    return pd.DataFrame(rows)


def ref_windows(fns):
    Z = [np.load(f"out/windows_sk2/{fn.replace('/', '__')}.npz") for fn in fns]
    Kall = np.vstack([z['K'] for z in Z if 'error' not in z])
    return np.nanmedian(Kall, 0), iqr(Kall) + 1e-12


def resid(X, cols, y, yr):
    return y - S._oof(X[cols].values.astype(float), y, yr, R10)


def cells(X):
    c = {'all': np.ones(len(X), bool)}
    t = pd.qcut(X.cf_tile.rank(method='first'), 3, labels=False)
    for i, nm in enumerate(('cover_low', 'cover_mid', 'cover_high')): c[nm] = (t == i).values
    for s in X.season.unique(): c['season_' + s] = (X.season == s).values
    for r in X.region.unique(): c['region_' + r] = (X.region == r).values
    gl = pd.qcut(X.glint40.rank(method='first'), 3, labels=False)
    c['glint_low'] = (gl == 0).values; c['glint_high'] = (gl == 2).values
    return c


def rho_matrix(Fm, r, m):
    """Spearman of each column of Fm with r over rows m (columns with < NMIN finite values -> nan)"""
    A = Fm[m]; b = r[m]; out = np.full(A.shape[1], np.nan)
    rb = rankdata(b)
    for j in range(A.shape[1]):
        ok = np.isfinite(A[:, j])
        if ok.sum() < NMIN or np.nanstd(A[ok, j]) == 0: continue
        out[j] = np.corrcoef(rankdata(A[ok, j]), rankdata(b[ok]) if not ok.all() else rb)[0, 1]
    return out


def sweep(Fm, r, yr, C):
    odd = yr % 2 == 1; res = {}
    for cn, cm in C.items():
        a, b = cm & odd, cm & ~odd
        if a.sum() < NMIN or b.sum() < NMIN: continue
        res[cn] = (rho_matrix(Fm, r, a), rho_matrix(Fm, r, b), int(a.sum()), int(b.sum()))
    return res


def nominated(res):
    out = []
    for cn, (ra, rb, na, nb) in res.items():
        hit = np.isfinite(ra) & np.isfinite(rb) & (np.sign(ra) == np.sign(rb)) & (np.abs(ra) >= THR) & (np.abs(rb) >= THR)
        out += [(cn, j, ra[j], rb[j], na, nb) for j in np.nonzero(hit)[0]]
    return out


def shuffled(r, yr):
    rp = r.copy()
    for t in np.unique(yr):
        ii = np.nonzero(yr == t)[0]; rp[ii] = r[rng.permutation(ii)]
    return rp


if __name__ == '__main__':
    out = {}; noms = []
    # ---------------- data ----------------
    g0, X0 = S.scenes('orig'); X0 = X0[X0.sat_aqua == 0].reset_index(drop=True)
    X0['y'] = 2 * np.minimum(X0.FP, X0.FN)
    EX = ['cimg', 'cfm', 'cimg_x_cfm', 'cimg_var', 'cfm_var', 'mcommon_frac', 'glint25', 'glint40']
    ref = ref_windows(X0.fn)
    sys.argv = ['x', 'run']; import s46_vm as V
    gv = S.machinery('out/features_vm.csv'); Fv = gv['F']
    O = pd.read_csv('out/vm_outcome.csv'); Wd = pd.read_csv('out/vm_wind.csv')
    D = O.merge(Wd, on=['region', 'date']).merge(Fv.drop(columns=['date']), on='fn')
    XA = D[(D['sample'] == 'A') & (D.frac >= 0.25) & D.D_cancel.notna()].reset_index(drop=True)
    Cv = gv['B'] + V.cover_terms(XA)
    XA['offset'] = XA.fM - XA.fV
    Co = gv['B'] + ['fV', 'fV_var', 'frac', 'dt', 'glint25', 'glint40', 'ws10_aqua']
    K29 = g0['K']; K50 = sorted(c for c in X0.columns if c.startswith('k_') and not c.startswith('k_mix'))
    sets = {'SK2c': (X0, g0['B'] + EX, 'y'), 'VMc': (XA, Cv, 'D_cancel'), 'VMo': (XA, Co, 'offset')}
    s09 = json.load(open('out/s09_subset.json'))['table']
    for name, (X, C, yn) in sets.items():
        X = X.merge(window_feats(X.fn, ref), on='fn', how='left')
        X['season'] = X.rs.str.split('_').str[1]
        feats = K50 + [f'sp_{k}' for k in K50] + ['k_mix50']
        feats = [f for f in feats if f in X.columns]
        Fm = X[feats].values.astype(float); y, yr = X[yn].values, X.year.values
        C_ = cells(X)
        info = {'n': int(len(X)), 'features': len(feats), 'cells': len(C_)}
        for base, cols in (('r0', C), ('r1', C + K29)):
            r = resid(X, cols, y, yr)
            res = sweep(Fm, r, yr, C_); hits = nominated(res)
            null = [len(nominated(sweep(Fm, shuffled(r, yr), yr, C_))) for _ in range(NNULL)]
            info[base] = {'hits': len(hits), 'null_mean': float(np.mean(null)), 'null_q95': float(np.quantile(null, .95)), 'null_max': int(max(null))}
            print(name, base, info[base], flush=True)
            for cn, j, ra, rb, na, nb in hits:
                f = feats[j]; core = f.replace('sp_', '')
                noms.append(dict(outcome=name, residual=base, cell=cn, feature=f, kind='spread' if f.startswith('sp_') or f == 'k_mix50' else 'median',
                                 in_29=core in K29, rho_odd=ra, rho_even=rb, n_odd=na, n_even=nb,
                                 jpeg_q40=s09.get(core, {}).get('jpeg_q40'), worldview=s09.get(core, {}).get('worldview'), grid_shift=s09.get(core, {}).get('grid_shift')))
        out[name] = info
    N = pd.DataFrame(noms)
    N['min_abs_rho'] = np.minimum(N.rho_odd.abs(), N.rho_even.abs()) if len(N) else []
    N.sort_values(['outcome', 'residual', 'min_abs_rho'], ascending=[True, True, False]).to_csv('out/s50_nominations.csv', index=False)
    json.dump(out, open('out/s50_sweep.json', 'w'), indent=1)
    print('nominations', len(N), flush=True)
