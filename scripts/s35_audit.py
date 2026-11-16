"""AU1 audit (PROTOCOL_AUDIT.json). Usage: s35_audit.py orig|r1|n1
Conditional permutation, refit bootstrap, cluster-t, year-blocked ridge tuning, nonlinear morning state, attribution."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, pandas as pd, warnings
import multiprocessing as mp
from scipy import stats
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeCV
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
from s34_n1_test import machinery, assemble, W, MET

MODE = sys.argv[1]
SRC = {'orig': ('out/features.csv', 'out/p1_outcome.csv', 'out/wind_terra_time.csv', 'out/met_terra_orig.csv', 'out/modis_outcome_orig.csv', 4659),
       'r1': ('out/features_r1.csv', 'out/p1_outcome_r1.csv', 'out/wind_terra_time_r1.csv', 'out/met_terra_r1.csv', 'out/modis_outcome_r1.csv', 3554),
       'n1': ('out/features_n1.csv', 'out/p1_outcome_n1.csv', 'out/wind_terra_time_n1.csv', 'out/met_terra_n1.csv', 'out/modis_outcome_n1.csv', 5978)}[MODE]
OFF = {'orig': 0, 'r1': 1000, 'n1': 2000}[MODE]
g = machinery(SRC[0])
oof, ridge, hgb, r2, run = g['oof'], g['ridge'], g['hgb'], g['r2'], g['run']
_, Dm = assemble(g, SRC[1], pd.read_csv(SRC[2]), pd.read_csv(SRC[3]), pd.read_csv(SRC[4]))
assert len(Dm) == SRC[5], (len(Dm), SRC[5])
P1x = ['cf_terra_common', 'aqua_gap_frac', 'aqua_gap_x']; Mc = ['cfm_terra_common', 'mcommon_frac']
C = g['B'] + P1x + Mc + W + MET; A = g['A'] + P1x + Mc + W + MET; K = g['K']
y = Dm.dCFm.values; yr = Dm.year.values; Y = np.unique(yr)
XC = Dm[C].values.astype(float); XK = Dm[K].values.astype(float)
MODELS = {'ridge': ridge, 'hgb': hgb}


def _init(F_, E_, R2C_):
    # worker processes are spawned fresh (fork after the boosting threads start deadlocks); hand them the parent's arrays
    global F, E, R2C
    F, E, R2C = F_, E_, R2C_


# ---------- AU1 conditional permutation ----------
def kfit():
    m = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30)))
    Kf = SimpleImputer(strategy='median').fit_transform(XK)
    F = np.column_stack([m.fit(XC, Kf[:, j]).predict(XC) for j in range(Kf.shape[1])])
    return F, Kf - F


def _cpt(args):
    i, mname = args
    rng = np.random.default_rng(20261031 + OFF + (0 if mname == 'ridge' else 500) + i)
    Ep = E.copy()
    for t in Y:
        ii = np.nonzero(yr == t)[0]; Ep[ii] = E[rng.permutation(ii)]
    p = oof(np.hstack([XC, F + Ep]), y, yr, MODELS[mname])
    return r2(y, p) - R2C[mname]


# ---------- AU2 refit bootstrap ----------
def _boot(args):
    i, mname = args
    rng = np.random.default_rng(20261031 + OFF + 700 + (0 if mname == 'ridge' else 5000) + i)
    s = np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))])
    X0, X1, ys, ts = XC[s], np.hstack([XC, XK])[s], y[s], yr[s]
    return r2(ys, oof(X1, ys, ts, MODELS[mname])) - r2(ys, oof(X0, ys, ts, MODELS[mname]))


def cluster_t(p0, p1):
    sst = np.sum((y - y.mean()) ** 2)
    c = np.array([(np.sum((y[yr == t] - p0[yr == t]) ** 2) - np.sum((y[yr == t] - p1[yr == t]) ** 2)) / sst for t in Y])
    G = len(Y); h = stats.t.ppf(0.975, G - 1) * G * c.std(ddof=1) / np.sqrt(G)
    return dict(dR2=float(c.sum()), ci95=[float(c.sum() - h), float(c.sum() + h)], years_positive=int((c > 0).sum()), years=G,
                per_year={int(t): round(float(v), 5) for t, v in zip(Y, c)})


# ---------- AU2a ridge with year-blocked inner tuning ----------
ALPHAS = np.logspace(-3, 4, 30)


def _prep(Xtr, Xte):
    imp = SimpleImputer(strategy='median').fit(Xtr); sc = StandardScaler().fit(imp.transform(Xtr))
    return sc.transform(imp.transform(Xtr)), sc.transform(imp.transform(Xte))


def _ridge_all(Xtr, ytr, Xte):
    """Predictions on Xte for every alpha (intercept = mean of ytr; columns standardized on train)."""
    U, s, Vt = np.linalg.svd(Xtr, full_matrices=False); my = ytr.mean(); uy = U.T @ (ytr - my)
    return np.stack([my + Xte @ (Vt.T @ (s / (s ** 2 + a) * uy)) for a in ALPHAS])


def ridge_yb_oof(X):
    p = np.full(len(y), np.nan)
    for t in Y:
        tr, te = yr != t, yr == t
        Xtr_raw, ytr, ytr_yr = X[tr], y[tr], yr[tr]
        sse = np.zeros(len(ALPHAS))
        for u in np.unique(ytr_yr):
            a, b = ytr_yr != u, ytr_yr == u
            A_, B_ = _prep(Xtr_raw[a], Xtr_raw[b])
            sse += ((_ridge_all(A_, ytr[a], B_) - ytr[b]) ** 2).sum(axis=1)
        k = int(np.argmin(sse)); A_, B_ = _prep(Xtr_raw, X[te])
        p[te] = _ridge_all(A_, ytr, B_)[k]
    return p


# ---------- AU3 nonlinear morning ----------
def nl_cols(D):
    out = D.copy(); cols = []
    for c in ('cfm_terra_common', 'cf_terra_common'):
        v = out[[c]].fillna(out[c].median()).values
        B = SplineTransformer(n_knots=5, degree=3, knots='quantile', include_bias=False).fit_transform(v)
        for j in range(B.shape[1]): out[f'{c}_sp{j}'] = B[:, j]; cols.append(f'{c}_sp{j}')
    out['cfm_x_cf'] = out.cfm_terra_common * out.cf_terra_common; cols.append('cfm_x_cf')
    return out, cols


if __name__ == '__main__':
    t0 = time.time(); out = {'mode': MODE, 'n': int(len(Dm)), 'years': int(len(Y))}
    P0 = {m: oof(XC, y, yr, MODELS[m]) for m in MODELS}; P1 = {m: oof(np.hstack([XC, XK]), y, yr, MODELS[m]) for m in MODELS}
    R2C = {m: r2(y, P0[m]) for m in MODELS}
    out['dR2'] = {m: float(r2(y, P1[m]) - R2C[m]) for m in MODELS}
    print('point', out['dR2'], flush=True)
    F, E = kfit()
    out['AU1_K_on_C_R2_median'] = float(np.median([1 - E[:, j].var() / (F[:, j] + E[:, j]).var() for j in range(E.shape[1])]))
    ctx = mp.get_context('spawn')
    with ctx.Pool(10, initializer=_init, initargs=(F, E, R2C)) as pool:
        for m, nd in (('ridge', 500), ('hgb', 100)):
            null = np.array(pool.map(_cpt, [(i, m) for i in range(nd)]))
            out[f'AU1_{m}'] = dict(dR2=out['dR2'][m], draws=nd, null_mean=float(null.mean()), null_q95=float(np.quantile(null, .95)),
                                   p=float((1 + (null >= out['dR2'][m]).sum()) / (1 + nd)))
            print(f'AU1_{m}', out[f'AU1_{m}'], round(time.time() - t0), flush=True)
        for m, nd in (('ridge', 1000), ('hgb', 200)):
            b = np.array(pool.map(_boot, [(i, m) for i in range(nd)]))
            out[f'AU2_{m}'] = dict(dR2=out['dR2'][m], draws=nd, ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))], boot_mean=float(b.mean()))
            print(f'AU2_{m}', out[f'AU2_{m}'], round(time.time() - t0), flush=True)
    for m in MODELS:
        out[f'AU2t_{m}'] = cluster_t(P0[m], P1[m]); print(f'AU2t_{m}', {k: v for k, v in out[f'AU2t_{m}'].items() if k != 'per_year'}, flush=True)
    q0, q1 = ridge_yb_oof(XC), ridge_yb_oof(np.hstack([XC, XK]))
    out['AU2a'] = dict(R2_C=float(r2(y, q0)), dR2=float(r2(y, q1) - r2(y, q0)), cluster_t=cluster_t(q0, q1))
    print('AU2a', out['AU2a']['dR2'], out['AU2a']['cluster_t']['ci95'], flush=True)
    Dn, NL = nl_cols(Dm)
    out['AU3'] = run(Dn, 'dCFm', C + NL, f'AU3_{MODE}', {'A': A + NL, 'K': K}, nperm=50)
    print('AU3', out['AU3']['dR2_ridge'], out['AU3']['dR2_ridge_ci95'], out['AU3']['HGB_dR2'], out['AU3']['HGB_dR2_ci95'], flush=True)
    Gen = [k for k in K if k.startswith(('k_tex_', 'k_tonal_', 'k_blob_')) or k == 'k_edge_density']; Dist = [k for k in K if k not in Gen]
    out['AU4_sets'] = {'Gen': Gen, 'Dist': Dist}
    for name, base, add in (('AU4a_Dist_over_C_Gen', C + Gen, Dist), ('AU4b_Gen_over_C_Dist', C + Dist, Gen),
                            ('AU4c_Gen_over_C', C, Gen), ('AU4c_Dist_over_C', C, Dist)):
        out[name] = run(Dm, 'dCFm', base, f'{name}_{MODE}', {'A': A, 'K': add}, nperm=50)
        print(name, round(out[name]['dR2_ridge'], 4), out[name]['dR2_ridge_ci95'], round(out[name]['HGB_dR2'], 4), out[name]['HGB_dR2_ci95'], flush=True)
    # readings (PROTOCOL_AUDIT.json)
    lo = lambda d: d['ci95'][0]
    ridge_ok = dict(AU1=out['AU1_ridge']['p'] < 0.05, AU2=lo(out['AU2_ridge']) > 0, AU3=out['AU3']['dR2_ridge_ci95'][0] > 0)
    out['reading_ridge'] = 'SURVIVES_AUDIT' if all(ridge_ok.values()) else 'NARROWED: fails ' + ', '.join(k for k, v in ridge_ok.items() if not v)
    out['reading_ridge_parts'] = ridge_ok
    hgb_ok = dict(AU1=out['AU1_hgb']['p'] < 0.05, AU2=lo(out['AU2_hgb']) > 0, AU3=out['AU3']['HGB_dR2_ci95'][0] > 0)
    out['reading_hgb'] = ('SURVIVES_UNDER_BOOSTING' if all(hgb_ok.values()) else 'NARROWED: fails ' + ', '.join(k for k, v in hgb_ok.items() if not v)) + ('' if MODE == 'n1' else ' (descriptive)')
    out['reading_hgb_parts'] = hgb_ok
    a, b = out['AU4a_Dist_over_C_Gen']['dR2_ridge_ci95'][0] > 0, out['AU4b_Gen_over_C_Dist']['dR2_ridge_ci95'][0] > 0
    out['reading_attribution'] = 'DISTINCTIVE_BEYOND_GENERIC' if a else ('GENERIC_CARRIES_IT' if b else 'SHARED')
    print('READINGS', out['reading_ridge'], '|', out['reading_hgb'], '|', out['reading_attribution'], round(time.time() - t0), flush=True)
    json.dump(out, open(f'out/s35_audit_{MODE}.json', 'w'), indent=1)
