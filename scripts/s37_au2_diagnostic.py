"""POST HOC (after the AU1 audit readings were known). Usage: s37_au2_diagnostic.py orig|r1|n1
Question: is the AU2 ridge refit-bootstrap failure a property of the signal, or of the bootstrap meeting generalized-CV
tuning? A year drawn twice puts duplicate rows in the training set; generalized (leave-one-row-out) CV then sees each
row's twin and can pick a near-zero penalty. Same first 200 resamples as AU2 (same seeds); per draw: dR2 with RidgeCV
(as AU2), the chosen penalties, and dR2 with the penalty chosen by inner leave-one-year-out (as AU2a)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, multiprocessing as mp, warnings
warnings.filterwarnings('ignore')
MODE = sys.argv[1]
sys.argv = [sys.argv[0], MODE]
sys.path.insert(0, 'scripts')
import s35_audit as A          # loads the AU1 sample exactly (asserts n)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline

ALPHAS = A.ALPHAS
OFF = A.OFF


def gcv_oof(X, y, yr):
    p = np.full(len(y), np.nan); al = []
    for t in np.unique(yr):
        tr, te = yr != t, yr == t
        m = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(X[tr], y[tr])
        p[te] = m.predict(X[te]); al.append(float(m[-1].alpha_))
    return p, al


def yb_oof(X, y, yr):
    p = np.full(len(y), np.nan)
    for t in np.unique(yr):
        tr, te = yr != t, yr == t
        Xtr, ytr, ttr = X[tr], y[tr], yr[tr]
        sse = np.zeros(len(ALPHAS))
        for u in np.unique(ttr):
            a, b = ttr != u, ttr == u
            P, Q = A._prep(Xtr[a], Xtr[b]); sse += ((A._ridge_all(P, ytr[a], Q) - ytr[b]) ** 2).sum(axis=1)
        P, Q = A._prep(Xtr, X[te]); p[te] = A._ridge_all(P, ytr, Q)[int(np.argmin(sse))]
    return p


def draw(i):
    rng = np.random.default_rng(20261031 + OFF + 700 + i)          # = AU2 ridge draw i
    s = np.concatenate([np.nonzero(A.yr == t)[0] for t in rng.choice(A.Y, len(A.Y))])
    X0, X1, ys, ts = A.XC[s], np.hstack([A.XC, A.XK])[s], A.y[s], A.yr[s]
    p0, a0 = gcv_oof(X0, ys, ts); p1, a1 = gcv_oof(X1, ys, ts)
    q0, q1 = yb_oof(X0, ys, ts), yb_oof(X1, ys, ts)
    return dict(i=i, d_gcv=A.r2(ys, p1) - A.r2(ys, p0), d_yb=A.r2(ys, q1) - A.r2(ys, q0),
                alpha_min_C=min(a0), alpha_min_CK=min(a1), years_distinct=int(len(np.unique(ts))))


if __name__ == '__main__':
    with mp.get_context('spawn').Pool(10) as pool:
        R = pool.map(draw, range(200))
    d_g = np.array([r['d_gcv'] for r in R]); d_y = np.array([r['d_yb'] for r in R]); amin = np.array([r['alpha_min_CK'] for r in R])
    low = d_g < np.quantile(d_g, .05)
    out = dict(mode=MODE, draws=len(R), note='post hoc; not part of the AU1 decision',
               gcv=dict(ci95=[float(np.quantile(d_g, .025)), float(np.quantile(d_g, .975))], mean=float(d_g.mean()), min=float(d_g.min())),
               yearblocked=dict(ci95=[float(np.quantile(d_y, .025)), float(np.quantile(d_y, .975))], mean=float(d_y.mean()), min=float(d_y.min())),
               alpha_min_CK_median=float(np.median(amin)), alpha_min_CK_median_in_worst5pct=float(np.median(amin[low])),
               share_draws_alpha_at_grid_floor=float(np.mean(amin <= ALPHAS[0] * 1.0001)),
               per_draw=R)
    json.dump(out, open(f'out/s37_au2_diag_{MODE}.json', 'w'), indent=1)
    print(MODE, {k: v for k, v in out.items() if k != 'draws'}, flush=True)
