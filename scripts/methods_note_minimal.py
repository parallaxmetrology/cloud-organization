"""Minimal reproductions for the methods note (paper/methods_note.html): three ways a careful pipeline misleads itself.
Pure numpy/scipy/sklearn, synthetic data, seed fixed. Run: python methods_note_minimal.py"""
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer

rng = np.random.default_rng(0)


def partial_rank(x, y, Z):
    """Spearman partial correlation of x and y given columns Z (rank, regress out, correlate residuals)."""
    r = lambda v: rankdata(v)
    Zr = np.column_stack([r(z) for z in Z.T]) if Z.size else np.empty((len(x), 0))
    res = lambda v: r(v) - LinearRegression().fit(Zr, r(v)).predict(Zr) if Zr.shape[1] else r(v) - r(v).mean()
    return float(np.corrcoef(res(x), res(y))[0, 1])


def referee(n=5000):
    """1. A third instrument 'agrees with both sides'. Truth T; two instruments with independent errors whose size
    varies by scene; a near-perfect referee L. A scene-level leftover that tracks how much I and M disagree correlates
    with BOTH departures from L, although nothing is shared between I and M."""
    T = rng.uniform(0.1, 0.9, n); s = rng.uniform(0.01, 0.12, n)          # scene-dependent error size
    I = T + rng.normal(0, 1, n) * s; M = T + rng.normal(0, 1, n) * s; L = T + rng.normal(0, 0.01, n)
    D = np.abs(I - M); leftover = D + rng.normal(0, 0.05, n)             # leftover partly tracks disagreement
    Z = np.column_stack([L, I, M])                                        # controls: track amounts, as in the study
    before = (partial_rank(leftover, np.abs(I - L), Z), partial_rank(leftover, np.abs(M - L), Z))
    after = (partial_rank(leftover, np.abs(I - L), np.column_stack([Z, D])), partial_rank(leftover, np.abs(M - L), np.column_stack([Z, D])))
    return before, after


def misfit(n=4000):
    """2. A misfit comparator manufactures persistence. The same scene property x drives both passes nonlinearly;
    errors are independent. Fit a linear comparator to each pass; its residuals share the misfit."""
    x = rng.uniform(-2, 2, (n, 1)); f = np.sin(2 * x[:, 0]) + 0.5 * x[:, 0] ** 2
    yt = f + rng.normal(0, 0.6, n); ya = f + rng.normal(0, 0.6, n)
    rt = yt - LinearRegression().fit(x, yt).predict(x); ra = ya - LinearRegression().fit(x, ya).predict(x)
    ft = make_pipeline(SplineTransformer(n_knots=8), LinearRegression())
    rt2 = yt - ft.fit(x, yt).predict(x); ra2 = ya - ft.fit(x, ya).predict(x)
    return float(np.corrcoef(rt, ra)[0, 1]), float(np.corrcoef(rt2, ra2)[0, 1])


def dry_run(n=3000, years=8):
    """3. A noise dry run that only checks readings. Morning cover lives above about 0.2; cubic splines with knots fixed
    on [0, 1] leave basis columns that are almost always zero. Two rare low-cover days in one year are enough: in the
    folds that train on other years the column varies on a single row, standardisation divides by a tiny standard
    deviation, and the held-out year's predictions explode. On a pure-noise outcome the gain is still 'not bounded', so
    a readings-only check passes; the out-of-fold R2 and the interval width do not."""
    from sklearn.linear_model import RidgeCV
    r = np.random.default_rng(0)
    cover = np.clip(r.beta(5, 2, n) * 0.79 + 0.21, 0.21, 1.0); yr = r.integers(0, years, n)
    cover[np.nonzero(yr == 3)[0][:2]] = 0.19; cover[np.nonzero(yr == 5)[0][:1]] = 0.205
    y = r.normal(0, 1, n)
    def oof(X):
        p = np.empty(n)
        for t in range(years):
            tr, te = yr != t, yr == t
            p[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30))).fit(X[tr], y[tr]).predict(X[te])
        return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), float(np.abs(p).max())
    fixed = SplineTransformer(n_knots=6, degree=3, knots=np.linspace(0, 1, 6)[:, None], extrapolation='linear').fit_transform(cover[:, None])
    quant = SplineTransformer(n_knots=6, degree=3, knots=np.quantile(cover, np.linspace(.05, .95, 6))[:, None], extrapolation='linear').fit_transform(cover[:, None])
    quant = quant[:, quant.std(0) >= 1e-3]
    return oof(fixed), oof(quant), float(fixed.std(0).min())


if __name__ == '__main__':
    b, a = referee(); print(f'1. referee: leftover vs |I-L|, |M-L| given track amounts {b[0]:+.3f} {b[1]:+.3f}; adding |I-M| {a[0]:+.3f} {a[1]:+.3f}')
    m1, m2 = misfit(); print(f'2. misfit: residual correlation across passes, linear comparator {m1:+.3f}; flexible comparator {m2:+.3f} (errors independent)')
    (f, fm), (q, qm), sd = dry_run(); print(f'3. dry run on noise: fixed knots R2 {f:+.3f}, largest |prediction| {fm:.1f} (smallest column sd {sd:.1e}); percentile knots R2 {q:+.4f}, largest |prediction| {qm:.2f}')
