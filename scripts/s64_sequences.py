"""EXPLORATORY (follows s61/s63): day-by-day sequences of runs where the leftover stays high.
Leftover = cancelling disagreement minus its leave-one-year-out prediction from Cs + 29 + calm glint (ridge 10), per satellite;
box-day value = mean of Terra and Aqua. Run = consecutive calendar days in one region with the box-day value at or above the
sample's 85th percentile. Low runs (at or below the 15th) are drawn as a contrast.
Usage: s64_sequences.py runs | maps | sheets
Writes out/s64_leftover.csv, out/s64_runs.csv, out/s64_runs.json, out/writeup_fig/seq_*.jpg."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
MODES = ('r1', 'n1')


def leftover():
    import s36_seek as S, s53_aq as A
    from s60_persist_ladder import WF, CG
    g0, _ = S.scenes('orig'); K = g0['K']; out = []
    for m in MODES:
        g, Xall = S.scenes(m); Wd = pd.read_csv(WF[m])[['date', 'region', 'speed10']]; per = {}
        for sat, tag in ((0, 't'), (1, 'a')):
            X = Xall[Xall.sat_aqua == sat].merge(Wd, on=['date', 'region'], how='left').reset_index(drop=True)
            X['ws'] = X.speed10; X['calm'] = 1 / (X.speed10 + 1)
            for gn in ('25', '40'): X[f'calm_g{gn}'] = X.calm * X[f'glint{gn}']; X[f'ws_g{gn}'] = X.ws * X[f'glint{gn}']
            y, yr = (2 * np.minimum(X.FP, X.FN)).values, X.year.values
            X['r'] = y - S._oof(X[g['B'] + A.EX + K + CG].values.astype(float), y, yr, A.R10)
            per[tag] = X[['date', 'region', 'year', 'fn', 'r', 'FP', 'FN', 'cimg', 'cfm', 'speed10']]
        P = per['t'].merge(per['a'], on=['date', 'region', 'year'], suffixes=('_t', '_a'))
        P['rb'] = (P.r_t + P.r_a) / 2; out.append(P.assign(mode=m))
    return pd.concat(out, ignore_index=True)


def runs(L):
    R = []
    for m in MODES:
        D = L[L['mode'] == m]; hi, lo = D.rb.quantile(0.85), D.rb.quantile(0.15)
        for reg, Z in D.groupby('region'):
            Z = Z.assign(t=pd.to_datetime(Z.date.astype(str))).sort_values('t')
            for kind, ok in (('high', Z.rb >= hi), ('low', Z.rb <= lo)):
                cur = []
                for (t, k, d, rb) in zip(Z.t, ok, Z.date, Z.rb):
                    if k and cur and (t - cur[-1][0]).days == 1: cur.append((t, d, rb)); continue
                    if len(cur) >= 3: R.append(dict(mode=m, region=reg, kind=kind, start=cur[0][1], end=cur[-1][1], n=len(cur), mean_rb=float(np.mean([c[2] for c in cur]))))
                    cur = [(t, d, rb)] if k else []
                if len(cur) >= 3: R.append(dict(mode=m, region=reg, kind=kind, start=cur[0][1], end=cur[-1][1], n=len(cur), mean_rb=float(np.mean([c[2] for c in cur]))))
    return pd.DataFrame(R)


def pick(R):
    out = []
    for m in MODES:
        for kind, k in (('high', 4), ('low', 1)):
            Q = R[(R['mode'] == m) & (R.kind == kind)].assign(score=lambda q: q.n * q.mean_rb.abs()).sort_values('score', ascending=False)
            seen = set()
            for r in Q.itertuples():
                if r.region in seen: continue
                seen.add(r.region); out.append(r._asdict())
                if len(seen) == k: break
    return pd.DataFrame(out)


def window(L, r):
    t0, t1 = pd.Timestamp(str(r['start'])) - pd.Timedelta(days=1), pd.Timestamp(str(r['end'])) + pd.Timedelta(days=1)
    t1 = min(t1, t0 + pd.Timedelta(days=8))
    D = L[(L['mode'] == r['mode']) & (L.region == r['region'])].assign(t=lambda d: pd.to_datetime(d.date.astype(str)))
    return D[(D.t >= t0) & (D.t <= t1)].sort_values('t')


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'runs':
        L = leftover(); L.to_csv('out/s64_leftover.csv', index=False)
        R = runs(L); R.to_csv('out/s64_runs.csv', index=False)
        print(R.groupby(['mode', 'kind']).n.describe()); print(pick(R).to_string())
    elif stage == 'maps':
        import s56_persistent as S6
        L = pd.read_csv('out/s64_leftover.csv'); R = pd.read_csv('out/s64_runs.csv'); Pk = pick(R)
        jobs = []
        for r in Pk.to_dict('records'):
            jobs += [(x['mode'], x['region'], x['date'], x['fn_t'], x['fn_a']) for x in window(L, r).to_dict('records')]
        with mp.get_context('spawn').Pool(10) as p: res = p.map(S6.make_map, jobs)
        print(len(jobs), 'maps', sum(str(x).startswith('error') for x in res), 'errors')
    elif stage == 'sheets':
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        from s57_persist_contact import overlay
        L = pd.read_csv('out/s64_leftover.csv'); R = pd.read_csv('out/s64_runs.csv'); Pk = pick(R)
        for r in Pk.to_dict('records'):
            W = window(L, r); n = len(W)
            fig, ax = plt.subplots(n, 2, figsize=(10, 2.3 * n))
            for i, x in enumerate(W.to_dict('records')):
                z = np.load(f"out/persist_maps/{x['mode']}_{x['region']}_{x['date']}.npz")
                inrun = r['start'] <= x['date'] <= r['end']
                for j, (s, fn, rv) in enumerate((('Terra', x['fn_t'], x['r_t']), ('Aqua', x['fn_a'], x['r_a']))):
                    a_ = ax[i, j]; a_.imshow(overlay(fn, x['mode'], z['ci_' + s].astype(float), z['cf_' + s].astype(float)))
                    a_.set_xticks([]); a_.set_yticks([])
                    a_.set_title(f"{x['date']} {s}  leftover {rv:+.3f}  FP {x['FP_' + s[0].lower()]:.2f} FN {x['FN_' + s[0].lower()]:.2f}  wind {x['speed10_t']:.1f}" + ('  [run]' if inrun else ''), fontsize=7, loc='left')
            fig.suptitle(f"{r['mode']} {r['region']} {r['kind']} run {r['start']}-{r['end']}   red: image cloud, MODIS clear   blue: MODIS cloud, image clear", fontsize=8, y=1.0)
            out = f"out/writeup_fig/seq_{r['kind']}_{r['mode']}_{r['region']}_{r['start']}.jpg"
            fig.savefig(out, dpi=80, bbox_inches='tight', pil_kwargs={'quality': 78}); plt.close(fig); print(out)
    elif stage == 'describe':
        import scene, glint, regions_n1 as N
        BOX = {'Region1': (-61, -40, 10, 24), 'Region2': (159, 180, 8, 22), 'Region3': (-135, -114, -15, -1)}; BOX.update(N.BOX)
        IMG = {'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}
        L = pd.read_csv('out/s64_leftover.csv'); R = pd.read_csv('out/s64_runs.csv'); Pk = pick(R); rows = []
        blk = lambda x: x.reshape(700, 2, 1050, 2).mean(axis=(1, 3))
        for r in Pk.to_dict('records'):
            for x in window(L, r).to_dict('records'):
                z = np.load(f"out/persist_maps/{x['mode']}_{x['region']}_{x['date']}.npz")
                for s, fn in (('Terra', x['fn_t']), ('Aqua', x['fn_a'])):
                    g = scene.load_gray(f"{IMG[x['mode']]}/{fn.replace('/', '__')}")
                    ga = blk(np.nan_to_num(glint.glint_angle(~scene.gap_mask(g), BOX[x['region']], s, x['date'])[0], nan=999.0))
                    d = z['ci_' + s].astype(float) - z['cf_' + s].astype(float); ok = np.isfinite(d); fp = np.where(ok, np.maximum(d, 0), 0)
                    rows.append(dict(run=f"{r['kind']} {r['mode']} {r['region']} {r['start']}", kind=r['kind'], inrun=bool(r['start'] <= x['date'] <= r['end']), date=x['date'], sat=s,
                                     wind=x['speed10_t'], fp=float(fp[ok].mean()), fp_g40_share=float(fp[ok & (ga < 40)].sum() / max(fp[ok].sum(), 1e-9)), area_g40=float((ok & (ga < 40)).sum() / ok.sum())))
        D = pd.DataFrame(rows); D.to_csv('out/s64_run_days.csv', index=False)
        T = D.groupby(['run', 'inrun'])[['wind', 'fp', 'fp_g40_share', 'area_g40']].mean().round(3); print(T.to_string())
        # chance: runs of >= 3 above the 85th percentile when box-day values are shuffled within region-year
        rng = np.random.default_rng(20261101); obs = R[R.kind == 'high'].groupby('mode').size().to_dict(); null = {m: [] for m in MODES}
        for i in range(200):
            Lp = L.copy(); Lp['rb'] = Lp.groupby(['mode', 'region', 'year']).rb.transform(lambda v: rng.permutation(v.values))
            Rp = runs(Lp)
            for m in MODES: null[m].append(int(((Rp['mode'] == m) & (Rp.kind == 'high')).sum()) if len(Rp) else 0)
        out = {'per_run': {f'{a}|{b}': v for (a, b), v in T.to_dict('index').items()},
               'high_runs_observed': obs, 'high_runs_shuffled_mean': {m: float(np.mean(null[m])) for m in MODES}, 'high_runs_shuffled_q99': {m: float(np.quantile(null[m], 0.99)) for m in MODES}}
        json.dump(out, open('out/s64_runs.json', 'w'), indent=1); print({k: v for k, v in out.items() if k != 'per_run'})
