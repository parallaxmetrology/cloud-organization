"""EMB4 (DRAFT_PROTOCOL_EMB4.md -> PROTOCOL_EMB4.json at freezing): a cloud-trained embedding (convml-tt, Denby 2020)
and a satellite-trained embedding with its web-trained twin (DINOv3 ViT-L/16), on the P1 rows of entries 38-39.
New code, 2026-11-15, derived from from_original/scripts/s105_emb3_test.py. Rows, comparator, control blocks, ridge
model, leave-one-year-out and year-block bootstrap come from the ORIGINAL project's own modules, imported in place and
read only (s105 build with amendment A1 splines; s36_seek ridge and out-of-fold code). This script changes directory to
the original project because those modules use relative paths; every file it writes goes to THIS folder's out/.
Usage (original project's Python): s109_emb4_test.py p1|p2 dry|run
  p1: the convml-tt arms (E3, E3b) and readings R16 to R19.  p2: the DINOv3 arms (E4, E5) and readings R20 to R23.
      The split was made 2026-11-15 after the rev-2 draft was hashed (DRAFT_PROTOCOL_EMB4_rev2.sha256) so that part 1
      could run while the DINOv3 embeddings were still being computed. Rows, seed, model and reading rules are the
      same in both parts; part 2 checks that its row restriction equals part 1's.
  dry: outcomes replaced by standard-normal noise, 12 draws
  run: frozen test, 500 draws
Writes out/s109_emb4_{part}.json (or _dry), out/s109_log_{part}.txt (or _dry)."""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.dont_write_bytecode = True                      # no __pycache__ writes into the original project
ORIG = '/Volumes/Temp_flex/cloud-organization'
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE = [a for a in sys.argv[1:] if a in ('dry', 'run')][0] if any(a in ('dry', 'run') for a in sys.argv[1:]) else 'run'
DRY = STAGE == 'dry'; SEED = 20261115; NB = 12 if DRY else 500
PART = [a for a in sys.argv[1:] if a in ('p1', 'p2')][0]      # required
os.chdir(ORIG); sys.path.insert(0, f'{ORIG}/scripts')
import json, time, warnings, numpy as np, pandas as pd
import multiprocessing as mp
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore')
_argv = sys.argv; sys.argv = ['s105', 'a1']        # original modules read their stage from argv at import; a1 = amended splines
import s36_seek as S
import s105_emb3_test as T3
sys.argv = _argv
G = {}
NEW = {'E3': ('emb3', 13), 'E3b': ('emb3b', 4), 'E4': ('emb4', 4), 'E5': ('emb5', 4)}   # arm: (file tag, minimum valid tiles)
# minimum valid tiles: 4 of 24 for the 350-px tiling (as E and E2); 13 of 77 for the 180-px tiling (the same share, rounded up)
ALL = ['C0', 'CONV', 'CONVM', 'GEOM', 'SPL', 'MP3', 'HIGH']
B = ['C0', 'CONV']
ARMS = {'C0': ['C0'], 'B': B, 'M': ['C0', 'CONVM'], 'ALL': ALL,
        'B_E': B + ['E'], 'B_E3': B + ['E3'], 'B_E3b': B + ['E3b'], 'B_E4': B + ['E4'], 'B_E5': B + ['E5'],
        'B_E_E3': B + ['E', 'E3'], 'B_E_E3b': B + ['E', 'E3b'], 'B_E_E4': B + ['E', 'E4'], 'B_E_E5': B + ['E', 'E5'], 'B_E4_E5': B + ['E4', 'E5'],
        'C0_E3': ['C0', 'E3'], 'M_E3': ['C0', 'CONVM', 'E3'],
        'ALL_E': ALL + ['E'], 'ALL_E3': ALL + ['E3'], 'ALL_E4': ALL + ['E4'], 'ALL_E5': ALL + ['E5'], 'ALL_E_E3': ALL + ['E', 'E3'], 'ALL_E_E4': ALL + ['E', 'E4']}
GDEF = {  # readings
        'g_E3_over_CONV': ('B_E3', 'B'), 'g_E_over_CONV_E3': ('B_E_E3', 'B_E3'), 'g_E3_over_CONV_E': ('B_E_E3', 'B_E'), 'g_E3_over_ALL': ('ALL_E3', 'ALL'),
        'g_E4_over_CONV': ('B_E4', 'B'), 'g_E4_over_CONV_E5': ('B_E4_E5', 'B_E5'), 'g_E5_over_CONV_E4': ('B_E4_E5', 'B_E4'), 'g_E4_over_ALL': ('ALL_E4', 'ALL'),
        # reported without a reading
        'g_E_over_CONV': ('B_E', 'B'), 'g_E_over_ALL': ('ALL_E', 'ALL'), 'g_E5_over_CONV': ('B_E5', 'B'), 'g_E5_over_ALL': ('ALL_E5', 'ALL'),
        'g_E3_over_C0': ('C0_E3', 'C0'), 'g_E3_over_CONVM': ('M_E3', 'M'),
        'g_E3b_over_CONV': ('B_E3b', 'B'), 'g_E_over_CONV_E3b': ('B_E_E3b', 'B_E3b'), 'g_E3b_over_CONV_E': ('B_E_E3b', 'B_E'),
        'g_E_over_ALL_E3': ('ALL_E_E3', 'ALL_E3'), 'g_E3_over_ALL_E': ('ALL_E_E3', 'ALL_E'),
        'g_E_over_CONV_E4': ('B_E_E4', 'B_E4'), 'g_E4_over_CONV_E': ('B_E_E4', 'B_E'), 'g_E_over_CONV_E5': ('B_E_E5', 'B_E5'), 'g_E5_over_CONV_E': ('B_E_E5', 'B_E'),
        'g_E_over_ALL_E4': ('ALL_E_E4', 'ALL_E4'), 'g_E4_over_ALL_E': ('ALL_E_E4', 'ALL_E')}
SUB_ARMS = {'B': B, 'B_E': B + ['E'], 'B_E3': B + ['E3'], 'B_E4': B + ['E4']}
SUB_GDEF = {'g_E_over_CONV': ('B_E', 'B'), 'g_E3_over_CONV': ('B_E3', 'B'), 'g_E4_over_CONV': ('B_E4', 'B')}
P2 = {'E4', 'E5'}                                   # the split: part 1 holds every quantity with no DINOv3 block, part 2 every quantity with one
def _part(arms, gdef):
    has = lambda g: bool(P2 & (set(arms[gdef[g][0]]) | set(arms[gdef[g][1]])))
    gd = {g: v for g, v in gdef.items() if has(g) == (PART == 'p2')}
    return {a: arms[a] for a in arms if any(a in v for v in gd.values())}, gd
ARMS, GDEF = _part(ARMS, GDEF); SUB_ARMS, SUB_GDEF = _part(SUB_ARMS, SUB_GDEF)
ROWS_BY = ['E3', 'E3b'] if PART == 'p1' else list(NEW)    # arms whose valid-tile counts restrict the rows
if PART == 'p1': NEW = {k: NEW[k] for k in ('E3', 'E3b')}


def load(tag, m):
    e = np.load(f'{HERE}/out/{tag}_{m}.npz')
    return pd.DataFrame(e['med'], index=e['fn']), pd.Series(e['n_tiles'], index=e['fn'])


def build():
    T = T3.build(); out = {}; info = {}; raw = {}
    pcs = {}
    for arm, (tag, nmin) in NEW.items():   # components fitted, without the outcome, on sample A Terra scenes with enough valid tiles
        M, nt = load(tag, 'orig'); sel = (nt >= nmin).values
        pcs[arm] = PCA(min(29, M.shape[1]), random_state=0).fit(M.values[sel])
    for m in ('orig', 'r1', 'n1'):
        b, y, yr, arms, gd, X = T[f'P1_{m}']
        L = {arm: load(tag, m) for arm, (tag, nmin) in NEW.items()}
        okd = {arm: X.fn_img.map(L[arm][1]).fillna(0).ge(NEW[arm][1]).values for arm in ROWS_BY}
        ok = okd['E3'] & okd['E3b']                   # part 1's rows
        info[m] = {'rows_entry39': int(len(X)), 'rows_emb4': int(ok.sum())}
        for arm in ROWS_BY: assert not (ok & ~okd[arm]).any(), f'{arm} lacks tiles on part-1 rows ({m})'   # part 2: same rows as part 1
        X = X[ok].reset_index(drop=True); bl = {k: v[ok] for k, v in b.items()}; y = y[ok]; yr = yr[ok]
        for arm in NEW:
            Z = L[arm][0].loc[X.fn_img].values; bl[arm] = pcs[arm].transform(Z); raw[(m, arm)] = Z
        out[f'P1_{m}'] = (bl, y, yr, ARMS, GDEF, X)
        sh = ((X.high3_share <= T3.THRESH['high3_max']) & (X.ice_t <= T3.THRESH['ice_max'])).values   # entry 39 thresholds, unchanged
        for nm, s in (('SHALLOW', sh), ('DEEP', ~sh)):
            out[f'{nm}_{m}'] = ({k: v[s] for k, v in bl.items()}, y[s], yr[s], SUB_ARMS, SUB_GDEF, X[s].reset_index(drop=True))
    return out, info, raw


def r2oof(Z, y, yr, s): return S._r2(y[s], S._oof(Z[s], y[s], yr[s], S.ridge))


def gains(key, s=None):
    blocks, y, yr, arms, gdef = G[key]
    if s is None: s = np.arange(len(y))
    R = {a: r2oof(np.hstack([blocks[b] for b in bl]), y, yr, s) for a, bl in arms.items()}
    return {g: R[a] - R[b] for g, (a, b) in gdef.items()} | {'R2_' + a: v for a, v in R.items()}


def _boot(args):
    i, key = args; yr = G[key][2]
    rng = np.random.default_rng(SEED + 10000 * G['keys'].index(key) + i); Y = np.unique(yr)
    return key, gains(key, np.concatenate([np.nonzero(yr == t)[0] for t in rng.choice(Y, len(Y))]))


def _init(d): G.update(d)


def all_dims(T, raw):
    """Point only: each new arm with all of its dimensions in place of 29 components, beyond comparator and image-mask metrics."""
    out = {}; mine = [a for a in NEW if (a in P2) == (PART == 'p2')]
    for m in ('orig', 'r1', 'n1'):
        b, y, yr, *_ = T[f'P1_{m}']; base = np.hstack([b['C0'], b['CONV']]); s = np.arange(len(y)); r0 = r2oof(base, y, yr, s)
        out[m] = {f'g_{arm}_alldims_over_CONV': r2oof(np.hstack([base, raw[(m, arm)]]), y, yr, s) - r0 for arm in mine} | {f'dims_{arm}': int(raw[(m, arm)].shape[1]) for arm in mine}
    return out


if __name__ == '__main__':
    t0 = time.time(); T, info, raw = build(); SUF = '_dry' if DRY else ''
    sys.argv = _argv                                # the original build() leaves sys.argv changed; spawned workers re-read it
    log = open(f'{HERE}/out/s109_log_{PART}{SUF}.txt', 'w')
    def say(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
    say('part', PART, 'stage', STAGE, 'draws', NB, 'seed', SEED); say('rows', info)
    shared = {'keys': list(T)}
    for k, (b, y, yr, arms, gd, X) in T.items():
        if DRY: y = np.random.default_rng(len(k) + 11).normal(size=len(y))
        shared[k] = (b, y, yr, arms, gd)
        say('rows', k, len(y), 'years', len(np.unique(yr)), 'blocks', {n: v.shape[1] for n, v in b.items()}, 'nan share', {n: round(float(np.isnan(v).mean()), 3) for n, v in b.items()})
    G.update(shared)
    with mp.get_context('spawn').Pool(10, initializer=_init, initargs=(shared,)) as pool:
        pts = dict(zip(T, pool.map(gains, list(T))))
        bd = pool.map(_boot, [(i, k) for k in T for i in range(NB)], chunksize=1)
    res = {}
    for k in T:
        Bd = pd.DataFrame([g for kk, g in bd if kk == k]); p = pts[k]
        res[k] = {'n': int(len(T[k][1])), 'point': p, 'ci95': {g: [float(Bd[g].quantile(.025)), float(Bd[g].quantile(.975))] for g in T[k][4]}}
        res[k]['bounded'] = {g: bool(p[g] > 0 and res[k]['ci95'][g][0] > 0) for g in T[k][4]}
        say(k, {g: f"{p[g]:+.4f} [{res[k]['ci95'][g][0]:+.4f},{res[k]['ci95'][g][1]:+.4f}]{'*' if res[k]['bounded'][g] else ''}" for g in T[k][4]})
    nb = lambda g: sum(res[f'P1_{m}']['bounded'][g] for m in ('orig', 'r1', 'n1'))
    rd = lambda g, yes, no: None if g not in GDEF else (yes if nb(g) >= 2 else no)      # None: the other part's reading
    read = {'R16_DOMAIN_MODEL': rd('g_E3_over_CONV', 'DOMAIN_MODEL_BEYOND_METRICS', 'DOMAIN_MODEL_NOT_BEYOND_METRICS'),
            'R17_GENERAL_BEYOND_DOMAIN (primary)': rd('g_E_over_CONV_E3', 'GENERAL_ADDS_BEYOND_DOMAIN', 'GENERAL_NOT_BEYOND_DOMAIN'),
            'R18_DOMAIN_BEYOND_GENERAL': rd('g_E3_over_CONV_E', 'DOMAIN_ADDS_BEYOND_GENERAL', 'DOMAIN_NOT_BEYOND_GENERAL'),
            'R19_DOMAIN_ALL': rd('g_E3_over_ALL', 'DOMAIN_SURVIVES_ALL_CONTROLS', 'DOMAIN_NOT_BEYOND_ALL_CONTROLS'),
            'R20_SATELLITE_MODEL': rd('g_E4_over_CONV', 'SATELLITE_MODEL_BEYOND_METRICS', 'SATELLITE_MODEL_NOT_BEYOND_METRICS'),
            'R21_SATELLITE_BEYOND_WEB_TWIN': rd('g_E4_over_CONV_E5', 'SATELLITE_ADDS_BEYOND_WEB_TWIN', 'SATELLITE_NOT_BEYOND_WEB_TWIN'),
            'R22_WEB_TWIN_BEYOND_SATELLITE': rd('g_E5_over_CONV_E4', 'WEB_TWIN_ADDS_BEYOND_SATELLITE', 'WEB_TWIN_NOT_BEYOND_SATELLITE'),
            'R23_SATELLITE_ALL': rd('g_E4_over_ALL', 'SATELLITE_SURVIVES_ALL_CONTROLS', 'SATELLITE_NOT_BEYOND_ALL_CONTROLS')}
    read = {k: v for k, v in read.items() if v is not None}
    say('READINGS', read)
    out = {'part': PART, 'stage': STAGE, 'seed': SEED, 'rows': info, 'tasks': res, 'readings': read, 'thresholds': T3.THRESH}
    if not DRY:
        out['secondary_all_dims'] = all_dims(T, raw); say('all dims', out['secondary_all_dims'])
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open(f'{HERE}/out/s109_emb4_{PART}{SUF}.json', 'w'), indent=1, default=float)
