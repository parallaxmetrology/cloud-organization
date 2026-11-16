"""VM prep (products only, no kernel): per-pass MODIS-VIIRS disagreement on near-coincident pixels.
Per pixel of the 1050x700 box grid: cloudy = opaque pixel in the Cloud_Top_Height_Day snapshot (alpha > 0); time = start
of the CMR day granule whose footprint covers it (granules within 3 h of the expected Aqua pass); pixels covered by two
granules of one product with different times are excluded. Blocks of 5 x 5 grid pixels (about 11 km); a block counts when
all 25 pixels are covered by both products. Coverage is eroded by 10 pixels (footprint polygons are approximate). dt of a block = mean |t_M - t_V|.
Per pass: near-coincident (dt <= 10 min) block covers fM, fV, M_only, V_only, D_cancel_VM = 2 min(M_only, V_only),
near-coincident common fraction, mean dt, Aqua glint-angle area fractions (< 25, < 40 deg, glint.py); the same for 20-40 min blocks (VM4 contrast); D_cancel sums by dt bin (VM4).
Writes out/vm_outcome.csv. Usage: s44_vm_outcome.py [n]   (n = first n passes, for checks)"""
import os, sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import multiprocessing as mp
sys.path.insert(0, 'scripts')
BIN = [0, 5, 10, 20, 40, 1e9]
H, W, B = 700, 1050, 5


def grid(box):
    lo0, lo1, la0, la1 = box
    lon = lo0 + (np.arange(W) + 0.5) * (lo1 - lo0) / W; lat = la1 - (np.arange(H) + 0.5) * (la1 - la0) / H
    LO, LA = np.meshgrid(lon, lat)
    return np.c_[LO.ravel(), LA.ravel()]


def poly_mask(pts, ring, centre):
    from matplotlib.path import Path
    v = np.array(ring.split(), float).reshape(-1, 2)[:, ::-1]   # (lon, lat)
    v[:, 0] = (v[:, 0] - centre + 180) % 360 - 180 + centre   # unwrap longitudes around the box centre (dateline)
    return Path(v).contains_points(pts).reshape(H, W)


def time_map(grans, pts, centre, expect):
    T = np.full((H, W), np.nan); amb = np.zeros((H, W), bool)
    for g in grans:
        t = pd.Timestamp(g['start']).tz_localize(None)
        if abs((t - expect).total_seconds()) > 3 * 3600 or not g['polygons']: continue
        m = np.zeros((H, W), bool)
        for poly in g['polygons']: m |= poly_mask(pts, poly[0], centre)
        tm = (t - expect).total_seconds() / 60
        clash = m & np.isfinite(T) & (np.abs(T - tm) > 1); amb |= clash
        T = np.where(m & ~np.isfinite(T), tm, T)
    T[amb] = np.nan
    return T


def cloud(p):
    from PIL import Image
    return np.array(Image.open(p).convert('RGBA'))[..., 3] > 0


def blk(x): return x[:H // B * B, :W // B * B].reshape(H // B, B, W // B, B)


def stats_on(sel, fM, fV):
    if sel.sum() == 0: return dict(n=0)
    a, b = fM[sel], fV[sel]
    mo, vo = float(np.maximum(a - b, 0).mean()), float(np.maximum(b - a, 0).mean())
    return dict(n=int(sel.sum()), fM=float(a.mean()), fV=float(b.mean()), M_only=mo, V_only=vo, D_cancel=2 * min(mo, vo))


def one(r):
    import passtime, regions_n1 as N
    N.install()
    from s43_fetch_vm import BOX
    out = dict(sample=r['sample'], region=r['region'], season=r['season'], date=r['date'], fn=r['fn'])
    try:
        rec = json.load(open(f"data/vm/cmr/{r['region']}_{r['date']}.json"))
        box = BOX[r['region']]; centre = (box[0] + box[1]) / 2; pts = grid(box)
        expect = passtime.pass_utc(r['date'], r['region'], 'Aqua')
        TM, TV = time_map(rec['M'], pts, centre, expect), time_map(rec['V'], pts, centre, expect)
        cM, cV = cloud(f"data/vm/masks/{r['region']}_{r['date']}_M.png"), cloud(f"data/vm/masks/{r['region']}_{r['date']}_V.png")
        from scipy.ndimage import binary_erosion
        cov = binary_erosion(np.isfinite(TM) & np.isfinite(TV), iterations=10)   # footprints are approximate: trim ~20 km off every edge
        full = blk(cov).all(axis=(1, 3))
        dtb = np.abs(np.nanmean(blk(np.where(cov, TM - TV, np.nan)), axis=(1, 3)))
        fM, fV = blk(cM.astype(float)).mean(axis=(1, 3)), blk(cV.astype(float)).mean(axis=(1, 3))
        nb = full.size
        import scene, glint
        g = scene.load_gray(f"{r['img_dir']}/{r['fn'].replace('/', '__')}")
        ga, _, _ = glint.glint_angle(~scene.gap_mask(g), box, 'Aqua', r['date'])
        h2 = lambda x: x.reshape(H, 2, W, 2).mean(axis=(1, 3))
        g25 = blk(h2((ga < 25).astype(float))).mean(axis=(1, 3)) if np.isfinite(ga).any() else None
        g40 = blk(h2((ga < 40).astype(float))).mean(axis=(1, 3)) if np.isfinite(ga).any() else None
        out['common_frac'] = float(full.mean()); out['tM_offset_min'] = float(np.nanmedian(TM)) if np.isfinite(TM).any() else np.nan
        near = full & (dtb <= 10); far = full & (dtb > 20) & (dtb <= 40)
        for tag, sel in (('', near), ('far_', far)):
            s = stats_on(sel, fM, fV)
            out[f'{tag}frac'] = s['n'] / nb
            if s['n']:
                for k in ('fM', 'fV', 'M_only', 'V_only', 'D_cancel'): out[f'{tag}{k}'] = s[k]
                out[f'{tag}dt'] = float(dtb[sel].mean())
                out[f'{tag}glint25'] = float(g25[sel].mean()) if g25 is not None else np.nan
                out[f'{tag}glint40'] = float(g40[sel].mean()) if g40 is not None else np.nan
        for i in range(len(BIN) - 1):
            sel = full & (dtb >= BIN[i]) & (dtb < BIN[i + 1]); s = stats_on(sel, fM, fV)
            out[f'bin{i}_n'] = s['n']
            if s['n']: out[f'bin{i}_D_cancel'] = s['D_cancel']; out[f'bin{i}_absdiff'] = abs(s['fM'] - s['fV'])
    except Exception as e:
        out['error'] = str(e)[:120]
    return out


if __name__ == '__main__':
    P = pd.read_csv('data/vm/PASSES.csv')
    P = P[[os.path.exists(f"data/vm/cmr/{r.region}_{r.date}.json") and os.path.exists(f"data/vm/masks/{r.region}_{r.date}_V.png") for r in P.itertuples()]]
    if len(sys.argv) > 1: P = P.head(int(sys.argv[1]))
    with mp.get_context('spawn').Pool(10) as pool:
        T = pd.DataFrame(pool.map(one, P.to_dict('records'), chunksize=4))
    T.to_csv('out/vm_outcome.csv' if len(sys.argv) == 1 else 'out/vm_outcome_check.csv', index=False)
    print('passes', len(T), 'errors', int(T['error'].notna().sum()) if 'error' in T else 0, flush=True)
