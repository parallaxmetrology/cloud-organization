"""PROTOCOL_EMB3 (entry 39): (1) the 13 conventional organization metrics recomputed the way the literature does, on the
MODIS morning (Terra) cloud field over the whole scene rather than on the image brightness mask in 256-px windows;
(2) high-cloud share per box-day from the decoded GIBS cloud-top-height layer.
MODIS field: GIBS MODIS_Terra_Cloud_Fraction_Day (s23, 1050x700), decoded as s24. Mask = cloud fraction >= 0.5;
no-data pixels count as not cloudy for object metrics and are filled with the valid mean for spectral metrics; the
valid fraction is kept as a column. Same cloudmetrics calls as scene.window_metrics, applied to the whole field (spectra: mean of the left and right 700x700 squares, as cloudmetrics needs a square field).
High-cloud share: fraction of retrieved cloud-top-height pixels above 3 km (and above 5 km).
Writes out/convm_{orig,r1,n1}.csv. Usage: s104_conv_modis.py [orig r1 n1] [--test N]"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, time, numpy as np, pandas as pd, warnings
import multiprocessing as mp
warnings.filterwarnings('ignore'); sys.path.insert(0, 'scripts')
G = {}


def _init():
    import s24_modis_cf_test as S24  # noqa (decoder defined at import)
    G['dec_cf'] = S24.decode
    import s98_emb_test as E
    g = E._decoder(); G['cth_dec'] = g['decode']; G['cth_lut'] = g['lut'](g['binned_map'](E.LAYER_XML['cth']))
    if not hasattr(np, 'trapz'): np.trapz = np.trapezoid
    import cloudmetrics as cm; G['cm'] = cm
    import fast_props; fast_props.install()


def one(job):
    region, date = job; cm = G['cm']; r = {'date': date, 'region': region}
    p = f'data/modis_cf/{region}_Terra_{date}.png'
    try:
        cf = G['dec_cf'](p)
    except Exception:
        return r
    ok = np.isfinite(cf); r['m_valid'] = float(ok.mean())
    if ok.sum() < 1000: return r
    m = ((cf >= 0.5) & ok).astype(int); r['m_cf'] = float(cf[ok].mean()); r['m_mask_cf'] = float(m[ok].mean())
    def safe(f, *a, **k):
        try: return float(f(*a, **k))
        except Exception: return np.nan
    if m.sum() >= 10:
        r['m_iorg'] = safe(cm.mask.iorg_objects, m, periodic_domain=False)
        r['m_scai'] = safe(cm.mask.scai_objects, m, periodic_domain=False)
        r['m_cop'] = safe(cm.mask.cop_objects, m, periodic_domain=False)
        r['m_open_sky'] = safe(cm.mask.open_sky, m, summary_measure='mean', periodic_domain=False)
        r['m_num_obj'] = safe(cm.mask.num_objects, m, periodic_domain=False)
        r['m_mean_len'] = safe(cm.mask.mean_object_length_scale, m, periodic_domain=False)
        r['m_max_len'] = safe(cm.mask.max_object_length_scale, m, periodic_domain=False)
        r['m_mean_ecc'] = safe(cm.mask.mean_object_eccentricity, m, periodic_domain=False)
        r['m_orientation'] = safe(cm.mask.orientation, m)
        r['m_fractal_dim'] = safe(cm.mask.fractal_dimension, m)
    f = np.where(ok, cf, cf[ok].mean()); H, W = f.shape; sq = []
    for x0 in (0, W - H):   # cloudmetrics spectra need a square field: left and right squares, averaged
        g = f[:, x0:x0 + H]
        try:
            k1d, prad, pazi = cm.scalar.compute_spectra(g - g.mean(), window='Hann')
            sq.append((cm.scalar.spectral_slope(k1d, prad), cm.scalar.spectral_length_median(k1d, prad), cm.scalar.spectral_anisotropy(pazi)))
        except Exception:
            pass
    if sq: r['m_spec_slope'], r['m_spec_len_median'], r['m_spec_aniso'] = (float(np.mean(v)) for v in zip(*sq))
    q = f'data/markers/cth_{region}_Terra_{date}.png'
    if os.path.exists(q):
        h = G['cth_dec'](q, G['cth_lut']); hk = np.isfinite(h)
        if hk.sum() >= 50: r['high3_share'] = float((h[hk] > 3000).mean()); r['high5_share'] = float((h[hk] > 5000).mean())
    return r


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a in ('orig', 'r1', 'n1')]; test = int(sys.argv[sys.argv.index('--test') + 1]) if '--test' in sys.argv else 0
    for m in (args or ['orig', 'r1', 'n1']):
        M = pd.read_csv(f'out/microphys_{m}.csv', usecols=['date', 'region'])
        jobs = [(r.region, int(r.date)) for r in M.itertuples()][: test or None]
        t0 = time.time()
        with mp.get_context('spawn').Pool(10, initializer=_init) as p: R = pd.DataFrame(p.map(one, jobs, chunksize=8))
        print(m, len(R), 'seconds', round(time.time() - t0), 'nan share', R.isna().mean().round(3).to_dict(), flush=True)
        if not test: R.to_csv(f'out/convm_{m}.csv', index=False)
        else: print(R.describe().T[['mean', '50%']].round(3).to_string())
