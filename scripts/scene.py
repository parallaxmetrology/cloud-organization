"""Scene representation shared by all later steps (declared 2026-10-29, before outcomes).

Image: the labelers' 2100 x 1400 JPEG (~1.1 km/px), PIL 'L' grey, float64.
valid:  swath gap = connected regions of pixel < 3 larger than 20,000 px (dark ocean
        JPEG specks are excluded); valid = not gap, eroded 8 px.
cloud:  local-excess mask robust to smooth sun glint:
        gap pixels filled by normalized Gaussian fill from valid pixels (sigma 40 px),
        bg = 10th-percentile filter, 151 px window (computed on a 1/4 grid);
        cloud = valid & (g - bg > 30).
Windows: non-overlapping W x W grid with origin offset (oy, ox); keep fully valid
         windows; if more than NMAX, keep NMAX evenly spaced in raster order.
Scene reading: median over windows of each kernel coordinate (and of each
               window-level comparator metric).
"""
import importlib.util, warnings
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, percentile_filter, zoom, label, gaussian_filter

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('kernel', ROOT / 'vendor/kernel_1.0.0/kernel.py')
kernel = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(kernel)
COORDS = list(kernel.COORDINATES)
NMAX = 16


def load_gray(path):
    return np.asarray(Image.open(path).convert('L'), np.float64)


def gap_mask(g):
    lab, n = label(g < 3)
    if n == 0:
        return np.zeros(g.shape, bool)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    return np.isin(lab, np.nonzero(sizes > 20000)[0])


def valid_mask(g):
    return binary_erosion(~gap_mask(g), iterations=8)


def cloud_mask(g, valid):
    vs = valid[::4, ::4].astype(float); small = g[::4, ::4] * vs
    fill = gaussian_filter(small, 10) / np.maximum(gaussian_filter(vs, 10), 1e-6)
    small = np.where(vs > 0, small, fill)
    bg = percentile_filter(small, 10, size=151 // 4)
    bg = zoom(bg, (g.shape[0] / small.shape[0], g.shape[1] / small.shape[1]), order=1)[:g.shape[0], :g.shape[1]]
    return valid & ((g - bg) > 30)


def windows(valid, W, oy=0, ox=0):
    H, Wd = valid.shape
    ii = np.pad(np.cumsum(np.cumsum(~valid, 0), 1), ((1, 0), (1, 0)))
    out = []
    for y in range(oy, H - W + 1, W):
        for x in range(ox, Wd - W + 1, W):
            if ii[y + W, x + W] - ii[y, x + W] - ii[y + W, x] + ii[y, x] == 0:
                out.append((y, x))
    if len(out) > NMAX:
        idx = np.round(np.linspace(0, len(out) - 1, NMAX)).astype(int)
        out = [out[i] for i in idx]
    return out


def kernel_reading(win):
    r = kernel.measure(win)
    return [r['fields'][c]['value'] if r['fields'][c]['valid'] else np.nan for c in COORDS]


# ---------- comparator: conventional + expert organization metrics ----------
if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid  # cloudmetrics 0.3.0 predates NumPy 2.4; same function, renamed
import cloudmetrics as cm
import fast_props; fast_props.install()  # amendment A1: speed only, verified equal (s12)

WIN_METRICS = ['cf_w', 'iorg', 'scai', 'cop', 'open_sky', 'num_obj', 'mean_len', 'max_len',
               'mean_ecc', 'orientation', 'fractal_dim', 'spec_slope', 'spec_aniso', 'spec_len_median']


def window_metrics(win, cwin):
    m = cwin.astype(int)
    out = dict(cf_w=float(m.mean()))
    def safe(f, *a, **k):
        try:
            v = f(*a, **k); return float(v)
        except Exception:
            return np.nan
    if m.sum() < 10:
        out.update({k: np.nan for k in WIN_METRICS if k != 'cf_w'}); return out
    out['iorg'] = safe(cm.mask.iorg_objects, m, periodic_domain=False)
    out['scai'] = safe(cm.mask.scai_objects, m, periodic_domain=False)
    out['cop'] = safe(cm.mask.cop_objects, m, periodic_domain=False)
    out['open_sky'] = safe(cm.mask.open_sky, m, summary_measure='mean', periodic_domain=False)
    out['num_obj'] = safe(cm.mask.num_objects, m, periodic_domain=False)
    out['mean_len'] = safe(cm.mask.mean_object_length_scale, m, periodic_domain=False)
    out['max_len'] = safe(cm.mask.max_object_length_scale, m, periodic_domain=False)
    out['mean_ecc'] = safe(cm.mask.mean_object_eccentricity, m, periodic_domain=False)
    out['orientation'] = safe(cm.mask.orientation, m)
    out['fractal_dim'] = safe(cm.mask.fractal_dimension, m)
    try:
        k1d, prad, pazi = cm.scalar.compute_spectra(win - win.mean(), window='Hann')
        out['spec_slope'] = float(cm.scalar.spectral_slope(k1d, prad))
        out['spec_len_median'] = float(cm.scalar.spectral_length_median(k1d, prad))
        out['spec_aniso'] = float(cm.scalar.spectral_anisotropy(pazi))
    except Exception:
        out['spec_slope'] = out['spec_len_median'] = out['spec_aniso'] = np.nan
    return out


def tile_stats(g, valid, cmask):
    v = g[valid]
    q = np.percentile(v, [10, 25, 50, 75, 90])
    gm = gap_mask(g); gy, gx = np.nonzero(gm)
    return dict(cf_tile=float(cmask[valid].mean()), g_mean=float(v.mean()), g_sd=float(v.std()),
                g_p10=q[0], g_p25=q[1], g_p50=q[2], g_p75=q[3], g_p90=q[4],
                cloud_bright=float(g[cmask].mean()) if cmask.any() else np.nan,
                gap_frac=float(gm.mean()), gap_x=float(gx.mean() / g.shape[1]) if len(gx) else 0.5)


def read_scene(g, W, oy=0, ox=0, with_kernel=True):
    valid = valid_mask(g); cmask = cloud_mask(g, valid)
    ws = windows(valid, W, oy, ox)
    out = tile_stats(g, valid, cmask); out['n_windows'] = len(ws)
    if not ws:
        return out
    wm = [window_metrics(g[y:y + W, x:x + W], cmask[y:y + W, x:x + W]) for y, x in ws]
    for k in WIN_METRICS:
        out[k] = float(np.nanmedian([d[k] for d in wm])) if np.isfinite([d[k] for d in wm]).any() else np.nan
    if with_kernel:
        K = np.array([kernel_reading(g[y:y + W, x:x + W]) for y, x in ws])
        for j, c in enumerate(COORDS):
            col = K[:, j]
            out['k_' + c] = float(np.nanmedian(col)) if np.isfinite(col).any() else np.nan
    return out
