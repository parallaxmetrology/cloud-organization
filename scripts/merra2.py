"""MERRA-2 meteorology at the Terra pass (PROTOCOL_MET.json). Fetch via NASA cloud OPeNDAP (Earthdata token),
cut to the region box on the server, cache per (product, region, UTC day) as npz. Features are box means over
grid points inside the box. No MERRA-2 cloud variables are used."""
import os, time, urllib.request, numpy as np, pandas as pd

raw = open('secrets/earthdata_token.txt').read().strip()
TOK = raw.split('=', 1)[1].strip() if raw.lower().startswith('earthdata_token=') else raw
COLL = {'slv': ('C1276812863-GES_DISC', 'M2T1NXSLV', 'tavg1_2d_slv_Nx'), 'np': ('C1276812879-GES_DISC', 'M2I3NPASM', 'inst3_3d_asm_Np')}
VARS = {'slv': ['TS', 'T2M', 'T2MDEW', 'QV2M', 'PS', 'T850', 'OMEGA500', 'TQV', 'U10M', 'V10M', 'PBLTOP'],
        'np': ['T', 'RH', 'QV', 'OMEGA', 'H']}
LEV700 = 12   # M2I3NPASM lev index of 700 hPa (checked)
# MERRA-2 grid: lat -90 + 0.5 i, lon -180 + 0.625 j; index ranges of grid points inside each box
IDX = {'Region1': ((200, 228), (191, 208)), 'Region2': ((196, 224), (543, 575)), 'Region3': ((150, 178), (72, 105))}
OUT = 'data/merra2'


class _Keep(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, hdrs, newurl):
        n = super().redirect_request(req, fp, code, msg, hdrs, newurl)
        if n is not None: n.add_unredirected_header('Authorization', 'Bearer ' + TOK)
        return n


OPENER = urllib.request.build_opener(_Keep)


def streams(day):
    y = day.year
    return ['300'] if y <= 2010 else ['400', '401']


def path(prod, reg, day): return f'{OUT}/{prod}_{reg}_{day:%Y%m%d}.npz'


def fetch(prod, reg, day):
    import h5py, io
    p = path(prod, reg, day)
    if os.path.exists(p): return 'have'
    cid, short, long = COLL[prod]
    (a0, a1), (o0, o1) = IDX[reg]
    nt = 24 if prod == 'slv' else 8
    if prod == 'slv': ce = ';'.join(f'/{v}[0:{nt - 1}][{a0}:{a1}][{o0}:{o1}]' for v in VARS[prod])
    else: ce = ';'.join(f'/{v}[0:{nt - 1}][{LEV700}:{LEV700}][{a0}:{a1}][{o0}:{o1}]' for v in VARS[prod]) + f';/lev[{LEV700}:{LEV700}]'
    ce += f';/lat[{a0}:{a1}];/lon[{o0}:{o1}]'
    ce = ce.replace('[', '%5B').replace(']', '%5D').replace(';', '%3B')
    err = ''
    for s in streams(day):
        url = (f'https://opendap.earthdata.nasa.gov/collections/{cid}/granules/{short}.5.12.4%3AMERRA2_{s}.{long}.{day:%Y%m%d}.nc4'
               f'.dap.nc4?dap4.ce={ce}')
        for a in range(4):
            try:
                b = OPENER.open(urllib.request.Request(url, headers={'Authorization': 'Bearer ' + TOK}), timeout=180).read()
                f = h5py.File(io.BytesIO(b))
                d = {v: np.asarray(f[v][:], dtype=np.float32) for v in VARS[prod]}
                d['lat'], d['lon'] = f['lat'][:], f['lon'][:]
                if prod == 'np': assert abs(float(f['lev'][0]) - 700) < 1e-3
                os.makedirs(OUT, exist_ok=True)
                np.savez_compressed(p + '.part.npz', stream=s, **d); os.replace(p + '.part.npz', p)
                return 'ok'
            except urllib.error.HTTPError as e:
                err = f'HTTP {e.code}'
                if e.code in (400, 404): break   # try next stream
                time.sleep(10 * (a + 1))
            except Exception as e:
                err = str(e)[:80]; time.sleep(10 * (a + 1))
    return 'fail: ' + err


def days_needed(t):
    """UTC days covering t-3h .. t+3h."""
    return sorted({(t - pd.Timedelta(hours=3)).normalize(), (t + pd.Timedelta(hours=3)).normalize()})


def _load(prod, reg, t):
    ds = [np.load(path(prod, reg, d)) for d in days_needed(t)]
    base = days_needed(t)[0]
    step = 1.0 if prod == 'slv' else 3.0
    off = 0.5 if prod == 'slv' else 0.0
    times = np.concatenate([((d - base) / pd.Timedelta(hours=1)) + off + step * np.arange(24 if prod == 'slv' else 8) for d in days_needed(t)])
    data = {v: np.concatenate([x[v] for x in ds]) for v in VARS[prod]}
    return times, data, ds[0]['lat'], ds[0]['lon'], (t - base) / pd.Timedelta(hours=1)


def _fill(x):
    x = np.where(np.abs(x) > 1e14, np.nan, x)
    return x


def features(reg, t):
    """Box-mean meteorology at time t (UTC Timestamp). SLV: mean of hourly means within t +- 1.5 h.
    NP (700 hPa): linear interpolation between the bracketing 3-hourly instants."""
    ts, S, lat, lon, h = _load('slv', reg, t)
    w = np.abs(ts - h) <= 1.5
    s = {v: _fill(S[v][w]).mean(axis=0) for v in VARS['slv']}            # (lat, lon)
    tn, N, _, _, _ = _load('np', reg, t)
    i = np.searchsorted(tn, h) - 1; f = (h - tn[i]) / 3.0
    n = {v: _fill((1 - f) * N[v][i, 0] + f * N[v][i + 1, 0]) for v in VARS['np']}
    kap = 0.2857
    TS, PS = s['TS'], s['PS'] / 100.0                                       # K, hPa
    th700 = n['T'] * (1000 / 700) ** kap; th0 = TS * (1000 / PS) ** kap
    lts = th700 - th0
    zlcl = 125.0 * (s['T2M'] - s['T2MDEW'])                                 # m (Lawrence 2005)
    Tm = 0.5 * (TS + n['T'])                                                # Wood & Bretherton 2006
    es = 6.112 * np.exp(17.67 * (Tm - 273.15) / (Tm - 29.65)); qs = 0.622 * es / (850 - es)
    g, cp, Lv, Rd, Rv = 9.81, 1004.0, 2.5e6, 287.0, 461.5
    gam = g / cp * (1 - (1 + Lv * qs / (Rd * Tm)) / (1 + Lv ** 2 * qs / (cp * Rv * Tm ** 2)))
    eis = lts - gam * (n['H'] - zlcl)
    es2 = 6.112 * np.exp(17.67 * (s['T2MDEW'] - 273.15) / (s['T2MDEW'] - 29.65))
    es2s = 6.112 * np.exp(17.67 * (s['T2M'] - 273.15) / (s['T2M'] - 29.65))
    # SST advection by 10 m wind, K per day (centred differences on the 0.5 x 0.625 deg grid)
    dy = 0.5 * 111.32e3; dx = 0.625 * 111.32e3 * np.cos(np.deg2rad(lat))[:, None]
    gy, gx = np.gradient(TS, axis=0), np.gradient(TS, axis=1)
    adv = -(s['U10M'] * gx / dx + s['V10M'] * gy / dy) * 86400
    m = lambda x: float(np.nanmean(x))
    return dict(sst=m(TS), eis=m(eis), lts=m(lts), eis_sd=float(np.nanstd(eis)), rh700=m(n['RH']) * 100,
                qv700=m(n['QV']) * 1000, omega700=m(n['OMEGA']), omega500=m(s['OMEGA500']), tqv=m(s['TQV']),
                t2m_minus_sst=m(s['T2M'] - TS), rh2m=m(100 * es2 / es2s), qv2m=m(s['QV2M']) * 1000,
                sst_adv=m(adv), pbltop=m(s['PBLTOP']) / 100, t850=m(s['T850']))


MET = ['sst', 'eis', 'lts', 'eis_sd', 'rh700', 'qv700', 'omega700', 'omega500', 'tqv', 't2m_minus_sst', 'rh2m', 'qv2m', 'sst_adv', 'pbltop', 't850']
