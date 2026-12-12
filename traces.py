"""Sources of link quality along a route. If the measured datasets are present in DATA_DIR, outdoor LoRaWAN RSSI,
outdoor NB-IoT RSRP and BLE small-scale variation are drawn from them; otherwise standard models are used.
  - LoRaWAN: Aernouts et al., Antwerp urban LoRaWAN dataset (Zenodo 3904158), lorawan_dataset_antwerp.csv
  - NB-IoT : De Nardis et al., Oslo/Rome NB-IoT drive tests (Zenodo 7674299), NB-IoT_coverage_C*.csv
  - BLE    : UCI BLE RSSI dataset for indoor localization (id 586), raw_rssi.csv
"""
import os
import numpy as np

DATA_DIR = os.environ.get('ROAM_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
_cache = {}
SOURCE = {'lora': 'model', 'nb': 'model', 'ble': 'model'}
# The drive tests used a roof-mounted scanner and the LoRaWAN trackers rode on vehicles; a body-worn antenna loses
# more (on-body antenna efficiency and body shadowing, typically 5-10 dB at sub-GHz). These offsets are applied.
BODY_LOSS_NB = 8.0
BODY_LOSS_LORA = 6.0


def _gud(n, sigma, dcorr, rng, step=1.0):
    rho = np.exp(-step / dcorr)
    z = rng.normal(0, 1, n)
    out = np.empty(n); out[0] = sigma * z[0]
    for i in range(1, n):
        out[i] = rho * out[i - 1] + np.sqrt(1 - rho * rho) * sigma * z[i]
    return out


def _path_dist(d0, L, rng):
    s = np.arange(int(L) + 1, dtype=float)
    th = rng.uniform(0, np.pi)
    return np.sqrt(d0 ** 2 + s ** 2 - 2 * d0 * s * np.cos(th)) / 1000.0


# ------------------------------------------------------------------------------------------------ LoRaWAN
def lora_field(L, rng):
    if 'lora_tracks' in _cache or _load_lora():
        return _lora_measured(L, rng)
    best = None
    for _ in range(3):                                           # three gateways, strongest one counts
        d = _path_dist(rng.uniform(1500, 6000), L, rng)
        r = 14.0 + 6.0 - (120.5 + 30.0 * np.log10(np.maximum(d, 0.05))) + _gud(len(d), 8.0, 50.0, rng)
        best = r if best is None else np.maximum(best, r)
    return best


def _load_lora():
    f = os.path.join(DATA_DIR, 'lorawan_antwerp_2019_dataset.csv')
    if not os.path.exists(f):
        return False
    import pandas as pd
    df = pd.read_csv(f)
    bs = [c for c in df.columns if c.startswith('BS')]
    rss = df[bs].to_numpy(float)
    rss[rss <= -200] = np.nan
    best = np.nanmax(np.where(np.isnan(rss), -np.inf, rss), axis=1)
    lat, lon = df['Latitude'].to_numpy(float), df['Longitude'].to_numpy(float)
    ok = np.isfinite(best)
    x = (lon[ok] - lon[ok].mean()) * 111320 * np.cos(np.deg2rad(lat[ok].mean()))
    y = (lat[ok] - lat[ok].mean()) * 110540
    from scipy.spatial import cKDTree
    _cache['lora_tracks'] = dict(xy=np.c_[x, y], rssi=best[ok] - BODY_LOSS_LORA, tree=cKDTree(np.c_[x, y]))
    SOURCE['lora'] = 'Antwerp LoRaWAN (measured)'
    return True


def _lora_measured(L, rng):
    """Walk a straight path of length L through the measured area; at each metre take the RSSI of a random one of the
    k nearest measured messages (keeps the measured spread and its spatial structure)."""
    c = _cache['lora_tracks']
    xy = c['xy']
    p0 = xy[rng.integers(len(xy))]
    th = rng.uniform(0, 2 * np.pi)
    s = np.arange(int(L) + 1, dtype=float)
    pts = p0 + np.c_[np.cos(th) * s, np.sin(th) * s]
    d, idx = c['tree'].query(pts, k=8)
    pick = idx[np.arange(len(pts)), rng.integers(0, 8, len(pts))]
    raw = c['rssi'][pick]
    # nearest messages are points, not a field: smooth over ~20 m so consecutive metres are correlated
    k = 21
    ker = np.ones(k) / k
    sm = np.convolve(np.pad(raw, k // 2, mode='edge'), ker, mode='valid')
    return sm


# ------------------------------------------------------------------------------------------------ NB-IoT
def nb_field(L, rng):
    if 'nb_tracks' in _cache or _load_nb():
        return _nb_measured(L, rng)
    best = None
    for _ in range(2):
        d = _path_dist(rng.uniform(300, 1500), L, rng)
        r = 30.0 - (128.1 + 37.6 * np.log10(np.maximum(d, 0.03))) + _gud(len(d), 8.0, 50.0, rng)
        best = r if best is None else np.maximum(best, r)
    return best


def _load_nb():
    f = os.path.join(DATA_DIR, 'nbiot_serving.csv')
    if not os.path.exists(f):
        return False
    import pandas as pd
    df = pd.read_csv(f, parse_dates=['ts'])
    tracks = []
    for (city, camp, ear), g in df.groupby(['city', 'campaign', 'EARFCN']):
        if len(g) < 30:
            continue
        g = g.sort_values('ts')
        la, lo = g['Latitude'].to_numpy(float), g['Longitude'].to_numpy(float)
        dx = np.diff(lo) * 111320 * np.cos(np.deg2rad(la.mean())); dy = np.diff(la) * 110540
        step = np.sqrt(dx ** 2 + dy ** 2)
        gap = (np.diff(g['ts'].to_numpy()).astype('timedelta64[s]').astype(float) > 30) | (step > 300)
        cut = np.r_[0, np.flatnonzero(gap) + 1, len(g)]
        dist = np.r_[0, np.cumsum(np.where(gap, 0, step))]
        val = g['rsrp'].to_numpy(float) - BODY_LOSS_NB
        for a, b in zip(cut[:-1], cut[1:]):
            if b - a >= 20 and dist[b - 1] - dist[a] > 300:
                dd = dist[a:b] - dist[a]
                keep = np.r_[True, np.diff(dd) > 0.5]                 # drop stationary duplicates
                tracks.append((dd[keep], val[a:b][keep], '%s-C%s-%d' % (city, camp, ear)))
    if not tracks:
        return False
    _cache['nb_tracks'] = tracks
    SOURCE['nb'] = 'Oslo/Rome NB-IoT drive tests (measured)'
    return True


def _nb_measured(L, rng):
    """Serving-cell RSRP along a contiguous piece of a measured drive-test track, re-sampled per metre of walking."""
    tr = _cache['nb_tracks']
    for _ in range(50):
        dist, val, _f = tr[rng.integers(len(tr))]
        if dist[-1] >= 200:
            break
    s = np.arange(int(L) + 1, dtype=float)
    span = dist[-1]
    out = np.empty(len(s))
    pos, direction, off = rng.uniform(0, span), 1, 0                 # bounce back and forth if the track is short
    x = pos
    for i in range(len(s)):
        out[i] = np.interp(x, dist, val)
        x += direction
        if x > span or x < 0:
            direction = -direction; x += 2 * direction
    return out


# ------------------------------------------------------------------------------------------------ BLE small scale
def ble_residual(T, rng):
    if 'ble_res' in _cache or _load_ble():
        r = _cache['ble_res']
        out = np.empty(T); i = 0
        while i < T:                                                # block bootstrap of measured residuals
            k = min(T - i, 60)
            a = rng.integers(0, len(r) - k)
            out[i:i + k] = r[a:a + k]; i += k
        return out
    rho, sig = 0.7, 3.0
    return _gud(T, sig, -1.0 / np.log(rho), rng)


def _load_ble():
    import glob
    fs = glob.glob(os.path.join(DATA_DIR, '**', 'raw_rssi.csv'), recursive=True)
    if not fs:
        return False
    import pandas as pd
    df = pd.read_csv(fs[0])
    res = []
    for _, g in df.sort_values('timestamp').groupby('name'):
        for c in ('rssiOne', 'rssiTwo'):
            x = g[c].to_numpy(float)
            x = x[np.isfinite(x) & (x < 0)]
            if len(x) > 200:
                trend = np.convolve(np.pad(x, 15, mode='edge'), np.ones(31) / 31, mode='valid')
                res.append(x - trend)
    if not res:
        return False
    r = np.concatenate(res)
    _cache['ble_res'] = r - r.mean()
    SOURCE['ble'] = 'UCI BLE RSSI (measured)'
    return True
