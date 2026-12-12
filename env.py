"""Routes of an ambulatory patient (home -> street -> clinic, optional return) at 1 Hz and the link quality of each radio
along them. Wide-area quality (LoRaWAN gateway RSSI, NB-IoT RSRP) and BLE small-scale variation come from measured
traces when traces.py finds them; otherwise from standard log-distance models with correlated shadowing.
"""
import numpy as np
import radios as RD
import traces as TR

ENV = ['home', 'street', 'clinic']
E_HOME, E_STREET, E_CLINIC = 0, 1, 2


def _corr_shadow(dist, sigma, dcorr, rng):
    """Gudmundson exponentially correlated log-normal shadowing sampled along cumulative distance `dist`."""
    out = np.empty(len(dist))
    out[0] = rng.normal(0, sigma)
    dd = np.abs(np.diff(dist))
    rho = np.exp(-dd / dcorr)
    z = rng.normal(0, 1, len(dist) - 1)
    for i in range(1, len(dist)):
        out[i] = rho[i - 1] * out[i - 1] + np.sqrt(1 - rho[i - 1] ** 2) * sigma * z[i - 1]
    return out


def _indoor_walk(T, w, h, rng, speed=(0.3, 0.8), pause=60.0):
    """Random-waypoint walk with exponential pauses inside a w x h room, T seconds at 1 Hz."""
    pos = np.empty((T, 2)); p = rng.uniform([0, 0], [w, h]); t = 0
    while t < T:
        if rng.random() < 0.5:                                 # pause
            k = min(T - t, int(rng.exponential(pause)) + 1)
            pos[t:t + k] = p; t += k
        else:
            q = rng.uniform([0, 0], [w, h]); v = rng.uniform(*speed)
            k = max(1, int(np.linalg.norm(q - p) / v))
            k2 = min(T - t, k)
            pos[t:t + k2] = p + (q - p) * (np.arange(1, k2 + 1) / k)[:, None]
            p = pos[t + k2 - 1]; t += k2
    return pos


def _pl24(d, n, walls):
    return 40.05 + 10 * n * np.log10(np.maximum(d, 0.5)) + 4.0 * walls


def make_route(rng, cfg=None):
    """One patient trip. Returns dict with per-second env label, speed and quality (dBm) of each radio."""
    cfg = cfg or {}
    segs = []
    # ---------------- home
    T_home = int(rng.uniform(300, 1200))
    hp = _indoor_walk(T_home, 12.0, 9.0, rng)
    if rng.random() < cfg.get('p_garden', 0.4):                 # balcony / garden excursion beyond the facade
        a = int(rng.uniform(0.1, 0.6) * T_home); b = min(T_home, a + int(rng.uniform(120, 360)))
        hp[a:b] = np.c_[rng.uniform(16, 34, b - a).cumsum() * 0 + rng.uniform(16, 34), np.full(b - a, rng.uniform(0, 9))]
    segs.append(('home', hp))
    # ---------------- street out
    L = rng.uniform(600, 1800)
    v = rng.uniform(1.0, 1.4)
    s = []
    x = 0.0
    while x < L:                                               # walking with stops at crossings
        if rng.random() < 0.004:
            s += [x] * int(rng.uniform(15, 60))
        x += v + rng.normal(0, 0.1); s.append(min(x, L))
    segs.append(('street', np.array(s)))
    # ---------------- clinic
    T_cl = int(rng.uniform(600, 1800))
    cp = _indoor_walk(T_cl, 60.0, 12.0, rng, pause=240.0)
    basement = rng.random() < cfg.get('p_basement', 0.35)
    segs.append(('clinic', cp))
    ret = rng.random() < cfg.get('p_return', 0.5)
    if ret:
        segs.append(('street', np.array(s[::-1])))
        T_h2 = int(rng.uniform(120, 600)); segs.append(('home', _indoor_walk(T_h2, 12.0, 9.0, rng)))

    env, q, spd = [], [[], [], [], []], []
    lora_out = TR.lora_field(L, rng)                            # gateway RSSI along the outdoor path (by metre)
    nb_out = TR.nb_field(L, rng)                                # serving-cell RSRP along the outdoor path
    door_pen = {'home': (rng.normal(12, 4), rng.normal(10, 4)), 'clinic': (rng.normal(18, 5), rng.normal(16, 5))}
    for name, seg in segs:
        T = len(seg)
        if name == 'street':
            d = seg
            env += [E_STREET] * T
            sp = np.abs(np.diff(np.r_[d[0], d])); spd.append(sp)
            idx = np.clip(d.astype(int), 0, len(lora_out) - 1)
            q[RD.R_LORA].append(lora_out[idx]); q[RD.R_NB].append(nb_out[idx])
            # BLE / Thread leak from home (start) and clinic (end) through the facade
            dh = d + 6.0; dc = (L - d) + 6.0
            for r, ptx in ((RD.R_BLE, RD.BLE_TX), (RD.R_THR, RD.THR_TX + 3.0)):
                lk = ptx - np.minimum(_pl24(dh, 2.3, 0) + 10.0, _pl24(dc, 2.3, 0) + 12.0)
                q[r].append(lk + _corr_shadow(np.minimum(dh, dc), 5.0, 5.0, rng))
        else:
            env += [E_HOME if name == 'home' else E_CLINIC] * T
            sp = np.r_[0, np.linalg.norm(np.diff(seg, axis=0), axis=1)]; spd.append(sp)
            cum = np.cumsum(sp)
            if name == 'home':
                gw = [np.array([6.0, 4.5])]
                rt = [np.array([2.0, 2.0]), np.array([10.0, 7.0])]
                walls_fn = lambda p, g: (np.abs(np.floor(np.minimum(p[:, 0], 12.0) / 6.0) - np.floor(g[0] / 6.0)) +
                                         np.abs(np.floor(p[:, 1] / 4.5) - np.floor(g[1] / 4.5)) +
                                         2.5 * (p[:, 0] > 12.0))           # exterior wall counts as 2.5 walls (10 dB)
                lpen, npen = door_pen['home']
                end = 0
            else:
                gw = [np.array([x, 6.0]) for x in (7.5, 22.5, 37.5, 52.5)]
                rt = [np.array([x, y]) for x in (10, 30, 50) for y in (3, 9)]
                walls_fn = lambda p, g: np.floor(np.abs(p[:, 0] - g[0]) / 10.0) + 1.5 * (np.abs(p[:, 1] - 6.0) > 3.0)
                lpen, npen = door_pen['clinic']
            # BLE: best gateway; Thread: best router (mesh parent)
            for r, nodes, ptx in ((RD.R_BLE, gw, RD.BLE_TX), (RD.R_THR, rt, RD.THR_TX)):
                cand = np.stack([ptx - _pl24(np.linalg.norm(seg - g, axis=1), 2.2 if name == 'home' else 2.6,
                                             walls_fn(seg, g)) for g in nodes])
                q[r].append(cand.max(0) + _corr_shadow(cum, 4.0, 2.0, rng))
            # LoRaWAN / NB-IoT: outdoor value at the door minus penetration loss (+ basement episode in the clinic)
            base_l = lora_out[0] if name == 'home' else lora_out[-1]     # home sits at the path start, clinic at its end
            base_n = nb_out[0] if name == 'home' else nb_out[-1]
            extra = np.zeros(T)
            if name == 'clinic' and basement:
                a = int(rng.uniform(0.2, 0.6) * T); b = min(T, a + int(rng.uniform(240, 900)))
                ramp = np.clip(np.minimum(np.arange(T) - a, b - np.arange(T)) / 20.0, 0, 1)
                extra = 28.0 * ramp
                for r in (RD.R_BLE, RD.R_THR):
                    q[r][-1] = q[r][-1] - 40.0 * ramp
            q[RD.R_LORA].append(base_l - lpen - extra + _corr_shadow(cum, 4.0, 3.0, rng))
            q[RD.R_NB].append(base_n - npen - extra + _corr_shadow(cum, 3.0, 3.0, rng))
    env = np.array(env, dtype=np.int8)
    q = np.stack([np.concatenate(x) for x in q])
    T = q.shape[1]
    # fast fading: BLE/Thread from measured walking residuals if available, LPWAN log-normal 2 dB
    body = np.zeros(T); st = 0; t = 0
    while t < T:                                                  # two-state body-blockage process (LOS / body NLOS)
        k = int(rng.exponential(30.0 if st == 0 else 20.0)) + 1
        if st:
            body[t:t + k] = max(0.0, rng.normal(12.0, 4.0))
        st ^= 1; t += k
    q[RD.R_BLE] -= body; q[RD.R_THR] -= body
    q[RD.R_BLE] += TR.ble_residual(T, rng)
    q[RD.R_THR] += TR.ble_residual(T, rng)
    q[RD.R_LORA] += rng.normal(0, 2.0, T)
    q[RD.R_NB] += rng.normal(0, 1.5, T)
    return dict(env=env, q=q, speed=np.concatenate(spd), basement=basement, T=T, body=body, seed=int(rng.integers(1 << 31)))


def margins(q):
    """Link margin (dB) above the radio's sensitivity; LoRa uses SF12 sensitivity (the most robust ADR choice)."""
    return q - RD.SENS[:, None]
