"""Second-by-second replay of one route under a radio-selection policy.

Every second the active radio either has a usable link (margin >= 0 and attached) or the patient is in outage.
Reports are generated every 10 s (routine, deadline 60 s) and as Poisson alarms (4 per hour, deadline 10 s).
Decisions are taken every DECISION seconds and when the active link is declared lost. A switch is either
break-before-make (old radio off at once, outage until the new one is attached) or make-before-break (old radio kept
until the new one is attached). Energy counts base power, probing, attaches, overlap and every transmission.
"""
import numpy as np
import radios as RD

DECISION = 10
H = 30                       # outage-prediction horizon (s)
ROUTINE, ALARM_RATE = 10, 4 / 3600.0
DL_ROUTINE, DL_ALARM = 60, 10
LORA_PROBE = 60
N_FEAT_R, N_FEAT_G = 6, 9


class Obs:
    """Probe history of each radio and the context features derived from it."""
    def __init__(self, T):
        self.hist = [[] for _ in range(4)]       # (t, margin) per radio

    def probe(self, t, m, noise):
        for r in range(4):
            per = LORA_PROBE if r == RD.R_LORA else DECISION
            if t % per == 0:
                self.hist[r].append((t, m[r] + noise[r]))   # RSSI/RSRP report with measurement noise

    def features(self, t, env, speed, t_env, active_r):
        f = np.zeros(4 * N_FEAT_R + N_FEAT_G, dtype=np.float32)
        for r in range(4):
            h = self.hist[r][-6:]
            if not h:
                f[r * N_FEAT_R:(r + 1) * N_FEAT_R] = [-1, -1, 0, 0, 1, 1]
                continue
            v = np.array([x[1] for x in h]); ts = np.array([x[0] for x in h])
            last = v[-1]
            slope = (v[-1] - v[0]) / max(ts[-1] - ts[0], 1) * 10 if len(v) > 1 else 0.0
            f[r * N_FEAT_R:(r + 1) * N_FEAT_R] = [last / 30, v[-3:].mean() / 30, slope / 10, v.std() / 10,
                                                  (t - ts[-1]) / 60, (v < 3).mean()]
        g = 4 * N_FEAT_R
        f[g + env] = 1
        f[g + 3] = min(speed, 2.0) / 2
        f[g + 4] = min(t_env, 600) / 600
        if active_r is not None:
            f[g + 5 + active_r] = 1
        return f


def contexts(route):
    """Context vector at every second of a route (active-radio flags left at zero). Probes and their noise do not
    depend on the policy, so every policy sees the same observations."""
    if 'ctx' in route:
        return route['ctx']
    q, env, spd, T = route['q'], route['env'], route['speed'], route['T']
    m = q - RD.SENS[:, None]
    noise = np.random.default_rng(route.get('seed', 0)).normal(0, 1.0, (T, 4))
    obs = Obs(T); out = np.zeros((T, 4 * N_FEAT_R + N_FEAT_G), np.float32); t_env = 0
    for t in range(T):
        if t > 0 and env[t] != env[t - 1]:
            t_env = 0
        t_env += 1
        obs.probe(t, m[:, t], noise[t])
        out[t] = obs.features(t, env[t], spd[t], t_env, None)
    route['ctx'] = out
    return out


def window_target(m, t, r):
    """Outage fraction of radio r over (t, t+H]."""
    seg = m[r, t + 1:t + 1 + H]
    return float((seg < 0).mean()) if len(seg) else 0.0


def run_route(route, policy, rng, mbb=True, learn=True, record=False):
    q = route['q']; env = route['env']; spd = route['speed']; T = route['T']
    m = q - RD.SENS[:, None]
    CTX = contexts(route)
    if hasattr(policy, 'begin_route'):
        policy.begin_route(route)
    # packets
    gen = list(range(0, T, ROUTINE))
    alarms = np.flatnonzero(rng.random(T) < ALARM_RATE)
    pk_t = np.r_[gen, alarms]; pk_dl = np.r_[np.full(len(gen), DL_ROUTINE), np.full(len(alarms), DL_ALARM)]
    pk_alarm = np.r_[np.zeros(len(gen), bool), np.ones(len(alarms), bool)]
    order = np.argsort(pk_t, kind='stable'); pk_t, pk_dl, pk_alarm = pk_t[order], pk_dl[order], pk_alarm[order]
    pk_state = np.zeros(len(pk_t), np.int8)          # 0 pending, 1 delivered, 2 lost (expired / silent LoRa loss)
    pk_deliv_t = np.full(len(pk_t), -1)
    nxt = 0; queue = []

    arm = None; attached = False; attach_left = 0.0; old_arm = None
    down_run = 0; bucket = RD.DC_BUCKET; last_batch = 0
    E = 0.0; E_parts = np.zeros(5)                    # base, probe, attach, tx, overlap
    outage = np.zeros(T, bool); active = np.full(T, -1, np.int8)
    switches = 0; lora_uplinks = 0
    t_env = 0; win = None
    log = []

    def start_switch(new_arm, t):
        nonlocal arm, attached, attach_left, old_arm, switches, E
        if arm is not None and RD.ARM_RADIO[new_arm] == RD.ARM_RADIO[arm]:
            arm = new_arm; return                       # setting change only, no re-attach
        if arm is not None:
            switches += 1
        r = RD.ARM_RADIO[new_arm]
        old_arm = arm if (mbb and arm is not None and attached) else None
        arm = new_arm; attached = False; attach_left = RD.ATTACH_T[r]
        E_parts[2] += RD.ATTACH_E[r]

    for t in range(T):
        if t > 0 and env[t] != env[t - 1]:
            t_env = 0
        t_env += 1
        if t % DECISION == 0:
            E_parts[1] += RD.PROBE_E[:3].sum()
        if t % LORA_PROBE == 0:
            E_parts[1] += RD.lora_packet_energy(RD.lora_sf(q[RD.R_LORA, t]))[0] * 0.25   # LinkCheckReq, ~1/4 frame
        # ---------------- decision
        r_act = None if arm is None else RD.ARM_RADIO[arm]
        lost = arm is not None and attached and down_run >= _detect(arm)
        if t % DECISION == 0 or lost or arm is None:
            ctx = CTX[t].copy()
            if r_act is not None:
                ctx[4 * N_FEAT_R + 5 + r_act] = 1
            if win is not None and learn:
                policy.update(win['ctx'], win['arm'], _cost(win, E, outage, t, switches), ctx)
            choice, info = policy.decide(ctx, t, lost)
            if arm is None or choice != arm:
                start_switch(choice, t)
            win = dict(ctx=ctx, arm=arm, t0=t, E0=E, sw0=switches, info=info, lost0=int((pk_state == 2).sum()))
            if record:
                log.append(dict(t=t, arm=arm, env=int(env[t]), U=info.get('U'), excl=info.get('excluded'),
                                y=[window_target(m, t, r) for r in range(4)], ctx=ctx))
        # ---------------- attach progress
        r = RD.ARM_RADIO[arm]
        if not attached:
            if m[r, t] >= 0:
                attach_left -= 1
                if attach_left <= 0:
                    attached = True; old_arm = None
            else:
                attach_left = RD.ATTACH_T[r]            # attach fails while out of coverage; retried
        usable = attached and m[r, t] >= 0
        if not attached and old_arm is not None:      # make-before-break: old link carries traffic meanwhile
            ro = RD.ARM_RADIO[old_arm]
            E_parts[4] += RD.ARMS[old_arm][2]
            usable_old = m[ro, t] >= 0
        else:
            usable_old = False
        down_run = 0 if usable or not attached else down_run + 1
        outage[t] = not (usable or usable_old)
        active[t] = r if attached else (RD.ARM_RADIO[old_arm] if old_arm is not None else -1)
        E_parts[0] += RD.ARMS[arm][2]
        # ---------------- packets
        while nxt < len(pk_t) and pk_t[nxt] <= t:
            queue.append(nxt); nxt += 1
        # expire
        keep = []
        for i in queue:
            if t - pk_t[i] > pk_dl[i]:
                pk_state[i] = 2
            else:
                keep.append(i)
        queue = keep
        if queue and (usable or usable_old):
            ra = r if usable else RD.ARM_RADIO[old_arm]
            arm_tx = arm if usable else old_arm
            mg = m[ra, t]
            if arm_tx == 6:                             # NB-IoT RAI + eDRX: batched, alarms go at once
                due = (t - last_batch) >= RD.NB_BATCH or any(pk_alarm[i] for i in queue)
                if due:
                    E_parts[3] += RD.E_NB_RRC
                    last_batch = t
                    _send_all(queue, ra, mg, q[ra, t], t, pk_state, pk_deliv_t, E_parts, rng)
                    queue = []
            elif ra == RD.R_LORA:
                sf = RD.lora_sf(q[ra, t])
                n_agg = min(len(queue), 3)
                e, toa = RD.lora_packet_energy(sf)
                toa = RD.lora_toa(sf, RD.PAYLOAD * n_agg + 13)
                if bucket >= toa:
                    bucket -= toa; lora_uplinks += 1
                    E_parts[3] += RD.V_LORA * (RD.I_LORA_TX * toa) + (e - RD.V_LORA * RD.I_LORA_TX * RD.lora_toa(sf))
                    ok = rng.random() > RD.per(q[ra, t] - RD.LORA_SENS[sf])
                    for i in queue[:n_agg]:
                        pk_state[i] = 1 if ok else 2
                        pk_deliv_t[i] = t if ok else -1
                    queue = queue[n_agg:]
            else:
                _send_all(queue, ra, mg, q[ra, t], t, pk_state, pk_deliv_t, E_parts, rng)
                queue = [i for i in queue if pk_state[i] == 0]
        bucket = min(RD.DC_BUCKET, bucket + RD.DC_FRACTION)
        E = E_parts.sum()
    for i in queue:
        if pk_state[i] == 0:
            pk_state[i] = 2
    if win is not None and learn:
        policy.update(win['ctx'], win['arm'], _cost(win, E, outage, T, switches), None)
    deliv = int((pk_state == 1).sum())
    res = dict(T=T, E=E, E_parts=E_parts.copy(), outage_s=int(outage.sum()), switches=switches,
               delivered=deliv, n_pk=len(pk_t), lost=int((pk_state == 2).sum()),
               alarm_lost=int(((pk_state == 2) & pk_alarm).sum()), n_alarm=int(pk_alarm.sum()),
               latency=float(np.mean(pk_deliv_t[pk_state == 1] - pk_t[pk_state == 1])) if deliv else np.nan,
               share=np.bincount(active[active >= 0], minlength=4) / T, outage_env=[int(outage[env == e].sum()) for e in range(3)],
               env_s=[int((env == e).sum()) for e in range(3)])
    if record:
        res['log'] = log; res['outage'] = outage; res['active'] = active
    return res


def _detect(arm):
    d = RD.ARMS[arm][4]
    return d if d is not None else RD.LORA_LINKCHECK * ROUTINE


def _send_all(queue, r, mg, quality, t, pk_state, pk_deliv_t, E_parts, rng):
    p_fail = RD.per(mg) ** 4                            # link-layer retries (BLE, 802.15.4, NB-IoT HARQ)
    e = RD.packet_energy(r, quality) * (1 + RD.per(mg))
    for i in queue:
        E_parts[3] += e
        if rng.random() > p_fail:
            pk_state[i] = 1; pk_deliv_t[i] = t


# ------------------------------------------------------------------------------------------------ cost of a window
E_REF = RD.ARMS[5][2] * DECISION                       # energy of NB-IoT C-DRX over one window
LAM_OUT, LAM_SW = 10.0, 0.05


def _cost(win, E, outage, t, switches):
    span = max(t - win['t0'], 1)
    e = (E - win['E0']) / E_REF * (DECISION / span)
    o = outage[win['t0']:t].mean()
    sw = switches - win['sw0']
    return float(e + LAM_OUT * o * 1.0 + LAM_SW * sw)
