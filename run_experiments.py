"""Main experiment for one seed: routes, conformal outage bounds, all policies, sweeps.
Usage: python run_experiments.py <seed> [out_dir]
Writes <out_dir>/seed<seed>.pkl with per-route results for every policy plus conformal diagnostics.
"""
import os, sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import radios as RD, env as EN, sim as S, conformal as C, policies as P, traces as TR

seed = int(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else 'out'
os.makedirs(out, exist_ok=True)
torch.set_num_threads(1)
N_TR, N_CAL, N_TE = 200, 100, 150
ALPHA, BETA, PEN, CONFIRM = 0.2, 0.2, 0.1, 2          # chosen on a pilot validation set (seed 10), not on test
t0 = time.time()
rng = np.random.default_rng(1000 + seed)
R_tr = [EN.make_route(rng) for _ in range(N_TR)]
R_cal = [EN.make_route(rng) for _ in range(N_CAL)]
R_te = [EN.make_route(rng) for _ in range(N_TE)]
for r in R_tr + R_cal + R_te:
    S.contexts(r)
print('routes %.0f s' % (time.time() - t0), TR.SOURCE, flush=True)

Xtr, Ytr, Etr = C.collect(R_tr); Xc, Yc, Ec = C.collect(R_cal); Xt, Yt, Et = C.collect(R_te)
bounds = {a: C.OutageBound(alpha=a, seed=seed).fit(Xtr, Ytr).calibrate(Xc, Yc, Ec) for a in (0.05, 0.1, 0.2, 0.3)}
bounds_pooled = C.OutageBound(alpha=ALPHA, mondrian=False, seed=seed).fit(Xtr, Ytr).calibrate(Xc, Yc, Ec)
cover = {}
for a, B in list(bounds.items()) + [('pooled', bounds_pooled)]:
    U = B.upper(Xt, Et)
    cover[a] = dict(per_radio=(Yt <= U).mean(0), joint=(Yt <= U).all(1).mean(),
                    per_env=[((Yt <= U)[Et == e].mean(0), (Yt <= U)[Et == e].all(1).mean()) for e in range(3)],
                    mean_U=U.mean(0), excl=(U > BETA).mean(0), true_over=(Yt > BETA).mean(0),
                    width=(U - Yt).mean(0))
pt = bounds[ALPHA].point(Xt)
cover['point_auroc'] = None
try:
    from sklearn.metrics import roc_auc_score
    cover['point_auroc'] = [float(roc_auc_score(Yt[:, r] > BETA, pt[:, r])) for r in range(4)]
except Exception:
    pass
# time-ordered (online) check: coverage within each test route's sequence of decisions
print('conformal %.0f s' % (time.time() - t0), {k: round(float(v['joint']), 3) for k, v in cover.items() if isinstance(v, dict)},
      flush=True)
B = bounds[ALPHA]
for a, b_ in bounds.items():
    b_.key = 'mondrian%g' % a
bounds_pooled.key = 'pooled'


def run(pol, train, test, mbb=None, freeze_explore=True):
    mbb = pol.mbb if mbb is None else mbb
    rg = np.random.default_rng(seed * 7 + 1)
    for r in train:
        S.run_route(r, pol, rg, mbb=mbb)
    if freeze_explore and hasattr(pol, 'explore'):
        pol.explore = False
    rg = np.random.default_rng(seed * 7 + 2)                  # identical packet / alarm draws for every policy
    res = []
    for r in test:
        o = S.run_route(r, pol, np.random.default_rng(r['seed']), mbb=mbb)
        o.pop('log', None)
        res.append(o)
    return res


def mk_ts():
    return P.NeuralTS(seed=seed, retrain=1000)


policies = [
    ('RSSI-threshold', lambda: P.RSSIThreshold(), False, None),
    ('LinUCB', lambda: P.LinUCB(seed=seed), True, None),
    ('DQN', lambda: P.DQN(seed=seed, eps_steps=20000), True, None),
    ('Neural-TS', lambda: P.ROAMCare(_Open(), beta=1.0, base=mk_ts(), sw_pen=PEN, confirm=CONFIRM, name='Neural-TS'), True, None),
    ('ROAM-Care', lambda: P.ROAMCare(B, beta=BETA, base=mk_ts(), sw_pen=PEN, confirm=CONFIRM), True, None),
    ('ROAM-Care (BBM)', lambda: P.ROAMCare(B, beta=BETA, base=mk_ts(), sw_pen=PEN, confirm=CONFIRM, mbb=False,
                                           name='ROAM-Care (BBM)'), True, None),
    ('ROAM-Care (pooled CP)', lambda: P.ROAMCare(bounds_pooled, beta=BETA, base=mk_ts(), sw_pen=PEN, confirm=CONFIRM,
                                                 name='ROAM-Care (pooled CP)'), True, None),
    ('Conformal+priority', lambda: P.ROAMCare(B, beta=BETA, base=P.PriorityPick(), sw_pen=PEN, confirm=CONFIRM,
                                              name='Conformal+priority'), False, None),
    ('NB-IoT only', lambda: P.Fixed(5, 'NB-IoT only'), False, None),
]


class _Open:
    """A bound that admits every radio (used to obtain the Neural-TS ablation from the same code path)."""
    key = 'open'

    def upper(self, ctx, env=None):
        return np.zeros((len(np.atleast_2d(ctx)), 4))


results = {}
for name, mk, learn, _ in policies:
    t1 = time.time()
    pol = mk()
    results[name] = run(pol, R_tr if learn else [], R_te)
    T = sum(o['T'] for o in results[name])
    print('%-24s out %.3f%%  sw/h %.2f  mJ/pkt %.2f  (%.0f s)' % (
        name, 100 * sum(o['outage_s'] for o in results[name]) / T, 3600 * sum(o['switches'] for o in results[name]) / T,
        1e3 * sum(o['E'] for o in results[name]) / max(1, sum(o['delivered'] for o in results[name])), time.time() - t1),
        flush=True)

# ------------------------------------------------------------------ sweeps (Pareto): beta for ROAM-Care, thresholds for RSSI
sweep = {}
if seed < 3:
    for beta in (0.1, 0.3, 0.4):
        pol = P.ROAMCare(B, beta=beta, base=mk_ts(), sw_pen=PEN, confirm=CONFIRM, name='ROAM b=%g' % beta)
        sweep[('ROAM-Care', beta)] = run(pol, R_tr, R_te)
    for up, down in ((6, 0), (14, 6), (18, 10)):
        sweep[('RSSI-threshold', (up, down))] = run(P.RSSIThreshold(up=up, down=down), [], R_te)
    for beta in (0.1, 0.3, 0.4):
        sweep[('Conformal+priority', beta)] = run(P.ROAMCare(B, beta=beta, base=P.PriorityPick(), sw_pen=PEN,
                                                            confirm=CONFIRM), [], R_te)
    print('sweeps done %.0f s' % (time.time() - t0), flush=True)

# ------------------------------------------------------------------ decision-time cost of ROAM-Care on this CPU
pol = P.ROAMCare(B, beta=BETA, base=mk_ts(), sw_pen=PEN, confirm=CONFIRM)
ctxs = R_te[0]['ctx'][::10][:300]
t1 = time.perf_counter()
Ub = B.upper(ctxs)
t_bound = (time.perf_counter() - t1) / len(ctxs)
pol._U = Ub
t1 = time.perf_counter()
for i, c in enumerate(ctxs):
    pol.decide(c, i, False)
t_dec = (time.perf_counter() - t1) / len(ctxs)
meta = dict(seed=seed, n=(N_TR, N_CAL, N_TE), alpha=ALPHA, beta=BETA, pen=PEN, confirm=CONFIRM, source=dict(TR.SOURCE),
            t_bound_ms=1e3 * t_bound, t_decide_ms=1e3 * t_dec, n_cal=len(Xc), n_test_pts=len(Xt),
            route_T=[r['T'] for r in R_te], route_env=[[int((r['env'] == e).sum()) for e in range(3)] for r in R_te],
            basement=[bool(r['basement']) for r in R_te])
pickle.dump(dict(meta=meta, cover=cover, results=results, sweep=sweep), open(os.path.join(out, 'seed%d.pkl' % seed), 'wb'))
print('finished %.0f s' % (time.time() - t0), flush=True)
