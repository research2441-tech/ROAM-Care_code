"""Aggregate the per-seed results of run_experiments.py into results_summary.json.

Metrics per policy (time-weighted over all test routes of a seed, then mean and 95% t-interval over seeds):
outage time (% of route time with no usable link), radio switches per hour, energy per delivered report (mJ),
delivery ratio, alarm loss, mean delivery latency. Route-level paired tests: Wilcoxon signed-rank of ROAM-Care against
each baseline on per-route outage fraction, switches per hour and energy per delivered report, pooled over seeds,
Holm-corrected within each metric; Cliff's delta as effect size.
"""
import glob, json, os, pickle, sys
import numpy as np
from scipy import stats

OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'
runs = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(os.path.join(OUT, 'seed*.pkl')))]
seeds = [r['meta']['seed'] for r in runs]
POL = list(runs[0]['results'].keys())
REF = 'ROAM-Care'


def totals(res):
    T = sum(o['T'] for o in res); D = sum(o['delivered'] for o in res)
    return dict(outage=100 * sum(o['outage_s'] for o in res) / T, sw_h=3600 * sum(o['switches'] for o in res) / T,
                mj_pkt=1e3 * sum(o['E'] for o in res) / max(D, 1), pdr=100 * D / sum(o['n_pk'] for o in res),
                alarm_loss=100 * sum(o['alarm_lost'] for o in res) / max(1, sum(o['n_alarm'] for o in res)),
                latency=float(np.nanmean([o['latency'] for o in res])), mw=1e3 * sum(o['E'] for o in res) / T,
                parts=(1e3 * np.sum([o['E_parts'] for o in res], 0) / max(D, 1)).tolist(),
                share=(np.sum([o['share'] * o['T'] for o in res], 0) / T).tolist(),
                env_out=[100 * sum(o['outage_env'][e] for o in res) / max(1, sum(o['env_s'][e] for o in res)) for e in range(3)])


def per_route(res):
    return dict(outage=np.array([o['outage_s'] / o['T'] for o in res]),
                sw_h=np.array([3600 * o['switches'] / o['T'] for o in res]),
                mj_pkt=np.array([1e3 * o['E'] / max(o['delivered'], 1) for o in res]))


def ci(v):
    v = np.asarray(v, float); m = v.mean()
    if len(v) < 2:
        return [m, m, m]
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [m, m - h, m + h]


def cliff(a, b):
    a = np.asarray(a); b = np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


S = dict(seeds=seeds, policies=POL, metrics={}, tests={}, coverage={}, sweep={}, meta={})
for p in POL:
    tt = [totals(r['results'][p]) for r in runs]
    S['metrics'][p] = {k: ci([t[k] for t in tt]) for k in ('outage', 'sw_h', 'mj_pkt', 'pdr', 'alarm_loss', 'latency', 'mw')}
    S['metrics'][p]['parts'] = np.mean([t['parts'] for t in tt], 0).tolist()
    S['metrics'][p]['share'] = np.mean([t['share'] for t in tt], 0).tolist()
    S['metrics'][p]['env_out'] = np.mean([t['env_out'] for t in tt], 0).tolist()
    S['metrics'][p]['per_seed'] = tt

# paired route-level tests: ROAM-Care vs each other policy
for metric in ('outage', 'sw_h', 'mj_pkt'):
    raw = {}
    for p in POL:
        if p == REF:
            continue
        a = np.concatenate([per_route(r['results'][REF])[metric] for r in runs])
        b = np.concatenate([per_route(r['results'][p])[metric] for r in runs])
        d = a - b
        if np.allclose(d, 0):
            pv = 1.0
        else:
            pv = float(stats.wilcoxon(a, b, zero_method='wilcox').pvalue)
        raw[p] = dict(p=pv, delta=float(cliff(a, b)), n=len(a), med_ref=float(np.median(a)), med_b=float(np.median(b)),
                      frac_better=float(np.mean(a < b)), frac_worse=float(np.mean(a > b)))
    # Holm within metric
    order = sorted(raw, key=lambda k: raw[k]['p'])
    m = len(order); prev = 0
    for i, k in enumerate(order):
        adj = min(1.0, max(prev, (m - i) * raw[k]['p'])); prev = adj
        raw[k]['p_holm'] = adj
    S['tests'][metric] = raw

# paired route-level bootstrap of the relative change of ROAM-Care against each baseline (ratio of totals)
rng_b = np.random.default_rng(12345)
S['boot'] = {}
for p in POL:
    if p == REF:
        continue
    A = [o for r in runs for o in r['results'][REF]]; Bq = [o for r in runs for o in r['results'][p]]
    n = len(A)
    arr = lambda L, k: np.array([o[k] for o in L], float)
    TA, TB = arr(A, 'T'), arr(Bq, 'T')
    oa, ob = arr(A, 'outage_s'), arr(Bq, 'outage_s'); sa, sb = arr(A, 'switches'), arr(Bq, 'switches')
    ea, eb = arr(A, 'E'), arr(Bq, 'E'); da, db = arr(A, 'delivered'), arr(Bq, 'delivered')
    out = {k: [] for k in ('outage', 'sw_h', 'mj_pkt')}
    for _ in range(2000):
        i = rng_b.integers(0, n, n)
        out['outage'].append(100 * (oa[i].sum() / TA[i].sum() / max(ob[i].sum() / TB[i].sum(), 1e-12) - 1))
        out['sw_h'].append(100 * (sa[i].sum() / TA[i].sum() / max(sb[i].sum() / TB[i].sum(), 1e-12) - 1))
        out['mj_pkt'].append(100 * (ea[i].sum() / da[i].sum() / (eb[i].sum() / db[i].sum()) - 1))
    S['boot'][p] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}

# conformal coverage
for key in runs[0]['cover']:
    if key == 'point_auroc':
        S['coverage']['point_auroc'] = np.mean([r['cover']['point_auroc'] for r in runs], 0).tolist()
        continue
    c = [r['cover'][key] for r in runs]
    S['coverage'][str(key)] = dict(
        per_radio=[ci([x['per_radio'][j] for x in c]) for j in range(4)],
        joint=ci([x['joint'] for x in c]),
        per_env_joint=[ci([x['per_env'][e][1] for x in c]) for e in range(3)],
        per_env_radio=[[float(np.mean([x['per_env'][e][0][j] for x in c])) for j in range(4)] for e in range(3)],
        mean_U=np.mean([x['mean_U'] for x in c], 0).tolist(), excl=np.mean([x['excl'] for x in c], 0).tolist(),
        true_over=np.mean([x['true_over'] for x in c], 0).tolist(), width=np.mean([x['width'] for x in c], 0).tolist())

# Pareto sweeps (seeds that ran them) plus the main operating points of the same seeds
sw_runs = [r for r in runs if r['sweep']]
pts = {}
for r in sw_runs:
    for (name, par), res in r['sweep'].items():
        pts.setdefault('%s|%s' % (name, par), []).append(totals(res))
    for name, par in (('ROAM-Care', 0.2), ('Conformal+priority', 0.2), ('RSSI-threshold', (10, 3)), ('Neural-TS', None),
                      ('LinUCB', None), ('DQN', None), ('NB-IoT only', None)):
        pts.setdefault('%s|%s' % (name, par), []).append(totals(r['results'][name]))
cisd = lambda v: ci(v) + [float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]
S['sweep'] = {k: dict(outage=cisd([t['outage'] for t in v]), mj_pkt=cisd([t['mj_pkt'] for t in v]), sw_h=cisd([t['sw_h'] for t in v]),
                      n=len(v)) for k, v in pts.items()}
S['sweep_seeds'] = [r['meta']['seed'] for r in sw_runs]

# meta: data sources, route statistics, timing
m0 = runs[0]['meta']
S['meta'] = dict(n=m0['n'], alpha=m0['alpha'], beta=m0['beta'], pen=m0['pen'], confirm=m0['confirm'], source=m0['source'],
                 t_bound_ms=ci([r['meta']['t_bound_ms'] for r in runs]), t_decide_ms=ci([r['meta']['t_decide_ms'] for r in runs]),
                 n_cal=int(np.mean([r['meta']['n_cal'] for r in runs])), n_test_pts=int(np.mean([r['meta']['n_test_pts'] for r in runs])))
T = np.concatenate([r['meta']['route_T'] for r in runs]); EV = np.concatenate([r['meta']['route_env'] for r in runs])
S['routes'] = dict(n=int(len(T)), T_med_min=float(np.median(T) / 60), T_iqr_min=[float(np.percentile(T, 25) / 60), float(np.percentile(T, 75) / 60)],
                   env_frac=(EV.sum(0) / EV.sum()).tolist(), basement=float(np.mean(np.concatenate([r['meta']['basement'] for r in runs]))),
                   hours=float(T.sum() / 3600))
# alpha sensitivity (sens_alpha.py) on the seeds that ran it, with alpha = 0.2 taken from the main runs of the same seeds
S['sens'] = {}
sens = {int(f.split('seed')[-1].split('.')[0]): pickle.load(open(f, 'rb')) for f in glob.glob(os.path.join(OUT, 'sens_seed*.pkl'))}
if sens:
    by_seed = {r['meta']['seed']: r for r in runs}
    for name in ('ROAM-Care', 'Conformal+priority'):
        for a in (0.05, 0.1, 0.2, 0.3):
            tt = []
            for sd_, d_ in sorted(sens.items()):
                res = by_seed[sd_]['results'][name] if a == 0.2 else d_[(name, a)]
                tt.append(totals(res))
            S['sens']['%s|%g' % (name, a)] = {k: ci([t[k] for t in tt]) + [float(np.std([t[k] for t in tt], ddof=1)) if len(tt) > 1 else 0.0]
                                             for k in ('outage', 'mj_pkt', 'sw_h')}
    S['sens_seeds'] = sorted(sens)
json.dump(S, open(os.path.join(OUT, 'results_summary.json'), 'w'), indent=1, default=float)

# console digest
print('seeds', seeds, 'routes', S['routes']['n'], 'hours %.0f' % S['routes']['hours'])
for p in POL:
    q = S['metrics'][p]
    print('%-24s out %.3f [%.3f,%.3f]  sw/h %.2f  mJ/pkt %.2f  pdr %.2f  alarm %.2f  lat %.1f' % (
        p, *q['outage'], q['sw_h'][0], q['mj_pkt'][0], q['pdr'][0], q['alarm_loss'][0], q['latency'][0]))
for metric, d in S['tests'].items():
    print(metric, {k: (round(v['p_holm'], 4), round(v['delta'], 3)) for k, v in d.items()})
for k, v in S['coverage'].items():
    if k != 'point_auroc':
        print('cover', k, 'joint %.3f' % v['joint'][0], 'radio', [round(x[0], 3) for x in v['per_radio']], 'excl', [round(x, 3) for x in v['excl']])
for k, v in sorted(S['sweep'].items()):
    print('sweep %-34s out %.3f  mJ/pkt %.2f  sw/h %.2f (n=%d)' % (k, v['outage'][0], v['mj_pkt'][0], v['sw_h'][0], v['n']))
