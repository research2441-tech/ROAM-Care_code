"""Record one test route of seed 0 under RSSI-threshold and ROAM-Care for the example-trace figure.
Reproduces the seed-0 routes and bound of run_experiments.py, trains ROAM-Care online on the training routes, then
replays a test route that visits all three environments and the clinic basement. Writes out/trace_example.npz.
"""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import radios as RD, env as EN, sim as S, conformal as C, policies as P

torch.set_num_threads(1)
seed = 0
N_TR, N_CAL, N_TE = 200, 100, 150
ALPHA, BETA, PEN, CONFIRM = 0.2, 0.2, 0.1, 2
rng = np.random.default_rng(1000 + seed)
R_tr = [EN.make_route(rng) for _ in range(N_TR)]
R_cal = [EN.make_route(rng) for _ in range(N_CAL)]
R_te = [EN.make_route(rng) for _ in range(N_TE)]
for r in R_tr + R_cal + R_te:
    S.contexts(r)
Xtr, Ytr, Etr = C.collect(R_tr); Xc, Yc, Ec = C.collect(R_cal)
B = C.OutageBound(alpha=ALPHA, seed=seed).fit(Xtr, Ytr).calibrate(Xc, Yc, Ec)
B.key = 'mondrian0.2'
pol = P.ROAMCare(B, beta=BETA, base=P.NeuralTS(seed=seed, retrain=1000), sw_pen=PEN, confirm=CONFIRM)
rg = np.random.default_rng(seed * 7 + 1)
for r in R_tr:
    S.run_route(r, pol, rg, mbb=True)
# a test route with all three environments, a basement visit and a moderate length
cand = [i for i, r in enumerate(R_te) if r['basement'] and len(set(r['env'].tolist())) == 3 and 2400 < r['T'] < 4200]
i = cand[0]
rt = R_te[i]
o_roam = S.run_route(rt, pol, np.random.default_rng(rt['seed']), mbb=True, record=True)
o_rssi = S.run_route(rt, P.RSSIThreshold(), np.random.default_rng(rt['seed']), mbb=False, record=True)
log = o_roam['log']
np.savez('out/trace_example.npz', idx=i, env=rt['env'], m=rt['q'] - RD.SENS[:, None], T=rt['T'],
         act_roam=o_roam['active'], out_roam=o_roam['outage'], act_rssi=o_rssi['active'], out_rssi=o_rssi['outage'],
         dec_t=np.array([e['t'] for e in log]), dec_U=np.array([e['U'] for e in log]), dec_y=np.array([e['y'] for e in log]),
         dec_arm=np.array([e['arm'] for e in log]))
print('route', i, 'T', rt['T'], 'outage ROAM', int(o_roam['outage'].sum()), 'RSSI', int(o_rssi['outage'].sum()),
      'switches', o_roam['switches'], o_rssi['switches'])
