"""Sensitivity of ROAM-Care and Conformal+priority to the miscoverage level alpha (beta fixed at 0.2).
Usage: python sens_alpha.py <seed> [<seed> ...]   -> out/sens_seed<seed>.pkl
Routes, splits and seeds are those of run_experiments.py, so results at alpha = 0.2 reproduce the main run.
"""
import os, sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import env as EN, sim as S, conformal as C, policies as P

torch.set_num_threads(1)
N_TR, N_CAL, N_TE = 200, 100, 150
BETA, PEN, CONFIRM = 0.2, 0.1, 2
for seed in map(int, sys.argv[1:]):
    t0 = time.time()
    rng = np.random.default_rng(1000 + seed)
    R_tr = [EN.make_route(rng) for _ in range(N_TR)]
    R_cal = [EN.make_route(rng) for _ in range(N_CAL)]
    R_te = [EN.make_route(rng) for _ in range(N_TE)]
    for r in R_tr + R_cal + R_te:
        S.contexts(r)
    Xtr, Ytr, _ = C.collect(R_tr); Xc, Yc, Ec = C.collect(R_cal)
    res = {}
    for a in (0.05, 0.1, 0.3):
        B = C.OutageBound(alpha=a, seed=seed).fit(Xtr, Ytr).calibrate(Xc, Yc, Ec)
        B.key = 'mondrian%g' % a
        for name, mk, learn in (('ROAM-Care', lambda: P.ROAMCare(B, beta=BETA, base=P.NeuralTS(seed=seed, retrain=1000),
                                                                    sw_pen=PEN, confirm=CONFIRM), True),
                                ('Conformal+priority', lambda: P.ROAMCare(B, beta=BETA, base=P.PriorityPick(), sw_pen=PEN,
                                                                             confirm=CONFIRM), False)):
            pol = mk()
            rg = np.random.default_rng(seed * 7 + 1)
            if learn:
                for r in R_tr:
                    S.run_route(r, pol, rg, mbb=True)
            out = []
            for r in R_te:
                o = S.run_route(r, pol, np.random.default_rng(r['seed']), mbb=True)
                o.pop('log', None); out.append(o)
            res[(name, a)] = out
            T = sum(o['T'] for o in out)
            print(seed, name, a, 'out %.3f%%' % (100 * sum(o['outage_s'] for o in out) / T),
                  'mJ/pkt %.2f' % (1e3 * sum(o['E'] for o in out) / sum(o['delivered'] for o in out)), flush=True)
    pickle.dump(res, open('out/sens_seed%d.pkl' % seed, 'wb'))
    print('seed', seed, 'done %.0f s' % (time.time() - t0), flush=True)
