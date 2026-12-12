"""Coverage of the conformal bounds as a function of the number of calibration routes (alpha = 0.2, Mondrian).
Usage: python calib_size.py <seed> [...]  -> out/calib_seed<seed>.json
The regressors are fitted once on the training routes; calibration uses the first k calibration routes, repeated over
20 random subsets per k, and coverage is measured on the decisions of all 150 test routes."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import env as EN, sim as S, conformal as C

N_TR, N_CAL, N_TE = 200, 100, 150
for seed in map(int, sys.argv[1:]):
    rng = np.random.default_rng(1000 + seed)
    R_tr = [EN.make_route(rng) for _ in range(N_TR)]
    R_cal = [EN.make_route(rng) for _ in range(N_CAL)]
    R_te = [EN.make_route(rng) for _ in range(N_TE)]
    Xtr, Ytr, _ = C.collect(R_tr); Xt, Yt, Et = C.collect(R_te)
    cal = [C.collect([r]) for r in R_cal]
    B = C.OutageBound(alpha=0.2, seed=seed).fit(Xtr, Ytr)
    out = {}
    rs = np.random.default_rng(seed)
    for k in (5, 10, 25, 50, 100):
        joint, excl = [], []
        for rep in range(20 if k < 100 else 1):
            idx = rs.choice(N_CAL, k, replace=False)
            Xc = np.concatenate([cal[i][0] for i in idx]); Yc = np.concatenate([cal[i][1] for i in idx])
            Ec = np.concatenate([cal[i][2] for i in idx])
            B.calibrate(Xc, Yc, Ec)
            U = B.upper(Xt, Et)
            joint.append(float((Yt <= U).all(1).mean())); excl.append(float((U > 0.2).mean()))
        out[k] = dict(joint_mean=float(np.mean(joint)), joint_min=float(np.min(joint)), joint_p10=float(np.percentile(joint, 10)),
                      excl=float(np.mean(excl)), n_points=int(np.mean([sum(len(cal[i][0]) for i in rs.choice(N_CAL, k, replace=False)) for _ in range(3)])))
        print(seed, k, out[k], flush=True)
    json.dump(out, open('out/calib_seed%d.json' % seed, 'w'), indent=1)
