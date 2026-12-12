"""Split conformal upper bounds on the short-horizon outage fraction of each radio.

For radio r, a gradient-boosted quantile regressor q_r(x) is fitted on training routes to the (1 - alpha_r) quantile
of y_r(t) = fraction of the next H seconds with negative link margin. On calibration routes the non-conformity score
s = y - q_r(x) is computed at decision instants spaced H seconds apart, and the bound is
    U_r(x) = min(1, q_r(x) + s_(k)),   k = ceil((n + 1)(1 - alpha_r)),
which covers a new y_r with probability at least 1 - alpha_r when calibration and test points are exchangeable.
With alpha_r = alpha / 4 the four bounds hold simultaneously with probability at least 1 - alpha (union bound).
A Mondrian variant calibrates separately in each environment (home, street, clinic).
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import sim as S

G0 = 4 * S.N_FEAT_R


def radio_x(ctx, r):
    """Features of radio r: its own probe statistics plus environment, speed and time in environment."""
    ctx = np.atleast_2d(ctx)
    return np.c_[ctx[:, r * S.N_FEAT_R:(r + 1) * S.N_FEAT_R], ctx[:, G0:G0 + 5]]


class OutageBound:
    def __init__(self, alpha=0.1, n_radios=4, mondrian=True, seed=0):
        self.alpha_r = alpha / n_radios
        self.mondrian = mondrian
        self.models = [HistGradientBoostingRegressor(loss='quantile', quantile=1 - self.alpha_r, max_iter=200,
                                                     learning_rate=0.08, max_leaf_nodes=31, random_state=seed)
                       for _ in range(n_radios)]
        self.qhat = [None] * n_radios

    def fit(self, X, Y):
        for r, mdl in enumerate(self.models):
            mdl.fit(radio_x(X, r), Y[:, r])
        return self

    def calibrate(self, X, Y, env):
        self.n_cal = len(X)
        for r, mdl in enumerate(self.models):
            s = Y[:, r] - mdl.predict(radio_x(X, r))
            groups = range(3) if self.mondrian else [None]
            self.qhat[r] = {}
            for g in groups:
                sg = s if g is None else s[env == g]
                n = len(sg)
                k = int(np.ceil((n + 1) * (1 - self.alpha_r)))
                self.qhat[r][g] = np.inf if k > n else float(np.sort(sg)[k - 1])
        return self

    def upper(self, ctx, env=None):
        ctx = np.atleast_2d(ctx)
        if env is None:
            env = np.argmax(ctx[:, G0:G0 + 3], axis=1)
        env = np.atleast_1d(env)
        out = np.empty((len(ctx), len(self.models)))
        for r, mdl in enumerate(self.models):
            base = mdl.predict(radio_x(ctx, r))
            if self.mondrian:
                add = np.array([self.qhat[r][int(e)] for e in env])
            else:
                add = self.qhat[r][None]
            out[:, r] = np.clip(base + add, 0.0, 1.0)
        return out

    def point(self, ctx):
        ctx = np.atleast_2d(ctx)
        return np.c_[[np.clip(m.predict(radio_x(ctx, r)), 0, 1) for r, m in enumerate(self.models)]].T


def collect(routes, rng=None, every=S.H):
    """Policy-independent (context, target) pairs at instants spaced `every` seconds apart."""
    X, Y, E = [], [], []
    for rt in routes:
        ctx = S.contexts(rt)
        m = rt['q'] - S.RD.SENS[:, None]
        for t in range(S.DECISION, rt['T'] - S.H - 1, every):
            X.append(ctx[t]); Y.append([S.window_target(m, t, r) for r in range(4)]); E.append(rt['env'][t])
    return np.array(X, np.float32), np.array(Y), np.array(E)
