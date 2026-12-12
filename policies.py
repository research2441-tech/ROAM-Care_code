"""Radio-selection policies: RSSI-threshold switching, LinUCB, DQN, neural-linear Thompson sampling, and ROAM-Care
(Thompson sampling restricted to radios whose conformal outage bound is within the clinical budget, with
make-before-break switching ahead of a predicted outage)."""
import numpy as np
import torch
import torch.nn as nn
import radios as RD
import sim as S

N_ARMS = RD.N_ARMS
D = 4 * S.N_FEAT_R + S.N_FEAT_G
PRIORITY = [1, 3, 4, 5]                 # RSSI rule: BLE CI 100 ms > Thread > LoRaWAN > NB-IoT C-DRX
ENERGY_ORDER = [3, 2, 1, 0, 4, 6, 5]    # cheapest first (Thread, BLE 400/100/30 ms, LoRa, NB RAI, NB C-DRX)


def margin(ctx, r):
    return ctx[r * S.N_FEAT_R] * 30.0


class RSSIThreshold:
    name = 'RSSI-threshold'
    mbb = False

    def __init__(self, up=10.0, down=3.0, ttt=2, seed=0):
        self.up, self.down, self.ttt = up, down, ttt
        self.cnt = 0

    def reset(self):
        self.cnt = 0; self.cur = None

    def decide(self, ctx, t, lost):
        cur = getattr(self, 'cur', None)
        if cur is not None and not lost and margin(ctx, RD.ARM_RADIO[cur]) >= self.down:
            # move up only after the better radio stays above the up threshold for ttt probes
            better = [a for a in PRIORITY[:PRIORITY.index(cur)] if margin(ctx, RD.ARM_RADIO[a]) >= self.up]
            self.cnt = self.cnt + 1 if better else 0
            if better and self.cnt >= self.ttt:
                self.cur = better[0]; self.cnt = 0
            return self.cur, {}
        cand = [a for a in PRIORITY if margin(ctx, RD.ARM_RADIO[a]) >= self.up and (cur is None or a != cur or not lost)]
        self.cur = cand[0] if cand else PRIORITY[-1]
        self.cnt = 0
        return self.cur, {}

    def update(self, *a):
        pass


class Fixed:
    mbb = True

    def __init__(self, arm, name):
        self.arm, self.name = arm, name

    def reset(self):
        pass

    def decide(self, ctx, t, lost):
        return self.arm, {}

    def update(self, *a):
        pass


def _x(ctx):
    return np.r_[ctx, 1.0]


class LinUCB:
    name = 'LinUCB'
    mbb = True

    def __init__(self, alpha=0.5, lam=1.0, seed=0):
        d = D + 1
        self.A = np.stack([lam * np.eye(d) for _ in range(N_ARMS)]); self.b = np.zeros((N_ARMS, d))
        self.Ainv = np.stack([np.eye(d) / lam for _ in range(N_ARMS)])
        self.alpha = alpha

    def reset(self):
        pass

    def decide(self, ctx, t, lost, allowed=None):
        x = _x(ctx)
        theta = np.einsum('aij,aj->ai', self.Ainv, self.b)
        mu = theta @ x
        bonus = self.alpha * np.sqrt(np.einsum('i,aij,j->a', x, self.Ainv, x))
        score = mu + bonus                               # reward = -cost
        return int(np.argmax(score)), {}

    def update(self, ctx, arm, cost, nxt):
        x = _x(ctx); r = -cost
        Ai = self.Ainv[arm]
        Ax = Ai @ x
        self.Ainv[arm] = Ai - np.outer(Ax, Ax) / (1 + x @ Ax)    # Sherman-Morrison
        self.b[arm] += r * x


class MLP(nn.Module):
    def __init__(self, d, h=64, k=32, out=N_ARMS):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, k), nn.ReLU())
        self.head = nn.Linear(k, out)

    def forward(self, x):
        return self.head(self.body(x))


class DQN:
    name = 'DQN'
    mbb = True

    def __init__(self, gamma=0.8, seed=0, eps_steps=60000, lr=1e-3):
        torch.manual_seed(seed); self.rng = np.random.default_rng(seed)
        self.q = MLP(D); self.tgt = MLP(D); self.tgt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = []; self.cap = 50000; self.steps = 0; self.gamma = gamma; self.eps_steps = eps_steps
        self.explore = True

    def reset(self):
        pass

    def decide(self, ctx, t, lost):
        eps = max(0.05, 1 - self.steps / self.eps_steps) if self.explore else 0.0
        if self.rng.random() < eps:
            return int(self.rng.integers(N_ARMS)), {}
        with torch.no_grad():
            return int(torch.argmax(self.q(torch.from_numpy(ctx)[None]))), {}

    def update(self, ctx, arm, cost, nxt):
        self.buf.append((ctx, arm, -cost, nxt if nxt is not None else ctx, nxt is None))
        if len(self.buf) > self.cap:
            self.buf.pop(0)
        self.steps += 1
        if len(self.buf) < 500 or self.steps % 2:
            return
        idx = self.rng.integers(0, len(self.buf), 64)
        b = [self.buf[i] for i in idx]
        x = torch.tensor(np.stack([e[0] for e in b])); a = torch.tensor([e[1] for e in b])
        r = torch.tensor([e[2] for e in b], dtype=torch.float32); x2 = torch.tensor(np.stack([e[3] for e in b]))
        done = torch.tensor([e[4] for e in b], dtype=torch.float32)
        with torch.no_grad():
            y = r + self.gamma * (1 - done) * self.tgt(x2).max(1).values
        qa = self.q(x).gather(1, a[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(qa, y)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        if self.steps % 1000 == 0:
            self.tgt.load_state_dict(self.q.state_dict())


class NeuralTS:
    """Neural-linear Thompson sampling: an MLP learns a 32-d representation h(x) by regressing the observed cost of
    each arm; each arm keeps a Bayesian linear model of the reward on h with posterior N(A^-1 b, nu^2 A^-1)."""
    name = 'Neural-TS'
    mbb = True

    def __init__(self, nu=0.25, lam=1.0, seed=0, retrain=2000, lr=1e-3):
        torch.manual_seed(seed); self.rng = np.random.default_rng(seed)
        self.net = MLP(D); self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.k = 32; self.nu, self.lam = nu, lam
        self.buf = []; self.steps = 0; self.retrain = retrain
        self._reset_post()

    def _reset_post(self):
        self.A = np.stack([self.lam * np.eye(self.k) for _ in range(N_ARMS)])
        self.Ainv = np.stack([np.eye(self.k) / self.lam for _ in range(N_ARMS)])
        self.b = np.zeros((N_ARMS, self.k))

    def reset(self):
        pass

    def _h(self, ctx):
        with torch.no_grad():
            return self.net.body(torch.from_numpy(np.atleast_2d(ctx))).numpy().astype(float)

    def scores(self, ctx):
        h = self._h(ctx)[0]
        out = np.empty(N_ARMS)
        for a in range(N_ARMS):
            mu = self.Ainv[a] @ self.b[a]
            L = np.linalg.cholesky(self.nu ** 2 * self.Ainv[a] + 1e-9 * np.eye(self.k))
            th = mu + L @ self.rng.standard_normal(self.k)
            out[a] = th @ h
        return out

    def decide(self, ctx, t, lost, allowed=None, penalty=None):
        s = self.scores(ctx)
        if penalty is not None:
            s = s - penalty
        if allowed is not None:
            s = np.where(allowed, s, -np.inf)
        return int(np.argmax(s)), {}

    def update(self, ctx, arm, cost, nxt):
        self.buf.append((ctx, arm, -cost))
        h = self._h(ctx)[0]
        Ai = self.Ainv[arm]; Ah = Ai @ h
        self.Ainv[arm] = Ai - np.outer(Ah, Ah) / (1 + h @ Ah)
        self.b[arm] += -cost * h
        self.steps += 1
        if self.steps % self.retrain == 0:
            self._fit()

    def _fit(self, epochs=3):
        X = torch.tensor(np.stack([e[0] for e in self.buf[-30000:]])); A = torch.tensor([e[1] for e in self.buf[-30000:]])
        R = torch.tensor([e[2] for e in self.buf[-30000:]], dtype=torch.float32)
        n = len(X)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, 128):
                j = perm[i:i + 128]
                pred = self.net(X[j]).gather(1, A[j][:, None]).squeeze(1)
                loss = ((pred - R[j]) ** 2).mean()
                self.opt.zero_grad(); loss.backward(); self.opt.step()
        # rebuild the linear posteriors on the new representation
        self._reset_post()
        H = self._h(X.numpy()); a_np = A.numpy(); r_np = R.numpy()
        for a in range(N_ARMS):
            Ha = H[a_np == a]
            self.A[a] += Ha.T @ Ha
            self.b[a] = Ha.T @ r_np[a_np == a]
            self.Ainv[a] = np.linalg.inv(self.A[a])


class ROAMCare:
    """Neural-linear TS over the arms whose radio has conformal outage upper bound U_r <= beta."""
    name = 'ROAM-Care'

    def __init__(self, bound, beta=0.10, seed=0, mbb=True, base=None, name=None, eta=0.5, sw_pen=0.5, confirm=2):
        self.bound, self.beta, self.mbb, self.eta = bound, beta, mbb, eta
        self.sw_pen, self.confirm = sw_pen, confirm
        self.cur = None; self.pend = None; self.pend_n = 0
        self.ts = base if base is not None else NeuralTS(seed=seed)
        if name:
            self.name = name

    def reset(self):
        pass

    def begin_route(self, route):
        self.cur = None; self.pend = None; self.pend_n = 0
        key = ('U', getattr(self.bound, 'key', id(self.bound)))
        if key not in route:
            route[key] = self.bound.upper(route['ctx'], route['env'])
        self._U = route[key]

    def decide(self, ctx, t, lost):
        U = self._U[t]
        # hysteretic admission: the active radio stays admissible while U <= beta, a new radio must reach eta * beta
        thr = np.full(4, self.eta * self.beta)
        if self.cur is not None:
            thr[RD.ARM_RADIO[self.cur]] = self.beta
        ok_r = U <= thr
        if lost:
            cur = int(np.argmax(ctx[4 * S.N_FEAT_R + S.N_FEAT_G - 4:]))   # active radio one-hot
            ok_r[cur] = False if ok_r.sum() > 1 else ok_r[cur]
        if not ok_r.any():
            ok_r[np.argmin(U)] = True
        allowed = ok_r[RD.ARM_RADIO]
        cur_ok = self.cur is not None and ok_r[RD.ARM_RADIO[self.cur]] and not lost
        pen = None
        if cur_ok:                                         # a voluntary radio change pays a decision-time penalty
            pen = np.where(RD.ARM_RADIO == RD.ARM_RADIO[self.cur], 0.0, self.sw_pen)
        if isinstance(self.ts, PriorityPick):
            a, _ = self.ts.decide(ctx, t, lost, allowed)
        else:
            a, _ = self.ts.decide(ctx, t, lost, allowed=allowed, penalty=pen)
        if cur_ok and RD.ARM_RADIO[a] != RD.ARM_RADIO[self.cur]:
            # voluntary change: the new radio must win `confirm` consecutive decisions
            self.pend_n = self.pend_n + 1 if self.pend == a else 1
            self.pend = a
            if self.pend_n < self.confirm:
                a = self.cur
            else:
                self.pend, self.pend_n = None, 0
        else:
            self.pend, self.pend_n = None, 0
        self.cur = a
        return a, dict(U=U, excluded=(~ok_r).astype(int))

    def update(self, ctx, arm, cost, nxt):
        self.ts.update(ctx, arm, cost, nxt)


class PriorityPick:
    """Conformal filter with a fixed cheapest-first order instead of a learner (ablation)."""
    def decide(self, ctx, t, lost, allowed):
        for a in ENERGY_ORDER:
            if allowed[a]:
                return a, {}
        return 5, {}

    def update(self, *a):
        pass
