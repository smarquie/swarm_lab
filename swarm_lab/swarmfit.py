"""Top-down fit: the agents' update parameters estimated directly from observed swarm runs.

Each agent i holds a score over the meanings of the question,
    S_i,t = kappa0 * s_i0 + D_i,t,      D_i,t = delta * D_i,t-1 + E_i,t,
where s_i0 is the log of its smoothed round-0 sampled belief (kappa0 maps it into the update's units) and
E_i,t sums the items shown in round t (Definition 1, revised counting rule):
    its own previous answer: w_self the first time it states a meaning, r_self * w_self for each repeat;
    a neighbour's answer x: v the first time any neighbour states x, eta * kappa^(k-2) * v for the k-th source of
    x, and r times the first-received weight when the same neighbour repeats x.
Receiver types (here Qwen and Claude) have their own w_self and v; the other parameters are shared.

Likelihood, conditional on the observed answers (they are the messages):
    belief readouts:  sample counts ~ Multinomial(n, softmax(S_i,t));
    answers:          P(answer = x) = softmax(beta * S_i,t)(x).
Replication: with the fitted parameters, each run is then simulated from round 0 alone (answers = modes).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

SHARED = ("r_self", "eta", "kappa", "r", "delta", "kappa0", "beta")
BOUNDS = {"w_self": (0, 30), "v": (0, 30), "r_self": (0, 2), "eta": (0, 2), "kappa": (0, 1), "r": (0, 2),
          "delta": (0, 1), "kappa0": (0.05, 10), "beta": (0.1, 50)}
START = {"w_self": 3.0, "v": 4.0, "r_self": 0.2, "eta": 0.3, "kappa": 0.5, "r": 0.2, "delta": 0.8, "kappa0": 1.0,
         "beta": 3.0}


def _s0(belief, K):
    v = np.full(K, 0.5)
    for k, c in belief["counts"].items():
        v[int(k)] += c
    return np.log(v / v.sum())


class Agent:
    def __init__(self, s0, own0):
        self.s0, self.D = s0, np.zeros_like(s0)
        self.own_count, self.last_from, self.sources = Counter(), {}, {}
        self.answer = own0

    def step(self, own_prev, msgs, p):
        E = np.zeros_like(self.D)
        j = self.own_count[own_prev]
        E[own_prev] += p["w_self"] * (1.0 if j == 0 else p["r_self"])
        self.own_count[own_prev] += 1
        for nb, x in msgs:
            last = self.last_from.get(nb)
            if last is not None and last[0] == x:
                E[x] += p["r"] * last[1]
                continue
            k = len(self.sources.setdefault(x, set()))
            w = p["v"] * (1.0 if k == 0 else p["eta"] * p["kappa"] ** (k - 1))
            self.sources[x].add(nb)
            E[x] += w
            self.last_from[nb] = (x, w)
        self.D = p["delta"] * self.D + E
        return p["kappa0"] * self.s0 + self.D


def _params(theta, types):
    p = {}
    i = 0
    for t in types:
        p[t] = {"w_self": theta[i], "v": theta[i + 1]}
        i += 2
    shared = dict(zip(SHARED, theta[i:i + len(SHARED)]))
    for t in types:
        p[t].update(shared)
    return p


def negll(theta, rows, types, use_answers=True):
    P = _params(theta, types)
    ll = 0.0
    for r in rows:
        R, K = r["rounds"], r["n_clusters"]
        adj = np.array(r["adjacency"])
        obs = [[a["answer"]["cluster"] for a in rnd] for rnd in R]
        agents = [Agent(_s0(R[0][i]["belief"], K), obs[0][i]) for i in range(len(R[0]))]
        for t in range(1, len(R)):
            for i, ag in enumerate(agents):
                p = P[r["agents"][i]]
                S = ag.step(obs[t - 1][i], [(j, obs[t - 1][j]) for j in np.nonzero(adj[i])[0]], p)
                b = R[t][i]["belief"]
                if b:
                    lp = S - logsumexp(S)
                    for k, c in b["counts"].items():
                        ll += c * lp[int(k)]
                if use_answers:
                    ll += p["beta"] * S[obs[t][i]] - logsumexp(p["beta"] * S)
    return -ll


def fit(rows, n_starts=6, seed=0):
    types = sorted({t for r in rows for t in r["agents"]})
    names = [f"{n}_{t}" for t in types for n in ("w_self", "v")] + list(SHARED)
    base = lambda n: "w_self" if n.startswith("w_self") else ("v" if n.startswith("v_") else n)  # noqa: E731
    x0 = np.array([START[base(n)] for n in names])
    bnds = [BOUNDS[base(n)] for n in names]
    rng = np.random.default_rng(seed)
    best = None
    for s in range(n_starts):
        st = x0 if s == 0 else np.clip(x0 * rng.uniform(0.3, 2.0, len(x0)), [b[0] for b in bnds], [b[1] for b in bnds])
        res = minimize(negll, st, args=(rows, types), method="L-BFGS-B", bounds=bnds, options={"maxiter": 3000})
        if best is None or res.fun < best.fun:
            best = res
    return {"types": types, "names": names, "theta": best.x, "negll": float(best.fun),
            "params": {n: round(float(v), 3) for n, v in zip(names, best.x)}}


def simulate(row, P):
    """Whole run from round 0: each agent answers the mode of its score."""
    R, K = row["rounds"], row["n_clusters"]
    adj = np.array(row["adjacency"])
    obs0 = [a["answer"]["cluster"] for a in R[0]]
    agents = [Agent(_s0(R[0][i]["belief"], K), obs0[i]) for i in range(len(obs0))]
    pred = [list(obs0)]
    for t in range(1, len(R)):
        prev = pred[-1]
        new = []
        for i, ag in enumerate(agents):
            S = ag.step(prev[i], [(j, prev[j]) for j in np.nonzero(adj[i])[0]], P[row["agents"][i]])
            best = np.flatnonzero(S == S.max())
            new.append(prev[i] if prev[i] in best else int(best[0]))
        pred.append(new)
    return pred
