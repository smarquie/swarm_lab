"""Combined model: the registered belief update plus (i) a conflict discount on the belief side and
(ii) conformity and switching-cost terms on the utility side.

Belief side (per agent, as in swarm_lab.stage3.Agent), with one change:
    when an agent's neighbours do not all report the same answer in a round, every neighbour message of that
    round counts lam_c times its usual weight (lam_c = 1 is the registered model).
    lam_c is calibrated per model x prompt on the conflict probes (C1/C2 against P1), not on swarm data.
Belief  pi_t = softmax(S_t).

Utility side (per agent type, fitted top-down on swarm answers):
    U_t(x) = pi_t(x) + c_conf * (share of neighbours whose last answer is x) + c_stay * 1{x = own last answer}
    choice: P(x) proportional to exp(beta * U_t(x))  (likelihood); argmax U_t with ties kept (simulation).
c_conf = c_stay = 0 and beta -> infinity is the registered model (answer = mode of belief).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import minimize

from .stage3 import _logb0, _obs


POOL_ALPHA = 0.0   # pseudo-samples from the pooled round-0 belief of all agents (a common prior); 0 = registered


def _s0(row, i, F, K):
    """Round-0 score: kappa0 * log of the agent's sampled belief, smoothed toward the pooled round-0 belief."""
    if POOL_ALPHA <= 0:
        return F["kappa0"] * _logb0(row["rounds"][0][i]["belief"], K)
    pooled = np.full(K, 1e-3)
    for a in row["rounds"][0]:
        for k, c in (a["belief"] or {"counts": {}})["counts"].items():
            pooled[int(k)] += c
    pooled /= pooled.sum()
    v = np.full(K, 1e-3)
    for k, c in (row["rounds"][0][i]["belief"] or {"counts": {}})["counts"].items():
        v[int(k)] += c
    v = v + POOL_ALPHA * pooled
    return F["kappa0"] * np.log(v / v.sum())


class Agent:
    def __init__(self, s0, model, P, lam_c=1.0):
        self.S0, self.D, self.model, self.P, self.lam_c = s0, np.zeros_like(s0), model, P, lam_c
        self.own_count, self.last_from, self.sources = Counter(), {}, {}

    def step(self, own_prev, msgs):
        p = self.P
        E = np.zeros_like(self.D)
        E[own_prev] += p["w_self"] * (1.0 if self.own_count[own_prev] == 0 else p["r_self"])
        self.own_count[own_prev] += 1
        conflict = len({x for _, _, x in msgs}) > 1
        f = self.lam_c if conflict else 1.0
        for nb, model, x in msgs:
            v = p["v_same"] if model == self.model else p["v_alt"]
            last = self.last_from.get(nb)
            if last is not None and last[0] == x:
                E[x] += f * p["r"] * last[1]
                continue
            srcs = self.sources.setdefault(x, set())
            k = len(srcs)
            w = v * (1.0 if k == 0 else p["eta"] * p["kappa"] ** (k - 1))
            srcs.add(nb)
            E[x] += f * w
            self.last_from[nb] = (x, w)
        self.D = p["delta"] * self.D + E
        return self.S0 + self.D


def tenure(hist, i):
    """Consecutive rounds (up to and including the last) in which agent i has held its last answer."""
    x, n = hist[-1][i], 0
    for prof in reversed(hist):
        if prof[i] != x:
            break
        n += 1
    return n


def softmax(S):
    z = S - S.max()
    e = np.exp(z)
    return e / e.sum()


# ------------------------------------------------------------------ belief side: calibrate lam_c on probes
def probe_odds(rows, F, lam_c):
    """Predicted mean share on own answer for P1 / C1 / C2 / two types, from the registered update."""
    out = {"P1 one other": [], "C1 conflict": [], "C2 conflict, same type": [], "two types": []}
    msgs = {"P1 one other": [("claude", "a")], "C1 conflict": [("claude", "a"), ("qwen", "d")],
            "C2 conflict, same type": [("claude", "a"), ("claude", "d")],
            "two types": [("claude", "a"), ("qwen", "a")]}
    for r in rows:
        K = r["n_clusters"]
        for arm, ms in msgs.items():
            ag = Agent(F["kappa0"] * _logb0(r["belief0"], K), r["receiver"], F["params"], lam_c)
            S = ag.step(r["b"], [(j, m, r[x]) for j, (m, x) in enumerate(ms)])
            out[arm].append(softmax(S)[r["b"]])
    return {k: float(np.mean(v)) for k, v in out.items()}


def observed_probe(rows):
    out = {k: [] for k in ("P1 one other", "C1 conflict", "C2 conflict, same type", "two types")}
    for r in rows:
        for k in out:
            c = r["arms"][k]["belief"]["counts"]
            out[k].append(c.get(str(r["b"]), 0) / sum(c.values()))
    return {k: float(np.mean(v)) for k, v in out.items()}


def _odds(p):
    return (1 - p) / p


def conflict_ratio(m):
    return 0.5 * (_odds(m["C1 conflict"]) + _odds(m["C2 conflict, same type"])) / _odds(m["P1 one other"])


def calibrate_lam(rows, F):
    target = np.log(conflict_ratio(observed_probe(rows)))
    grid = np.linspace(0.5, 1.2, 281)
    vals = [np.log(conflict_ratio(probe_odds(rows, F, g))) for g in grid]
    i = int(np.argmin([abs(v - target) for v in vals]))
    return float(grid[i]), {"observed_ratio": float(np.exp(target)), "fitted_ratio": float(np.exp(vals[i])),
                            "registered_ratio": float(conflict_ratio(probe_odds(rows, F, 1.0)))}


# ------------------------------------------------------------------ utility side
def _beliefs_onestep(row, reg, lam):
    """Beliefs of every agent in every round t >= 1, driven by the observed previous profile."""
    prompt = row.get("prompt", "A_neutral")
    K, adj, models = row["n_clusters"], np.array(row["adjacency"]), row["agents"]
    obs = _obs(row)
    agents = []
    for i, m in enumerate(models):
        F = reg["fits"][f"{m}|{prompt}"]
        agents.append(Agent(_s0(row, i, F, K), m, F["params"],
                            lam.get(f"{m}|{prompt}", 1.0)))
    out = []
    for t in range(1, len(obs)):
        prev = obs[t - 1]
        for i, ag in enumerate(agents):
            nbs = list(np.nonzero(adj[i])[0])
            S = ag.step(prev[i], [(j, models[j], prev[j]) for j in nbs])
            share = np.zeros(K)
            for j in nbs:
                share[prev[j]] += 1 / len(nbs)
            stay = np.zeros(K); stay[prev[i]] = 1
            out.append((models[i], prompt, softmax(S), share, stay, obs[t][i], tenure(obs[:t], i)))
    return out


def type_key(model, prompt, by):
    return model if by == "model" else f"{model}|{prompt}"


UPARAMS = ("c_conf", "c_stay", "logbeta", "c_hab")


def _nll(theta, items):
    c_conf, c_stay, lb, c_hab = theta
    beta = np.exp(lb)
    tot = 0.0
    for pi, share, stay, y, ten in items:
        U = beta * (pi + c_conf * share + (c_stay + c_hab * (ten - 1)) * stay)
        U -= U.max()
        tot -= U[y] - np.log(np.exp(U).sum())
    return tot


def fit_utility(rows, reg, lam, by="model", free=("c_conf", "c_stay", "logbeta")):
    data = {}
    for r in rows:
        for m, pr, pi, share, stay, y, ten in _beliefs_onestep(r, reg, lam):
            data.setdefault(type_key(m, pr, by), []).append((pi, share, stay, y, ten))
    fits = {}
    for k, items in data.items():
        def f(th):
            full = dict(c_conf=0.0, c_stay=0.0, logbeta=np.log(30.0), c_hab=0.0)
            full.update(dict(zip(free, th)))
            if not -8 < full["logbeta"] < 8:
                return 1e12
            return _nll([full[n] for n in UPARAMS], items)
        best = None
        for s in ([0.0, 0.0, 3.0, 0.0], [0.3, 0.3, 2.0, 0.5], [0.0, 0.5, 4.0, 1.0], [0.5, 0.0, 3.0, 0.2]):
            st = [s[UPARAMS.index(n)] for n in free]
            r = minimize(f, st, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-6})
            if best is None or r.fun < best.fun:
                best = r
        full = dict(c_conf=0.0, c_stay=0.0, logbeta=np.log(30.0), c_hab=0.0)
        full.update(dict(zip(free, best.x)))
        fits[k] = {"c_conf": float(full["c_conf"]), "c_stay": float(full["c_stay"]), "c_hab": float(full["c_hab"]),
                   "beta": float(np.exp(full["logbeta"])), "nll": float(best.fun), "n": len(items),
                   "k": len(free)}
    return fits


def loglik(rows, reg, lam, U, by="model"):
    tot, n = 0.0, 0
    for r in rows:
        for m, pr, pi, share, stay, y, ten in _beliefs_onestep(r, reg, lam):
            u = U[type_key(m, pr, by)]
            tot -= _nll([u["c_conf"], u["c_stay"], np.log(u["beta"]), u.get("c_hab", 0.0)], [(pi, share, stay, y, ten)])
            n += 1
    return tot, n


def predict(row, reg, lam, U, by="model", mode="trajectory"):
    """Answer profiles by round (argmax of utility, ties keep the previous answer)."""
    prompt = row.get("prompt", "A_neutral")
    K, adj, models = row["n_clusters"], np.array(row["adjacency"]), row["agents"]
    obs = _obs(row)
    agents = []
    for i, m in enumerate(models):
        F = reg["fits"][f"{m}|{prompt}"]
        agents.append(Agent(_s0(row, i, F, K), m, F["params"],
                            lam.get(f"{m}|{prompt}", 1.0)))
    pred = [list(obs[0])]
    for t in range(1, len(obs)):
        prev = pred[-1] if mode == "trajectory" else obs[t - 1]
        new = []
        for i, ag in enumerate(agents):
            nbs = list(np.nonzero(adj[i])[0])
            S = ag.step(prev[i], [(j, models[j], prev[j]) for j in nbs])
            u = U.get(type_key(models[i], prompt, by), {"c_conf": 0.0, "c_stay": 0.0}) if U else {"c_conf": 0.0, "c_stay": 0.0}
            share = np.zeros(K)
            for j in nbs:
                share[prev[j]] += 1 / len(nbs)
            Ux = softmax(S) + u["c_conf"] * share
            hist = pred if mode == "trajectory" else obs[:t]
            Ux[prev[i]] += u["c_stay"] + u.get("c_hab", 0.0) * (tenure(hist, i) - 1)
            best = np.flatnonzero(Ux >= Ux.max() - 1e-12)
            new.append(prev[i] if prev[i] in best else int(best[0]))
        pred.append(new)
    return pred


def simulate(row, reg, lam, U, by="model", rng=None):
    """One stochastic run from round 0: each agent draws its answer from the logit choice rule."""
    rng = rng or np.random.default_rng()
    prompt = row.get("prompt", "A_neutral")
    K, adj, models = row["n_clusters"], np.array(row["adjacency"]), row["agents"]
    obs = _obs(row)
    agents = []
    for i, m in enumerate(models):
        F = reg["fits"][f"{m}|{prompt}"]
        agents.append(Agent(_s0(row, i, F, K), m, F["params"],
                            lam.get(f"{m}|{prompt}", 1.0)))
    pred = [list(obs[0])]
    for t in range(1, len(obs)):
        prev = pred[-1]
        new = []
        for i, ag in enumerate(agents):
            nbs = list(np.nonzero(adj[i])[0])
            S = ag.step(prev[i], [(j, models[j], prev[j]) for j in nbs])
            u = U[type_key(models[i], prompt, by)]
            share = np.zeros(K)
            for j in nbs:
                share[prev[j]] += 1 / len(nbs)
            Ux = softmax(S) + u["c_conf"] * share
            Ux[prev[i]] += u["c_stay"] + u.get("c_hab", 0.0) * (tenure(pred, i) - 1)
            z = u["beta"] * Ux
            p = np.exp(z - z.max()); p /= p.sum()
            new.append(int(rng.choice(K, p=p)))
        pred.append(new)
    return pred
