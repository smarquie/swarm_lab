"""The ideal testimony weight beta_T* (specification, section 3.7).

For agent i at round 1, the ideal posterior pi_bar given the shared clues, its own clues and its neighbours' round-0
messages, when each neighbour is a decisive agent applying the ideal update to its own clues, is

    pi_bar(x)  oc  pi_0(x) prod_c lambda_c(x)  *  Pr(neighbours' messages | x*=x, S_i),

where the second factor is computed by sampling the generator's allocation of the remaining elimination clues
(one per rival not eliminated by S_i, dealt to `depth` holders) under the hypothesis x* = x. The generator's
rejection step (H1-H3) is not reproduced in this likelihood; this is recorded as an approximation.
beta_T* minimises the mean KL(pi_bar || p^1(beta)) over agents and problems, with p^1(beta) the belief of Lemma 1
at round 1 under alpha = 1, omega = infinity, beta_R = 0.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from . import model as mA
from .networks import neighbours
from .problems import strict_argmax


def ideal_message(G, elim_sets, K):
    lp = G.copy()
    for e in elim_sets:
        lp[list(e)] = -np.inf
    p = np.exp(lp - lp.max()); p /= p.sum()
    a = strict_argmax(np.where(np.isfinite(lp), lp, -1e300))
    a = int(np.argmax(p)) if a is None else a
    return a, mA.round5(p[a])


def _sample_blocks(rng, items, k):
    order = list(rng.permutation(len(items)))
    cuts = sorted(rng.choice(np.arange(1, len(items)), k - 1, replace=False)) if k > 1 else []
    return [[items[int(j)] for j in b] for b in np.split(np.array(order, int), cuts)]


def ideal_posterior(problem, adj, i, rng, S=400):
    K, G, k = problem.K, problem.G(), problem.depth
    own = [problem.clues[c].elim for c in problem.seats[i]]
    E_i = set().union(*own) if own else set()
    nb = neighbours(adj, i)
    obs = {j: ideal_message(G, [problem.clues[c].elim for c in problem.seats[j]], K) for j in nb}
    others = [j for j in range(problem.N) if j != i]
    w = np.zeros(K)
    for x in range(K):
        if x in E_i:
            continue
        R = [frozenset([y]) for y in range(K) if y != x and y not in E_i]
        n_hold = k - 1 if own else k
        if n_hold == 0:
            hit = all(obs[j] == ideal_message(G, [], K) for j in nb) if not R else False
            w[x] = float(hit)
            continue
        if len(R) < n_hold:
            continue
        hits = 0
        for _ in range(S):
            holders = list(rng.choice(others, n_hold, replace=False))
            blocks = _sample_blocks(rng, R, n_hold)
            seat = {h: b for h, b in zip(holders, blocks)}
            ok = all(ideal_message(G, seat.get(j, []), K) == obs[j] for j in nb)
            hits += ok
        w[x] = hits / S
    prior = np.exp(G - G.max()) * w
    if prior.sum() == 0:
        return None, obs
    return prior / prior.sum(), obs


def model_round1(problem, i, obs, beta):
    K = problem.K
    lp = problem.G().copy()
    for c in problem.seats[i]:
        lp[list(problem.clues[c].elim)] = -np.inf
    for a, kap in obs.values():
        lp = lp + beta * mA.log_q(a, kap, K)
    p = np.exp(lp - lp[np.isfinite(lp)].max()); return p / p.sum()


def beta_T_star(problems_adj, seed=0, S=400):
    """problems_adj: list of (problem, adjacency). Returns beta_T*, the mean KL at the optimum, and the cases."""
    rng = np.random.default_rng(seed)
    cases = []
    for p, adj in problems_adj:
        for i in range(p.N):
            if not neighbours(adj, i):
                continue
            pib, obs = ideal_posterior(p, adj, i, rng, S)
            if pib is not None:
                cases.append((p, i, obs, pib))

    def kl(beta):
        tot = 0.0
        for p, i, obs, pib in cases:
            q = model_round1(p, i, obs, beta)
            m = pib > 0
            tot += float((pib[m] * (np.log(pib[m]) - np.log(np.maximum(q[m], 1e-300)))).sum())
        return tot / len(cases)

    r = minimize_scalar(kl, bounds=(0, 5), method="bounded")
    return dict(beta_T_star=float(r.x), mean_kl=float(r.fun), kl_at_1=kl(1.0), kl_at_0=kl(0.0), n_cases=len(cases))
