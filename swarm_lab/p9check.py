"""Does the bounded update fit probe P9? Goodness-of-fit checks, one prompt condition at a time.

Three checks, on the same likelihood as p9fit (binomial sample counts, random question effect):

1. Against a free description. The "saturated" model gives every arm and turn its own free shift
   (L_t = L0_q + theta[arm, t]): it describes the data as well as any model with this random-effect structure
   can, without any theory. If the bounded update (8 parameters) loses little likelihood against it (AIC), its
   structure is adequate; if it loses a lot, the theory misses something the data show.
2. Predictive check. From the fitted model, each question's later readouts are simulated given its own
   turn-0 readout (its baseline is drawn from the posterior given that readout alone), and the mean share of
   samples on the planted answer is computed for every arm and turn. A cell is covered if the observed mean
   lies in the 90% band of the simulations.
3. Out of sample in time. The model is fitted on turns 1-2 only and predicts turns 3-4 of every arm, against
   the naive forecast that nothing changes after turn 2.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import p9fit
from .p9fit import _GH_LW, _GH_X, _paths, _unpack, build


def _state(items_so_far):
    """History of the own-answer items shown so far (meaning sign and original/adopted), the only
    question-specific input of the update: the saturated model gets a free shift for each."""
    return tuple((it[2], it[3]) for items in items_so_far for it in items if it[0] == "own")


def _keys(obs):
    out = []
    for qi, arm, design, seq in obs:
        ks = []
        for t in range(1, len(seq) + 1):
            ks.append((arm, t, _state([s[0] for s in seq[:t]])))
        out.append(ks)
    return out


def _cells(obs):
    return sorted({k for ks in _keys(obs) for k in ks}, key=str)


def _sat_negll(theta, cells, obs, base, nq):
    th = dict(zip(cells, theta[:-2]))
    mu, sigma = theta[-2], theta[-1]
    L0 = mu + sigma * _GH_X
    X = [[] for _ in range(nq)]; M = [[] for _ in range(nq)]; D = [[] for _ in range(nq)]
    for qi, x, m in base:
        X[qi].append(x); M[qi].append(m); D[qi].append(0.0)
    for (qi, arm, design, seq), ks in zip(obs, _keys(obs)):
        for (items, x, m), k in zip(seq, ks):
            X[qi].append(x); M[qi].append(m); D[qi].append(th[k])
    total = 0.0
    for x, m, d in zip(X, M, D):
        x, m, d = map(np.array, (x, m, d))
        L = L0[:, None] + d[None, :]
        total += np.logaddexp.reduce((x * L - m * np.logaddexp(0, L)).sum(1) + _GH_LW)
    return -total


def saturated(rows):
    obs, base, qids = build(rows)
    cells = _cells(obs)
    th0 = np.array([0.0] * len(cells) + [-2.0, 2.0])
    bnds = [(-20, 20)] * len(cells) + [(-15, 15), (0.05, 15)]
    res = minimize(_sat_negll, th0, args=(cells, obs, base, len(qids)), method="L-BFGS-B", bounds=bnds,
                   options={"maxiter": 5000})
    return {"negll": float(res.fun), "k": len(cells) + 2, "aic": float(2 * res.fun + 2 * (len(cells) + 2))}


def _observed_shares(obs):
    out = {}
    for qi, arm, design, seq in obs:
        for t, (items, x, m) in enumerate(seq, start=1):
            if m:
                out.setdefault((arm, t), []).append(x / m)
    return {k: float(np.mean(v)) for k, v in out.items()}


def predictive(result, rows, n_sim=400, seed=0):
    """Simulated 90% bands for the mean planted share of every arm and turn, given each question's baseline."""
    rng = np.random.default_rng(seed)
    obs, base, nq = result["_obs"]
    free = result["free"]
    p = _unpack(result["_theta"][:len(free)], free)
    mu, sigma = result["_theta"][-2], result["_theta"][-1]
    nodes = mu + sigma * _GH_X
    post = {}
    for qi, x, m in base:                                  # posterior over L0 given the turn-0 readout only
        lw = _GH_LW + x * nodes - m * np.logaddexp(0, nodes)
        w = np.exp(lw - lw.max()); post[qi] = w / w.sum()
    paths = _paths(p, obs)
    sims = {}
    for _ in range(n_sim):
        L0 = {qi: rng.choice(nodes, p=w) for qi, w in post.items()}
        acc = {}
        for (qi, arm, design, seq), ds in zip(obs, paths):
            for t, ((items, x, m), d) in enumerate(zip(seq, ds), start=1):
                if m:
                    acc.setdefault((arm, t), []).append(rng.binomial(m, expit(L0[qi] + d)) / m)
        for k, v in acc.items():
            sims.setdefault(k, []).append(np.mean(v))
    obs_sh = _observed_shares(obs)
    cells = {}
    for k in sorted(sims):
        lo, hi = np.percentile(sims[k], [5, 95])
        cells[f"{k[0]} t{k[1]}"] = {"observed": round(obs_sh[k], 3), "predicted": round(float(np.mean(sims[k])), 3),
                                    "band90": [round(float(lo), 3), round(float(hi), 3)],
                                    "covered": bool(lo <= obs_sh[k] <= hi)}
    return cells


def later_turns(rows, k=2, free=None):
    """Fit on turns 1..k only, then predict turns k+1.. of every arm (all parameters are identified by turn 2).
    Compared with the naive forecast that each arm's share stays where it was at turn k."""
    train = [dict(r, arms={a: v[:k] for a, v in r["arms"].items()}) for r in rows]
    res = p9fit.fit(train, free or p9fit.MAIN, n_starts=3)
    full = p9fit.fit(rows, free or p9fit.MAIN, n_starts=1)
    theta = np.array([res["params"][kk] for kk in full["free"]] + [res["L0_mu"], res["L0_sigma"]])
    cells = predictive(dict(full, _theta=theta), rows, n_sim=300)
    later = {c: v for c, v in cells.items() if int(c.rsplit("t", 1)[1]) > k}
    naive = []
    for c, v in later.items():
        arm = c.rsplit(" t", 1)[0]
        naive.append(abs(v["observed"] - cells[f"{arm} t{k}"]["observed"]))
    return {"covered": sum(v["covered"] for v in later.values()), "n": len(later),
            "mean_abs_error": round(float(np.mean([abs(v["observed"] - v["predicted"]) for v in later.values()])), 3),
            "naive_mean_abs_error": round(float(np.mean(naive)), 3), "cells": later}


def check(rows, free=None):
    main = p9fit.fit(rows, free or p9fit.MAIN, n_starts=3)
    sat = saturated(rows)
    cells = predictive(main, rows)
    return {
        "params": {k: round(main["params"][k], 3) for k in main["free"]},
        "aic_model": round(main["aic"], 1), "aic_saturated": round(sat["aic"], 1),
        "delta_aic_model_minus_saturated": round(main["aic"] - sat["aic"], 1),
        "k_model": len(main["free"]) + 2, "k_saturated": sat["k"],
        "cells_covered": sum(v["covered"] for v in cells.values()), "n_cells": len(cells),
        "mean_abs_error_share": round(float(np.mean([abs(v["observed"] - v["predicted"]) for v in cells.values()])), 3),
        "cells": cells,
        "later_turns": later_turns(rows, free=free),
    }
