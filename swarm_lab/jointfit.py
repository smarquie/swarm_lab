"""Joint fit of one receiver's update under one prompt, on all its single-agent data: the single-round probes
(P1, P3-P8) and the multi-round probe P9, which use the same questions.

One parameter set (the revised update of the paper):
    w_self, r_self         own answer: first statement, each repeat
    v_S, v_alt, v_same     first message from the sender type (Claude in the probes), the third type, own type
    v_impl                 first message for an implausible answer (copying test: ~ v_S means no copying)
    eta, kappa             k-th further source of the same meaning: eta * kappa^(k-2) of a first message
    r                      a sender repeating itself: r times its first weight
    delta                  memory
    omega                  echo of the receiver's own answer by another agent
    pi_fix                 share of questions on which the receiver cannot be moved (knowing agents)
    mu, sigma              prior log-odds of the planted answer against the own answer, across questions
Both likelihoods are binomial on the samples that give the planted or the own meaning, integrated over the
question effect; they share every parameter they both contain.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from . import p9fit, probefit

NAMES = ("w_self", "r_self", "v_S", "v_alt", "v_same", "v_impl", "eta", "kappa", "r", "delta", "omega", "pi_fix")
BOUNDS = {"w_self": (0, 40), "r_self": (0, 3), "v_S": (0, 40), "v_alt": (0, 40), "v_same": (0, 40),
          "v_impl": (0, 40), "eta": (0, 3), "kappa": (0, 1), "r": (0, 3), "delta": (0, 1), "omega": (0, 3),
          "pi_fix": (0, 0.95)}
START = {"w_self": 10, "r_self": 0.1, "v_S": 12, "v_alt": 12, "v_same": 12, "v_impl": 12, "eta": 0.2, "kappa": 0.5,
         "r": 0.1, "delta": 0.8, "omega": 0.5, "pi_fix": 0.1}


def _nodes(pi_fix, mu, sigma):
    L0 = mu + sigma * p9fit._GH_X
    pf = min(max(pi_fix, 1e-6), 1 - 1e-6)
    return np.append(L0, -60.0), np.append(p9fit._GH_LW + np.log1p(-pf), np.log(pf))


def _p9_negll(P, mu, sigma, p9data, show_own):
    obs, base, nq = p9data
    p = dict(w_self=P["w_self"] if show_own else 0.0, w_adopt=P["w_self"] if show_own else 0.0,
             r_self=P["r_self"], v_sender=P["v_S"], v_alt=P["v_alt"], v_impl=P["v_impl"], r=P["r"],
             eta=P["eta"], kappa=P["kappa"], rho=1.0, delta=P["delta"], c_switch=0.0, hyst=False)
    L0, LW = _nodes(P["pi_fix"], mu, sigma)
    tot = 0.0
    for x, m, D in p9fit._question_data(p, obs, base, nq):
        L = L0[:, None] + D[None, :]
        tot += np.logaddexp.reduce((x * L - m * np.logaddexp(0, L)).sum(1) + LW)
    return -tot


def _probe_negll(P, mu, sigma, Q):
    q = {"w_self": P["w_self"], "vS": P["v_S"], "valt": P["v_alt"], "vsame": P["v_same"], "vimpl": P["v_impl"],
         "omega": P["omega"], "eta": P["eta"], "kappa": P["kappa"]}
    L0, LW = _nodes(P["pi_fix"], mu, sigma)
    tot = 0.0
    for (x0, m0), obs in Q:
        x = np.array([x0] + [o[1] for o in obs]); m = np.array([m0] + [o[2] for o in obs])
        D = np.array([0.0] + [probefit.evidence("revised", q, o[0], o[3], o[4]) for o in obs])
        L = L0[:, None] + D[None, :]
        tot += np.logaddexp.reduce((x * L - m * np.logaddexp(0, L)).sum(1) + LW)
    return -tot


def fit(probe_rows, p9_rows, n_starts=4, seed=0):
    show_own = any((r.get("prompt_options") or {}).get("show_own_answer", True) for r in probe_rows)
    obs, base, qids = p9fit.build([r for r in p9_rows if not r.get("skipped")])
    p9data = (obs, base, len(qids))
    Q = probefit.data(probe_rows)
    names = [n for n in NAMES if show_own or n not in ("w_self", "r_self")]
    bnds = [BOUNDS[n] for n in names] + [(-15, 15), (0.05, 15)]

    def f(th):
        P = dict(zip(names, th[:-2])); P.setdefault("w_self", 0.0); P.setdefault("r_self", 0.0)
        return _p9_negll(P, th[-2], th[-1], p9data, show_own) + _probe_negll(P, th[-2], th[-1], Q)

    x0 = np.array([START[n] for n in names] + [-3.0, 2.0])
    rng = np.random.default_rng(seed)
    best = None
    for s in range(n_starts):
        st = x0 if s == 0 else np.clip(x0 * rng.uniform(0.5, 1.5, len(x0)), [b[0] for b in bnds], [b[1] for b in bnds])
        res = minimize(f, st, method="L-BFGS-B", bounds=bnds, options={"maxiter": 3000})
        if best is None or res.fun < best.fun:
            best = res
    P = dict(zip(names, best.x[:-2])); P.setdefault("w_self", 0.0); P.setdefault("r_self", 0.0)
    return {"params": {k: float(v) for k, v in P.items()}, "mu": float(best.x[-2]), "sigma": float(best.x[-1]),
            "negll": float(best.fun), "show_own": show_own, "n_probe_questions": len(Q), "n_p9_questions": len(qids),
            "kappa0": prior_scale(Q, P, best.x[-2], best.x[-1])}


def prior_scale(Q, P, mu, sigma):
    """kappa0: the slope that maps a question's smoothed sampled log-odds (planted vs own) into the fitted prior
    units: the posterior mean of L0 given that question's turn-0 readout, regressed through the origin on the
    smoothed log-odds, over the movable component. Used to put a swarm agent's round-0 beliefs in these units."""
    L0 = mu + sigma * p9fit._GH_X
    xs, ys = [], []
    for (x0, m0), obs in Q:
        if not m0:
            continue
        lw = p9fit._GH_LW + x0 * L0 - m0 * np.logaddexp(0, L0)
        w = np.exp(lw - lw.max()); w /= w.sum()
        xs.append(np.log((x0 + 0.5) / (m0 - x0 + 0.5))); ys.append(float(w @ L0))
    xs, ys = np.array(xs), np.array(ys)
    return float((xs @ ys) / (xs @ xs))
