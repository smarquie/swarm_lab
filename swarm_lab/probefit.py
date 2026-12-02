"""Fit of the single-round probes (P1, P3-P8, two types) of Stage 2, under two counting rules.

Every probe shows the receiver its own round-0 answer b and one round of planted messages; the readout is the
pairwise log-odds of a target meaning t (the planted a, or the third meaning c in P3) against b:
    L = L0 + E,     E = -w_self (own answer shown) + evidence for t from the messages,
and x ~ Binomial(m, logistic(L)) for the samples on t or b. L0 is a random question effect, as in p9fit.

Counting rules for n messages stating the same meaning t:
    paper:    per sender type h, w_h * l * [1 + w_dup (n_h - 1)]: copies of one type are discounted by w_dup,
              messages of different types add fully (the rule of the paper's Definition 1).
    revised:  the first message counts its sender's vote value v_T; the k-th (k >= 2), of any type, counts
              eta * kappa^(k-2) * v_T: every further source is discounted, and less and less.
Also fitted: a free value per probe ("free"), against which each rule's adequacy is judged by AIC.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

GX, GW = np.polynomial.hermite_e.hermegauss(40)
GLW = np.log(GW / GW.sum())

# probe -> list of (sender role, meaning) ; roles: S sender type, alt third type, same receiver's type
from .experiments import PROBES  # noqa: E402


def data(rows):
    """Per question and target meaning: the turn-0 counts and, for each probe, (counts, messages)."""
    Q = []
    for r in rows:
        if r.get("skipped"):
            continue
        show = (r.get("prompt_options") or {}).get("show_own_answer", True)
        b = r["b"]
        for tk in ("a", "c"):
            t = r.get(tk)
            if t is None or t == b:
                continue
            c0 = r["belief0"]["counts"]
            obs = []
            for arm, A in r["arms"].items():
                if (tk == "c") != (arm == "P3 implausible"):
                    continue
                cnt = A["belief"]["counts"]
                x = cnt.get(str(t), 0); m = x + cnt.get(str(b), 0)
                sign = {"a": 1 if tk == "a" else 0, "b": -1, "c": 1 if tk == "c" else 0}
                msgs = [(who, sign[mm]) for who, mm in PROBES[arm]]
                obs.append((arm, x, m, msgs, show))
            Q.append(((c0.get(str(t), 0), c0.get(str(t), 0) + c0.get(str(b), 0)), obs))
    return Q


ROLE_V = {"S": "vS", "alt": "valt", "same": "vsame"}


def evidence(rule, P, arm, msgs, show):
    E = -P["w_self"] if show else 0.0
    if rule.startswith("free"):
        return P["s_" + arm]
    if arm == "P3 implausible":                           # the planted meaning is the implausible one
        return E + P["vimpl"]
    pos = [who for who, sg in msgs if sg > 0]
    neg = [who for who, sg in msgs if sg < 0]             # echo: messages restating b
    E -= sum(P[ROLE_V[w]] * P["omega"] for w in neg)
    if rule.startswith("paper"):
        for role in set(pos):
            n = pos.count(role)
            E += P[ROLE_V[role]] * (1 + P["wdup"] * (n - 1))
    else:
        for k, role in enumerate(pos):
            E += P[ROLE_V[role]] * (1.0 if k == 0 else P["eta"] * P["kappa"] ** (k - 1))
    return E


def _names(rule, Q):
    show = any(o[4] for _, obs in Q for o in obs)
    arms = sorted({o[0] for _, obs in Q for o in obs})
    if rule.startswith("free"):
        return ["s_" + a for a in arms] + (["pi_fix"] if rule.endswith("+fixed") else [])
    common = (["w_self"] if show else []) + ["vS", "valt", "vsame", "vimpl", "omega"]
    extra = ["pi_fix"] if rule.endswith("+fixed") else []
    return common + (["wdup"] if rule.startswith("paper") else ["eta", "kappa"]) + extra


def _nodes(P, mu, sg):
    """Quadrature for L0: normal, plus (if pi_fix is a parameter) an atom of questions on which the receiver
    cannot be moved at all, the paper's knowing agent."""
    L0 = mu + sg * GX
    if "pi_fix" not in P:
        return L0, GLW
    pf = min(max(P["pi_fix"], 1e-6), 1 - 1e-6)
    return np.append(L0, -60.0), np.append(GLW + np.log1p(-pf), np.log(pf))


def negll(th, names, rule, Q):
    P = dict(zip(names, th[:-2])); P.setdefault("w_self", 0.0)
    mu, sg = th[-2], th[-1]
    L0, LW = _nodes(P, mu, sg)
    tot = 0.0
    for (x0, m0), obs in Q:
        x = np.array([x0] + [o[1] for o in obs]); m = np.array([m0] + [o[2] for o in obs])
        D = np.array([0.0] + [evidence(rule, P, o[0], o[3], o[4]) for o in obs])
        L = L0[:, None] + D[None, :]
        tot += np.logaddexp.reduce((x * L - m * np.logaddexp(0, L)).sum(1) + LW)
    return -tot


def fit(rows, rule):
    Q = data(rows)
    names = _names(rule, Q)
    lo = {"wdup": 0, "eta": 0, "kappa": 0, "omega": 0, "pi_fix": 0}
    hi = {"wdup": 3, "eta": 3, "kappa": 1, "omega": 3, "pi_fix": 0.95}
    bnds = [((-40, 40) if n.startswith("s_") else (lo.get(n, 0), hi.get(n, 40))) for n in names] + [(-15, 15), (0.05, 15)]
    x0 = np.array([0.0 if n.startswith("s_") else {"wdup": 0.2, "eta": 0.2, "kappa": 0.5, "omega": 0.5,
                                                    "pi_fix": 0.1}.get(n, 5.0)
                   for n in names] + [-3.0, 2.0])
    best = None
    for s in range(4):
        st = x0 if s == 0 else x0 * np.random.default_rng(s).uniform(0.6, 1.4, len(x0)) + (0 if rule != "free" else 0)
        st = np.clip(st, [b[0] for b in bnds], [b[1] for b in bnds])
        res = minimize(negll, st, args=(names, rule, Q), method="L-BFGS-B", bounds=bnds, options={"maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    P = dict(zip(names, best.x[:-2]))
    k = len(names) + 2
    return {"rule": rule, "params": P, "mu": best.x[-2], "sigma": best.x[-1], "negll": best.fun,
            "aic": 2 * best.fun + 2 * k, "k": k, "_Q": Q, "_names": names, "_theta": best.x}


def arm_fit(res):
    """Observed and predicted mean share on the target, per probe (prediction given each question's baseline)."""
    Q, names, th = res["_Q"], res["_names"], res["_theta"]
    P = dict(zip(names, th[:-2])); P.setdefault("w_self", 0.0)
    mu, sg = th[-2], th[-1]
    L0, LW = _nodes(P, mu, sg)
    out = {}
    for (x0, m0), obs in Q:
        lw = LW + x0 * L0 - m0 * np.logaddexp(0, L0); w = np.exp(lw - lw.max()); w /= w.sum()
        for arm, x, m, msgs, show in obs:
            if not m:
                continue
            D = evidence(res["rule"], P, arm, msgs, show)
            out.setdefault(arm, [[], []])
            out[arm][0].append(x / m); out[arm][1].append(float(w @ expit(L0 + D)))
    return {a: (round(float(np.mean(v[0])), 3), round(float(np.mean(v[1])), 3)) for a, v in out.items()}


def compare(rows):
    res = {rule: fit(rows, rule) for rule in ("free", "free+fixed", "paper", "revised", "revised+fixed")}
    return {
        "params_paper": {k: round(float(v), 3) for k, v in res["paper"]["params"].items()},
        "params_revised": {k: round(float(v), 3) for k, v in res["revised"]["params"].items()},
        "dAIC_paper_vs_free": round(res["paper"]["aic"] - res["free"]["aic"], 1),
        "dAIC_revised_vs_free": round(res["revised"]["aic"] - res["free"]["aic"], 1),
        "params_revised_fixed": {k: round(float(v), 3) for k, v in res["revised+fixed"]["params"].items()},
        "dAIC_revised_fixed_vs_free": round(res["revised+fixed"]["aic"] - res["free"]["aic"], 1),
        "dAIC_revised_fixed_vs_free_fixed": round(res["revised+fixed"]["aic"] - res["free+fixed"]["aic"], 1),
        "arms_paper": arm_fit(res["paper"]), "arms_revised": arm_fit(res["revised"]),
        "arms_revised_fixed": arm_fit(res["revised+fixed"]),
    }
