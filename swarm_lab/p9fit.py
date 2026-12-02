"""Maximum-likelihood fit of the bounded update to probe P9, on the sample counts themselves.

What is measured. At every turn t of every arm, the receiver's belief is read from n samples. Only samples
giving the planted meaning a or the receiver's own initial meaning b enter: x = #a out of m = #a + #b, so
x ~ Binomial(m, sigmoid(L_t)), where L_t = log pi_t(a)/pi_t(b) is the pairwise log-odds of the paper.
Fitting counts (not log-odds of smoothed frequencies) handles the many readouts where all samples agree,
which pin L_t only from one side.

The update. Each round shows the receiver new items: its own previous answer, and the messages of that round.
With D_0 = 0,
    L_t = L0_q + D_t,     D_t = delta * D_{t-1} + E_t,     E_t = sum of the weights of the items shown in round t,
signed +1 for the planted meaning a, -1 for the own meaning b, 0 for any other meaning.
Item weights (the free parameters):
    own answer, first time this meaning is stated      w_self
    own answer, j-th repeat of the same meaning         w_self * r_self * rho^(j-1)
    message from a sender type T, first message seen     v_T            (T = sender, e.g. Claude, or alt, e.g. Qwen)
    same sender repeating, j-th repeat                   v_T * r * rho^(j-1)
    a further, distinct agent of type T saying a         v_T * eta      (corroboration by an independent source)
rho = 1 is the paper's constant replay weight; rho < 1 means a repeat counts less each time.
L0_q, the receiver's log-odds before any message, is a random effect, L0_q ~ N(mu, sigma^2), integrated out
by Gauss-Hermite quadrature (questions differ a lot in how firmly the receiver holds its answer).
Own answers after turn 0 are the receiver's recorded answers in that arm, so a receiver that switches to a
starts to reinforce a.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln

PARAMS = ("w_self", "w_adopt", "r_self", "v_sender", "v_alt", "v_impl", "r", "eta", "rho", "delta", "c_switch",
          "kappa")
BOUNDS = {"w_self": (0, 40), "w_adopt": (0, 40), "r_self": (0, 3), "v_sender": (0, 40), "v_alt": (0, 40),
          "v_impl": (0, 40), "r": (0, 3), "eta": (0, 3), "rho": (0, 1), "delta": (0, 1), "c_switch": (0, 40), "kappa": (0, 1)}
PRIOR_SD = 3.0


def _sign(cluster, a, b):
    return 1 if cluster == a else (-1 if cluster == b else 0)


def _arm_messages(row, arm, t):
    """Messages shown in round t of an arm, as (agent id, sender type). Reconstructs the design of the run."""
    S, alt = row.get("sender", "claude"), row.get("alt_sender", "qwen")
    design = row.get("design", 1)
    if arm == "own only":
        return []
    if arm == "nothing new":
        return [("agent2", S)] if t == 1 else []
    if arm == "replay":
        return [("agent2", S)]
    if arm == "other sender":
        return [("agent2", alt)] if t == 1 else []
    if arm == "implausible":
        return [("agent2", "implausible")] if t == 1 else []
    if arm == "new source":
        if design >= 2:
            return [(f"agent{t + 1}", S)]
        others = ["qwen", "claude"]                     # design 1 (first pilot): alternating types from turn 1
        return [(f"agent{t + 1}", others[(t - 1) % 2])]
    raise ValueError(arm)


def build(rows):
    """Turn P9 rows into observations: for each (question, arm) a sequence of rounds with their items and the
    counts (x, m) read at that turn, plus the turn-0 counts per question."""
    obs, base, qids = [], [], []
    for r in rows:
        if r.get("skipped"):
            continue
        a, b = r["a"], r["b"]
        if a == b:
            continue
        qi = len(qids); qids.append(r["qid"])
        c0 = r["belief0"]["counts"]
        base.append((qi, c0.get(str(a), 0), c0.get(str(a), 0) + c0.get(str(b), 0)))
        S, alt = r.get("sender", "claude"), r.get("alt_sender", "qwen")
        show_own = (r.get("prompt_options") or {}).get("show_own_answer", True)
        for arm, turns in r["arms"].items():
            a, qa = r["a"], qi
            if arm == "implausible":                      # a different planted meaning: its own baseline
                a = r["a_implausible"]
                qa = len(qids); qids.append(r["qid"] + ":implausible")
                base.append((qa, c0.get(str(a), 0), c0.get(str(a), 0) + c0.get(str(b), 0)))
            own_hist = [r["own0"]["cluster"]] + [t["answer"]["cluster"] for t in turns]
            own_seen, sender_seen, sources = {}, {}, set()
            seq = []
            for t, tr in enumerate(turns, start=1):
                items = []
                k = own_hist[t - 1]                       # own answer stated in round t-1, shown from turn t
                s = _sign(k, a, b)
                j = own_seen.get(k, 0); own_seen[k] = j + 1
                if s and show_own:                        # own original answer, or an answer adopted later
                    items.append(("own", j, s, "w_self" if k == r["own0"]["cluster"] else "w_adopt"))
                for agent, typ in _arm_messages(r, arm, t):
                    if agent in sender_seen:              # the same agent again: a replay
                        jj = sender_seen[agent]; sender_seen[agent] = jj + 1
                        items.append(("replay", jj, 1, "v_sender" if typ == S else "v_alt"))
                    else:
                        sender_seen[agent] = 1
                        kind = "first" if not sources else "corroborate"
                        kk = len(sources)                 # number of earlier sources of this meaning
                        sources.add(agent)
                        items.append((kind, kk, 1, "v_impl" if typ == "implausible" else
                                      ("v_sender" if typ == S else "v_alt")))
                cnt = tr["belief"]["counts"]
                x = cnt.get(str(a), 0); m = x + cnt.get(str(b), 0)
                seq.append((items, x, m))
            obs.append((qa, arm, r.get("design", 1), seq))
    return obs, base, qids


def _unpack(theta, free):
    p = dict(w_self=0.0, w_adopt=None, r_self=1.0, v_sender=0.0, v_alt=None, v_impl=None, r=1.0, eta=1.0, rho=1.0,
             delta=1.0, c_switch=0.0, kappa=1.0)
    p.update(zip(free, theta))
    if p["w_adopt"] is None:                   # not free: an adopted answer commits as much as the original
        p["w_adopt"] = p["w_self"]
    p["hyst"] = "c_switch" in free
    if p["v_alt"] is None:                     # not free: no sender-type effect
        p["v_alt"] = p["v_sender"]
    if p["v_impl"] is None:                    # not free: an implausible answer counts like any other
        p["v_impl"] = p["v_sender"]
    return p


def _weight(item, p):
    kind, j, s, v = item
    if kind == "own":
        w0 = p[v or "w_self"]
        w = w0 if j == 0 else w0 * p["r_self"] * p["rho"] ** (j - 1)
    elif kind == "first":
        w = p[v]
    elif kind == "corroborate":                           # the (j+1)-th source: eta * kappa^(j-1)
        w = p[v] * p["eta"] * p["kappa"] ** (j - 1)
    else:                                                 # replay: j-th repeat of the same agent
        w = p[v] * p["r"] * p["rho"] ** (j - 1)
    return s * w


_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(40)       # nodes/weights for N(0, 1)
_GH_LW = np.log(_GH_W / _GH_W.sum())


def _paths(p, obs):
    """D_t for every observation sequence, given parameters."""
    if p.get("hyst"):
        return _paths_hyst(p, obs)
    out = []
    for qi, arm, design, seq in obs:
        D, ds = 0.0, []
        for items, x, m in seq:
            D = p["delta"] * D + sum(_weight(it, p) for it in items)
            ds.append(D)
        out.append(ds)
    return out


def _paths_hyst(p, obs):
    """Switching-cost variant: messages add evidence that is never forgotten (delta = 1); the agent's own
    previous answer is not evidence but a state: switching away from it costs c_switch. So
    D_t = N_t + c_switch * s_t, with N_t the accumulated message evidence and s_t = +1 / -1 / 0 as the answer
    shown as the agent's own at round t is a / b / neither."""
    out = []
    for qi, arm, design, seq in obs:
        N, ds = 0.0, []
        for items, x, m in seq:
            N += sum(_weight(it, p) for it in items if it[0] != "own")
            s = next((it[2] for it in items if it[0] == "own"), 0)
            ds.append(N + p["c_switch"] * s)
        out.append(ds)
    return out


def _question_data(p, obs, base, nq):
    """Per question: arrays x, m, D (D = 0 for the turn-0 readout)."""
    X = [[] for _ in range(nq)]; Mm = [[] for _ in range(nq)]; Dd = [[] for _ in range(nq)]
    for qi, x, m in base:
        X[qi].append(x); Mm[qi].append(m); Dd[qi].append(0.0)
    for (qi, arm, design, seq), ds in zip(obs, _paths(p, obs)):
        for (items, x, m), D in zip(seq, ds):
            X[qi].append(x); Mm[qi].append(m); Dd[qi].append(D)
    return [(np.array(a), np.array(b), np.array(c)) for a, b, c in zip(X, Mm, Dd)]


def negll(theta, free, obs, base, nq):
    p = _unpack(theta[:len(free)], free)
    mu, sigma = theta[-2], theta[-1]
    L0 = mu + sigma * _GH_X                                   # quadrature nodes for L0_q
    total = 0.0
    for x, m, D in _question_data(p, obs, base, nq):
        L = L0[:, None] + D[None, :]                          # nodes x readouts
        ll = (x * L - m * np.logaddexp(0, L)).sum(1)          # binomial log-likelihood (no constant)
        total += np.logaddexp.reduce(ll + _GH_LW)
    return -total


def fit(rows, free=PARAMS, start=None, n_starts=4):
    obs, base, qids = build(rows)
    nq = len(qids)
    arms = {arm for _, arm, _, _ in obs}
    shown_own = any((r.get("prompt_options") or {}).get("show_own_answer", True) for r in rows)
    drop = set()
    if "implausible" not in arms: drop.add("v_impl")
    if "other sender" not in arms and not any(r.get("design", 1) < 2 for r in rows): drop.add("v_alt")
    if not shown_own: drop |= {"w_self", "w_adopt", "r_self", "c_switch"}
    if "new source" not in arms: drop |= {"eta", "kappa"}
    free = tuple(k for k in free if k not in drop)
    x0 = [dict(w_self=2, w_adopt=1, r_self=0.3, v_sender=3, v_alt=2, v_impl=2, r=0.3, eta=0.7, rho=0.5, delta=0.8,
               c_switch=2, kappa=0.5)[k]
          for k in free]
    if start:
        x0 = [start.get(k, v) for k, v in zip(free, x0)]
    th0 = np.array(x0 + [(start or {}).get("L0_mu", -2.0), (start or {}).get("L0_sigma", 2.0)])
    bnds = [BOUNDS[k] for k in free] + [(-15, 15), (0.05, 15)]
    best = None
    for jitter in range(n_starts):                                   # a few starts: the likelihood is not convex
        st = th0 if jitter == 0 else th0 * np.random.default_rng(jitter).uniform(0.5, 1.5, len(th0))
        st = np.clip(st, [b[0] for b in bnds], [b[1] for b in bnds])
        res = minimize(negll, st, args=(free, obs, base, nq), method="L-BFGS-B", bounds=bnds,
                       options={"maxiter": 3000})
        if best is None or res.fun < best.fun:
            best = res
    res = best
    p = _unpack(res.x[:len(free)], free)
    n_obs = len(base) + sum(len(s) for *_, s in obs)
    return {"params": {k: float(p[k]) for k in PARAMS}, "free": list(free), "negll": float(res.fun),
            "aic": float(2 * res.fun + 2 * (len(free) + 2)), "n_questions": nq, "n_readouts": n_obs,
            "L0_mu": float(res.x[-2]), "L0_sigma": float(res.x[-1]), "converged": bool(res.success),
            "_theta": res.x, "_obs": (obs, base, nq)}


MAIN = tuple(k for k in PARAMS if k not in ("rho", "w_adopt", "c_switch", "kappa"))   # the paper's pilot version
REVISED = MAIN + ("kappa",)                    # further sources of a meaning count eta * kappa^(k-2)
MAIN_ADOPT = tuple(k for k in PARAMS if k not in ("rho", "c_switch", "kappa"))  # plus: an adopted answer commits differently
HYST = ("c_switch", "v_sender", "v_alt", "v_impl", "r", "eta")        # switching-cost variant

# Restricted models: each drops one feature; a large AIC increase means the data need that feature.
VARIANTS = {
    "no self-anchoring (w_self = 0)": tuple(k for k in MAIN if k not in ("w_self", "r_self")),
    "replay counts as a new message (r = 1)": tuple(k for k in MAIN if k != "r"),
    "independent sources add fully (eta = 1)": tuple(k for k in MAIN if k != "eta"),
    "no sender-type effect (v_alt = v_sender)": tuple(k for k in MAIN if k != "v_alt"),
    "no forgetting (delta = 1)": tuple(k for k in MAIN if k != "delta"),
}


def compare(rows):
    """AIC of the main model and of each restricted variant (lower is better; differences above ~10 are
    decisive)."""
    main = fit(rows, MAIN)
    out = {"main model": {"aic": main["aic"], "params": main["params"]}}
    for name, free in VARIANTS.items():
        r = fit(rows, free, start=main["params"])
        out[name] = {"aic": r["aic"], "delta_aic": r["aic"] - main["aic"], "params": r["params"]}
    return main, out


def bootstrap(rows, free=MAIN, n_boot=100, seed=0, start=None):
    """Percentile intervals by resampling questions."""
    rows = [r for r in rows if not r.get("skipped") and r["a"] != r["b"]]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = [rows[i] for i in rng.integers(0, len(rows), len(rows))]
        pick = [dict(r, qid=f"{r['qid']}#{k}") for k, r in enumerate(pick)]
        draws.append([fit(pick, free, start, n_starts=1)["params"][k] for k in PARAMS])
    d = np.array(draws)
    return {k: (float(np.percentile(d[:, i], 5)), float(np.percentile(d[:, i], 95))) for i, k in enumerate(PARAMS)}


def _pooled_lo(mu, sigma, D, n=40):
    """Expected smoothed log-odds of a 40-sample readout, averaged over questions: comparable with the observed
    means, which are capped at +-log(40.5/0.5) = 4.39."""
    L = mu + sigma * _GH_X + D
    p = expit(L)
    k = np.arange(n + 1)
    lp = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    pk = np.exp(lp[None, :] + k[None, :] * np.log(p[:, None] + 1e-300) + (n - k)[None, :] * np.log1p(-p[:, None] + 1e-16))
    lo = np.log((k + 0.5) / (n - k + 0.5))
    return float((_GH_W / _GH_W.sum()) @ (pk @ lo))


def predicted_paths(result, rows):
    """Model and observed mean pairwise log-odds per arm and turn (observed: counts with 0.5 smoothing)."""
    obs, base, nq = result["_obs"]
    free = result["free"]
    p = _unpack(result["_theta"][:len(free)], free)
    mu, sigma = result["_theta"][-2], result["_theta"][-1]
    out = {}
    for qi, arm, design, seq in obs:
        D, pred, obsv = 0.0, [_pooled_lo(mu, sigma, 0.0)], []
        bx = [bb for bb in base if bb[0] == qi][0]
        obsv.append(np.log((bx[1] + 0.5) / (bx[2] - bx[1] + 0.5)))
        for items, x, m in seq:
            D = p["delta"] * D + sum(_weight(it, p) for it in items)
            pred.append(_pooled_lo(mu, sigma, D))
            obsv.append(np.log((x + 0.5) / (m - x + 0.5)))
        key = f"{arm} (design {design})"
        out.setdefault(key, {"pred": [], "obs": []})
        out[key]["pred"].append(pred); out[key]["obs"].append(obsv)
    return {k: {"pred": np.mean(v["pred"], 0).round(2).tolist(), "obs": np.mean(v["obs"], 0).round(2).tolist(),
                "n": len(v["pred"])} for k, v in out.items()}
