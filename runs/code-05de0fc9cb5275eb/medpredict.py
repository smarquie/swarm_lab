"""Predictions of the theory for mediated swarms (paper, Definition 5), and the rivals.

Everything is conditional on the observed round-0 profile and its correctness: the round-0 statements of a
real run fix each agent's starting answer and whether it is right. From round 1 on, the model simulates the
swarm: referees judge exactly (the partition of answers by meaning), the mediator computes the displayed
probabilities with the configured credibilities, and each agent chooses by the quantal response
    v(G) = log tau(G) + kappa_i 1{own} + omega 1{G top},  v(new) = log tau(none) + nu,
    kappa_i = kappa + kappa_K 1{own answer correct},  P(o) ~ exp(beta v(o)),
with the parameters of its model under the arm's account condition (arm B: one account, C: three, D: none;
E: three if the agent's display is ambiguous, none otherwise, by the same gap rule the real run uses;
F: the account parameters named in the registration (fit["_F_accounts"]: "three", or "targeted" from Stage 2c)
when the agent's own answer is within the gap of its strongest rival, none otherwise; G: the registered account
parameters on every display; H: as F, with the registered parameters for the split cases, "split").
A new answer is correct with probability zeta if the truth is not displayed, and a fresh wrong meaning otherwise.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .mediated import Mediator, accounts_shown, ARMS

ARM_ACCOUNTS = {"B": "one", "C": "three", "D": "none", "E": "gated", "F": "gated_own", "G": "targeted_all", "H": "gated_own",
                "H2": "gated_own", "H3": "gated_own"}
CORRECT = -1          # meaning id used for the truth when it is created as a new answer


def code_hash():
    h = hashlib.sha256()
    for f in ("medpredict.py", "mediated.py"):
        h.update((Path(__file__).parent / f).read_bytes())
    return h.hexdigest()[:16]


def _obs(row):
    return [[x["statement"]["cluster"] for x in res] for res in row["rounds"]]


def _correct_ids(row):
    return {x["statement"]["cluster"] for res in row["rounds"] for x in res if x["statement"]["correct"]}


def _hood(row):
    adj = np.array(row["adjacency"])
    return [[i] + [int(j) for j in np.nonzero(adj[i])[0]] for i in range(len(row["agents"]))]


def _display(med, models, answers):
    """Exact referees: groups are the meanings stated in the neighbourhood (agent first)."""
    groups = {}
    for k, a in enumerate(answers):
        groups.setdefault(a, []).append(k)
    P = list(groups.values())
    probs, none = med.posterior(P, models)
    return [answers[C[0]] for C in P], probs, none


def choice_probs(params, med, models, answers, own_correct, right=()):
    """Probabilities of each option for the agent at local index 0. Returns (option meanings + 'new', probs).
    v(G) = log tau(G) + omega 1{top} + (kappa + kknow 1{own correct}) 1{own} + krecog 1{G correct, not own};
    v(new) = log tau(none) + nu. krecog (recognition of a correct alternative) is 0 when absent."""
    metas, tau, none = _display(med, models, answers)
    own = metas.index(answers[0])
    p = params(tau, none, own) if callable(params) else params
    top = int(np.argmax(tau))
    v = []
    for k, (m, t) in enumerate(zip(metas, tau)):
        val = math.log(t) + p["omega"] * (k == top)
        if m == answers[0]:
            val += p["kappa"] + p["kknow"] * own_correct
        elif m in right:
            val += p.get("krecog", 0.0)
        v.append(val)
    v.append(math.log(none) + p["nu"])
    z = p["beta"] * np.array(v)
    z = np.exp(z - z.max())
    return metas + ["new"], z / z.sum()


class Model:
    def __init__(self, cfg, fit, rng=None):
        m = cfg["mediated"]
        self.med = Mediator(rho=m["rho"], M=m["M"], w=m.get("w", 0.0))
        self.fit = fit
        self.zeta = fit["_zeta"]["value"]
        self.rng = rng or np.random.default_rng(0)

    def params(self, model, arm, had=False):
        """had: the agent has already received the cases on this question (arm H3: no cases again)."""
        cond = ARM_ACCOUNTS[arm]
        if cond in ("gated", "gated_own"):        # chosen per decision from the agent's own display
            acc_key = "three" if cond == "gated" else self.fit.get("_F_accounts", "three")
            with_acc, none_ = self.fit[f"{model}|{acc_key}"], self.fit[f"{model}|none"]
            if had and ARMS[arm].get("once"):
                return none_
            return lambda tau, pn, own: with_acc if accounts_shown(arm, tau, pn, own) else none_
        if cond == "targeted_all":                # arm G: syntheses on every display
            return self.fit[f"{model}|{self.fit.get('_F_accounts', 'targeted')}"]
        return self.fit[f"{model}|{cond}"]

    def gets_cases(self, arm, models, answers, had):
        """Arm H3: whether this decision shows the cases for the first time (then the agent is marked)."""
        if not ARMS[arm].get("once") or had:
            return False
        metas, tau, none = _display(self.med, models, answers)
        return accounts_shown(arm, tau, none, metas.index(answers[0]))

    def simulate(self, row, rounds=None):
        """One stochastic run of the model from the observed round 0."""
        obs = _obs(row)
        T = rounds or len(obs) - 1
        hood, models = _hood(row), row["agents"]
        right = set(_correct_ids(row))
        cur = list(obs[0])
        fresh = [10_000]
        out = [list(cur)]
        had = set()
        for _ in range(T):
            new = []
            for i in range(len(cur)):
                loc = hood[i]
                ans = [cur[j] for j in loc]
                lm = [models[j] for j in loc]
                opts, pr = choice_probs(self.params(models[i], row["arm"], i in had), self.med, lm,
                                        ans, float(cur[i] in right), right)
                if self.gets_cases(row["arm"], lm, ans, i in had):
                    had.add(i)
                o = opts[int(self.rng.choice(len(opts), p=pr))]
                if o == "new":
                    if not (set(ans) & right) and self.rng.random() < self.zeta:
                        o = CORRECT
                        right.add(CORRECT)
                    else:
                        fresh[0] += 1
                        o = fresh[0]
                new.append(o)
            cur = new
            out.append(list(cur))
        return out, right

    def onestep(self, row):
        """Log-probability of each observed answer given the observed previous round (agents x rounds)."""
        obs = _obs(row)
        hood, models = _hood(row), row["agents"]
        right = _correct_ids(row)
        lps = []
        had = set()
        for t in range(1, len(obs)):
            for i in range(len(models)):
                loc = hood[i]
                ans = [obs[t - 1][j] for j in loc]
                lm = [models[j] for j in loc]
                opts, pr = choice_probs(self.params(models[i], row["arm"], i in had), self.med, lm,
                                        ans, float(obs[t - 1][i] in right), right)
                if self.gets_cases(row["arm"], lm, ans, i in had):
                    had.add(i)
                y = obs[t][i]
                lps.append(math.log(max(pr[opts.index(y)] if y in opts else pr[-1], 1e-12)))
        return lps


# ------------------------------------------------------------------------------------------- rivals
def rival_step(kind, med, models, answers):
    """Deterministic rivals: stay; local plurality (ties keep own); follow the mediator's top answer."""
    if kind == "stubborn":
        return answers[0]
    if kind == "plurality":
        cnt = {}
        for a in answers:
            cnt[a] = cnt.get(a, 0) + 1
        best = max(cnt.values())
        return answers[0] if cnt[answers[0]] == best else max(cnt, key=cnt.get)
    if kind == "top":
        metas, tau, _ = _display(med, models, answers)
        return metas[int(np.argmax(tau))]
    raise ValueError(kind)


def rival_run(kind, med, row):
    obs = _obs(row)
    hood, models = _hood(row), row["agents"]
    cur = list(obs[0]); out = [list(cur)]
    for _ in range(len(obs) - 1):
        cur = [rival_step(kind, med, [models[j] for j in hood[i]], [cur[j] for j in hood[i]])
               for i in range(len(cur))]
        out.append(list(cur))
    return out


# ------------------------------------------------------------------------------------------- scoring
def outcome(profile, right):
    if len(set(profile)) == 1:
        return "correct consensus" if profile[0] in right else "wrong consensus"
    return "disagreement"


def curves(profiles, rows, right_sets):
    """Mean over tasks of consensus, edge agreement, accuracy by round."""
    T = len(profiles[0])
    cons, edge, acc = np.zeros(T), np.zeros(T), np.zeros(T)
    for P, row, right in zip(profiles, rows, right_sets):
        adj = np.array(row["adjacency"]); E = np.argwhere(np.triu(adj, 1))
        for t in range(T):
            cons[t] += len(set(P[t])) == 1
            edge[t] += np.mean([P[t][a] == P[t][b] for a, b in E])
            acc[t] += np.mean([x in right for x in P[t]])
    n = len(rows)
    return {"consensus": (cons / n).tolist(), "edge_agreement": (edge / n).tolist(), "accuracy": (acc / n).tolist()}


def evaluate(rows, cfg, fit, n_sims=200, seed=0):
    model = Model(cfg, fit, np.random.default_rng(seed))
    obs = [_obs(r) for r in rows]
    rights = [_correct_ids(r) for r in rows]
    co = curves(obs, rows, rights)
    # model: simulated curves and outcome distribution
    sims = [[model.simulate(r) for _ in range(n_sims)] for r in rows]
    mc = {k: np.zeros(len(obs[0])) for k in co}
    for s in range(n_sims):
        c = curves([sims[n][s][0] for n in range(len(rows))], rows, [sims[n][s][1] for n in range(len(rows))])
        for k in mc:
            mc[k] += np.array(c[k]) / n_sims
    out_obs = [outcome(o[-1], r) for o, r in zip(obs, rights)]
    dist = []
    for n in range(len(rows)):
        d = {}
        for prof, right in sims[n]:
            k = outcome(prof[-1], right); d[k] = d.get(k, 0) + 1 / n_sims
        dist.append(d)
    model_out_acc = np.mean([max(d, key=d.get) == o for d, o in zip(dist, out_obs)])
    model_out_logscore = np.mean([math.log(max(d.get(o, 0), 1 / n_sims)) for d, o in zip(dist, out_obs)])
    # expected shares and their 90% predictive intervals
    shares = {}
    for k in ("correct consensus", "wrong consensus", "disagreement"):
        draws = [np.mean([outcome(sims[n][s][0][-1], sims[n][s][1]) == k for n in range(len(rows))])
                 for s in range(n_sims)]
        shares[k] = {"observed": float(np.mean([o == k for o in out_obs])),
                     "predicted": float(np.mean(draws)), "interval90": [float(np.quantile(draws, 0.05)),
                                                                         float(np.quantile(draws, 0.95))]}
    err = lambda c: float(np.mean([np.mean(np.abs(np.array(c[k][1:]) - np.array(co[k][1:]))) for k in co]))
    res = {"n_tasks": len(rows), "observed_curves": co,
           "model": {"curves": {k: v.tolist() for k, v in mc.items()}, "curve_error": err(mc),
                     "outcome_accuracy": float(model_out_acc), "outcome_logscore": float(model_out_logscore),
                     "outcome_shares": shares,
                     "onestep_loglik_per_decision": float(np.mean([x for r in rows for x in model.onestep(r)]))}}
    for kind in ("stubborn", "plurality", "top"):
        P = [rival_run(kind, model.med, r) for r in rows]
        c = curves(P, rows, rights)
        res[kind] = {"curves": c, "curve_error": err(c),
                     "outcome_accuracy": float(np.mean([outcome(p[-1], r) == o for p, r, o in zip(P, rights, out_obs)])),
                     "onestep_accuracy": float(np.mean([rival_step(kind, model.med, [r["agents"][j] for j in h],
                                                                    [ob[t - 1][j] for j in h]) == ob[t][i]
                                                         for r, ob in zip(rows, obs) for t in range(1, len(ob))
                                                         for i, h in enumerate(_hood(r))]))}
    # model's one-step modal accuracy, comparable with the rivals'
    hits = []
    for r, ob in zip(rows, obs):
        right = _correct_ids(r)
        had = set()
        for t in range(1, len(ob)):
            for i, h in enumerate(_hood(r)):
                ans = [ob[t - 1][j] for j in h]
                lm = [r["agents"][j] for j in h]
                opts, pr = choice_probs(model.params(r["agents"][i], r["arm"], i in had), model.med,
                                        lm, ans, float(ob[t - 1][i] in right), right)
                if model.gets_cases(r["arm"], lm, ans, i in had):
                    had.add(i)
                hits.append(opts[int(np.argmax(pr))] == ob[t][i])
    res["model"]["onestep_accuracy"] = float(np.mean(hits))
    res["rule2"] = rule2(model, rows, obs, rights, sims, res)
    return res


def _task_curves(P, row, right):
    """Consensus, edge agreement and accuracy by round for one task's profile sequence (arrays of length T+1)."""
    adj = np.array(row["adjacency"]); E = np.argwhere(np.triu(adj, 1))
    return np.array([[len(set(p)) == 1 for p in P], [np.mean([p[a] == p[b] for a, b in E]) for p in P],
                     [np.mean([x in right for x in p]) for p in P]], dtype=float)


def rule2(model, rows, obs, rights, sims, res, n_boot=2000, seed=1):
    """Probabilistic additions to the decision rule (registered from the Mistral test on).
    (a) Log score: the model's mean log-probability of each observed one-round-ahead choice, against each rival
        smoothed with the error rate that is best for it on these very data (hit with probability 1-e, otherwise
        uniform over the other options): the most favourable probabilistic version of each rival.
    (b) Curve error difference, model minus best rival, with a 95% interval from resampling tasks."""
    ll_model = float(np.mean([x for r in rows for x in model.onestep(r)]))
    riv = {}
    for kind in ("stubborn", "plurality", "top"):
        hit, K = [], []
        for r, ob in zip(rows, obs):
            for t in range(1, len(ob)):
                for i, h in enumerate(_hood(r)):
                    ans = [ob[t - 1][j] for j in h]
                    c = rival_step(kind, model.med, [r["agents"][j] for j in h], ans)
                    hit.append(c == ob[t][i]); K.append(len(set(ans)) + 1)
        hit = np.array(hit); K = np.array(K)
        e = min(max(1 - hit.mean(), 1e-6), 1 - 1e-6)
        ll = np.where(hit, np.log(1 - e), np.log(e / (K - 1)))
        riv[kind] = {"error_rate": float(e), "loglik_per_decision": float(ll.mean())}
    best_ll = max(v["loglik_per_decision"] for v in riv.values())
    # (b) bootstrap of the curve error difference
    T = len(obs[0])
    oc = np.array([_task_curves(o, r, rt) for o, r, rt in zip(obs, rows, rights)])               # tasks x 3 x T
    mc = np.array([np.mean([_task_curves(P, r, rt) for P, rt in S], axis=0) for S, r in zip(sims, rows)])
    best = min(("stubborn", "plurality", "top"), key=lambda k: res[k]["curve_error"])
    rc = np.array([_task_curves(rival_run(best, model.med, r), r, rt) for r, rt in zip(rows, rights)])
    err = lambda C, idx: float(np.mean(np.abs(C[idx].mean(0)[:, 1:] - oc[idx].mean(0)[:, 1:])))
    rng = np.random.default_rng(seed); n = len(rows); diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(err(mc, idx) - err(rc, idx))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"model_loglik_per_decision": ll_model, "rivals_smoothed": riv,
            "loglik_beats_best_rival": bool(ll_model > best_ll),
            "curve_error_diff_vs_best_rival": float(err(mc, np.arange(n)) - err(rc, np.arange(n))),
            "curve_error_diff_ci95": [float(lo), float(hi)], "best_rival": best,
            "curve_error_better_ci": bool(hi < 0)}
