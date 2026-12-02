"""Stage 3: predicting swarm runs from single-agent parameters, and the rival predictors.

The registered predictor uses, for each agent, the jointly fitted update of its model under the run's prompt
(swarm_lab.jointfit), frozen in runs/stage3-registration.json before any Stage 3 swarm was run:
    S_i,t(x) = kappa0 * log b_i,0(x) + D_i,t(x),   D_i,t = delta * D_i,t-1 + E_i,t,   answer = mode of S_i,t,
with b_i,0 the agent's smoothed round-0 sampled belief, and E_i,t the items shown in round t:
    own previous answer: w_self (first statement of that meaning), r_self * w_self (repeat);
    a neighbour's answer x: v_same if the neighbour runs the receiver's model, v_alt otherwise; the k-th
    source of x (k >= 2, any round, any type) counts eta * kappa^(k-2) of that; a neighbour repeating its
    previous answer counts r times what it counted when first received.
Not used: omega (not identified: the receiver already holds its answer at the ceiling) and pi_fix (which
questions an agent knows is not observable in advance; the round-0 belief carries that information).

Rivals (from the paper's design): everyone keeps its answer; plurality of own + neighbours; DeGroot averaging
of beliefs; pure copying (majority of neighbours, own answer ignored, own kept on ties).
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np


def _logb0(belief, K):
    v = np.full(K, 0.5)
    for k, c in (belief or {"counts": {}})["counts"].items():
        v[int(k)] += c
    return np.log(v / v.sum())


class Agent:
    def __init__(self, s0, own0, model, P):
        self.S0, self.D, self.model, self.P = s0, np.zeros_like(s0), model, P
        self.own_count, self.last_from, self.sources = Counter(), {}, {}

    def step(self, own_prev, msgs):
        p = self.P
        E = np.zeros_like(self.D)
        E[own_prev] += p["w_self"] * (1.0 if self.own_count[own_prev] == 0 else p["r_self"])
        self.own_count[own_prev] += 1
        for nb, model, x in msgs:
            v = p["v_same"] if model == self.model else p["v_alt"]
            last = self.last_from.get(nb)
            if last is not None and last[0] == x:
                E[x] += p["r"] * last[1]
                continue
            srcs = self.sources.setdefault(x, set())
            k = len(srcs)
            w = v * (1.0 if k == 0 else p["eta"] * p["kappa"] ** (k - 1))
            srcs.add(nb)
            E[x] += w
            self.last_from[nb] = (x, w)
        self.D = p["delta"] * self.D + E
        return self.S0 + self.D


def _obs(row):
    return [[a["answer"]["cluster"] for a in rnd] for rnd in row["rounds"]]


def registered(row, reg, mode="trajectory"):
    prompt = row.get("prompt", "A_neutral")
    K, adj, models = row["n_clusters"], np.array(row["adjacency"]), row["agents"]
    obs = _obs(row)
    agents = []
    for i, m in enumerate(models):
        F = reg["fits"][f"{m}|{prompt}"]
        agents.append(Agent(F["kappa0"] * _logb0(row["rounds"][0][i]["belief"], K), obs[0][i], m, F["params"]))
    pred = [list(obs[0])]
    for t in range(1, len(obs)):
        prev = pred[-1] if mode == "trajectory" else obs[t - 1]
        new = []
        for i, ag in enumerate(agents):
            S = ag.step(prev[i], [(j, models[j], prev[j]) for j in np.nonzero(adj[i])[0]])
            best = np.flatnonzero(S == S.max())
            new.append(prev[i] if prev[i] in best else int(best[0]))
        pred.append(new)
    return pred


def rival(row, kind, mode="trajectory"):
    K, adj = row["n_clusters"], np.array(row["adjacency"])
    obs = _obs(row)
    N = len(obs[0])
    pred = [list(obs[0])]
    B = [np.exp(_logb0(row["rounds"][0][i]["belief"], K)) for i in range(N)]
    for t in range(1, len(obs)):
        prev = pred[-1] if mode == "trajectory" else obs[t - 1]
        new = []
        for i in range(N):
            nbs = list(np.nonzero(adj[i])[0])
            if kind == "stubborn":
                new.append(prev[i])
            elif kind == "plurality":
                c = Counter([prev[i]] + [prev[j] for j in nbs]); top = max(c.values())
                new.append(prev[i] if c[prev[i]] == top else c.most_common(1)[0][0])
            elif kind == "copying":
                c = Counter(prev[j] for j in nbs); top = max(c.values())
                tops = [x for x, n in c.items() if n == top]
                new.append(prev[i] if prev[i] in tops else tops[0])
            elif kind == "degroot":
                pass
        if kind == "degroot":
            B = [np.mean([B[i]] + [B[j] for j in np.nonzero(adj[i])[0]], axis=0) for i in range(N)]
            new = [prev[i] if B[i][prev[i]] >= B[i].max() - 1e-12 else int(np.argmax(B[i])) for i in range(N)]
        pred.append(new)
    return pred


def outcome(final, correct):
    if len(set(final)) == 1:
        return "correct consensus" if correct.get(final[0], False) else "wrong consensus"
    return "disagreement"


def score(rows, predictor, mode="trajectory"):
    fin = nf = rnd = nr = out = 0
    per = []
    for r in rows:
        obs, pred = _obs(r), predictor(r, mode)
        corr = {a["answer"]["cluster"]: a["answer"]["correct"] for res in r["rounds"] for a in res}
        for t in range(1, len(obs)):
            for i in range(len(obs[t])):
                rnd += pred[t][i] == obs[t][i]; nr += 1
        for i in range(len(obs[-1])):
            fin += pred[-1][i] == obs[-1][i]; nf += 1
        po, oo = outcome(pred[-1], corr), outcome(obs[-1], corr)
        out += po == oo
        per.append({"qid": r["qid"], "observed": oo, "predicted": po})
    return {"final_answers": fin / nf, "agent_rounds": rnd / nr, "outcomes": out / len(rows), "n_tasks": len(rows)}, per


def evaluate(rows, reg):
    res = {}
    for mode in ("trajectory", "one-step"):
        res[mode] = {"registered model": score(rows, lambda r, m: registered(r, reg, m), mode)[0]}
        for k in ("stubborn", "plurality", "copying", "degroot"):
            res[mode][k] = score(rows, lambda r, m, k=k: rival(r, k, m), mode)[0]
    return res


def code_hash(root: Path):
    h = hashlib.sha256()
    for f in ("swarm_lab/stage3.py", "swarm_lab/jointfit.py", "swarm_lab/p9fit.py", "swarm_lab/probefit.py"):
        h.update((root / f).read_bytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------- evolution over rounds
def _curves(rows, profiles):
    """Population curves per round from answer profiles (one list of rounds per task): consensus share,
    agreement share over network edges, accuracy, and mean number of distinct answers."""
    T = min(len(p) for p in profiles)
    out = {"consensus": [], "edge_agreement": [], "accuracy": [], "distinct_answers": []}
    for t in range(T):
        cons, edges, acc, dist = [], [], [], []
        for r, prof in zip(rows, profiles):
            a = prof[t]
            corr = {x["answer"]["cluster"]: x["answer"]["correct"] for res in r["rounds"] for x in res}
            adj = np.array(r["adjacency"])
            iu = [(i, j) for i in range(len(a)) for j in range(i + 1, len(a)) if adj[i, j]]
            cons.append(len(set(a)) == 1)
            edges.append(np.mean([a[i] == a[j] for i, j in iu]))
            acc.append(np.mean([corr.get(x, False) for x in a]))
            dist.append(len(set(a)))
        for k, v in zip(out, (cons, edges, acc, dist)):
            out[k].append(float(np.mean(v)))
    return out


def _last_change(prof):
    last = 0
    for t in range(1, len(prof)):
        if prof[t] != prof[t - 1]:
            last = t
    return last


def evolution(rows, reg):
    """Observed and predicted evolution, for the registered model and each rival (whole runs from round 0)."""
    obs = [_obs(r) for r in rows]
    preds = {"registered model": [registered(r, reg) for r in rows]}
    for k in ("stubborn", "plurality", "copying", "degroot"):
        preds[k] = [rival(r, k) for r in rows]
    res = {"observed": _curves(rows, obs)}
    T = len(obs[0])
    for name, P in preds.items():
        c = _curves(rows, P)
        err = {k: float(np.mean(np.abs(np.array(c[k][1:]) - np.array(res["observed"][k][1:]))))
               for k in ("consensus", "edge_agreement", "accuracy")}
        match = [float(np.mean([P[n][t][i] == obs[n][t][i] for n in range(len(rows)) for i in range(len(obs[n][t]))]))
                 for t in range(T)]
        lc = [(_last_change(P[n]), _last_change(obs[n])) for n in range(len(rows))]
        res[name] = {"curves": c, "curve_error": err, "curve_error_mean": float(np.mean(list(err.values()))),
                     "agent_match_by_round": match, "agent_rounds": float(np.mean(match[1:])),
                     "settling_round_mae": float(np.mean([abs(a - b) for a, b in lc])),
                     "settling_round_mean": float(np.mean([a for a, _ in lc]))}
    res["observed"]["settling_round_mean"] = float(np.mean([_last_change(o) for o in obs]))
    return res
