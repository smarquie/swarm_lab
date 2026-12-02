"""Predict swarm runs from update parameters measured elsewhere (probe P9), and score the predictions.

Categorical form of the fitted update. Agent i holds a score per meaning x,
    S_i,t(x) = S_i,0(x) + D_i,t(x),      D_i,t(x) = delta * D_i,t-1(x) + sum of weights of the items saying x
shown in round t, and answers argmax_x S_i,t(x) (its mode, temperature 0). S_i,0 is the log of its round-0
belief (sampled before any interaction, smoothed). The items of round t are its own answer of round t-1 and
its neighbours' answers of round t-1, weighted as in p9fit:
    own answer: w_self the first time it states x, r_self * w_self for each repeat;
    a neighbour j saying x: v_T(j); w_dup * v_T(j) for each further sender of the same type saying x in the same
    round; eta * v_T(j) if x was already heard from some neighbour in an earlier round; and, when j repeats the
    meaning it sent before (a replay), r times what that message was worth when first received.
P9 does not identify w_dup (no arm has two senders in one round); unless given, w_dup is set to eta.
For a pair of meanings this reduces exactly to the pairwise log-odds model fitted on P9.

Predictions are made in two modes:
    trajectory   from the round-0 answers only, the whole run is simulated (the real test);
    one-step     each round is predicted from the observed answers of the previous round.
Baselines: everyone keeps their round-0 answer ("stubborn"), and "plurality": each agent adopts the most
common answer among itself and its neighbours (keeping its own on ties).
"""
from __future__ import annotations

from collections import Counter

import numpy as np


def _s0(belief, K):
    if not belief:
        return np.zeros(K)
    v = np.full(K, 0.5)
    for k, c in belief["counts"].items():
        v[int(k)] += c
    return np.log(v / v.sum())


def _type_weight(params, receiver_type, sender_type, sender_map):
    key = sender_map.get(sender_type, "v_alt")
    return params[key]


class Agent:
    def __init__(self, s0, own0, typ):
        self.S0, self.D = s0, np.zeros_like(s0)
        self.typ = typ
        self.own_count = Counter()          # meaning -> times stated as own answer
        self.last_from = {}                 # neighbour -> (meaning it sent last, its weight when first received)
        self.heard = set()                  # meanings already heard from some neighbour
        self.answer = own0

    def step(self, own_prev, msgs, params, sender_map):
        p = params
        E = np.zeros_like(self.D)
        j = self.own_count[own_prev]
        E[own_prev] += p["w_self"] * (1.0 if j == 0 else p["r_self"])
        self.own_count[own_prev] += 1
        new_heard, this_round = set(), set()
        for nb, typ, x in msgs:
            v = _type_weight(p, self.typ, typ, sender_map)
            last = self.last_from.get(nb)
            if last is not None and last[0] == x:          # replay: r times its first-received weight
                E[x] += p["r"] * last[1]
                continue
            if x in self.heard:                            # already heard in an earlier round: corroboration
                w = p["eta"] * v
            elif (x, typ) in this_round:                   # a further same-type copy in this round
                w = p.get("w_dup", p["eta"]) * v
            else:
                w = v
            this_round.add((x, typ)); new_heard.add(x)
            E[x] += w
            self.last_from[nb] = (x, w)
        self.heard |= new_heard
        self.D = p["delta"] * self.D + E
        S = self.S0 + self.D
        best = np.flatnonzero(S == S.max())
        self.answer = own_prev if own_prev in best else int(best[0])
        return self.answer


def _observed(row):
    return [[a["answer"]["cluster"] for a in rnd] for rnd in row["rounds"]]


def simulate(row, params, sender_map, mode="trajectory", kappa=1.0):
    obs = _observed(row)
    K = row["n_clusters"]
    adj = np.array(row["adjacency"])
    types = row["agents"]
    N, T = len(types), len(obs) - 1
    agents = [Agent(kappa * _s0(row["rounds"][0][i]["belief"], K), obs[0][i], types[i]) for i in range(N)]
    pred = [list(obs[0])]
    for t in range(1, T + 1):
        prev = pred[-1] if mode == "trajectory" else obs[t - 1]
        new = []
        for i, ag in enumerate(agents):
            msgs = [(j, types[j], prev[j]) for j in np.nonzero(adj[i])[0]]
            new.append(ag.step(prev[i], msgs, params, sender_map))
        pred.append(new)
    return pred


def baseline(row, kind, mode="trajectory"):
    obs = _observed(row)
    adj = np.array(row["adjacency"])
    N, T = len(row["agents"]), len(obs) - 1
    pred = [list(obs[0])]
    for t in range(1, T + 1):
        prev = pred[-1] if mode == "trajectory" else obs[t - 1]
        if kind == "stubborn":
            pred.append(list(prev))
            continue
        new = []
        for i in range(N):
            c = Counter([prev[i]] + [prev[j] for j in np.nonzero(adj[i])[0]])
            top = max(c.values())
            new.append(prev[i] if c[prev[i]] == top else c.most_common(1)[0][0])
        pred.append(new)
    return pred


def outcome(final, correct):
    if len(set(final)) == 1:
        return "correct consensus" if correct[final[0]] else "wrong consensus"
    return "disagreement"


def score(rows, predictor, mode="trajectory"):
    """Fraction of agents' final answers predicted, of all agent-rounds predicted (t >= 1), and of task
    outcomes (correct consensus / wrong consensus / disagreement) predicted."""
    fin = rnd = out = 0
    n_fin = n_rnd = 0
    per_task = []
    for r in rows:
        obs = _observed(r)
        pred = predictor(r, mode)
        corr = {}
        for res in r["rounds"]:
            for a in res:
                corr[a["answer"]["cluster"]] = a["answer"]["correct"]
        for t in range(1, len(obs)):
            for i in range(len(obs[t])):
                rnd += pred[t][i] == obs[t][i]; n_rnd += 1
        for i in range(len(obs[-1])):
            fin += pred[-1][i] == obs[-1][i]; n_fin += 1
        po = outcome(pred[-1], {k: corr.get(k, False) for k in set(pred[-1])})
        oo = outcome(obs[-1], corr)
        out += po == oo
        per_task.append({"qid": r["qid"], "observed": oo, "predicted": po,
                         "observed_final": obs[-1], "predicted_final": pred[-1]})
    return {"final_answers": fin / n_fin, "agent_rounds": rnd / n_rnd, "outcomes": out / len(rows),
            "n_tasks": len(rows)}, per_task


KAPPAS = np.round(np.arange(0.5, 4.01, 0.25), 2)


def loo_kappa(rows, params, sender_map, mode="trajectory"):
    """Leave-one-task-out: kappa (the scale that maps 20-sample prior log-odds to the update's units, the one
    quantity P9 cannot transfer) is chosen on the other tasks, then the held-out task is predicted."""
    per = {k: [score([r], lambda rr, m, k=k: simulate(rr, params, sender_map, m, k), mode)[0] for r in rows]
           for k in KAPPAS}
    fin = rnd = out = 0.0
    chosen = []
    for i in range(len(rows)):
        best = max(KAPPAS, key=lambda k: sum(per[k][j]["final_answers"] + per[k][j]["outcomes"]
                                              for j in range(len(rows)) if j != i))
        chosen.append(float(best))
        fin += per[best][i]["final_answers"]; rnd += per[best][i]["agent_rounds"]; out += per[best][i]["outcomes"]
    n = len(rows)
    return {"final_answers": fin / n, "agent_rounds": rnd / n, "outcomes": out / n, "n_tasks": n,
            "kappa_chosen": chosen}


def evaluate(rows, models: dict, sender_map):
    """models: name -> parameter dict. Returns scores for each model and for the baselines, in both modes."""
    res = {}
    for mode in ("trajectory", "one-step"):
        res[mode] = {}
        for name, params in models.items():
            res[mode][name], _ = score(rows, lambda r, m, p=params: simulate(r, p, sender_map, m), mode)
            res[mode][name + ", prior scale fitted (leave-one-out)"] = loo_kappa(rows, params, sender_map, mode)
        for b in ("stubborn", "plurality"):
            res[mode][b], _ = score(rows, lambda r, m, b=b: baseline(r, b, m), mode)
    return res
