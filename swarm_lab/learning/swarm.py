"""The swarm engine (specification, sections 2.4, 5.1 and 6.3-6.4).

One engine serves Model A and Model B. It keeps each agent's record of clues and every message sent, enforces
the protocol (only clues in the record can be cited, at most M, none at round 0; the arm decides what neighbours
see), and builds each agent's view. What fills in the decisions (Model A, an LLM, or the dry-run agent) is a
policy passed in from outside.
"""
from __future__ import annotations

import numpy as np

from . import model as mA
from .networks import neighbours

ARMS = ("full", "answers", "evidence")


class Swarm:
    def __init__(self, problem, adj, arm="full", rng=None, order_seed=None, M=None):
        assert arm in ARMS
        self.p, self.adj, self.arm = problem, np.asarray(adj), arm
        self.M = int(M) if M is not None else mA.M_CITE        # citation limit (section 2.3); 3 unless a cell sets it
        self.N = self.adj.shape[0]
        assert self.N == problem.N, "network size must equal the number of seats"
        rng = rng if rng is not None else np.random.default_rng(order_seed)
        # fixed within a problem, random across problems: the order in which each agent sees its neighbours
        self.order = [list(rng.permutation(neighbours(self.adj, i))) for i in range(self.N)]
        self.record = []
        for i in range(self.N):
            r = {c: ["shared"] for c in problem.shared}
            r.update({c: ["own"] for c in problem.seats[i]})
            self.record.append(r)
        self.msgs = []           # msgs[t][i] = {"a", "kappa", "cites", "report", "dropped"}

    @property
    def t(self):
        return len(self.msgs)

    def label_of(self, i, j):
        return self.order[i].index(j) + 1

    def view(self, i) -> dict:
        t = self.t
        nbrs = []
        for j in self.order[i]:
            h = []
            for s in range(t):
                m = self.msgs[s][j]
                h.append({"a": None if self.arm == "evidence" else m["a"],
                          "kappa": None if self.arm == "evidence" else m["kappa"],
                          "cites": None if self.arm == "answers" else list(m["cites"])})
            nbrs.append(h)
        me = [{"a": self.msgs[s][i]["a"], "kappa": self.msgs[s][i]["kappa"], "cites": list(self.msgs[s][i]["cites"])}
              for s in range(t)]
        v = {"pid": self.p.pid, "t": t, "arm": self.arm, "K": self.p.K, "own": list(self.p.seats[i]),
             "record": {c: list(o) for c, o in self.record[i].items()}, "nbrs": nbrs, "me": me}
        if self.M != mA.M_CITE:
            v["M"] = self.M                                     # shown to the agent and used by Model A
        return v

    def validate_cites(self, i, cites):
        """Protocol enforcement (section 6.4): keep identifiers of elimination clues in the agent's record, in
        order, without repeats, at most M; none at round 0. Returns (kept, dropped_invalid, dropped_other)."""
        kept, bad, other = [], 0, 0
        if mA.JUSTIFY:                                      # ls-3: the first clue of the record named; any kind, any round
            for c in cites or []:
                c = str(c).strip().upper()
                if c not in self.record[i]:
                    bad += 1
                elif kept:
                    other += 1
                else:
                    kept.append(c)
            return kept, bad, other
        for c in cites or []:
            c = str(c).strip().upper()
            if self.t == 0:
                other += 1
            elif c not in self.record[i]:
                bad += 1
            elif self.p.clues[c].kind != "elim" or c in kept:
                other += 1
            elif len(kept) >= self.M:
                other += 1
            else:
                kept.append(c)
        return kept, bad, other

    def commit(self, decisions):
        """decisions[i] = dict(a=int, cites=[ids], report=array, extra...). Applies the protocol and advances."""
        t = self.t
        row = []
        for i, d in enumerate(decisions):
            kept, bad, other = self.validate_cites(i, d.get("cites"))
            rep = mA.floor_norm(d["report"])
            kap = d.get("kappa_shown")
            kap = mA.round5(rep[d["a"]]) if kap is None else kap
            r = {"a": int(d["a"]), "kappa": kap, "cites": kept, "report": [float(x) for x in rep],
                 "dropped_invalid": bad, "dropped_other": other}
            for key in ("belief", "parse", "raw"):
                if key in d:
                    r[key] = d[key]
            row.append(r)
        self.msgs.append(row)
        if self.arm != "answers":
            for i in range(self.N):
                for k, j in enumerate(self.order[i], start=1):
                    for c in row[j]["cites"]:
                        if c not in self.record[i]:
                            self.record[i][c] = ["relayed", t, k]
        return row


def outcomes(problem, adj, answers) -> dict:
    """Section 5.2-5.3 for one run. answers: array (T+1, N) of stated candidates."""
    A = np.asarray(answers)
    x = problem.truth
    acc = (A == x).mean(1)
    cons = np.array([len(set(r)) == 1 for r in A], float)
    ccons = np.array([len(set(r)) == 1 and r[0] == x for r in A], float)
    E = np.argwhere(np.triu(np.asarray(adj)) > 0)
    agree = np.array([np.mean([r[u] == r[v] for u, v in E]) for r in A])
    disc = bool((A[0] != x).all() and (A[1:] == x).any())
    coll = disc and (A[-1] == x).mean() > 0.5
    comp = disc and bool((A[-1] == x).all())
    return dict(accuracy=acc.tolist(), consensus=cons.tolist(), correct_consensus=ccons.tolist(),
                agreement=agree.tolist(), discovery=disc, collective=bool(coll), complete=bool(comp))


def run_modelA(problem, adj, types, params, T, arm="full", rng=None, fixed_kappa=None, order_seed=None, M=None):
    """Simulate Model A from the problem's clues (section 5.1): update, choose, report, at every round.
    types[i] is the type of seat i; params[type] a Params. Returns the swarm (with all messages)."""
    rng = rng if rng is not None else np.random.default_rng()
    sw = Swarm(problem, adj, arm, rng=rng if order_seed is None else None, order_seed=order_seed, M=M)
    # each agent's persistent reading of the problem, drawn once and kept for every round (section 3.6)
    # the persistent reading is a property of how an LLM reads this problem: drawn once per type and problem and
    # shared by the agents of that type (agents shown the same clues read them the same way)
    by_type = {g: rng.normal(0.0, params[g].sigma, problem.K) if params[g].sigma else None for g in sorted(set(types))}
    offs = [by_type[g] for g in types]
    for _ in range(T + 1):
        ds = []
        for i in range(sw.N):
            d = mA.act(rng, problem, sw.view(i), params[types[i]], fixed_kappa=fixed_kappa, offset=offs[i])
            ds.append(dict(a=d.a, cites=d.cites, report=d.report, belief=[float(x) for x in d.belief],
                           kappa_shown=fixed_kappa))
        sw.commit(ds)
    return sw


def answers_of(sw):
    return np.array([[m["a"] for m in row] for row in sw.msgs])
