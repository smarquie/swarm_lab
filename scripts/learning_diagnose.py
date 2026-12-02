"""Diagnosis of the dynamic gaps of Model A on development and training swarms (never validation swarms).

Two kinds of comparison:
  one-step  : on every real agent-round, the model is given the exact view the real agent had, and its probability
              of each action is compared with what the real agent did (the decision rule, same situations);
  simulated : whole Model A swarms on the same problems, seats and types (the dynamics the rule produces).

Usage: python scripts/learning_diagnose.py --params P --swarms RUN [RUN ...] --data-dir D [--sims 20] [--out F]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm_lab.learning import model as mA            # noqa: E402
from swarm_lab.learning import problems as P          # noqa: E402
from swarm_lab.learning.swarm import Swarm            # noqa: E402
from swarm_lab.learning.runner import load_params, read_jsonl  # noqa: E402


# ---- information ------------------------------------------------------------------------------------------------

def posterior(problem, record):
    """Bayesian posterior over candidates from the clues in a record (independent witnesses, flat prior)."""
    lp = np.zeros(problem.K)
    for c in record:
        lam = np.asarray(problem.clues[c].lam, float)
        with np.errstate(divide="ignore"):
            lp = lp + np.log(lam)
    lp = lp - lp[np.isfinite(lp)].max()
    p = np.exp(lp)
    return p / p.sum()


def informed(problem, record):
    """The agent's own clues already single out the truth (the truth is the unique Bayesian top)."""
    p = posterior(problem, record)
    top = np.flatnonzero(p >= p.max() - 1e-12)
    return len(top) == 1 and top[0] == problem.truth


def eliminates(problem, c, a):
    cl = problem.clues[c]
    return cl.kind == "elim" and cl.lam[a] == 0


# ---- the model's one-step action probabilities -------------------------------------------------------------------

_RNG = np.random.default_rng(12345)


def model_step(problem, view, th, draws=60):
    """Returns (P(answer), P(clue cited) by clue id, E[number cited], belief) under Model A given this view.
    Under R' (the answer is chosen from the realised, noisy report) the probabilities are averaged over draws of
    the report; under R they are exact."""
    f = mA.features(problem, view)
    if th.q0 and view.get("t", None) == 0:                 # round-0 rule: exact mixture (section 9.8)
        pa, pc, ncit, p = model_step(problem, view, mA.Params(**{**th.__dict__, "q0": 0.0}), draws)
        return mA.round0_mix(pa, mA.round0_tops(f, th), th.q0), pc, ncit, p
    if th.Rprime:
        p = mA.belief(f, th, th.degree_norm)
        pa = np.zeros(problem.K)
        pc = defaultdict(float)
        ncit = 0.0
        for _ in range(draws):
            d = mA.act(_RNG, problem, view, th)
            pa[d.a] += 1.0 / draws
            ncit += len(d.cites) / draws
            for c in d.cites:
                pc[c] += 1.0 / draws
        return pa, dict(pc), ncit, p
    p = mA.belief(f, th, th.degree_norm)
    opts = mA.options(f)
    pr = mA.choice_probs(p, opts, th)
    pa = np.bincount(opts.a, pr, problem.K)
    pc = defaultdict(float)
    ncit = 0.0
    for o, C in enumerate(opts.C):
        ncit += pr[o] * len(C)
        for k in C:
            pc[f.cite_ids[k]] += pr[o]
    return pa, dict(pc), ncit, p


# ---- simulated swarms that keep their views ----------------------------------------------------------------------

def simulate(problem, adj, types, params, T, arm, rng, M=None):
    sw = Swarm(problem, adj, arm, rng=rng, M=M)
    by_type = {g: rng.normal(0.0, params[g].sigma, problem.K) if params[g].sigma else None for g in sorted(set(types))}
    views = []
    for _ in range(T + 1):
        vs = [sw.view(i) for i in range(sw.N)]
        ds = []
        for i in range(sw.N):
            d = mA.act(rng, problem, vs[i], params[types[i]], offset=by_type[types[i]])
            ds.append(dict(a=d.a, cites=d.cites, report=d.report))
        sw.commit(ds)
        views.append(vs)
    return dict(msgs=sw.msgs, views=views, types=types, arm=arm, T=T, adj=np.asarray(adj).tolist(),
                order=sw.order)


# ---- events ------------------------------------------------------------------------------------------------------

def neighbours_in_order(sw, i):
    if "order" in sw and sw["order"] and isinstance(sw["order"][0], list) and len(sw["order"]) == len(sw["types"]):
        o = sw["order"][i]
        if len(o) and isinstance(o[0], (int, np.integer)):
            return list(o)
    A = np.asarray(sw["adj"])
    return list(np.flatnonzero(A[i]))


def events(problem, sw, params=None):
    """Agent-round events. If params is given, the model's one-step probabilities on the same views are attached."""
    msgs, views, types = sw["msgs"], sw["views"], sw["types"]
    T = len(msgs) - 1
    N = len(types)
    A = np.array([[m["a"] for m in row] for row in msgs])
    adj = np.asarray(sw["adj"])
    out = []
    for t in range(1, T + 1):
        for i in range(N):
            v = views[t][i]
            rec = v["record"]
            nb = list(np.flatnonzero(adj[i]))
            prev = int(A[t - 1, i])
            nb_prev = [int(A[t - 1, j]) for j in nb]
            # what each neighbour lacks: clues in i's record that are not in j's record at round t
            lacks = {j: set(rec) - set(views[t][j]["record"]) for j in nb}
            e = dict(t=t, i=i, type=types[i], arm=sw["arm"], a=int(A[t, i]), prev=prev, nb_prev=nb_prev,
                     truth=problem.truth, informed=informed(problem, rec),
                     local_agree=all(x == prev for x in nb_prev),
                     switchers=[(int(A[t - 1, j]), bool(t >= 2 and A[t - 2, j] != A[t - 1, j])) for j in nb],
                     cites=list(msgs[t][i]["cites"]), record=list(rec), own=list(v["own"]),
                     nb_lacks={int(j): sorted(lacks[j]) for j in nb},
                     prev_cites=list(msgs[t - 1][i]["cites"]))
            # last cites received from neighbours (in the arms where citations are seen)
            if params is not None:
                pa, pc, nc, p = model_step(problem, v, params[types[i]])
                e.update(m_pa=pa.tolist(), m_pc=pc, m_ncite=nc)
            out.append(e)
    return out


def summarise(evs, model_onestep=False):
    """Rates of the behaviours of interest. With model_onestep, the model's expected rate on the same events."""
    def rate(sel, val, mval=None):
        xs = [val(e) for e in evs if sel(e)]
        r = dict(n=len(xs), real=float(np.mean(xs)) if xs else None)
        if model_onestep and mval is not None:
            ms = [mval(e) for e in evs if sel(e)]
            r["model"] = float(np.mean(ms)) if ms else None
        return r

    S = {}
    # --- speed: following a neighbour --------------------------------------------------------------------------
    def follow_targets(e, only_switch):
        return {b for (b, sw) in e["switchers"] if b != e["prev"] and (sw or not only_switch)}
    for only_switch, tag in ((True, "after a neighbour switched"), (False, "any differing neighbour")):
        for truth_side in (True, False):
            for inf in (True, False):
                key = (f"follow {tag} | target {'is' if truth_side else 'is not'} the truth | "
                       f"agent {'already informed' if inf else 'not informed'}")
                def sel(e, ts=truth_side, inf=inf, os_=only_switch):
                    tg = follow_targets(e, os_)
                    if e["arm"] == "evidence" or not tg:
                        return False
                    return e["informed"] == inf and ((e["truth"] in tg) if ts else bool(tg - {e["truth"]}))
                def val(e, ts=truth_side, os_=only_switch):
                    tg = follow_targets(e, os_)
                    tg = {e["truth"]} if ts else (tg - {e["truth"]})
                    return float(e["a"] in tg)
                def mval(e, ts=truth_side, os_=only_switch):
                    tg = follow_targets(e, os_)
                    tg = {e["truth"]} if ts else (tg - {e["truth"]})
                    return float(sum(e["m_pa"][b] for b in tg))
                S[key] = rate(sel, val, mval)
    # --- speed: an informed agent on a wrong answer moves to the truth --------------------------------------------
    for arm in ("full", "answers", "evidence"):
        S[f"informed, on a wrong answer, moves to the truth [{arm}]"] = rate(
            lambda e, arm=arm: e["arm"] == arm and e["informed"] and e["prev"] != e["truth"],
            lambda e: float(e["a"] == e["truth"]), lambda e: e["m_pa"][e["truth"]])
        S[f"not informed, on a wrong answer, moves to the truth [{arm}]"] = rate(
            lambda e, arm=arm: e["arm"] == arm and not e["informed"] and e["prev"] != e["truth"],
            lambda e: float(e["a"] == e["truth"]), lambda e: e["m_pa"][e["truth"]])
        S[f"on the truth, leaves it [{arm}]"] = rate(
            lambda e, arm=arm: e["arm"] == arm and e["prev"] == e["truth"],
            lambda e: float(e["a"] != e["truth"]), lambda e: 1 - e["m_pa"][e["truth"]])
    # --- stall: forwarding clues a neighbour lacks ----------------------------------------------------------------
    def fwd_events(e):
        out = []
        for j, miss in e["nb_lacks"].items():
            for c in miss:
                out.append((j, c))
        return out
    def clue_rate(sel_clue, label):
        xs, ms = [], []
        for e in evs:
            if e["arm"] == "answers":
                continue
            for j, c in fwd_events(e):
                if not sel_clue(e, j, c):
                    continue
                xs.append(float(c in e["cites"]))
                if model_onestep:
                    ms.append(e["m_pc"].get(c, 0.0))
        r = dict(n=len(xs), real=float(np.mean(xs)) if xs else None)
        if model_onestep:
            r["model"] = float(np.mean(ms)) if ms else None
        S[label] = r
    probs = _PROBS
    clue_rate(lambda e, j, c: probs[e["pid"]].clues[c].kind == "elim", "cites a clue a neighbour lacks [all]")
    clue_rate(lambda e, j, c: probs[e["pid"]].clues[c].kind == "elim" and c in e["own"],
              "cites a clue a neighbour lacks [own clue]")
    clue_rate(lambda e, j, c: probs[e["pid"]].clues[c].kind == "elim" and c not in e["own"],
              "cites a clue a neighbour lacks [relayed clue]")
    clue_rate(lambda e, j, c: probs[e["pid"]].clues[c].kind == "elim" and e["local_agree"],
              "cites a clue a neighbour lacks [all neighbours agree with the agent]")
    clue_rate(lambda e, j, c: probs[e["pid"]].clues[c].kind == "elim" and not e["local_agree"],
              "cites a clue a neighbour lacks [some neighbour disagrees]")
    clue_rate(lambda e, j, c: probs[e["pid"]].clues[c].kind == "elim" and eliminates(probs[e["pid"]], c, e["nb_prev_of"][j]),
              "cites a clue a neighbour lacks [the clue rules out that neighbour's answer]")
    clue_rate(lambda e, j, c: probs[e["pid"]].clues[c].kind == "elim" and not eliminates(probs[e["pid"]], c, e["nb_prev_of"][j]),
              "cites a clue a neighbour lacks [the clue does not touch that neighbour's answer]")
    # --- what the citation slots are used for ----------------------------------------------------------------
    def elim_rec(e):
        return [c for c in e["record"] if probs[e["pid"]].clues[c].kind == "elim"]
    def known_by_all(e, c):
        return all(c not in miss for miss in e["nb_lacks"].values())
    xs, ms = [], []
    for e in evs:
        if e["arm"] == "answers":
            continue
        for c in elim_rec(e):
            if known_by_all(e, c):
                xs.append(float(c in e["cites"]))
                if model_onestep:
                    ms.append(e["m_pc"].get(c, 0.0))
    S["cites a clue every neighbour already has"] = dict(n=len(xs), real=float(np.mean(xs)) if xs else None,
                                                         **({"model": float(np.mean(ms))} if model_onestep and ms else {}))
    S["repeats exactly last round's citations"] = rate(
        lambda e: e["arm"] != "answers" and e["t"] >= 2 and len(e["prev_cites"]) > 0,
        lambda e: float(sorted(e["cites"]) == sorted(e["prev_cites"])), None)
    S["share of cited clues that were news to some neighbour"] = rate(
        lambda e: e["arm"] != "answers" and len(e["cites"]) > 0,
        lambda e: float(np.mean([not known_by_all(e, c) for c in e["cites"]])), None)
    S["holds a clue some neighbour lacks (share of agent-rounds)"] = rate(
        lambda e: e["arm"] != "answers" and e["t"] >= 1,
        lambda e: float(any(len([c for c in m if probs[e["pid"]].clues[c].kind == "elim"]) for m in e["nb_lacks"].values())), None)
    for t0 in (1, 2, 3, 4, 6):
        clue_rate(lambda e, j, c, t0=t0: probs[e["pid"]].clues[c].kind == "elim" and
                  (e["t"] == t0 if t0 < 6 else e["t"] >= 6), f"cites a clue a neighbour lacks [round {t0}{'+' if t0 == 6 else ''}]")
    # --- citations per message ----------------------------------------------------------------------------------
    for la in (True, False):
        S[f"clues cited per message | {'all neighbours agree' if la else 'some disagree'}"] = rate(
            lambda e, la=la: e["arm"] != "answers" and e["local_agree"] == la and len(
                [c for c in e["record"] if probs[e["pid"]].clues[c].kind == "elim"]) > 0,
            lambda e: float(len(e["cites"])), lambda e: e["m_ncite"])
    return S


_PROBS = {}


def prepare(evs, pid):
    for e in evs:
        e["pid"] = pid
        e["nb_prev_of"] = {}
    return evs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--swarms", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sims", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out")
    a = ap.parse_args()
    params = load_params(a.params)
    rng = np.random.default_rng(a.seed)
    real_ev, sim_ev = defaultdict(list), defaultdict(list)
    flow_real, flow_sim = defaultdict(list), defaultdict(list)
    for run in a.swarms:
        meta = json.loads((Path(run) / "meta.json").read_text())
        st = meta.get("set", "dev")
        probs = P.load_problems(Path(a.data_dir) / st / "problems.json")
        _PROBS.update(probs)
        for sw in read_jsonl(Path(run) / "swarms.jsonl"):
            pb = probs[sw["pid"]]
            cell = sw["cell"]
            sw = dict(sw)
            if "adj" not in sw:
                jobs = {j["pid"]: j for j in json.loads((Path(a.data_dir) / st / "jobs.json").read_text())}
                sw["adj"] = jobs[sw["pid"]]["adj"]
            ev = prepare(events(pb, sw, params), sw["pid"])
            for e in ev:
                adj = np.asarray(sw["adj"])
                nb = list(np.flatnonzero(adj[e["i"]]))
                e["nb_prev_of"] = {int(j): int(x) for j, x in zip(nb, e["nb_prev"])}
            real_ev[cell] += ev
            flow_real[cell].append(flow(pb, sw))
            for s in range(a.sims):
                ss = simulate(pb, sw["adj"], sw["types"], params, sw["T"], sw["arm"], rng, M=sw.get("M"))
                ev = prepare(events(pb, ss), sw["pid"])
                for e in ev:
                    adj = np.asarray(ss["adj"])
                    nb = list(np.flatnonzero(adj[e["i"]]))
                    e["nb_prev_of"] = {int(j): int(x) for j, x in zip(nb, e["nb_prev"])}
                sim_ev[cell] += ev
                flow_sim[cell].append(flow(pb, ss))
        print(f"{run}: done", flush=True)
    res = {}
    cells = sorted(real_ev)
    for cell in cells + ["ALL"]:
        rv = sum((real_ev[c] for c in cells), []) if cell == "ALL" else real_ev[cell]
        sv = sum((sim_ev[c] for c in cells), []) if cell == "ALL" else sim_ev[cell]
        fr = sum((flow_real[c] for c in cells), []) if cell == "ALL" else flow_real[cell]
        fs = sum((flow_sim[c] for c in cells), []) if cell == "ALL" else flow_sim[cell]
        res[cell] = dict(onestep=summarise(rv, model_onestep=True), simulated=summarise(sv),
                         flow=dict(real=np.mean(fr, 0).tolist(), model=np.mean(fs, 0).tolist()))
    out = Path(a.out) if a.out else Path("diagnosis.json")
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"written {out}")


def flow(problem, sw):
    """Per round: share informed; share holding every elimination clue; share stating the truth."""
    views = sw["views"]
    msgs = sw["msgs"]
    T = len(msgs) - 1
    allel = {c for c, cl in problem.clues.items() if cl.kind == "elim"}
    out = []
    for t in range(T + 1):
        vs = views[t]
        inf = np.mean([informed(problem, v["record"]) for v in vs])
        full = np.mean([allel <= set(v["record"]) for v in vs])
        acc = np.mean([m["a"] == problem.truth for m in msgs[t]])
        out.append([inf, full, acc])
    return out


if __name__ == "__main__":
    main()
