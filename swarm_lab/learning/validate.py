"""Validation: predicting swarms Model A was not fitted on (specification, section 9).

    cell_jobs()        problems, seats and types for a cell
    register()/verify() registration of the code, the frozen parameters and the cells (never overwritten)
    simulate_cell()    200 Model A simulations per problem, from the clues, never using observed answers
    evaluate_cell()    the five predictions, the four rivals and the four decision rules
    verdict()          the overall rule (5 of 6 core cells, 4 of 5 new-setup cells, no cell clearly worse)
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import model as mA
from . import problems as P
from . import networks as nw
from .swarm import run_modelA, outcomes, answers_of

CURVES = ("accuracy", "consensus", "agreement")


# ---- cells and jobs ---------------------------------------------------------------------------------------------

def assign_types(types, N, j):
    """Seats to types, rotated across problems so that every type occupies every seat (and degree) equally often."""
    return [types[(s + j) % len(types)] for s in range(N)]


def cell_jobs(cell, types, n_problems, seed, prefix):
    rng = np.random.default_rng(seed)
    adj = nw.get(cell["network"])
    N = adj.shape[0]
    probs, jobs = [], []
    for j in range(n_problems):
        K = int(rng.choice(cell.get("K", [4, 5])))
        pid = f"{prefix}-{cell['name']}-{j:03d}"
        dep = cell["depth"]
        dep = int(rng.choice(dep)) if isinstance(dep, (list, tuple)) else int(dep)
        p = P.generate(rng, K=K, N=N, depth=dep, pid=pid)
        probs.append(p)
        jobs.append(dict(key=pid, pid=pid, cell=cell["name"], network=cell["network"], adj=adj.tolist(),
                         types=assign_types(types, N, j), T=cell["T"], arm=cell["arm"],
                         seed=int(rng.integers(2 ** 31)), **({"M": int(cell["M"])} if "M" in cell else {})))
    return probs, jobs


# ---- registration -----------------------------------------------------------------------------------------------

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def register(path, files, extra):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: a registration is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    reg = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), files={str(f): sha(f) for f in files}, **extra)
    path.write_text(json.dumps(reg, indent=1))
    return reg


def verify(reg_path):
    reg = json.loads(Path(reg_path).read_text())
    bad = [f for f, h in reg["files"].items() if not Path(f).exists() or sha(f) != h]
    if bad:
        raise RuntimeError(f"registered files changed since registration: {bad}")
    return reg


# ---- Model A predictions ----------------------------------------------------------------------------------------

def simulate_cell(probs, jobs, params, sims=200, seed=0):
    """For every problem, `sims` runs of Model A from the clues. Returns per-problem arrays."""
    rng = np.random.default_rng(seed)
    out = {}
    for p, j in zip(probs, jobs):
        adj = np.array(j["adj"])
        T = j["T"]
        curves = {c: np.zeros((sims, T + 1)) for c in CURVES}
        disc = np.zeros((sims, 3), bool)
        bx = np.zeros((sims, T + 1))
        cites = np.zeros((sims, T + 1))
        for s in range(sims):
            sw = run_modelA(p, adj, j["types"], params, T, j["arm"], rng=rng, M=j.get("M"))
            A = answers_of(sw)
            o = outcomes(p, adj, A)
            for c in CURVES:
                curves[c][s] = o[c]
            disc[s] = [o["discovery"], o["collective"], o["complete"]]
            # rule 4 compares with reported probabilities, so the prediction is the simulated report (which carries
            # the floor and the report noise of section 3.6), not the latent belief
            bx[s] = [np.mean([m["report"][p.truth] for m in row]) for row in sw.msgs]
            cites[s] = [np.mean([len(m["cites"]) for m in row]) for row in sw.msgs]
        out[p.pid] = dict(curves={c: v.mean(0) for c, v in curves.items()}, disc=disc, belief_truth=bx.mean(0),
                          belief_truth_sims=bx, cites=cites.mean(0))
    return out


def one_step_logprob(problem, view, th: mA.Params, report=None):
    """log Pr(observed answer | observed history) under Model A (marginal over citation sets)."""
    f = mA.features(problem, view)
    p = mA.belief(f, th, th.degree_norm)
    base = mA.floor_norm(report) if (th.Rprime and report is not None) else p
    opts = mA.options(f)
    pr = mA.choice_probs(base, opts, th)
    pa = np.bincount(opts.a, pr, problem.K)
    if th.q0 and view.get("t", None) == 0:
        pa = mA.round0_mix(pa, mA.round0_tops(f, th), th.q0)
    return pa


# ---- rivals (section 9.3) ---------------------------------------------------------------------------------------

def _visible_latest(view):
    return [(m[-1]["a"], m[-1]["kappa"]) for m in view["nbrs"] if m and m[-1]["a"] is not None]


def rival_dist(name, problem, view, own_prev, own_kappa, own_first):
    """The rival's distribution over candidates for one agent at one round, before smoothing (a set S, chosen
    uniformly within it)."""
    K = problem.K
    if name == "stay":
        return {own_first}
    if name == "plurality":
        votes = [own_prev] + [a for a, _ in _visible_latest(view)]
        c = np.bincount(votes, minlength=K)
        top = set(np.flatnonzero(c == c.max()).tolist())
        return {own_prev} if own_prev in top else {min(top)}
    if name == "confident":
        seen = [(own_kappa, own_prev, 0)] + [(k, a, 1) for a, k in _visible_latest(view)]
        mx = max(k for k, _, _ in seen)
        tops = [(o, a) for k, a, o in seen if k >= mx - 1e-12]
        return {own_prev} if any(o == 0 for o, _ in tops) else {tops[0][1]}
    if name == "pooler":
        el = set()
        for c in view["record"]:
            el |= set(problem.clues[c].elim)
        return set(range(K)) - el or set(range(K))
    raise ValueError(name)


RIVALS = ("stay", "plurality", "confident", "pooler")


def smoothed_prob(S, x, e, K):
    if len(S) == K:
        return 1.0 / K
    return (1 - e) / len(S) if x in S else e / (K - len(S))


def _forward_rival(name, problem, adj, A0, K0, views_by_round, T, rng):
    """Rival curves: run the rival forward from the observed round-0 answers (the pooler uses observed records)."""
    N = len(A0)
    A = [list(A0)]
    kap = list(K0)
    nb = [nw.neighbours(adj, i) for i in range(N)]
    for t in range(1, T + 1):
        prev = A[-1]
        new = []
        for i in range(N):
            vis = views_by_round[t][i]["arm"] != "evidence"
            if name == "stay":
                new.append(A0[i])
            elif name == "plurality":
                votes = [prev[i]] + ([prev[j] for j in nb[i]] if vis else [])
                c = np.bincount(votes, minlength=problem.K)
                top = np.flatnonzero(c == c.max())
                new.append(prev[i] if prev[i] in top else int(top[0]))
            elif name == "confident":
                cand = [(kap[i], 0, prev[i])] + ([(kap[j], 1, prev[j]) for j in nb[i]] if vis else [])
                mx = max(c[0] for c in cand)
                tops = [c for c in cand if c[0] >= mx - 1e-12]
                new.append(prev[i] if any(c[1] == 0 for c in tops) else tops[0][2])
            elif name == "pooler":
                S = sorted(rival_dist("pooler", problem, views_by_round[t][i], None, None, None))
                new.append(int(rng.choice(S)))
        if name == "confident":
            newk = []
            for i in range(N):
                src = [i] + (nb[i] if views_by_round[t][i]["arm"] != "evidence" else [])
                best = max(src, key=lambda j: (kap[j], j == i))
                newk.append(kap[best])
            kap = newk
        A.append(new)
    return np.array(A)


# ---- evaluation of one cell -------------------------------------------------------------------------------------

def _curve_err(pred, obs, pids, T):
    return float(np.mean([abs(np.mean([pred[p][c][t] for p in pids]) - np.mean([obs[p][c][t] for p in pids]))
                          for c in CURVES for t in range(1, T + 1)]))


def evaluate_cell(cell, probs, swarms, params, sims_out, n_boot=2000, seed=0, rival_sims=50, interval=0.95):
    rng = np.random.default_rng(seed)
    pmap = {p.pid: p for p in probs}
    T = cell["T"]
    obs_curves, obs_disc, obs_bx, obs_cites = {}, {}, {}, {}
    logs = {"model": []}
    rival_hits = {r: [] for r in RIVALS}                      # (S, observed answer, K) for smoothing
    rival_curves = {r: {} for r in RIVALS}
    for sw in swarms:
        p = pmap[sw["pid"]]
        adj = np.array(nw.get(sw["network"]))
        A = np.array([[m["a"] for m in row] for row in sw["msgs"]])
        o = sw["outcomes"]
        obs_curves[p.pid] = {c: np.array(o[c]) for c in CURVES}
        obs_disc[p.pid] = [o["discovery"], o["collective"], o["complete"]]
        obs_bx[p.pid] = np.array([np.mean([m["report"][p.truth] for m in row]) for row in sw["msgs"]])
        obs_cites[p.pid] = np.array([np.mean([len(m["cites"]) for m in row]) for row in sw["msgs"]])
        for t in range(1, T + 1):
            for i in range(len(A[t])):
                view = sw["views"][t][i]
                th = params[sw["types"][i]]
                dist = one_step_logprob(p, view, th, sw["msgs"][t][i]["report"])
                logs["model"].append(float(np.log(max(dist[A[t, i]], 1e-12))))
                prev, kp = sw["msgs"][t - 1][i]["a"], sw["msgs"][t - 1][i]["kappa"]
                for r in RIVALS:
                    rival_hits[r].append((rival_dist(r, p, view, prev, kp, A[0, i]), int(A[t, i]), p.K))
        K0 = [m["kappa"] for m in sw["msgs"][0]]
        for r in RIVALS:
            reps = rival_sims if r == "pooler" else 1
            cv = {c: np.zeros(T + 1) for c in CURVES}
            for _ in range(reps):
                Ar = _forward_rival(r, p, adj, A[0], K0, sw["views"], T, rng)
                orr = outcomes(p, adj, Ar)
                for c in CURVES:
                    cv[c] += np.array(orr[c]) / reps
            rival_curves[r][p.pid] = cv
    pids = list(obs_curves)
    # rule 1: one-round-ahead log score against every smoothed rival (each at its best error rate)
    score = {"model": float(np.mean(logs["model"]))}
    best_e = {}
    for r in RIVALS:
        grid = np.linspace(0.001, 0.999, 200)
        vals = [np.mean([np.log(smoothed_prob(S, x, e, K)) for S, x, K in rival_hits[r]]) for e in grid]
        score[r] = float(np.max(vals)); best_e[r] = float(grid[int(np.argmax(vals))])
    rule1 = all(score["model"] > score[r] for r in RIVALS)
    # rule 2: curve error
    pred = {pid: sims_out[pid]["curves"] for pid in pids}
    err = {"model": _curve_err(pred, obs_curves, pids, T)}
    for r in RIVALS:
        err[r] = _curve_err(rival_curves[r], obs_curves, pids, T)
    best_rival = min(RIVALS, key=lambda r: err[r])
    diffs = {r: [] for r in RIVALS}
    for _ in range(n_boot):
        draw = list(rng.choice(pids, len(pids), replace=True))
        em = _curve_err(pred, obs_curves, draw, T)
        for r in RIVALS:
            diffs[r].append(em - _curve_err(rival_curves[r], obs_curves, draw, T))
    ci = {r: [float(np.quantile(diffs[r], 0.025)), float(np.quantile(diffs[r], 0.975))] for r in RIVALS}
    rule2 = err["model"] < err[best_rival] and ci[best_rival][1] < 0
    clearly_worse = any(ci[r][0] > 0 for r in RIVALS)
    # rule 3: discovery rates inside their predictive intervals (registered level `interval`)
    D = np.array([sims_out[pid]["disc"] for pid in pids])     # (problems, sims, 3)
    rates_sim = D.mean(0)                                     # (sims, 3)
    lo, hi = np.quantile(rates_sim, (1 - interval) / 2, axis=0), np.quantile(rates_sim, (1 + interval) / 2, axis=0)
    obs_rates = np.array([obs_disc[pid] for pid in pids], float).mean(0)
    rule3 = bool(((obs_rates >= lo - 1e-12) & (obs_rates <= hi + 1e-12)).all())
    # rule 4: beliefs about x* within 0.05 at every round
    pb = np.mean([sims_out[pid]["belief_truth"] for pid in pids], 0)
    ob = np.mean([obs_bx[pid] for pid in pids], 0)
    rule4 = bool((np.abs(pb - ob) <= 0.05).all())
    # diagnostic, not a registered rule: the 90% predictive interval of the mean belief over a set of problems
    bs = np.array([sims_out[pid]["belief_truth_sims"] for pid in pids]).mean(0)      # (sims, T+1)
    b_lo, b_hi = np.quantile(bs, 0.05, axis=0), np.quantile(bs, 0.95, axis=0)
    res = dict(cell=cell["name"], group=cell["group"], n_problems=len(pids),
               rule1=dict(passed=bool(rule1), log_scores=score, rival_error_rates=best_e),
               rule2=dict(passed=bool(rule2), curve_error=err, best_rival=best_rival, diff_ci95=ci,
                          clearly_worse_than_a_rival=bool(clearly_worse)),
               rule3=dict(passed=rule3, observed=obs_rates.tolist(), interval=interval, lo=lo.tolist(), hi=hi.tolist(),
                          names=["discovery", "collective", "complete"]),
               rule4=dict(passed=rule4, predicted=pb.tolist(), observed=ob.tolist(),
                          diagnostic_pi90=[b_lo.tolist(), b_hi.tolist()],
                          diagnostic_inside_pi90=bool(((ob >= b_lo) & (ob <= b_hi)).all())),
               curves=dict(predicted={c: np.mean([pred[p][c] for p in pids], 0).tolist() for c in CURVES},
                           observed={c: np.mean([obs_curves[p][c] for p in pids], 0).tolist() for c in CURVES}),
               citations=dict(predicted=np.mean([sims_out[p]["cites"] for p in pids], 0).tolist(),
                              observed=np.mean([obs_cites[p] for p in pids], 0).tolist()))
    res["passed"] = bool(rule1 and rule2 and rule3 and rule4)
    return res


def verdict(results):
    core = [r for r in results if r["group"] == "core"]
    new = [r for r in results if r["group"] != "core"]
    nc, nn = sum(r["passed"] for r in core), sum(r["passed"] for r in new)
    worse = [r["cell"] for r in results if r["rule2"]["clearly_worse_than_a_rival"]]
    ok = nc >= min(5, len(core)) and nn >= min(4, len(new)) and not worse
    return dict(validated=bool(ok), core_passed=f"{nc}/{len(core)}", new_passed=f"{nn}/{len(new)}",
                cells_clearly_worse=worse)
