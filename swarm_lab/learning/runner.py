"""Running Model B: single-agent trials (Stages 0-2) and real swarms (training and validation cells).

All output is JSONL, one row per agent-call, appended as it arrives, so an interrupted run can be resumed by
running the same command again (rows already present are skipped).
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from . import model as mA
from . import protocol as pr
from .swarm import Swarm, answers_of, outcomes

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]


def load_ls_config(path=None):
    with open(path or ROOT / "learning.yaml") as f:
        return yaml.safe_load(f)


def run_dir(cfg_ls, name, simulate):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = ROOT / cfg_ls["run_dir"] / f"{stamp}-{name}{'-sim' if simulate else ''}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def default_sim_params(types):
    """Heterogeneous parameters for dry runs (they stand in for four LLMs; they are not estimates)."""
    base = [dict(alpha=0.9, omegaP=6.0, omegaR=4.0, betaT=0.6, betaR=0.10, tau=25.0, eta=25.0, D=0.30, kO=-0.03, kR=0.01),
            dict(alpha=0.7, omegaP=5.0, omegaR=2.5, betaT=0.9, betaR=0.20, tau=15.0, eta=15.0, D=0.45, kO=-0.01, kR=0.04),
            dict(alpha=1.1, omegaP=7.0, omegaR=5.0, betaT=0.4, betaR=0.05, tau=40.0, eta=35.0, D=0.20, kO=0.01, kR=0.02),
            dict(alpha=0.8, omegaP=4.0, omegaR=3.0, betaT=0.7, betaR=0.15, tau=20.0, eta=20.0, D=0.35, kO=-0.02, kR=0.05)]
    return {g: mA.Params(**base[i % len(base)]) for i, g in enumerate(types)}


def load_params(path):
    with open(path) as f:
        d = json.load(f)
    return {g: mA.Params.from_dict(v["params"] if "params" in v else v) for g, v in d.items()}


def make_agents(cfg_ls, simulate, rdir, sim_params=None, seed=0):
    types = cfg_ls["agents"]
    if simulate:
        sp = sim_params or default_sim_params(types)
        return {g: pr.DryRunAgent(sp[g], seed=seed + 101 * i) for i, g in enumerate(types)}, None
    import sys
    sys.path.insert(0, str(ROOT))
    from swarm_lab.core import load_config, load_env
    from swarm_lab.clients import Ledger, make_clients
    load_env()
    cfg = load_config()
    cfg = dict(cfg)
    cfg["models"] = {g: cfg["models"][g] for g in types}
    ledger = Ledger(rdir, cfg_ls["budget_usd"], 0.8 * cfg_ls["budget_usd"])
    clients = make_clients(cfg, ledger)
    agents = {g: pr.LLMAgent(clients[g], cfg_ls["temperature"], cfg_ls.get("max_tokens", 500)) for g in types}
    return agents, ledger


class JsonlWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.done = set()
        if self.path.exists():
            for line in open(self.path):
                try:
                    self.done.add(json.loads(line)["key"])
                except Exception:
                    pass

    def write(self, row):
        with self.lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")
            self.done.add(row["key"])


def validate_cites_view(problem, view, cites):
    rec = view["record"]
    kept, bad, other = [], 0, 0
    if mA.JUSTIFY:                                          # ls-3: one justifying clue, any clue of the record
        for c in cites or []:
            if c not in rec:
                bad += 1
            elif kept:
                other += 1
            else:
                kept.append(c)
        return kept, bad, other
    for c in cites or []:
        if view["t"] == 0:
            other += 1
        elif c not in rec:
            bad += 1
        elif problem.clues[c].kind != "elim" or c in kept or len(kept) >= int(view.get("M", mA.M_CITE)):
            other += 1
        else:
            kept.append(c)
    return kept, bad, other


def _call(agent, problem, view, tag):
    try:
        return agent(problem, view, tag=tag)
    except Exception as e:                                  # CallRejected, empty replies: the sample is dropped
        return dict(report=None, a=None, cites=[], status=[f"error:{type(e).__name__}"], raw=str(e)[:300])


def run_trials(trials, problems, agents, out_path, workers=16):
    """trials: list of dict(key, type, stage, pid, view, design). Writes one row per trial."""
    w = JsonlWriter(out_path)
    todo = [t for t in trials if t["key"] not in w.done]
    print(f"{len(trials)} trials, {len(trials) - len(todo)} already done, {len(todo)} to run")

    def one(tr):
        p = problems[tr["pid"]]
        out = _call(agents[tr["type"]], p, tr["view"], tag=tr["key"])
        kept, bad, other = validate_cites_view(p, tr["view"], out.get("cites"))
        row = dict(key=tr["key"], type=tr["type"], stage=tr["stage"], pid=tr["pid"], design=tr.get("design", {}),
                   holdout=bool(tr.get("holdout", False)),
                   view=tr["view"], report=None if out["report"] is None else [float(x) for x in out["report"]],
                   a=out["a"], cites=kept, dropped_invalid=bad, dropped_other=other, status=out["status"],
                   raw=out.get("raw", ""), belief=out.get("belief"))
        w.write(row)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, todo)):
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(todo)}")
    return out_path


def run_chains(chains, problems, agents, out_path, workers=16):
    """Stage 3: chains of calls to one agent at rounds 0-3, each view built from the agent's own earlier replies
    (planted.stage3_view). chains: list of dict(key, type, ...). Writes one row per call, keyed <key>:r<t>;
    a chain interrupted part-way is resumed from its rows already written."""
    from . import planted as PL
    w = JsonlWriter(out_path)
    old = {}
    if Path(out_path).exists():
        for line in open(out_path):
            try:
                r = json.loads(line)
                old[r["key"]] = r
            except Exception:
                pass
    nr = lambda ch: int(ch.get("rounds", PL.S3_ROUNDS))
    vf = lambda ch: PL.stage4_view if ch.get("stage") == "4" else PL.stage3_view
    todo = [ch for ch in chains if f"{ch['key']}:r{nr(ch) - 1}" not in w.done]
    print(f"{len(chains)} chains ({sum(nr(ch) for ch in chains)} calls), {len(chains) - len(todo)} already done, "
          f"{len(todo)} to run")

    def one(ch):
        p = problems[ch["pid"]]
        mine = []
        for t in range(nr(ch)):
            key = f"{ch['key']}:r{t}"
            view, info = vf(ch)(p, ch, t, mine)
            if key in old:
                row = old[key]
            else:
                out = _call(agents[ch["type"]], p, view, tag=key)
                kept, bad, other = validate_cites_view(p, view, out.get("cites"))
                row = dict(key=key, type=ch["type"], stage=ch.get("stage", "3"), pid=ch["pid"], chain=ch["key"], t=t,
                           design=dict(ch.get("design", {}), **info), holdout=bool(ch.get("holdout", False)),
                           view=view, report=None if out["report"] is None else [float(x) for x in out["report"]],
                           a=out["a"], cites=kept, dropped_invalid=bad, dropped_other=other, status=out["status"],
                           raw=out.get("raw", ""), belief=out.get("belief"))
                w.write(row)
            if row["a"] is None or row["report"] is None:
                return                                      # unreadable reply: the chain stops here
            rep = mA.floor_norm(row["report"])
            mine.append(dict(a=int(row["a"]), kappa=mA.round5(rep[int(row["a"])]), cites=list(row["cites"])))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, todo)):
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(todo)} chains")
    return out_path


def run_swarm_B(problem, adj, types, agents, T, arm, seed, key, inner_workers=8, M=None):
    """One real swarm (section 6). Returns a dict with every message, every view and the outcomes."""
    rng = np.random.default_rng(seed)
    sw = Swarm(problem, adj, arm, rng=rng, M=M)
    views = []
    for t in range(T + 1):
        vs = [sw.view(i) for i in range(sw.N)]
        with ThreadPoolExecutor(max_workers=inner_workers) as ex:
            outs = list(ex.map(lambda i: _call(agents[types[i]], problem, vs[i], f"{key}:t{t}:a{i}"), range(sw.N)))
        ds = []
        for i, o in enumerate(outs):
            if o["report"] is None or o["a"] is None:       # unreadable after one retry: repeat the last message
                prev = sw.msgs[-1][i] if sw.msgs else None
                rep = np.array(prev["report"]) if prev else np.full(problem.K, 1 / problem.K)
                a = prev["a"] if prev else int(rng.integers(problem.K))
                o = dict(o, report=rep, a=a, cites=[], status=(o["status"] if isinstance(o["status"], list)
                                                               else []) + ["filled"])
            ds.append(dict(a=o["a"], cites=o["cites"], report=o["report"], parse=o["status"],
                           raw=o.get("raw", ""), **({"belief": o["belief"]} if o.get("belief") else {})))
        sw.commit(ds)
        views.append(vs)
    A = answers_of(sw)
    return dict(key=key, pid=problem.pid, arm=arm, types=list(types), T=T, seed=seed, M=sw.M,
                order=[[int(j) for j in o] for o in sw.order], msgs=sw.msgs, views=views,
                outcomes=outcomes(problem, adj, A))


def run_swarms(jobs, problems, agents, out_path, parallel=4):
    """jobs: list of dict(key, pid, network, adj, types, T, arm, seed)."""
    w = JsonlWriter(out_path)
    todo = [j for j in jobs if j["key"] not in w.done]
    print(f"{len(jobs)} swarms, {len(jobs) - len(todo)} already done, {len(todo)} to run")

    def one(j):
        r = run_swarm_B(problems[j["pid"]], np.array(j["adj"]), j["types"], agents, j["T"], j["arm"], j["seed"],
                        j["key"], M=j.get("M"))
        r.update(cell=j.get("cell"), network=j["network"])
        w.write(r)
        o = r["outcomes"]
        print(f"  {j['key']}: final accuracy {o['accuracy'][-1]:.2f}, discovery {o['discovery']}")

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        list(ex.map(one, todo))
    return out_path


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
