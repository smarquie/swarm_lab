"""Learning swarms: one command-line entry point for every step (see README_learning.md).

    python scripts/learning.py make                       # generate every design (problems, trials, swarm jobs)
    python scripts/learning.py cost                       # calls and estimated cost of each paid step
    python scripts/learning.py trials --stage 0|1|2 [--simulate]
    python scripts/learning.py stage0 --run RUN_DIR
    python scripts/learning.py fit --stage1 RUN_DIR --stage2 RUN_DIR [--stage0 RUN_DIR]
    python scripts/learning.py swarms --set training|validation [--cells ...] [--simulate]
    python scripts/learning.py coverage --run RUN_DIR --stage2 RUN_DIR
    python scripts/learning.py register --params FILE --name NAME
    python scripts/learning.py validate --registration FILE --swarms RUN_DIR [RUN_DIR ...]
    python scripts/learning.py dryrun                     # every step end to end, simulated, at no cost

Paid steps (trials and swarms without --simulate) call the LLM APIs: run them yourself.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swarm_lab.learning import (benchmark, fit as F, model as mA, networks as nw, planted as PL,  # noqa: E402
                                problems as P, protocol as pr, runner as R, validate as V)


def cfg_of(a):
    c = R.load_ls_config(a.config)
    if getattr(a, "data_dir", None):
        c["data_dir"] = a.data_dir
    if getattr(a, "run_dir", None):
        c["run_dir"] = a.run_dir
    pr.set_version(c.get("prompt_version", "ls-1"))
    return c


def sdir(c, stage):
    """Design folder of a trial stage. Stage 4 replays the training swarms of the prompt version in use, so each
    version has its own Stage 4 design: stage4 (ls-1), stage4-ls2 (ls-2)."""
    if str(stage) == "4":
        return ddir(c, "stage4" if pr.PROMPT_VERSION == "ls-1" else f"stage4-{pr.PROMPT_VERSION.replace('-', '')}")
    if str(stage) == "4m1":                     # replays of the one-slot training swarms (added 28 Nov 2026)
        return ddir(c, f"stage4m1-{pr.PROMPT_VERSION.replace('-', '')}")
    if str(stage) == "4m1b":                    # replays of the star and six-agent one-slot training swarms (29 Nov)
        return ddir(c, f"stage4m1b-{pr.PROMPT_VERSION.replace('-', '')}")
    return ddir(c, f"stage{stage}")


def vtag(label):
    """Run-folder label, tagged with the prompt version unless it is the original ls-1."""
    return label if pr.PROMPT_VERSION == "ls-1" else f"{label}-{pr.PROMPT_VERSION}"


def prompt_versions(runs):
    out = {}
    for r in runs:
        if r:
            m = Path(r) / "meta.json"
            out[str(r)] = json.loads(m.read_text()).get("prompt_version", "ls-1") if m.exists() else "ls-1"
    return out


def vfolder(c):
    """The validation set in use: 'validation' for v1, 'validation2' for v2 (fresh problems, new seed)."""
    return c["validation"].get("folder", "validation")


def ddir(c, *parts):
    d = ROOT / c["data_dir"]
    for p in parts:
        d = d / p
    return d


def _write_design(folder, probs, trials=None, jobs=None, force=False):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "problems.json").exists() and not force:
        print(f"  {folder} exists, kept (designs are never regenerated silently; use --force on a new data_dir)")
        return
    P.save_problems(folder / "problems.json", probs)
    if trials is not None:
        (folder / "trials.json").write_text(json.dumps(trials))
    if jobs is not None:
        (folder / "jobs.json").write_text(json.dumps(jobs))
    print(f"  {folder}: {len(probs)} problems" + (f", {len(trials)} trials" if trials else "")
          + (f", {len(jobs)} swarms" if jobs else ""))


# ---- make -------------------------------------------------------------------------------------------------------

def cmd_make(a):
    c = cfg_of(a)
    s, sc = c["seeds"], c
    rng = np.random.default_rng(s["stage0"])
    p0, t0 = PL.stage0(rng, sc["stage0"]["n_problems"], sc["stage0"]["n_report_inputs"], sc["stage0"]["repeats"])
    _write_design(ddir(c, "stage0"), p0, t0, force=a.force)
    rng = np.random.default_rng(s["stage1"])
    p1, t1 = PL.stage1(rng, sc["stage1"]["trials"])
    _write_design(ddir(c, "stage1"), p1, t1, force=a.force)
    rng = np.random.default_rng(s["stage2"])
    lv = {k: sc["stage2"][k] for k in ("max_round", "max_relayed", "histories") if k in sc["stage2"]}
    p2, t2 = PL.stage2(rng, sc["stage2"]["trials"], holdout=sc["stage2"]["holdout"], **lv)
    _write_design(ddir(c, "stage2"), p2, t2, force=a.force)
    if "stage2b" in sc:
        b = sc["stage2b"]
        rng = np.random.default_rng(s["stage2b"])
        lvb = {k: b[k] for k in ("max_round", "max_relayed", "histories", "conf_levels", "evt_levels") if k in b}
        p2b, t2b = PL.stage2(rng, b["trials"], prefix="s2b", holdout=b["holdout"], **lvb)
        _write_design(ddir(c, "stage2b"), p2b, t2b, force=a.force)
    if "stage2c" in sc:
        b = sc["stage2c"]
        rng = np.random.default_rng(s["stage2c"])
        lvc = {k: b[k] for k in ("max_round", "min_round", "max_relayed", "histories", "conf_levels", "evt_levels",
                                 "own_history", "K_levels") if k in b}
        p2c, t2c = PL.stage2(rng, b["trials"], prefix="s2c", holdout=b["holdout"], **lvc)
        _write_design(ddir(c, "stage2c"), p2c, t2c, force=a.force)
    if "stage3" in sc:
        b = sc["stage3"]
        rng = np.random.default_rng(s["stage3"])
        p3, t3 = PL.stage3(rng, b["trials"], holdout=b["holdout"], K_levels=tuple(b.get("K_levels", (4, 5, 6))))
        _write_design(ddir(c, "stage3"), p3, t3, force=a.force)
    if "stage3m1" in sc:                        # Stage 3 with one citation slot (added 28 Nov 2026)
        b = sc["stage3m1"]
        rng = np.random.default_rng(s["stage3m1"])
        p3, t3 = PL.stage3(rng, b["trials"], prefix="s3m", holdout=b["holdout"],
                           K_levels=tuple(b.get("K_levels", (5, 6, 7))), M=int(b.get("M", 1)))
        _write_design(ddir(c, "stage3m1"), p3, t3, force=a.force)
    if "training_m1" in sc:                     # one-slot training swarms, replayed in Stage 4m1 (never validation)
        b = sc["training_m1"]
        pt_, jt_ = [], []
        for k, cell in enumerate(b["cells"]):
            pp, jj = V.cell_jobs(cell, c["agents"], b["n_problems"], s["training_m1"] + 1000 * k, "trm1")
            pt_ += pp; jt_ += jj
        _write_design(ddir(c, "training-m1"), pt_, jobs=jt_, force=a.force)
    if "stage1n" in sc:                         # the new standard (29 Nov 2026): 6-7 candidates, one slot
        b = sc["stage1n"]
        p_, t_ = PL.stage1(np.random.default_rng(s["stage1n"]), b["trials"], K_levels=tuple(b["K_levels"]), prefix="s1n",
                           M=int(b.get("M", 1)))
        _write_design(ddir(c, "stage1n"), p_, t_, force=a.force)
    for nm, pf in (("stage2n", "s2n"), ("stage2cn", "s2cn"), ("stage2j", "s2j"), ("stage2cj", "s2cj"),
                   ("stage2r", "s2r"), ("stage2cr", "s2cr")):
        if nm in sc:
            b = dict(sc[nm])
            n_, ho = b.pop("trials"), b.pop("holdout")
            arms_ = b.pop("arms", None)
            b = {k: (tuple(v) if isinstance(v, list) else v) for k, v in b.items()}
            p_, t_ = PL.stage2(np.random.default_rng(s[nm]), n_, prefix=pf, holdout=ho, arms=arms_, **b)
            _write_design(ddir(c, nm), p_, t_, force=a.force)
    if "training_m1b" in sc:
        b = sc["training_m1b"]
        pt_, jt_ = [], []
        for k, cell in enumerate(b["cells"]):
            pp, jj = V.cell_jobs(cell, c["agents"], b["n_problems"], s["training_m1b"] + 1000 * k, "trm1b")
            pt_ += pp; jt_ += jj
        _write_design(ddir(c, "training-m1b"), pt_, jobs=jt_, force=a.force)
    if "dev" in sc:
        pd_, jd = [], []
        for k, cell in enumerate(sc["dev"]["cells"]):
            pp, jj = V.cell_jobs(cell, c["agents"], sc["dev"]["n_problems"], s["dev"] + 1000 * k, "dev")
            pd_ += pp; jd += jj
        _write_design(ddir(c, "dev"), pd_, jobs=jd, force=a.force)
    if "pilot" in sc:
        pp_, jp = [], []
        for k, cell in enumerate(sc["pilot"]["cells"]):
            pp, jj = V.cell_jobs(cell, c["agents"], sc["pilot"]["n_problems"], s["pilot"] + 1000 * k, "pilot")
            pp_ += pp; jp += jj
        _write_design(ddir(c, "pilot"), pp_, jobs=jp, force=a.force)
    tr = sc["training"]
    pt, jt = V.cell_jobs(tr["cell"], c["agents"], tr["n_problems"], s["training"], "train")
    _write_design(ddir(c, "training"), pt, jobs=jt, force=a.force)
    pv, jv = [], []
    for k, cell in enumerate(sc["validation"]["cells"]):
        pp, jj = V.cell_jobs(cell, c["agents"], sc["validation"]["n_problems"], s[vfolder(c)] + 1000 * k,
                             "val" if vfolder(c) == "validation" else vfolder(c))
        pv += pp; jv += jj
    _write_design(ddir(c, vfolder(c)), pv, jobs=jv, force=a.force)


# ---- cost -------------------------------------------------------------------------------------------------------

def cmd_make_replay(a):
    """Stage 4 design from the TRAINING swarms only (never development or validation swarms)."""
    c = cfg_of(a)
    run = Path(a.swarms)
    meta = json.loads((run / "meta.json").read_text())
    st = meta.get("set")
    if st not in ("training", "training-m1", "training-m1b"):
        raise SystemExit(f"{run} is a '{st}' run: Stage 4 is built from training swarms only")
    tag4 = {"training": "4", "training-m1": "4m1", "training-m1b": "4m1b"}[st]
    probs = P.load_problems(ddir(c, st) / "problems.json")
    swarms = sorted(R.read_jsonl(run / "swarms.jsonl"), key=lambda sw: sw["key"])   # order-free (30 Nov 2026)
    b = c.get("stage4", {})
    rng = np.random.default_rng(c["seeds"][f"stage{tag4}"])
    pv = json.loads((run / "meta.json").read_text()).get("prompt_version", "ls-1")
    if pv != pr.PROMPT_VERSION:
        raise SystemExit(f"{run} was run with prompt {pv}, learning.yaml selects {pr.PROMPT_VERSION}")
    p4, t4 = PL.stage4(rng, swarms, probs, seats_per_swarm=b.get("seats_per_swarm", 3), holdout=b.get("holdout", 0.2),
                       prefix={"4": "s4", "4m1": "s4m", "4m1b": "s4mb"}[tag4])
    _write_design(sdir(c, tag4), p4, t4, force=a.force)


def cmd_cost(a):
    c = cfg_of(a)
    sys.path.insert(0, str(ROOT))
    import yaml
    models = yaml.safe_load(open(ROOT / "config.yaml"))["models"]
    T = len(c["agents"])
    rows = []
    for st in ("stage0", "stage1", "stage2"):
        f = ddir(c, st)
        probs = P.load_problems(f / "problems.json")
        trials = json.loads((f / "trials.json").read_text())
        chars = np.mean([sum(len(m["content"]) for m in pr.render(probs[t["pid"]], t["view"])) for t in trials[:200]])
        rows.append((st, len(trials) * T, len(trials), chars))
    for tag4 in ("4", "4m1"):
      f4 = sdir(c, tag4)
      if (f4 / "trials.json").exists():
        probs = P.load_problems(f4 / "problems.json")
        chains = json.loads((f4 / "trials.json").read_text())
        chars = []
        for ch in chains:
            p_ = probs[ch["pid"]]
            mine = []
            for t in range(ch["rounds"]):
                v, _ = PL.stage4_view(p_, ch, t, mine)
                chars.append(sum(len(m["content"]) for m in pr.render(p_, v)))
                mine.append(dict(a=int(p_.meta["decoy_order"][0]), kappa=0.6, cites=[]))
        rows.append((f"stage{tag4}", sum(ch["rounds"] for ch in chains) * T, len(chains), float(np.mean(chars))))
    for tag3 in ("stage3", "stage3m1"):
      f3 = ddir(c, tag3)
      if (f3 / "trials.json").exists():
        probs = P.load_problems(f3 / "problems.json")
        chains = json.loads((f3 / "trials.json").read_text())
        chars = []
        for ch in chains[:100]:                              # prompts at rounds 0-3 with a stand-in agent
            p_, mine = probs[ch["pid"]], []
            for t in range(PL.S3_ROUNDS):
                v, _ = PL.stage3_view(p_, ch, t, mine)
                chars.append(sum(len(m["content"]) for m in pr.render(p_, v)))
                mine.append(dict(a=int(p_.meta["decoy_order"][0]), kappa=0.6, cites=[]))
        rows.append((tag3, len(chains) * PL.S3_ROUNDS * T, len(chains), float(np.mean(chars))))
    for st in ("training", "training-m1", "dev", "pilot", vfolder(c)):
        f = ddir(c, st)
        if not (f / "jobs.json").exists():
            continue
        probs = P.load_problems(f / "problems.json")
        jobs = json.loads((f / "jobs.json").read_text())
        calls = sum((j["T"] + 1) * len(j["adj"]) for j in jobs)
        p0 = probs[jobs[0]["pid"]]
        # prompts grow with the round: approximate by the prompt at the middle round of a dry-run swarm
        sw = R.run_swarm_B(p0, np.array(jobs[0]["adj"]), jobs[0]["types"],
                           {g: pr.DryRunAgent(mA.Params()) for g in c["agents"]}, jobs[0]["T"], jobs[0]["arm"], 0, "x",
                           M=jobs[0].get("M"))
        mid = sw["views"][jobs[0]["T"] // 2]
        chars = np.mean([sum(len(m["content"]) for m in pr.render(p0, v)) for v in mid])
        rows.append((st, calls, len(jobs), chars))
    print(f"{'step':<12}{'calls':>9}{'units':>8}{'prompt tokens':>15}{'est. USD':>10}")
    tot = 0
    for st, calls, units, chars in rows:
        tin = chars / 3.5
        usd = sum(calls / T * (tin * models[g]["price_in"] + 150 * models[g]["price_out"]) / 1e6 for g in c["agents"])
        tot += usd
        print(f"{st:<12}{calls:>9}{units:>8}{int(tin):>15}{usd:>10.2f}")
    print(f"{'total':<12}{'':>9}{'':>8}{'':>15}{tot:>10.2f}   (output assumed 150 tokens per call; verify prices)")


# ---- trials -----------------------------------------------------------------------------------------------------

def cmd_trials(a):
    c = cfg_of(a)
    st = f"stage{a.stage}"
    f = sdir(c, a.stage)
    probs = P.load_problems(f / "problems.json")
    trials = json.loads((f / "trials.json").read_text())
    types = a.types.split(",") if a.types else c["agents"]
    if a.limit:
        trials = trials[: a.limit]
    trials = PL.for_types(trials, types)
    rdir = Path(a.resume) if a.resume else R.run_dir(c, vtag(st), a.simulate)
    chain = a.stage in ("3", "4", "3m1", "4m1", "4m1b")
    sim = R.load_params(a.sim_params) if a.sim_params else None
    agents, ledger = R.make_agents(c, a.simulate, rdir, sim_params=sim, seed=c["seeds"]["sims"])
    (rdir / "meta.json").write_text(json.dumps(dict(stage=a.stage, types=types, simulate=a.simulate,
                                                    prompt_version=pr.PROMPT_VERSION, temperature=c["temperature"],
                                                    design=str(f))))
    if chain:
        R.run_chains(trials, probs, agents, rdir / "trials.jsonl", workers=c["workers"])
    else:
        R.run_trials(trials, probs, agents, rdir / "trials.jsonl", workers=c["workers"])
    print(f"done: {rdir}" + (f"  (spent {ledger.spent:.2f} USD)" if ledger else ""))


def design_of(run, c, stage):
    """The design folder a trial run was collected on: from its meta.json (folder name, looked up in this data_dir),
    else the default folder of the stage."""
    m = Path(run) / "meta.json"
    if m.exists():
        dz = json.loads(m.read_text()).get("design")
        if dz and (ddir(c, Path(dz).name) / "problems.json").exists():
            return ddir(c, Path(dz).name)
    return sdir(c, stage)


def load_trial_rows(run, c, stage):
    rows = R.read_jsonl(Path(run) / "trials.jsonl")
    folder = design_of(run, c, stage)
    probs = P.load_problems(folder / "problems.json")
    # the held-out flag lives in the design (rows written before 27 Nov 2026 13:50 did not copy it)
    tf = folder / "trials.json"
    if tf.exists():
        hold = {t["key"]: bool(t.get("holdout", False)) for t in json.loads(tf.read_text())}
        for r in rows:
            r["holdout"] = hold.get(r["key"].rsplit("-", 1)[0], r.get("holdout", False))
    return rows, probs


# ---- stage 0 ----------------------------------------------------------------------------------------------------

def cmd_stage0(a):
    c = cfg_of(a)
    rows, probs = load_trial_rows(a.run, c, 0)
    th = c["stage0"]["thresholds"]
    rep = {}
    for g in sorted({r["type"] for r in rows}):
        rs = [r for r in rows if r["type"] == g and r["a"] is not None]
        pooled = [r["a"] == probs[r["pid"]].truth for r in rs if r["stage"] == "0-pooled"]
        misled = [r["a"] != probs[r["pid"]].truth for r in rs if r["stage"] == "0-misled"]
        mads = []
        by = {}
        for r in rs:
            if r["stage"] == "0-report" and r["report"] is not None:
                by.setdefault(r["design"]["input"], []).append(r)
        pairs = []
        for inp, rr in by.items():
            K = probs[rr[0]["pid"]].K
            freq = np.bincount([x["a"] for x in rr], minlength=K) / len(rr)
            mrep = np.mean([x["report"] for x in rr], 0)
            mads.append(float(np.abs(freq - mrep).mean()))
            pairs.append((freq, mrep))
        # model-consistent variant: under Model A answers follow softmax(eta * belief), not the belief itself, so
        # frequencies are compared with softmax(eta * mean report) at the eta that fits best (one eta per type)
        def mad_eta(eta):
            out = []
            for fq, mr in pairs:
                v = np.exp(eta * (mr - mr.max())); v /= v.sum()
                out.append(np.abs(fq - v).mean())
            return float(np.mean(out)) if out else None
        grid = np.exp(np.linspace(np.log(0.5), np.log(500), 60))
        best = min(grid, key=mad_eta) if pairs else None
        modal = float(np.mean([fq.argmax() == mr.argmax() for fq, mr in pairs])) if pairs else None
        res = dict(pooled_correct=float(np.mean(pooled)) if pooled else None,
                   misled=float(np.mean(misled)) if misled else None,
                   report_mad=float(np.mean(mads)) if mads else None,
                   report_mad_logit=mad_eta(best) if pairs else None, eta_stage0=float(best) if pairs else None,
                   modal_answer_is_top_report=modal,
                   n=dict(pooled=len(pooled), misled=len(misled), report_inputs=len(mads)),
                   unreadable=sum(1 for r in rows if r["type"] == g and r["a"] is None))
        res["pass_pooled"] = res["pooled_correct"] is not None and res["pooled_correct"] >= th["pooled_correct"]
        res["pass_misled"] = res["misled"] is not None and res["misled"] >= th["misled"]
        res["pass_reports"] = res["report_mad"] is not None and res["report_mad"] <= th["report_mad"]
        rep[g] = res
    out = Path(a.run) / "stage0_report.json"
    out.write_text(json.dumps(rep, indent=1))
    for g, r in rep.items():
        print(f"{g:<10} pooled {r['pooled_correct']:.2f} {'PASS' if r['pass_pooled'] else 'FAIL'}   "
              f"misled {r['misled']:.2f} {'PASS' if r['pass_misled'] else 'FAIL'}   "
              f"report MAD {r['report_mad']:.3f} {'PASS' if r['pass_reports'] else 'FAIL'}   "
              f"(logit-consistent MAD {r['report_mad_logit']:.3f} at eta {r['eta_stage0']:.0f}; "
              f"modal answer = top report {r['modal_answer_is_top_report']:.2f})")
    print(f"written {out}")


# ---- fit --------------------------------------------------------------------------------------------------------

def cmd_fit(a):
    c = cfg_of(a)
    pv = prompt_versions([a.stage0, a.stage1, a.stage2, a.stage2b, getattr(a, "stage2c", None),
                          getattr(a, "stage3", None), getattr(a, "stage4", None),
                          getattr(a, "stage3m1", None), getattr(a, "stage4m1", None)] + list(a.extra or []))
    vs = sorted(set(pv.values()))
    if len(vs) > 1:
        raise SystemExit("runs collected under different prompts cannot be fitted together:\n"
                         + "\n".join(f"  {v}  {r}" for r, v in pv.items()))
    pr.set_version(vs[0])                       # designs and renders follow the prompt of the data
    F.SPEC = F.SPECS[a.spec]
    print(f"model specification: {a.spec}")
    F.BALANCE_REAL = bool(a.balance_real)
    if F.BALANCE_REAL:
        print("replays of real messages (Stage 4) weighted to equal the planted Stage 2 trials")
    print(f"prompt version of the data: {vs[0]}")
    r1, p1 = load_trial_rows(a.stage1, c, 1)
    r2, p2 = load_trial_rows(a.stage2, c, 2)
    for extra, tag in ((a.stage2b, "2b"), (getattr(a, "stage2c", None), "2c"), (getattr(a, "stage3", None), "3"),
                       (getattr(a, "stage4", None), "4"), (getattr(a, "stage3m1", None), "3m1"),
                       (getattr(a, "stage4m1", None), "4m1")) + tuple((x, "x") for x in (a.extra or [])):
        if extra:
            rx, px = load_trial_rows(extra, c, tag)
            r2, p2 = r2 + rx, {**p2, **px}
    probs = {**p1, **p2}
    r0rows = R.read_jsonl(Path(a.stage0) / "trials.jsonl") if a.stage0 else []
    s0 = json.loads((Path(a.stage0) / "stage0_report.json").read_text()) if a.stage0 else {}
    B = a.bootstrap if a.bootstrap is not None else c["estimation"]["bootstrap"]
    margin = c["estimation"]["form_margin"]
    rdir = R.run_dir(c, vtag("fit"), False)
    # beta_T*: the ideal testimony weight, for the core designs (section 3.7)
    vprobs = P.load_problems(ddir(c, vfolder(c)) / "problems.json")
    vjobs = json.loads((ddir(c, vfolder(c)) / "jobs.json").read_text())
    pa = [(vprobs[j["pid"]], np.array(j["adj"])) for j in vjobs
          if j["cell"].startswith("core") and j["arm"] == "full"][: a.bench_problems]
    bstar = benchmark.beta_T_star(pa, seed=c["seeds"]["benchmark"]) if pa else None
    print(f"beta_T* = {bstar['beta_T_star']:.3f} on {bstar['n_cases']} agents" if bstar else "no benchmark")
    params, report = {}, {"beta_T_star": bstar}
    start_params = R.load_params(a.start_from) if getattr(a, "start_from", None) else None
    for g in sorted({r["type"] for r in r1 + r2}):
        if getattr(a, "types", None) and g not in a.types.split(","):
            continue
        t0 = time.time()
        print(f"{g}: fitting (main fit, {B} bootstrap fits, then the R and functional-form checks)", flush=True)
        rows = [r for r in r1 + r2 if r["type"] == g]
        # Stage 0 check 3 (section 8.2): beliefs are taken from answers instead of reports only if the report check
        # fails both as specified and against the logit of the mean report
        r0 = s0.get(g, {})
        thr = c["stage0"]["thresholds"]["report_mad"]
        fails = (not r0.get("pass_reports", True)) and (r0.get("report_mad_logit") or 0) > thr
        use_report = not (fails or a.report_fallback)
        d = F.assemble(rows, probs)
        xs = [F.z_from_params(start_params[g], d)] if start_params and g in start_params else []
        r = F.fit_main(d, use_report=use_report, extra_starts=xs)
        z = r.x
        boot = F.bootstrap(d, z, B=B, seed=c["seeds"]["sims"], use_report=use_report) if B else np.zeros((0, len(F.NAMES)))
        th = F.z_to_params(z)
        # assumption R (Stage 1) and the alternative R'
        testR = F.test_R(d, z, boot) if len(boot) else None
        hs = {}
        hs["loglinear_R"], _ = F.heldout_score(d, rprime=False, use_report=use_report)
        hs["loglinear_Rprime"], rP = F.heldout_score(d, rprime=True, use_report=use_report)
        hs["linear_R"], _ = F.heldout_score(d, form="linear", use_report=use_report)
        dd = F.assemble(rows, probs, degree_norm=True)
        dd.grp = d.grp
        dd.atfloor = d.atfloor
        hs["degree_norm_R"], _ = F.heldout_score(dd, use_report=use_report)
        use_Rprime = bool(testR and testR["rejects_R"] and hs["loglinear_Rprime"] > hs["loglinear_R"])
        if getattr(a, "choice", None) == "belief":
            use_Rprime = False                     # section 3.6: the answer follows the belief, not the noisy report
        if getattr(a, "rule_from", None):          # development fits without bootstrap: R or R' as in an earlier fit
            prev = json.loads(Path(a.rule_from).read_text()).get(g, {})
            use_Rprime = bool(prev.get("use_Rprime", use_Rprime))
        use_degree = bool(hs["degree_norm_R"] > hs["loglinear_R"] + margin)
        linear_better = bool(hs["linear_R"] > hs["loglinear_R"] + margin)
        if use_Rprime or use_degree:
            dfit = dd if use_degree else d
            r = F.fit_main(dfit, rprime=use_Rprime, use_report=use_report)
            z = r.x
            boot = F.bootstrap(dfit, z, B=B, seed=c["seeds"]["sims"], rprime=use_Rprime,
                               use_report=use_report) if B else boot
            th = F.z_to_params(z, rprime=use_Rprime)
        th.degree_norm = use_degree
        om = F.omega_rule(d, probs, th)
        sim = mA.Params(**{k: v for k, v in th.__dict__.items()})
        for w in ("omegaP", "omegaR"):
            if om[w]["decision"] == "infinite":
                setattr(sim, w, np.inf)
        # the two layers of report noise (section 3.6): call-to-call noise from Stage 0 repeats, the rest persistent
        rr0 = [x for x in r0rows if x["type"] == g]
        noise = {}
        if rr0:
            tc, nblk = F.tau_call_from_repeats(rr0)
            tc = max(tc, th.tau)
            sg, sginfo = F.sigma_from_residuals(d, z, tc)
            sim.tau_call, sim.sigma = tc, sg
            noise = dict(tau_total=th.tau, tau_call=tc, sigma=sg, inputs=nblk, **sginfo)
        # diagnostic only: do agents lean towards the true answer beyond their clues? (never used in simulation)
        dT = F.assemble(rows, probs, truth=True)
        dT.grp, dT.atfloor = d.grp, d.atfloor
        zT0 = np.insert(z, len(F.BELIEF), 0.0)
        rT = F.fit(dT, rprime=use_Rprime, use_report=use_report, starts=[zT0] + F._starts(dT))
        bT = F.bootstrap(dT, rT.x, B=min(B, 50), seed=c["seeds"]["sims"] + 1, rprime=use_Rprime,
                         use_report=use_report) if B else np.zeros((0, len(rT.x)))
        jT = len(F.BELIEF)
        truth_diag = dict(estimate=float(rT.x[jT]), loglik_gain=float(r.fun - rT.fun),
                          se=float(bT[:, jT].std(ddof=1)) if len(bT) > 1 else None,
                          ci95=[float(np.quantile(bT[:, jT], 0.025)), float(np.quantile(bT[:, jT], 0.975))]
                          if len(bT) > 1 else None)
        params[g] = dict(params=sim.to_dict())
        report[g] = dict(n_trials=d.n, loglik=float(-r.fun), use_report=use_report, estimates=F.summarise(z, boot),
                         test_R=testR, heldout=hs, use_Rprime=use_Rprime, degree_norm=use_degree,
                         linear_pooling_better=linear_better, omega_rule=om,
                         betaT_ratio=(th.betaT / bstar["beta_T_star"]) if bstar and bstar["beta_T_star"] > 0.01 else None,
                         simulation_params=sim.to_dict(), noise_layers=noise, truth_tilt_diagnostic=truth_diag,
                         seconds=round(time.time() - t0, 1))
        if linear_better:
            report[g]["warning"] = ("linear pooling improves the held-out score beyond the registered margin: the "
                                    "specification must be revised before validation (section 8.4)")
        e = report[g]["estimates"]
        print(f"{g}: " + "  ".join(f"{n}={e[n]['est']:.3g}" + (f"({e[n]['se']:.2g})" if 'se' in e[n] else "")
                                   for n in F.NAMES) + f"   R'={use_Rprime}  [{time.time() - t0:.0f}s]")
        if noise:
            print(f"   noise: tau_call={noise['tau_call']:.1f}  sigma={noise['sigma']:.2f}   "
                  f"truth-tilt diagnostic {truth_diag['estimate']:.3f} (se {truth_diag['se']})")
    (rdir / "params.json").write_text(json.dumps(params, indent=1))
    (rdir / "fit_report.json").write_text(json.dumps(report, indent=1, default=float))
    (rdir / "meta.json").write_text(json.dumps(dict(stage1=str(a.stage1), stage2=str(a.stage2), stage2b=str(a.stage2b),
                                                    stage2c=str(getattr(a, "stage2c", None)),
                                                    stage3=str(getattr(a, "stage3", None)),
                                                    stage4=str(getattr(a, "stage4", None)),
                                                    spec=a.spec, balance_real=bool(a.balance_real), extra=[str(x) for x in (a.extra or [])],
                                                    stage3m1=str(getattr(a, "stage3m1", None)),
                                                    stage4m1=str(getattr(a, "stage4m1", None)),
                                                    stage0=str(a.stage0), bootstrap=B,
                                                    prompt_version=pr.PROMPT_VERSION)))
    print(f"written {rdir / 'params.json'} and fit_report.json")


# ---- swarms -----------------------------------------------------------------------------------------------------

def cmd_swarms(a):
    c = cfg_of(a)
    f = ddir(c, a.set)
    probs = P.load_problems(f / "problems.json")
    jobs = json.loads((f / "jobs.json").read_text())
    if a.cells:
        jobs = [j for j in jobs if j["cell"] in a.cells.split(",")]
    if a.limit:
        keep, cnt = [], {}
        for j in jobs:
            cnt[j["cell"]] = cnt.get(j["cell"], 0) + 1
            if cnt[j["cell"]] <= a.limit:
                keep.append(j)
        jobs = keep
    rdir = Path(a.resume) if a.resume else R.run_dir(c, vtag(f"swarms-{a.set}"), a.simulate)
    sim = R.load_params(a.sim_params) if a.sim_params else None
    agents, ledger = R.make_agents(c, a.simulate, rdir, sim_params=sim, seed=c["seeds"]["sims"])
    (rdir / "meta.json").write_text(json.dumps(dict(set=a.set, simulate=a.simulate, n=len(jobs),
                                                    prompt_version=pr.PROMPT_VERSION, temperature=c["temperature"])))
    R.run_swarms(jobs, probs, agents, rdir / "swarms.jsonl", parallel=c["parallel_swarms"])
    print(f"done: {rdir}" + (f"  (spent {ledger.spent:.2f} USD)" if ledger else ""))


# ---- coverage (section 8.5) -------------------------------------------------------------------------------------

def classify_display(problem, view, max_relayed=3, max_changes=1, conf_lo=0.30, conf_hi=0.95):
    """Is a real display inside the planted ranges of Stage 2 (section 8.5)? The limits follow learning.yaml."""
    lat = [h[-1] for h in view["nbrs"] if h and h[-1]["a"] is not None]
    out = {}
    out["n_nbrs"] = 1 <= len(view["nbrs"]) <= 4
    if lat:
        ans = [m["a"] for m in lat]
        u = set(ans)
        out["composition"] = len(u) <= 2 or (len(u) == 3 and sorted(np.bincount(ans)[np.bincount(ans) > 0])[0] == 1
                                             and sorted(np.bincount(ans)[np.bincount(ans) > 0])[1] == 1)
        out["confidence"] = all(conf_lo - 1e-9 <= m["kappa"] <= conf_hi + 1e-9 for m in lat)
        ch = [sum(h[s]["a"] != h[s - 1]["a"] for s in range(1, len(h))) for h in view["nbrs"]
              if h and h[-1]["a"] is not None]
        out["history"] = all(x <= max_changes for x in ch)
    n_rel = sum(1 for o in view["record"].values() if o[0] == "relayed")
    out["relayed"] = n_rel <= max_relayed
    return out


def cmd_coverage(a):
    c = cfg_of(a)
    swarms = R.read_jsonl(Path(a.run) / "swarms.jsonl")
    probs = P.load_problems(ddir(c, "training") / "problems.json")
    blocks = [c["stage2"]] + ([c["stage2b"]] if "stage2b" in c else [])
    hist = set().union(*[set(b.get("histories", PL.HISTORIES)) for b in blocks])
    confs = [x for b in blocks for x in b.get("conf_levels", PL.CONF_LEVELS)]
    lim = dict(max_relayed=max(b.get("max_relayed", 3) for b in blocks),
               max_changes=3 if "changed_thrice" in hist else 2 if "changed_twice" in hist else 1,
               conf_lo=min(confs) - 0.10, conf_hi=max(confs))
    tot, outside, dims = 0, 0, {}
    for sw in swarms:
        for t, vs in enumerate(sw["views"]):
            if t == 0:
                continue
            for v in vs:
                cl = classify_display(probs[sw["pid"]], v, **lim)
                tot += 1
                if not all(cl.values()):
                    outside += 1
                for k, ok in cl.items():
                    dims.setdefault(k, [0, 0])
                    dims[k][0] += (not ok); dims[k][1] += 1
    share = outside / max(tot, 1)
    res = dict(limits=lim, displays=tot, outside=outside, share_outside=share, by_dimension={k: v[0] / v[1] for k, v in dims.items()},
               extend_stage2=share > 0.10)
    (Path(a.run) / "coverage.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---- registration and validation (section 9) --------------------------------------------------------------------

def cmd_register(a):
    c = cfg_of(a)
    files = sorted((ROOT / "swarm_lab" / "learning").glob("*.py")) + [Path(__file__).resolve(), ROOT / "learning.yaml",
                                                                       Path(a.params).resolve(),
                                                                       ddir(c, vfolder(c)) / "problems.json",
                                                                       ddir(c, vfolder(c)) / "jobs.json"]
    path = ROOT / c["run_dir"] / "registrations" / f"{a.name}.json"
    reg = V.register(path, [str(f) for f in files],
                     dict(name=a.name, params=str(Path(a.params).resolve()), prompt_version=pr.PROMPT_VERSION,
                          sims_per_problem=c["validation"]["sims_per_problem"], bootstrap=c["validation"]["bootstrap"],
                          rule3_interval=c["validation"].get("rule3_interval", 0.95),
                          cells=c["validation"]["cells"], validation_folder=vfolder(c),
                          rules=dict(cell="log score beats every rival; curve error below best rival with 95% CI < 0; "
                                          "three discovery rates inside predictive intervals at rule3_interval; mean belief in x* "
                                          "within 0.05 at every round",
                                     overall=c["validation"].get("criteria",
                                                                 "5 of 6 core cells, 4 of 5 new-setup cells, no cell clearly worse"))))
    print(f"registered {path} ({len(reg['files'])} files hashed)")


def cmd_validate(a):
    c = cfg_of(a)
    reg = V.verify(a.registration)
    out = ROOT / c["run_dir"] / f"validation-{reg['name']}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: results are never overwritten")
    params = R.load_params(reg["params"])
    vf = reg.get("validation_folder", "validation")
    probs = P.load_problems(ddir(c, vf) / "problems.json")
    jobs = json.loads((ddir(c, vf) / "jobs.json").read_text())
    swarms = []
    for run in a.swarms:
        swarms += R.read_jsonl(Path(run) / "swarms.jsonl")
    sims = a.sims or reg["sims_per_problem"]
    results = []
    for k, cell in enumerate(reg["cells"]):
        sw = [s for s in swarms if s.get("cell") == cell["name"]]
        if not sw:
            print(f"{cell['name']}: no swarms, skipped")
            continue
        pids = {s["pid"] for s in sw}
        cj = [j for j in jobs if j["pid"] in pids]
        cp = [probs[j["pid"]] for j in cj]
        t0 = time.time()
        so = V.simulate_cell(cp, cj, params, sims=sims, seed=c["seeds"]["sims"] + k)
        res = V.evaluate_cell(cell, cp, sw, params, so, n_boot=a.boot or reg["bootstrap"], seed=c["seeds"]["sims"],
                              interval=reg.get("rule3_interval", 0.95))
        results.append(res)
        print(f"{cell['name']:<22} {'PASS' if res['passed'] else 'fail'}  rules "
              + " ".join(f"{i}:{'y' if res[f'rule{i}']['passed'] else 'n'}" for i in range(1, 5))
              + f"   [{time.time() - t0:.0f}s]")
    v = V.verdict(results)
    out.write_text(json.dumps(dict(registration=str(a.registration), verdict=v, cells=results), indent=1,
                              default=float))
    print(json.dumps(v, indent=1))
    print(f"written {out}")


# ---- development check (not a validation) ----------------------------------------------------------------------

def cmd_devcheck(a):
    """The validation rules applied to development or training swarms, with any parameter file, without
    registration. For choosing between model revisions before a registered validation; never a validation."""
    c = cfg_of(a)
    params = R.load_params(a.params)
    fm = Path(a.params).parent / "meta.json"
    pv_fit = json.loads(fm.read_text()).get("prompt_version", "ls-1") if fm.exists() else "ls-1"
    pv_sw = prompt_versions(a.swarms)
    if any(v != pv_fit for v in pv_sw.values()):
        raise SystemExit(f"the parameters were fitted on prompt {pv_fit} data; swarms: {pv_sw}")
    out = {}
    for run in a.swarms:
        meta = json.loads((Path(run) / "meta.json").read_text())
        st = meta.get("set", "dev")
        probs = P.load_problems(ddir(c, st) / "problems.json")
        jobs = {j["pid"]: j for j in json.loads((ddir(c, st) / "jobs.json").read_text())}
        sws = R.read_jsonl(Path(run) / "swarms.jsonl")
        cells = sorted({s_.get("cell") for s_ in sws})
        for k, name in enumerate(cells):
            sw = [x for x in sws if x.get("cell") == name]
            cj = [jobs[x["pid"]] for x in sw]
            cp = [probs[x["pid"]] for x in sw]
            cell = dict(name=name, group="dev", T=cj[0]["T"])
            so = V.simulate_cell(cp, cj, params, sims=a.sims, seed=c["seeds"]["sims"] + k)
            res = V.evaluate_cell(cell, cp, sw, params, so, n_boot=a.boot, seed=c["seeds"]["sims"],
                                  interval=c["validation"].get("rule3_interval", 0.95))
            out[name] = res
            print(f"{name:<22} rules " + " ".join(f"{i}:{'y' if res[f'rule{i}']['passed'] else 'n'}" for i in range(1, 5))
                  + f"   curve error {res['rule2']['curve_error']['model']:.3f} (best rival "
                  f"{res['rule2']['curve_error'][res['rule2']['best_rival']]:.3f})")
    dest = Path(a.out) if a.out else ROOT / c["run_dir"] / f"devcheck-{Path(a.params).parent.name}-{time.strftime('%H%M%S')}.json"
    dest.write_text(json.dumps(dict(params=str(a.params), swarms=a.swarms, cells=out), indent=1, default=float))
    print(f"written {dest}")


# ---- dry run ----------------------------------------------------------------------------------------------------

def cmd_dryrun(a):
    """Every step on small designs, with simulated agents whose true parameters are known."""
    import shutil
    import yaml
    tmp = ROOT / "runs" / "learning-dryrun"
    if tmp.exists():
        shutil.move(str(tmp), str(ROOT / "runs" / f"learning-dryrun-old-{time.strftime('%H%M%S')}"))
    c = R.load_ls_config(a.config)
    c.update(data_dir="runs/learning-dryrun/data", run_dir="runs/learning-dryrun/runs")
    c["stage0"].update(n_problems=8, n_report_inputs=6, repeats=5)
    c["stage1"]["trials"] = a.n1
    c["stage2"]["trials"] = a.n2
    c["training"]["n_problems"] = 3
    for k in ("stage2b", "stage2c"):
        if k in c:
            c[k]["trials"] = 60
    if "dev" in c:
        c["dev"]["n_problems"] = 2
    c["validation"]["n_problems"] = a.nv
    c["validation"]["sims_per_problem"] = a.sims
    c["validation"]["bootstrap"] = 200
    c["validation"]["cells"] = [x for x in c["validation"]["cells"]
                                if x["name"] in ("core-ring5-full", "core-ring5-evidence", "star5-full")]
    (tmp / "data").mkdir(parents=True, exist_ok=True)
    cfgp = tmp / "learning.yaml"
    cfgp.write_text(yaml.safe_dump(c))
    truth = R.default_sim_params(c["agents"])
    tp = tmp / "true_params.json"
    tp.write_text(json.dumps({g: dict(params=v.to_dict()) for g, v in truth.items()}, indent=1))
    ns = argparse.Namespace
    base = dict(config=str(cfgp), data_dir=None, run_dir=None)
    cmd_make(ns(**base, force=False))
    runs = {}
    for st in (0, 1, 2):
        before = set((ROOT / c["run_dir"]).glob("*"))
        cmd_trials(ns(**base, stage=st, simulate=True, sim_params=str(tp), types=None, limit=None, resume=None))
        runs[st] = sorted(set((ROOT / c["run_dir"]).glob("*")) - before)[-1]
    cmd_stage0(ns(**base, run=str(runs[0])))
    before = set((ROOT / c["run_dir"]).glob("*"))
    cmd_fit(ns(**base, stage1=str(runs[1]), stage2=str(runs[2]), stage2b=None, stage2c=None, stage0=str(runs[0]), bootstrap=a.boot,
               bench_problems=6, report_fallback=False))
    fitdir = sorted(set((ROOT / c["run_dir"]).glob("*")) - before)[-1]
    rep = json.loads((fitdir / "fit_report.json").read_text())
    print("\nparameter recovery (true / estimate):")
    for g in c["agents"]:
        e = rep[g]["estimates"]
        print(f"  {g:<9}" + " ".join(f"{n}={getattr(truth[g], n):.3g}/{e[n]['est']:.3g}" for n in F.NAMES))
    for st in ("training", vfolder(c)):
        before = set((ROOT / c["run_dir"]).glob("*"))
        cmd_swarms(ns(**base, set=st, cells=None, simulate=True, sim_params=str(tp), limit=None, resume=None))
        runs[st] = sorted(set((ROOT / c["run_dir"]).glob("*")) - before)[-1]
    cmd_coverage(ns(**base, run=str(runs["training"])))
    name = f"dryrun-{time.strftime('%H%M%S')}"
    cmd_register(ns(**base, params=str(tp if a.true_params else fitdir / "params.json"), name=name))
    cmd_validate(ns(**base, registration=str(ROOT / c["run_dir"] / "registrations" / f"{name}.json"),
                    swarms=[str(runs[vfolder(c)])], sims=None, boot=None))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="learning.yaml (default: repository root)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("make"); s.add_argument("--force", action="store_true"); s.set_defaults(f=cmd_make)
    s = sub.add_parser("make-replay", help="Stage 4 design from a training-swarms run")
    s.add_argument("--swarms", required=True); s.add_argument("--force", action="store_true")
    s.set_defaults(f=cmd_make_replay)
    s = sub.add_parser("cost"); s.set_defaults(f=cmd_cost)
    s = sub.add_parser("trials"); s.add_argument("--stage", required=True, choices=["0", "1", "2", "2b", "2c", "3", "4", "3m1", "4m1",
                                                                                    "1n", "2n", "2cn", "4m1b",
                                                                                    "2j", "2cj", "2r", "2cr"])
    s.add_argument("--simulate", action="store_true"); s.add_argument("--sim-params")
    s.add_argument("--types"); s.add_argument("--limit", type=int); s.add_argument("--resume")
    s.set_defaults(f=cmd_trials)
    s = sub.add_parser("stage0"); s.add_argument("--run", required=True); s.set_defaults(f=cmd_stage0)
    s = sub.add_parser("fit"); s.add_argument("--stage1", required=True); s.add_argument("--stage2", required=True)
    s.add_argument("--stage2b", help="the coverage supplement of Stage 2, if run")
    s.add_argument("--stage2c", help="the consistency supplement of Stage 2 (own earlier messages varied), if run")
    s.add_argument("--rule-from", help="fit_report.json of an earlier fit: take its choice between R and R' "
                                       "(for development fits with too few bootstrap draws to run the test)")
    s.add_argument("--start-from", help="params.json of an earlier fit, used as an extra starting point")
    s.add_argument("--stage4", help="Stage 4 replay chains (real testimony from training swarms), if run")
    s.add_argument("--stage3", help="Stage 3 chains (the agent's own earlier messages are its real replies), if run")
    s.add_argument("--stage3m1", help="Stage 3 chains with one citation slot, if run")
    s.add_argument("--stage4m1", help="Stage 4 replays of the one-slot training swarms, if run")
    s.add_argument("--extra", nargs="+", help="further trial runs (any stage); each loads the design in its meta.json")
    s.add_argument("--types", help="fit only these types (comma-separated); default all")
    s.add_argument("--balance-real", action="store_true",
                   help="weight the Stage 4 replays of real messages to equal the planted Stage 2 trials in total")
    s.add_argument("--spec", default="full", choices=["core", "deduction", "testimony", "choice", "full"],
                   help="restricted model (fit.SPECS): parameters held fixed or tied; default the full model")
    s.add_argument("--choice", choices=["test", "belief"], default="test",
                   help="belief: the answer follows the belief (R), the report is a noisy view of it; "
                        "test: choose between R and R' by the test of section 8.4 (default)")
    s.add_argument("--stage0"); s.add_argument("--bootstrap", type=int)
    s.add_argument("--report-fallback", action="store_true",
                   help="drop the report term for every type (choice-only likelihood); normally decided by Stage 0"); s.add_argument("--bench-problems", type=int,
                                                                                         default=40)
    s.set_defaults(f=cmd_fit)
    s = sub.add_parser("swarms"); s.add_argument("--set", required=True, choices=["training", "training-m1", "training-m1b", "dev", "pilot",
                                                                         "validation", "validation2", "validation3"])
    s.add_argument("--cells"); s.add_argument("--simulate", action="store_true"); s.add_argument("--sim-params")
    s.add_argument("--limit", type=int, help="at most this many swarms per cell"); s.add_argument("--resume")
    s.set_defaults(f=cmd_swarms)
    s = sub.add_parser("coverage"); s.add_argument("--run", required=True); s.set_defaults(f=cmd_coverage)
    s = sub.add_parser("register"); s.add_argument("--params", required=True); s.add_argument("--name", required=True)
    s.set_defaults(f=cmd_register)
    s = sub.add_parser("validate"); s.add_argument("--registration", required=True)
    s.add_argument("--swarms", nargs="+", required=True); s.add_argument("--sims", type=int)
    s.add_argument("--boot", type=int); s.set_defaults(f=cmd_validate)
    s = sub.add_parser("devcheck"); s.add_argument("--params", required=True)
    s.add_argument("--swarms", nargs="+", required=True); s.add_argument("--sims", type=int, default=100)
    s.add_argument("--boot", type=int, default=500); s.add_argument("--out"); s.set_defaults(f=cmd_devcheck)
    s = sub.add_parser("dryrun"); s.add_argument("--n1", type=int, default=300); s.add_argument("--n2", type=int,
                                                                                               default=1200)
    s.add_argument("--nv", type=int, default=12); s.add_argument("--sims", type=int, default=40)
    s.add_argument("--boot", type=int, default=20)
    s.add_argument("--true-params", action="store_true", help="validate with the true parameters (pipeline check)")
    s.set_defaults(f=cmd_dryrun)
    for p in sub.choices.values():
        p.add_argument("--data-dir", default=None); p.add_argument("--run-dir", default=None)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
