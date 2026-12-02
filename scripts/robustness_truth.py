"""Robustness of the swarm predictions to the use of the truth (post hoc, no API calls).

The registered model conditions on which round-0 answers are correct: the knowledge term kknow and the recognition
term krecog depend on correctness, and a new answer is correct with probability zeta when the truth is not
displayed. The rivals never use correctness. This script compares, on the same swarms:
  full   the registered model (fit-H2.json);
  blind  the same response model refitted on the same planted trials with kknow = krecog = 0 and zeta = 0, so that
         its dynamics never use correctness (correctness is used only to score);
  top    the best registered rival, adopt the mediator's most probable answer;
  oracle adopt the most probable answer unless one's own answer is correct, then keep it (a rival given the
         answer key).
    python scripts/robustness_truth.py fit   --out runs/fit-blind.json
    python scripts/robustness_truth.py eval  --label NAME --runs <run dirs...> [--arm-filter D]
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from swarm_lab.core import load_config                                                    # noqa: E402
from swarm_lab.medpredict import (Model, curves, outcome, _obs, _correct_ids, _hood, _display,   # noqa: E402
                                  rival_run, _task_curves)
import fit_response as FR                                                                  # noqa: E402

NONE = ["runs/20261121-223002-planted", "runs/20261122-091140-planted2b"]
SPLIT = ["runs/20261124-074107-planted2f"]
BLIND = ["logbeta", "kappa", "omega", "nu"]


def nll_blind(th, data):
    p = dict(zip(BLIND, th)); p["beta"] = math.exp(p.pop("logbeta")); p["kknow"] = 0.0; p["krecog"] = 0.0
    return -sum(math.log(max(FR.probs(p, d)[d[5]], 1e-300)) for d in data)


def fit_blind(data):
    best = None
    for s in ([0.5, 0.2, 0.5, -1.0], [1.0, -0.2, 0.3, -3.0], [0.3, 0.5, 1.0, -0.5], [0.0, 1.0, 0.0, -2.0]):
        r = minimize(nll_blind, s, args=(data,), method="L-BFGS-B", bounds=FR.BOUNDS[:4])
        if best is None or r.fun < best.fun:
            best = r
    p = dict(zip(BLIND, map(float, best.x))); p["beta"] = math.exp(p.pop("logbeta"))
    p.update(kknow=0.0, krecog=0.0)
    return p, best.fun


def oracle_run(med, row):
    obs = _obs(row); hood, models = _hood(row), row["agents"]; right = _correct_ids(row)
    cur = list(obs[0]); out = [list(cur)]
    for _ in range(len(obs) - 1):
        new = []
        for i in range(len(cur)):
            if cur[i] in right:
                new.append(cur[i]); continue
            metas, tau, _ = _display(med, [models[j] for j in hood[i]], [cur[j] for j in hood[i]])
            new.append(metas[int(np.argmax(tau))])
        cur = new; out.append(list(cur))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("fit", "eval"))
    ap.add_argument("--out"); ap.add_argument("--label"); ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--sims", type=int, default=200)
    a = ap.parse_args()
    if a.what == "fit":
        full = json.load(open(ROOT / "runs/fit-H2.json"))
        exclude = {("kimi", "135")}
        sets = {"none": [t for r in NONE for t in FR.load(ROOT / r, exclude) if t["accounts"] == "none"],
                "split": [t for r in SPLIT for t in FR.load(ROOT / r, exclude) if t["accounts"] == "split"]}
        out = {"_zeta": {"value": 0.0, "note": "blind: new answers are never correct"},
               "_F_accounts": "split", "_note": f"robustness_truth.py blind fit; none from {NONE}; split from {SPLIT}"}
        for cond, T in sets.items():
            for m in sorted({t["receiver"] for t in T}):
                d = FR.prep([t for t in T if t["receiver"] == m])
                p, f = fit_blind(d); p["n"] = len(d); out[f"{m}|{cond}"] = p
                _, ffull = None, FR.nll([math.log(full[f'{m}|{cond}']['beta'])] + [full[f'{m}|{cond}'][k] for k in ('kappa', 'omega', 'nu', 'kknow', 'krecog')], d, FR.NAMES)
                print(f"{m:9s} {cond:6s} n {len(d):5d}  loglik/choice blind {-f/len(d):.3f}  full {-ffull/len(d):.3f}  "
                      + str({k: round(v, 2) for k, v in p.items() if k in ('kappa', 'omega', 'nu', 'beta')}))
        dest = ROOT / a.out
        if dest.exists():
            raise SystemExit(f"{dest} exists")
        json.dump(out, open(dest, "w"), indent=1); print("written", dest)
        return
    cfg = load_config()
    reg = json.load(open(ROOT / "runs/mediated-registration-H3.json")); cfg["mediated"].update(reg["mediator"])
    fits = {"full": reg["fit"], "blind": json.load(open(ROOT / "runs/fit-blind.json"))}
    rows = [r for d in a.runs for r in map(json.loads, open(ROOT / d / "mediated.jsonl")) if not r.get("skipped")]
    obs = [_obs(r) for r in rows]; rights = [_correct_ids(r) for r in rows]
    co = curves(obs, rows, rights)
    oc = np.array([_task_curves(o, r, rt) for o, r, rt in zip(obs, rows, rights)])
    res = {"label": a.label, "n_tasks": len(rows), "observed": co}
    tc = {}
    for name, fit in fits.items():
        model = Model(cfg, fit, np.random.default_rng(0))
        sims = [[model.simulate(r) for _ in range(a.sims)] for r in rows]
        tc[name] = np.array([np.mean([_task_curves(P, r, rt) for P, rt in S], axis=0) for S, r in zip(sims, rows)])
        draws = {k: [np.mean([outcome(sims[n][s][0][-1], sims[n][s][1]) == k for n in range(len(rows))])
                     for s in range(a.sims)] for k in ("correct consensus", "wrong consensus", "disagreement")}
        res[name] = {"outcome_shares": {k: [float(np.mean(v)), float(np.quantile(v, .05)), float(np.quantile(v, .95))]
                                        for k, v in draws.items()},
                     "onestep_loglik": float(np.mean([x for r in rows for x in model.onestep(r)]))}
    med = Model(cfg, fits["full"]).med
    tc["top"] = np.array([_task_curves(rival_run("top", med, r), r, rt) for r, rt in zip(rows, rights)])
    tc["oracle"] = np.array([_task_curves(oracle_run(med, r), r, rt) for r, rt in zip(rows, rights)])
    names = ("consensus", "edge", "accuracy")
    err = lambda C, idx, k=None: float(np.mean(np.abs(C[idx].mean(0)[:, 1:] - oc[idx].mean(0)[:, 1:])[slice(None) if k is None else k]))
    allidx = np.arange(len(rows))
    for name, C in tc.items():
        res.setdefault(name, {})
        res[name]["curve_error"] = err(C, allidx)
        res[name]["by_curve"] = {names[k]: err(C, allidx, k) for k in range(3)}
        res[name]["final"] = {names[k]: float(C[:, k, -1].mean()) for k in range(3)}
    res["observed_final"] = {names[k]: float(oc[:, k, -1].mean()) for k in range(3)}
    rng = np.random.default_rng(1); n = len(rows); boot = {}
    pairs = [("full", "top"), ("blind", "top"), ("full", "oracle"), ("blind", "oracle"), ("full", "blind")]
    for p in pairs:
        boot[p] = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        e = {k: err(C, idx) for k, C in tc.items()}
        for x, y in pairs:
            boot[(x, y)].append(e[x] - e[y])
    res["diffs"] = {f"{x}-{y}": [res[x]["curve_error"] - res[y]["curve_error"]] + list(map(float, np.quantile(boot[(x, y)], [.025, .975])))
                    for x, y in pairs}
    print(f"== {a.label}: {n} tasks")
    print("   observed final  " + "  ".join(f"{k} {v:.3f}" for k, v in res["observed_final"].items()))
    for name in ("full", "blind", "top", "oracle"):
        r = res[name]
        print(f"   {name:6s} curve err {r['curve_error']:.4f}  (" + ", ".join(f"{k} {v:.4f}" for k, v in r["by_curve"].items())
              + ")  final " + "  ".join(f"{k} {v:.3f}" for k, v in r["final"].items())
              + (f"  loglik {r['onestep_loglik']:.3f}" if "onestep_loglik" in r else ""))
    for name in ("full", "blind"):
        print(f"   {name:6s} shares " + "  ".join(f"{k} {v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}]" for k, v in res[name]["outcome_shares"].items()))
    print("   observed shares " + "  ".join(f"{k} {np.mean([outcome(o[-1], rt) == k for o, rt in zip(obs, rights)]):.2f}"
                                       for k in ("correct consensus", "wrong consensus", "disagreement")))
    for k, v in res["diffs"].items():
        print(f"   {k:12s} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
    out = ROOT / "runs" / f"robustness-{a.label}.json"
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
