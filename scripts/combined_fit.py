"""Combined model (belief conflict discount + utility conformity/switching/habit), cross-network validation.

    python scripts/combined_fit.py --triangle runs/<stage3 swarm runs> --ring runs/<ring swarm runs> \
        --conflict runs/<conflict probe runs>
Ring runs re-run with --redo-skipped: pass both the original and the redo directory; later rows replace earlier.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm_lab import combined as C, stage3  # noqa: E402
from swarm_lab.analysis import _load  # noqa: E402


def rows_of(dirs):
    by = {}
    for d in dirs:
        for r in _load(Path(d) / "swarm.jsonl"):
            by[(Path(d).name.split("swarm-")[1], r["qid"])] = r
    return list(by.values())


def sim_metrics(rows, sim, ns=30):
    rng = np.random.default_rng(1)
    obs = [stage3._obs(r) for r in rows]
    co = stage3._curves(rows, obs)
    curves, match = [], []
    for _ in range(ns):
        P = [sim(r, rng) for r in rows]
        curves.append(stage3._curves(rows, P))
        match.append(np.mean([P[n][t][i] == obs[n][t][i] for n in range(len(rows))
                              for t in range(1, len(obs[n])) for i in range(len(obs[n][t]))]))
    mc = {k: np.mean([c[k] for c in curves], 0) for k in co}
    ce = np.mean([np.mean(np.abs(mc[k][1:] - np.array(co[k][1:]))) for k in ("consensus", "edge_agreement", "accuracy")])
    return {"agent_rounds": float(np.mean(match)), "curve_err": float(ce),
            "curves": {k: v.tolist() for k, v in mc.items()}, "observed": co}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--triangle", nargs="+", required=True)
    ap.add_argument("--ring", nargs="+", required=True)
    ap.add_argument("--conflict", nargs="+", required=True)
    ap.add_argument("--registration", default=str(ROOT / "runs" / "ring-registration.json"))
    a = ap.parse_args()
    reg = json.load(open(a.registration))
    lam = {}
    for d in a.conflict:
        pr = [json.loads(l) for l in open(Path(d) / "probes.jsonl")]
        pr = [r for r in pr if "arms" in r and len({r["a"], r["b"], r["d"]}) == 3]
        key = f"{pr[0]['receiver']}|{pr[0]['prompt']}"
        lam[key], info = C.calibrate_lam(pr, reg["fits"][key])
        print("conflict discount", key, round(lam[key], 3), info)
    data = {"triangle": rows_of(a.triangle), "ring": rows_of(a.ring)}
    out = {"lambda": lam}
    for tn, train in data.items():
        U = C.fit_utility(train, reg, lam, by="model", free=("c_conf", "c_stay", "logbeta", "c_hab"))
        print(f"\nutility fitted on {tn}:", {m: {k: round(v, 2) for k, v in u.items() if k in ("c_conf", "c_stay", "c_hab", "beta")} for m, u in U.items()})
        for testn, test in data.items():
            ll, n = C.loglik(test, reg, lam, U)
            m = sim_metrics(test, lambda r, rng, U=U: C.simulate(r, reg, lam, U, "model", rng))
            out[f"{tn}->{testn}"] = dict(m, U=U, loglik_per_obs=ll / n)
            print(f"  -> {testn:9s} loglik/obs {ll / n:.4f}  expected agent-round match {m['agent_rounds']:.3f}  curve error {m['curve_err']:.3f}")
    json.dump(out, open(ROOT / "runs" / "combined-report.json", "w"), indent=1, default=float)
