"""Register the model for a mediated swarm test, or evaluate it against real runs.

    python scripts/eval_mediated.py --register runs/stage2-fit.json          # before the swarm runs
    python scripts/eval_mediated.py --evaluate runs/<run dirs>               # after them
    --registration runs/<file>.json selects another registration (default runs/mediated-registration.json);
    each code version gets its own registration file, and none is ever overwritten.
The registration file fixes the parameters, the credibilities, M and the code hash; evaluation refuses to run
if the code or parameters changed since registration.
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm_lab.core import load_config  # noqa: E402
from swarm_lab.medpredict import code_hash, evaluate  # noqa: E402

REG = ROOT / "runs" / "mediated-registration.json"
RULE = ("H2 passes on a network if the model's curve error (consensus, edge agreement, accuracy, rounds 1..T) "
        "is lower than every rival's, its one-step modal accuracy is not below the best rival's, and each observed "
        "outcome share lies inside the model's 90% predictive interval.")

RULE2 = ("Added from the Mistral test on, reported beside RULE: the model's mean log-probability of the observed "
         "one-round-ahead choices exceeds that of every rival smoothed with its own best error rate on the same data; "
         "and the 95% interval, from resampling tasks, of the model's curve error minus the best rival's lies below 0.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--register")
    ap.add_argument("--evaluate", nargs="+")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--registration", default=str(REG), help="registration file to write or check against")
    ap.add_argument("--F-accounts", choices=("three", "targeted", "split", "none"), default=None,
                    help="arms F and G: account parameters to register (three = Stage 2/2b, targeted = Stage 2c fit, "
                         "none = the no-account parameters, i.e. syntheses assumed to have no effect)")
    ap.add_argument("--out", default="mediated-evaluation.json", help="file name under runs/")
    a = ap.parse_args()
    cfg = load_config()
    REG = Path(a.registration)
    if not REG.is_absolute():
        REG = ROOT / REG
    if a.register:
        fit = json.load(open(a.register))
        if a.F_accounts:
            if a.F_accounts in ("targeted", "split") and not any(k.endswith("|" + a.F_accounts) for k in fit):
                raise SystemExit(f"this fit file has no {a.F_accounts} parameters (run scripts/fit_stage2c.py first)")
            fit["_F_accounts"] = a.F_accounts
        reg = {"code_hash": code_hash(), "fit_file": a.register, "fit": fit, "mediator": {k: cfg["mediated"][k] for k in ("rho", "M", "w")},
               "decision_rule": RULE, "decision_rule_2": RULE2}
        if REG.exists():
            raise SystemExit(f"{REG} exists: a registration is never overwritten")
        json.dump(reg, open(REG, "w"), indent=1)
        print("registered, code hash", reg["code_hash"])
    if a.evaluate:
        reg = json.load(open(REG))
        if reg["code_hash"] != code_hash():
            raise SystemExit(f"code changed since registration {REG.name} (registered {reg['code_hash']}, now {code_hash()})")
        cfg["mediated"].update(reg["mediator"])
        rows = [json.loads(l) for d in a.evaluate for l in open(Path(d) / "mediated.jsonl")]
        rows = [r for r in rows if not r.get("skipped")]
        groups = {}
        for r in rows:
            groups.setdefault((r["arm"], "".join(m[0].upper() for m in r["agents"]),
                               "triangle" if len(r["agents"]) == 3 else f"{len(r['agents'])} agents"), []).append(r)
        report = {}
        for key, rs in sorted(groups.items()):
            res = evaluate(rs, cfg, reg["fit"], n_sims=a.sims)
            report["|".join(key)] = res
            m = res["model"]
            print(f"\n== arm {key[0]}  agents {key[1]}  {key[2]}  ({res['n_tasks']} tasks)")
            print(f"   curve error   model {m['curve_error']:.3f} | " +
                  " | ".join(f"{k} {res[k]['curve_error']:.3f}" for k in ("stubborn", "plurality", "top")))
            print(f"   one-step acc  model {m['onestep_accuracy']:.3f} | " +
                  " | ".join(f"{k} {res[k]['onestep_accuracy']:.3f}" for k in ("stubborn", "plurality", "top")))
            print(f"   outcome acc   model {m['outcome_accuracy']:.3f} | " +
                  " | ".join(f"{k} {res[k]['outcome_accuracy']:.3f}" for k in ("stubborn", "plurality", "top")))
            for k, v in m["outcome_shares"].items():
                print(f"   {k:18s} observed {v['observed']:.2f}  predicted {v['predicted']:.2f}  90% [{v['interval90'][0]:.2f}, {v['interval90'][1]:.2f}]")
            r2 = res["rule2"]
            print(f"   log score     model {r2['model_loglik_per_decision']:.3f} | " +
                  " | ".join(f"{k} {v['loglik_per_decision']:.3f} (e={v['error_rate']:.3f})" for k, v in r2["rivals_smoothed"].items())
                  + f"  -> {'beats' if r2['loglik_beats_best_rival'] else 'does not beat'} every rival")
            print(f"   curve error minus best rival ({r2['best_rival']}): {r2['curve_error_diff_vs_best_rival']:+.3f} "
                  f"[{r2['curve_error_diff_ci95'][0]:+.3f}, {r2['curve_error_diff_ci95'][1]:+.3f}]")
        json.dump(report, open(ROOT / "runs" / a.out, "w"), indent=1)
        print("written to runs/" + a.out)
