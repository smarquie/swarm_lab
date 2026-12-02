"""Prompt-sensitivity study: probe P9 on the same questions under every prompt condition, in parallel.

    python scripts/run_p9_prompts.py --qids-from runs/<p9 run> runs/<p9 run 2>

Each condition (config.yaml, prompt_conditions) runs as its own process and run folder (runs/<stamp>-p9-<cond>);
its terminal output goes to runs/p9-prompts-<stamp>/<cond>.log. When all are done, the update is fitted for
each condition and a comparison table is printed and saved there as comparison.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swarm_lab.core import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qids-from", nargs="+", required=True)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--stage1", default="latest")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    cfg = load_config(None)
    conds = a.conditions or list(cfg["prompt_conditions"])
    stamp = time.strftime('%Y%m%d-%H%M%S')
    out = ROOT / "runs" / f"p9-prompts-{stamp}"
    out.mkdir(parents=True)
    procs = {}
    for c in conds:
        cmd = [sys.executable, str(ROOT / "scripts" / "run_p9.py"), "--from-stage1", a.stage1, "--n", str(a.n),
               "--prompt", c, "--qids-from", *a.qids_from] + (["--simulate"] if a.simulate else [])
        log = open(out / f"{c}.log", "w")
        procs[c] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log)
        print(f"started {c}")
        time.sleep(2)                     # distinct run-folder timestamps
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs.values()):
        time.sleep(30)
        running = [c for c, (p, _) in procs.items() if p.poll() is None]
        print(f"{(time.time() - t0) / 60:5.1f} min: still running {', '.join(running)}", flush=True)
    for c, (p, log) in procs.items():
        log.close()
        print(f"{c}: exit code {p.returncode}" + ("" if p.returncode == 0 else f"  (see {out / (c + '.log')})"))

    # fit each condition
    from swarm_lab import p9fit
    from swarm_lab.analysis import _load
    table = {}
    for c in conds:
        runs = sorted((ROOT / "runs").glob(f"*-p9-{c}" + ("-sim" if a.simulate else "")))
        runs = [d for d in runs if d.name[:15] >= stamp and (d / "p9.jsonl").exists()]
        if not runs:
            continue
        rows = _load(runs[-1] / "p9.jsonl")
        res = p9fit.fit(rows, p9fit.MAIN, n_starts=3)
        P = res["params"]
        table[c] = {"run": runs[-1].name, "n_questions": res["n_questions"],
                    **{k: round(P[k], 3) for k in res["free"]},
                    "w_self / v_sender": round(P["w_self"] / P["v_sender"], 2) if "w_self" in res["free"] else None,
                    "v_impl / v_sender": round(P["v_impl"] / P["v_sender"], 2) if "v_impl" in res["free"] else None}
    with open(out / "comparison.json", "w") as f:
        json.dump(table, f, indent=1)
    keys = ["n_questions", "w_self", "v_sender", "w_self / v_sender", "v_alt", "v_impl / v_sender", "r", "eta", "delta"]
    print("\n" + "condition".ljust(15) + "".join(k[:16].rjust(17) for k in keys))
    for c, row in table.items():
        print(c.ljust(15) + "".join(str(row.get(k, "-")).rjust(17) for k in keys))
    print(f"\nsaved {out / 'comparison.json'}")


if __name__ == "__main__":
    main()
