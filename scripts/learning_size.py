"""How often does the TRUE model pass a validation cell? (size of the decision rules of section 9.4)

Observed swarms are simulated from Model A with known parameters, and Model A with the same parameters is then
evaluated on them exactly as in validation. Any failure is a false rejection of a correct model.

    python scripts/learning_size.py --cell core-ring5-full --reps 20 --sims 200 --problems 60
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm_lab.learning import runner as R, validate as V, swarm as S, networks as nw  # noqa: E402


def one(args):
    cell, rep, n, sims, boot = args
    c = R.load_ls_config()
    params = R.default_sim_params(c["agents"])
    probs, jobs = V.cell_jobs(cell, c["agents"], n, 9000 + rep, f"size{rep}")
    rng = np.random.default_rng(rep)
    swarms = []
    for p, j in zip(probs, jobs):
        adj = np.array(j["adj"])
        sw = S.run_modelA(p, adj, j["types"], params, j["T"], j["arm"], rng=rng)
        views = []
        sub = S.Swarm(p, adj, j["arm"]); sub.order = sw.order
        for row in sw.msgs:
            views.append([sub.view(i) for i in range(sub.N)])
            sub.commit([dict(a=m["a"], cites=m["cites"], report=np.array(m["report"]), kappa_shown=m["kappa"])
                        for m in row])
        swarms.append(dict(pid=p.pid, network=j["network"], types=j["types"], msgs=sw.msgs, views=views,
                           outcomes=S.outcomes(p, adj, S.answers_of(sw)), cell=cell["name"]))
    so = V.simulate_cell(probs, jobs, params, sims=sims, seed=rep + 1)
    res = V.evaluate_cell(cell, probs, swarms, params, so, n_boot=boot, seed=rep,
                         interval=R.load_ls_config()["validation"].get("rule3_interval", 0.95))
    return {k: res[k]["passed"] for k in ("rule1", "rule2", "rule3", "rule4")} | {
        "passed": res["passed"], "rule4_diag": res["rule4"]["diagnostic_inside_pi90"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="core-ring5-full"); ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--sims", type=int, default=200); ap.add_argument("--problems", type=int, default=60)
    ap.add_argument("--boot", type=int, default=500); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    cell = next(x for x in R.load_ls_config()["validation"]["cells"] if x["name"] == a.cell)
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(one, [(cell, r, a.problems, a.sims, a.boot) for r in range(a.reps)]))
    summ = {k: float(np.mean([o[k] for o in out])) for k in out[0]}
    print(a.cell, json.dumps(summ))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(cell=a.cell, reps=out, rates=summ), indent=1))
