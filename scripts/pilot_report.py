"""Pilot analysis: Stage 1, the P9 maximum-likelihood fit, and the test of swarm predictions. No API calls.

    python scripts/pilot_report.py --stage1 runs/<stage1> --p9 runs/<p9 a> runs/<p9 b> --swarm runs/<swarm> --out runs/pilot

Uses the regraded results files when present. Writes pilot.json, estimates.tex (numbers for the paper) and
figures to --out.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm_lab.analysis import _load, stage1_estimates, swarm_summary  # noqa: E402
from swarm_lab import p9fit, predict  # noqa: E402

SENDER_MAP = {"claude": "v_sender", "qwen": "v_alt"}


def stage1_extra(rows):
    """Accuracy, consistency and error overlap per model (from the regraded clusters)."""
    return stage1_estimates(rows)


def yield_table(rows):
    """Tasks where the two A agents agree and B differs at round 0: B's prior margin and whether it yielded."""
    out = []
    for r in rows:
        R = r["rounds"]
        c0 = [a["answer"]["cluster"] for a in R[0]]
        if not (c0[0] == c0[1] != c0[2]):
            continue
        b = R[0][2]["belief"]
        own, qa = c0[2], c0[0]
        cnt = {int(k): v for k, v in b["counts"].items()}
        n, K = b["n"], r["n_clusters"]
        lo = np.log((cnt.get(own, 0) + 0.5) / (cnt.get(qa, 0) + 0.5))
        final = [a["answer"]["cluster"] for a in R[-1]]
        when = next((t for t in range(1, len(R)) if R[t][2]["answer"]["cluster"] == qa), None)
        out.append({"qid": r["qid"], "margin": float(lo), "own_share": cnt.get(own, 0) / n,
                    "yielded": final[2] == qa, "yield_round": when,
                    "pair_moved": final[0] != qa or final[1] != qa,
                    "b_correct": R[0][2]["answer"]["correct"], "a_correct": R[0][0]["answer"]["correct"]})
    return out


def fig_p9(paths, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = ["own only", "nothing new", "replay", "new source", "other sender"]
    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for arm, c in zip(arms, colors):
        key = f"{arm} (design 2)"
        if key not in paths:
            continue
        o, p = paths[key]["obs"], paths[key]["pred"]
        ax.plot(range(len(o)), o, "o", color=c, ms=4)
        ax.plot(range(len(p)), p, "-", color=c, lw=1.5, label=arm)
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.set_xlabel("turn"); ax.set_ylabel("log-odds, planted vs own answer")
    ax.set_xticks(range(5))
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_yield(table, threshold, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 2.0))
    for t in table:
        y = 1 if t["yielded"] else 0
        ax.plot(t["margin"], y + np.random.default_rng(hash(t["qid"]) % 2**32).uniform(-0.08, 0.08), "o",
                color="#d62728" if t["yielded"] else "#1f77b4", ms=6)
    ax.axvline(threshold, color="#555555", ls="--", lw=1)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["held", "yielded"])
    ax.set_xlabel("Claude's prior margin (log-odds, own answer vs the pair's)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--p9", nargs="+", required=True)
    ap.add_argument("--swarm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=100)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rep = {}

    s1 = _load(Path(a.stage1) / "stage1.jsonl")
    rep["stage1"] = stage1_extra(s1)

    p9rows = [r for d in a.p9 for r in _load(Path(d) / "p9.jsonl")]
    main_fit, comparison = p9fit.compare(p9rows)
    ci = p9fit.bootstrap(p9rows, n_boot=a.boot, start=main_fit["params"])
    paths = p9fit.predicted_paths(main_fit, p9rows)
    rep["p9"] = {"params": main_fit["params"], "ci90": ci, "L0_mu": main_fit["L0_mu"],
                 "L0_sigma": main_fit["L0_sigma"], "n_questions": main_fit["n_questions"],
                 "n_readouts": main_fit["n_readouts"],
                 "comparison": {k: {kk: vv for kk, vv in v.items() if kk != "params"} for k, v in comparison.items()},
                 "paths": paths}
    fig_p9(paths, out / "p9_fit.pdf")

    sw = _load(Path(a.swarm) / "swarm.jsonl")
    rep["swarm"] = swarm_summary(sw)
    P = main_fit["params"]
    noself = comparison["no self-anchoring (w_self = 0)"]["params"]
    rep["prediction"] = predict.evaluate(sw, {"fitted update (P9)": P, "fitted without self-commitment": noself},
                                         SENDER_MAP)
    yt = yield_table(sw)
    z = P["v_alt"] * (1 + P["eta"])
    thr = z - P["w_self"]
    rep["yield"] = {"threshold_transfer": thr, "tasks": yt}
    fig_yield(yt, thr, out / "yield.pdf")

    with open(out / "pilot.json", "w") as f:
        json.dump(rep, f, indent=1, default=float)

    f2 = lambda x: f"{x:.2f}"
    ci_txt = lambda k: f"{P[k]:.2f} [{ci[k][0]:.2f}, {ci[k][1]:.2f}]"
    est = {
        "estWself": f2(P["w_self"]), "estWselfRatio": f2(P["w_self"] / P["v_sender"]),
        "estRself": ci_txt("r_self"), "estEta": ci_txt("eta"), "estR": ci_txt("r"), "estDelta": ci_txt("delta"),
        "estVsender": f2(P["v_sender"]), "estValt": f2(P["v_alt"]), "estYieldThreshold": f"{thr:.1f}",
    }
    with open(out / "estimates.tex", "w") as f:
        for k, v in est.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("swarm",)}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
