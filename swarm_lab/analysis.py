"""Analysis of a run folder: Stage 1 estimates, P9 curves and fit, swarm trajectories and yield rounds."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .beliefs import belief_vector


def _load_all(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------------------------------------- Stage 1
def _load(path):
    """Rows of a results file, without questions that were skipped. If the run was regraded
    (scripts/regrade.py), the regraded file is used."""
    path = Path(path)
    rg = path.with_name(path.stem + ".regraded.jsonl")
    return [r for r in _load_all(rg if rg.exists() else path) if not r.get("skipped")]


def stage1_estimates(rows):
    models = list(rows[0]["models"])
    est = {}
    for m in models:
        acc, top_right, top_wrong = [], [], []
        for r in rows:
            b = r["models"][m]["belief"]; K = r["n_clusters"]
            p = belief_vector(b["counts"], K, prior=0.0)
            mode = int(np.argmax(p))
            right = mode in b["correct_clusters"]
            acc.append(r["models"][m]["answer"]["correct"])
            (top_right if right else top_wrong).append(p[mode])
        est[m] = {"k_answer_accuracy": float(np.mean(acc)), "n": len(acc),
                  "mode_share_when_right": float(np.mean(top_right)) if top_right else None,
                  "mode_share_when_wrong": float(np.mean(top_wrong)) if top_wrong else None}
    pairs = {}
    for a, b in itertools.combinations(models, 2):
        same = both = 0
        for r in rows:
            ra, rb = r["models"][a]["answer"], r["models"][b]["answer"]
            if not ra["correct"] and not rb["correct"]:
                both += 1; same += ra["cluster"] == rb["cluster"]
        pairs[f"{a}|{b}"] = {"both_wrong": both, "same_wrong_answer": same,
                            "share_same": same / both if both else None}
    return {"models": est, "pairs": pairs}


# ---------------------------------------------------------------------------------------------- P9
ARMS = ("own only", "nothing new", "replay", "new source", "other sender", "implausible")
MSG_ARMS = ("nothing new", "replay", "new source", "other sender")
# Design 1 (first pilot) opened the new-source arm with a message from another model type: that arm is not
# comparable and is left out. Its other arms are identical to design 2 and are pooled.
_DESIGN1_INCOMPATIBLE = {"new source"}


def p9_curves(rows):
    """Pairwise log-odds log pi(a)/pi(b) by arm and turn (turn 0 = before any message)."""
    out = {arm: [] for arm in ARMS}
    for r in rows:
        if r.get("skipped"):
            continue
        K, b = r["n_clusters"], r["b"]
        for arm in ARMS:
            if arm not in r["arms"] or (r.get("design", 1) < 2 and arm in _DESIGN1_INCOMPATIBLE):
                continue
            a = r["a_implausible"] if arm == "implausible" else r["a"]
            lo0 = np.log(belief_vector(r["belief0"]["counts"], K)[a]) - np.log(belief_vector(r["belief0"]["counts"], K)[b])
            path = [lo0] + [np.log(belief_vector(t["belief"]["counts"], K)[a]) - np.log(belief_vector(t["belief"]["counts"], K)[b])
                            for t in r["arms"][arm]]
            out[arm].append(path)
    return {arm: np.array(v) for arm, v in out.items()}


def p9_fit(curves):
    """Fit the bounded update's pairwise log-odds paths (log pooling, no copying) to the arm means:
    LO_t = LO_0 + sum_{s<=t} delta^(t-s) e_s, with e_1 = v and, from turn 2, e_s = 0 (nothing new), r v (replay), v (new source).
    Returns v (first-turn vote), r (replay weight), delta (memory) and the residual.
    If the control arm ("own only": the agent sees its own previous answers and no message) was run, the fit is
    to each message arm minus the control, so self-anchoring on its own answers is removed from v, r and delta;
    the control path itself is reported as self_anchoring."""
    raw = {arm: c.mean(0) for arm, c in curves.items() if len(c)}
    base = raw.get("own only")
    means = {arm: (raw[arm] - base if base is not None else raw[arm]) for arm in MSG_ARMS if arm in raw}
    n = len(next(iter(means.values()))) - 1

    def path(v, r, d, vo, arm, lo0):
        lo, S = [lo0], 0.0
        for t in range(1, n + 1):
            if arm == "other sender":
                e = vo if t == 1 else 0.0
            else:
                e = v if t == 1 else {"nothing new": 0.0, "replay": r * v, "new source": v}[arm]
            S = d * S + e
            lo.append(lo0 + S)
        return np.array(lo)

    def resid(th):
        v, r, d, vo = th
        return np.concatenate([path(v, r, d, vo, arm, means[arm][0]) - means[arm] for arm in means])

    sol = least_squares(resid, x0=[1.0, 0.5, 0.9, 1.0], bounds=([0, 0, 0, 0], [20, 2, 1, 20]))
    v, r, d, vo = sol.x
    jump_back = float(means["nothing new"][2] - means["nothing new"][1]) if n >= 2 and "nothing new" in means else None
    return {"v_first_turn": float(v), "v_other_sender": float(vo) if "other sender" in means else None,
            "n_by_arm": {arm: int(len(curves[arm])) for arm in curves},
            "r_replay_weight": float(r), "delta_memory": float(d),
            "rmse": float(np.sqrt(np.mean(sol.fun ** 2))), "nothing_new_change_turn2": jump_back,
            "means": {arm: raw[arm].tolist() for arm in raw},
            "self_anchoring": (base - base[0]).tolist() if base is not None else None}


# ---------------------------------------------------------------------------------------------- swarm
def swarm_summary(rows):
    T = len(rows[0]["rounds"])
    acc = np.array([[np.mean([a["answer"]["correct"] for a in r["rounds"][t]]) for t in range(T)] for r in rows])
    cons = np.array([[len({a["answer"]["cluster"] for a in r["rounds"][t]}) == 1 for t in range(T)] for r in rows])
    out = {"accuracy_by_round": acc.mean(0).tolist(), "consensus_by_round": cons.mean(0).tolist(), "tasks": len(rows)}
    yields = []
    final = {"correct consensus": 0, "wrong consensus": 0, "disagreement": 0}
    for r, c in zip(rows, cons):
        last = r["rounds"][-1]
        if c[-1]:
            final["correct consensus" if last[0]["answer"]["correct"] else "wrong consensus"] += 1
        else:
            final["disagreement"] += 1
        if not c[0] and c.any():
            yields.append(int(np.argmax(c)))
    out["final"] = {k: v / len(rows) for k, v in final.items()}
    out["consensus_round_among_initial_disagreements"] = {"n": len(yields), "mean": float(np.mean(yields)) if yields else None,
                                                          "distribution": np.bincount(yields).tolist() if yields else []}
    return out


def p9_pooled(run_dirs):
    """P9 fit on the questions of several runs together (e.g. the first pilot and a later run)."""
    rows = [r for d in run_dirs for r in _load(Path(d) / "p9.jsonl")]
    curves = p9_curves(rows)
    out = p9_fit(curves)
    out["runs"] = [Path(d).name for d in run_dirs]
    return out


def report(run_dir):
    run_dir = Path(run_dir)
    rep = {}
    if (run_dir / "stage1.jsonl").exists():
        rep["stage1"] = stage1_estimates(_load(run_dir / "stage1.jsonl"))
    if (run_dir / "p9.jsonl").exists():
        rows = _load(run_dir / "p9.jsonl")
        curves = p9_curves(rows)
        if rows and all(len(curves[a]) for a in ("nothing new", "replay")):
            from . import p9fit                      # maximum-likelihood fit on the sample counts (no bootstrap)
            res = p9fit.fit(rows, p9fit.MAIN, n_starts=2)
            rep["p9"] = {"fit": "binomial ML (p9fit)", "params": {k: round(res["params"][k], 3) for k in res["free"]},
                         "n_questions": len({r["qid"] for r in rows}),
                         "mean_logodds": {a: np.round(c.mean(0), 2).tolist() for a, c in curves.items() if len(c)}}
            _plot_p9(curves, run_dir / "p9.png")
    if (run_dir / "swarm.jsonl").exists():
        rep["swarm"] = swarm_summary(_load(run_dir / "swarm.jsonl"))
    with open(run_dir / "report.json", "w") as f:
        json.dump(rep, f, indent=1)
    return rep


def _plot_p9(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for arm, c in curves.items():
        if not len(c):
            continue
        m, se = c.mean(0), c.std(0) / np.sqrt(max(len(c), 1))
        ax.errorbar(range(len(m)), m, yerr=1.96 * se, marker="o", ms=3, capsize=2, label=arm)
    ax.set_xlabel("turn"); ax.set_ylabel("log-odds, planted vs own answer"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
