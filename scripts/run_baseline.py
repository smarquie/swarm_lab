"""Creation baseline zeta^0 (paper, Definition of the response and H3).

For every new answer in the given mediated runs (an answer whose meaning is outside the agent's displayed groups),
the same model is asked the question again, alone, with the round-0 prompt, K times at temperature 1 (or at its
fixed temperature). Its samples are mapped to meanings with the run's own meaning index, so that they can be
compared with the groups the agent saw. zeta^0 is the share of correct answers among the samples whose meaning
lies outside those groups; zeta is the share of correct answers among the new answers themselves.

    python scripts/run_baseline.py runs/<mediated run> [runs/<mediated run> ...] [--k 10] [--dry-run]

Writes baseline.jsonl and prints zeta and zeta^0 by arm and pooled, each with the number of events.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm_lab.core import load_config, Session          # noqa: E402
from swarm_lab.meaning import MeaningIndex                # noqa: E402
from swarm_lab.mediated import RealBackend, render_round0  # noqa: E402


def load_index(sess, d, qid, question, gold):
    m = json.load(open(Path(d) / "meanings.json"))[str(qid)]
    idx = MeaningIndex(str(qid), question, gold, sess.judge, sess.cfg["judge"].get("temperature", 0.0))
    idx.reps = list(m["reps"]); idx.members = [set(x) for x in m["members"]]
    idx.correct = {int(k): bool(v) for k, v in m.get("correct", {}).items()}
    idx.extracted = dict(m.get("extracted", {}))
    return idx


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true", help="list the new answers and stop (no calls)")
    a = ap.parse_args()
    events = []
    for d in a.runs:
        arm = Path(d).name.split("-mediated-")[1].split("-")[0]
        for l in open(Path(d) / "mediated.jsonl"):
            r = json.loads(l)
            if r.get("skipped"):
                continue
            for t, rd in enumerate(r["rounds"][1:], start=1):
                for x in rd:
                    if x.get("new"):
                        events.append(dict(run=str(d), arm=arm, qid=r["qid"], question=r["question"], gold=r["gold"],
                                           round=t, model=x["model"], answer=x["statement"]["answer"],
                                           correct=bool(x["statement"]["correct"]),
                                           displayed=x["displayed_clusters"]))
    print(f"{len(events)} new answers in {len(a.runs)} runs; {sum(e['correct'] for e in events)} correct")
    if a.dry_run:
        raise SystemExit(0)
    cfg = load_config()
    sess = Session(cfg, "baseline")
    backend = RealBackend(sess)
    idxs = {}
    out = []
    for e in events:
        key = (e["run"], e["qid"])
        if key not in idxs:
            idxs[key] = load_index(sess, e["run"], e["qid"], e["question"], e["gold"])
        idx = idxs[key]
        b = backend.belief(e["model"], render_round0(e["question"]), idx, a.k, f"baseline-{e['model']}")
        outside = {int(c): n for c, n in b["counts"].items() if int(c) not in set(e["displayed"])}
        n_out = sum(outside.values())
        n_ok = sum(n for c, n in outside.items() if idx.is_correct(c))
        out.append(dict(e, samples=b["samples"], counts=b["counts"], n=b["n"], n_outside=n_out, n_outside_correct=n_ok))
        print(f"  {e['arm']:3s} {e['model']:9s} q{e['qid']:>5}  new answer {'right' if e['correct'] else 'wrong'}; "
              f"alone: {n_out} of {b['n']} outside the display, {n_ok} of them right")
    sess.write("baseline.jsonl", out)
    by = defaultdict(list)
    for o in out:
        by[o["arm"]].append(o); by["all"].append(o)
    print("arm   new answers  zeta (new answers right)  zeta0 (alone, outside the display, right)")
    for k, v in by.items():
        z = sum(o["correct"] for o in v) / len(v)
        no = sum(o["n_outside"] for o in v); nr = sum(o["n_outside_correct"] for o in v)
        print(f"{k:5s} {len(v):11d}  {z:24.2f}  {nr / no if no else float('nan'):.2f} ({nr} of {no} samples)")
    print(sess.summary())
