"""Confidence in a consensus (paper, Section on results: reading a consensus).

    python scripts/consensus_confidence.py runs/<mediated run> [...]

For every swarm that ends in consensus, the confidence of the consensus is the mediator's posterior probability of
the consensus meaning computed from all agents' round-0 statements, which are independent given the truth
(Proposition on exactness), with exact meanings from the measuring instrument; it is 0 if no agent stated that
meaning at round 0. Prints the share of correct consensus by band of confidence, overall and by arm. No calls.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm_lab.core import load_config                  # noqa: E402
from swarm_lab.mediated import mediator_from_config     # noqa: E402
from swarm_lab.medpredict import _display, _obs, _correct_ids  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("runs", nargs="+")
a = ap.parse_args()
med = mediator_from_config(load_config())
rows = []
for d in a.runs:
    arm = Path(d).name.split("-mediated-")[1].split("-")[0]
    for l in open(Path(d) / "mediated.jsonl"):
        r = json.loads(l)
        if r.get("skipped"):
            continue
        ob = _obs(r); right = _correct_ids(r)
        if len(set(ob[-1])) != 1:
            continue
        m = ob[-1][0]
        metas, tau, _ = _display(med, r["agents"], ob[0])
        rows.append((arm, tau[metas.index(m)] if m in metas else 0.0, m in right))
A = np.array([x[1] for x in rows]); C = np.array([x[2] for x in rows])
print(f"{len(rows)} swarms ending in consensus; {C.mean():.2f} of them correct")
for lo, hi in ((0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)):
    s = (A >= lo) & (A < hi)
    if s.sum():
        print(f"  confidence [{lo:.1f}, {min(hi, 1):.1f}{')' if hi < 1 else ']'}: {s.sum():4d} swarms, mean confidence "
              f"{A[s].mean():.2f}, correct {C[s].mean():.2f}")
for arm in sorted({x[0] for x in rows}):
    s = np.array([x[0] == arm for x in rows]); hi = s & (A >= 0.5); lo = s & (A < 0.5)
    print(f"  arm {arm:3s} {s.sum():4d} consensus, correct {C[s].mean():.2f} | confidence >= 0.5: {hi.sum():3d}, correct "
          f"{C[hi].mean() if hi.sum() else float('nan'):.2f} | < 0.5: {lo.sum():3d}, correct {C[lo].mean() if lo.sum() else float('nan'):.2f}")
