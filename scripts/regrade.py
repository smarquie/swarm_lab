"""Re-group and re-grade finished runs from their saved samples (only the judge is called; agents are not).

    python scripts/regrade.py runs/<stage1 run> runs/<p9 run> [runs/<p9 run 2>] runs/<swarm run> ...

Give together all runs that share questions (a P9 or swarm run with the Stage 1 run its questions came from).
Writes <kind>.regraded.jsonl next to each results file (the analysis then uses it), plus a regrade folder with
the shared meanings and audit.csv: every rambling reply with the answer extracted from it, and every pair of
answers the judge merged.
"""
from _common import parser, setup  # noqa: F401

from swarm_lab.analysis import report
from swarm_lab.regrade import regrade

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    cfg, sess, _, _ = setup(args, "regrade")
    regrade(sess, args.runs)
    for d in args.runs:
        print(d, report(d))
    print(sess.summary())
