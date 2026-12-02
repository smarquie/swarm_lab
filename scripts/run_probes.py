"""Stage 2 single-round probes (P1, P3-P8 of the paper, plus a two-types arm), one receiver, one prompt.

    python scripts/run_probes.py --from-stage1 latest --qids-from runs/<p9 run> ... --prompt A_neutral --receiver qwen
"""
import json
from pathlib import Path

from _common import informative_questions, parser, setup
from swarm_lab.experiments import probes

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--qids-from", nargs="*", default=[], metavar="RUN")
    ap.add_argument("--receiver", default=None, help="model whose update is probed (default: config p9.receiver)")
    ap.add_argument("--conflict", action="store_true", help="run only the conflict / plausibility arms (and references)")
    args = ap.parse_args()
    cfg, sess, s1, _ = setup(args, ("conflict" if args.conflict else "probes") + (f"-{args.receiver}" if args.receiver else ""))
    P = sess.cfg["p9"]
    if args.receiver:
        others = [m for m in ("deepseek", "qwen") if m != args.receiver]
        P["receiver"], P["alt_sender"] = args.receiver, others[0]
    if args.from_stage1:
        s1, _ = informative_questions(args.from_stage1, [P["receiver"], P["sender"]], 1.0)
    if args.qids_from:
        keep = set()
        for d in args.qids_from:
            f = Path(d) / "p9.regraded.jsonl"
            f = f if f.exists() else Path(d) / "p9.jsonl"
            keep |= {r["qid"] for r in map(json.loads, open(f)) if not r.get("skipped")}
        s1 = [q for q in s1 if q["id"] in keep]
        print(f"probing the {len(s1)} questions of {len(args.qids_from)} earlier P9 run(s)")
    from swarm_lab.experiments import CONFLICT_ARMS
    rows = probes(sess, s1[: args.n or len(s1)], arms=CONFLICT_ARMS if args.conflict else None)
    print(f"{sum(not r.get('skipped') for r in rows)} questions probed")
    print(sess.summary())
