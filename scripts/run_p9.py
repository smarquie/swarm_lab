"""Probe P9: repetition, sender type and deference. Arms: own only (control), nothing new, replay, new source,
other sender, implausible.

    python scripts/run_p9.py --from-stage1 latest --qids-from runs/<p9 run> ... --prompt B_open
"""
from _common import informative_questions, parser, setup
from swarm_lab.analysis import report
from swarm_lab.experiments import p9

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--exclude", nargs="*", default=[], metavar="RUN", help="P9 run folders whose questions to skip")
    ap.add_argument("--receiver", default=None, help="model whose update is probed (default: config p9.receiver)")
    ap.add_argument("--qids-from", nargs="*", default=[], metavar="RUN",
                    help="probe exactly the questions of these P9 runs (none skipped), for comparisons across prompts")
    args = ap.parse_args()
    cfg, sess, s1, _ = setup(args, "p9" + (f"-{args.receiver}" if args.receiver else ""))
    if args.receiver:                          # the third swarm type becomes the "other sender"
        others = [m for m in ("deepseek", "qwen") if m != args.receiver]
        sess.cfg["p9"]["receiver"], sess.cfg["p9"]["alt_sender"] = args.receiver, others[0]
    n = args.n or cfg["p9"]["n_questions"]
    if args.from_stage1:                       # receiver and sender disagree, or the receiver is unsure
        P = cfg["p9"]
        s1, _ = informative_questions(args.from_stage1, [P["receiver"], P["sender"]], P.get("max_top_share", 0.9))
    if args.exclude:                           # questions already probed in earlier P9 runs
        import json
        from pathlib import Path
        done = {json.loads(l)["qid"] for d in args.exclude for l in open(Path(d) / "p9.jsonl")}
        s1 = [q for q in s1 if q["id"] not in done]
        print(f"excluding {len(done)} questions already probed")
    if args.qids_from:
        import json
        from pathlib import Path
        keep = []
        for d in args.qids_from:
            f = Path(d) / "p9.regraded.jsonl"
            f = f if f.exists() else Path(d) / "p9.jsonl"
            keep += [r["qid"] for r in map(json.loads, open(f)) if not r.get("skipped")]
        s1 = [q for q in s1 if q["id"] in set(keep)]
        sess.cfg["p9"]["max_top_share"] = 1.0             # same questions in every condition: never skip
        print(f"probing the {len(s1)} questions of {len(args.qids_from)} earlier P9 run(s)")
    p9(sess, s1[:n])
    rep = report(sess.dir).get("p9")
    print({k: v for k, v in (rep or {}).items() if k != "means"})
    print(sess.summary())
