"""Round-by-round swarm on the configured network (default: A, A, B on the complete graph)."""
from _common import informative_questions, parser, setup
from swarm_lab.analysis import report
from swarm_lab.experiments import swarm

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--agents", nargs="+", default=None, help="model of each agent, e.g. deepseek deepseek qwen")
    ap.add_argument("--questions-json", default=None, help="questions to use (e.g. data/stage3_questions.json)")
    ap.add_argument("--adjacency", default=None, help="complete | ring | line | prism | CSV path")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--readouts", type=int, nargs="*", default=None, help="rounds at which beliefs are sampled")
    ap.add_argument("--redo-skipped", default=None, metavar="RUN",
                    help="run only the questions that were skipped in this earlier swarm run")
    args = ap.parse_args()
    tag = "swarm" + ("-" + "".join(a[0].upper() for a in args.agents) if args.agents else "") \
        + (f"-{args.adjacency}" if args.adjacency else "")
    cfg, sess, _, s3 = setup(args, tag)
    if args.agents:
        sess.cfg["swarm"]["agents"] = args.agents
    if args.adjacency:
        sess.cfg["swarm"]["adjacency"] = args.adjacency
    if args.rounds:
        sess.cfg["swarm"]["rounds"] = args.rounds
    if args.readouts is not None:
        sess.cfg["swarm"]["belief_readout_rounds"] = args.readouts
    n = args.n or cfg["questions"]["swarm_n"]
    if args.questions_json:
        import json
        s3 = json.load(open(args.questions_json))
        n = args.n or len(s3)
    if args.redo_skipped:
        import json
        from pathlib import Path
        todo = {r["qid"] for r in map(json.loads, open(Path(args.redo_skipped) / "swarm.jsonl")) if r.get("skipped")}
        s3 = [q for q in s3 if q["id"] in todo]
        n = len(s3)
        print(f"redoing {n} skipped questions of {Path(args.redo_skipped).name}")
    if args.from_stage1:                       # the swarm's model types disagree, or one is unsure
        s3, _ = informative_questions(args.from_stage1, sorted(set(cfg["swarm"]["agents"])))
    swarm(sess, s3[:n])
    print(report(sess.dir).get("swarm"))
    print(sess.summary())
