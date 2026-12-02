"""Mediated swarm (paper, Section 3): referees judge agreement, the mediator shows each agent the posterior
probability of every answer in its neighbourhood, agents respond.

    python scripts/run_mediated.py --arm C --agents deepseek qwen glm --adjacency complete --rounds 5 \
        --questions-json data/stage3_questions.json --n 10
    python scripts/run_mediated.py --simulate --arm C --n 5          # dry run, no cost
Arms: B (one referee + account), C (three referees + accounts), D (three referees, no accounts),
E (accounts when the display is ambiguous), F (targeted accounts when the agent's own answer is contested;
justifications written apart from the process), G (as F, syntheses on every display). --round0-from <run dir> reuses that run's round-0 statements.
"""
from _common import parser, setup
from swarm_lab.mediated import ARMS, run_swarm

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--agents", nargs="+", default=None, help="model of each agent (default: mediated.agents[:3])")
    ap.add_argument("--adjacency", default="complete", help="complete | ring | line | prism | mixed6")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--readouts", type=int, nargs="*", default=[], help="rounds at which beliefs are sampled")
    ap.add_argument("--questions-json", default=None)
    ap.add_argument("--round0-from", default=None, help="run folder whose round-0 statements are reused")
    ap.add_argument("--skip", type=int, default=0, help="skip the first questions (they were used in Stage 2b)")
    args = ap.parse_args()
    import yaml
    from swarm_lab.core import load_config
    agents = args.agents or load_config(args.config)["mediated"]["agents"][:3]
    tag = f"mediated-{args.arm}-" + "".join(a[0].upper() for a in agents) + f"-{args.adjacency}"
    cfg, sess, _, qs = setup(args, tag)
    if args.questions_json:
        import json
        qs = json.load(open(args.questions_json))
    n = args.n or len(qs)
    qs = qs[args.skip:args.skip + n]
    r0 = None
    if args.round0_from:
        import json
        from pathlib import Path
        src = [json.loads(l) for l in open(Path(args.round0_from) / "mediated.jsonl")]
        src = {str(r["qid"]): r for r in src if not r.get("skipped")}
        bad = [r["qid"] for r in src.values() if r["agents"] != agents]
        if bad:
            raise SystemExit(f"{args.round0_from} used other agents: {src[str(bad[0])]['agents']}")
        missing = [q["id"] for q in qs if str(q["id"]) not in src]
        if missing:
            print(f"no round 0 in {args.round0_from} for questions {missing}: they are skipped")
            qs = [q for q in qs if str(q["id"]) in src]
        r0 = {k: [x["statement"] for x in r["rounds"][0]] for k, r in src.items()}
    rows = run_swarm(sess, qs, agents, args.adjacency, args.arm, args.rounds,
                     readout_rounds=set(args.readouts), round0=r0)
    from collections import Counter
    fin = Counter()
    for r in rows:
        if r.get("skipped"):
            fin["skipped"] += 1; continue
        last = r["rounds"][-1]
        cl = {x["statement"]["cluster"] for x in last}
        ok = [x["statement"]["correct"] for x in last]
        fin["correct consensus" if len(cl) == 1 and ok[0] else "wrong consensus" if len(cl) == 1 else "disagreement"] += 1
        fin["new answers"] += sum(x.get("new", False) for res in r["rounds"][1:] for x in res)
    print(dict(fin))
    print(sess.summary())
