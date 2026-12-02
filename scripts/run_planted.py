"""Stage 2 of the mediated protocol: planted mediator outputs (paper, Section 6.4).

Each receiver sees its own round-0 statement, one or two alternatives taken from the other models' round-0
statements, planted probabilities on a grid, and no account, one, or three (written by the real referees).
Its choice (keep / adopt an alternative / new answer) is recorded for fitting the response model.

    python scripts/run_planted.py --from-stage1 latest --n 30
    python scripts/run_planted.py --simulate --n 3
    python scripts/run_planted.py --stage2c --questions-json data/stage2c_questions.json --n 25   # arm F
    python scripts/run_planted.py --stage2f --questions-json data/stage2c_questions.json --n 25   # arm H2
    python scripts/run_planted.py --stage2d --questions-json data/stage2c_questions.json --n 25   # arm G
"""
from _common import parser, setup
from swarm_lab.mediated import run_planted, run_planted_targeted

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--receivers", nargs="+", default=None, help="default: mediated.agents")
    ap.add_argument("--questions-json", default=None)
    ap.add_argument("--stage2b", action="store_true",
                    help="extended design: 1 or 3 alternatives with decreasing shares, own at 0.2/0.4/0.6, "
                         "'none' at 0.05/0.25/0.45, accounts none or three")
    ap.add_argument("--stage2c", action="store_true",
                    help="arm F: answer-and-confidence format, ambiguous displays, no account or targeted accounts")
    ap.add_argument("--stage2d", action="store_true", help="as --stage2c, on clear displays (own answer clearly ahead or behind)")
    ap.add_argument("--stage2g", action="store_true",
                    help="new agent models: no content, arm-F statement format, the display range of Stages 2 and 2b")
    ap.add_argument("--stage2f", action="store_true",
                    help="arm H2: as --stage2e, on every display with |own - rival| < 0.30")
    ap.add_argument("--stage2e", action="store_true",
                    help="arm H: contested displays, no account or the two split cases (for / against), ordered")
    ap.add_argument("--skip", type=int, default=0, help="skip the first questions (to use fresh ones)")
    args = ap.parse_args()
    cfg, sess, _, qs = setup(args, "planted2g" if args.stage2g else "planted2f" if args.stage2f else "planted2e" if args.stage2e else "planted2d" if args.stage2d else "planted2c" if args.stage2c else "planted2b" if args.stage2b else "planted")
    if args.questions_json:
        import json
        qs = json.load(open(args.questions_json))
    agents = cfg["mediated"]["agents"]
    if args.from_stage1:                      # questions on which the agent models disagree or are unsure
        from _common import informative_questions
        qs, _ = informative_questions(args.from_stage1, agents)
    n = args.n or len(qs)
    qs = qs[args.skip:args.skip + n]
    kw = dict(n_alts=(1, 3), own_grid=(0.2, 0.4, 0.6), none_grid=(0.05, 0.25, 0.45),
              account_conds=("none", "three"), shaped=True) if args.stage2b else {}
    if args.stage2g:
        from swarm_lab.mediated import FULL_DISPLAYS
        rows = run_planted_targeted(sess, qs, args.receivers or agents, agents, account_conds=("none",),
                                    displays=FULL_DISPLAYS)
    elif args.stage2f:
        from swarm_lab.mediated import H2_DISPLAYS
        rows = run_planted_targeted(sess, qs, args.receivers or agents, agents, account_conds=("none", "split"),
                                    displays=H2_DISPLAYS)
    elif args.stage2e:
        rows = run_planted_targeted(sess, qs, args.receivers or agents, agents, account_conds=("none", "split"))
    elif args.stage2d:
        from swarm_lab.mediated import CLEAR_DISPLAYS
        rows = run_planted_targeted(sess, qs, args.receivers or agents, agents, displays=CLEAR_DISPLAYS)
    elif args.stage2c:
        rows = run_planted_targeted(sess, qs, args.receivers or agents, agents)
    else:
        rows = run_planted(sess, qs, args.receivers or agents, agents, **kw)
    from collections import Counter
    c = Counter(t["choice"] for r in rows if not r.get("skipped") for t in r["trials"])
    print("choices:", dict(c))
    print(sess.summary())
