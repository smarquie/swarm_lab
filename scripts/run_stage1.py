"""Stage 1: every model answers each question alone; beliefs are read by sampling.

    python scripts/run_stage1.py --models deepseek qwen glm kimi --n 60
"""
from _common import parser, setup
from swarm_lab.analysis import report
from swarm_lab.experiments import stage1

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--models", nargs="+", default=None, help="default: every model in config.yaml")
    args = ap.parse_args()
    cfg, sess, s1, _ = setup(args, "stage1")
    qs = s1[: args.n] if args.n else s1
    stage1(sess, qs, models=args.models)
    print(report(sess.dir).get("stage1"))
    print(sess.summary())
