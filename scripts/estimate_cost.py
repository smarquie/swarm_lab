"""Estimate calls and cost of a real run by running it with simulated agents (free) and pricing the calls.
Assumes ~350 input and ~15 output tokens per answer call (adjust below after the smoke test)."""
import json
from collections import Counter
from pathlib import Path

from _common import parser, setup
from swarm_lab.experiments import p9, stage1, swarm

TOK_IN, TOK_OUT = 350, 15

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    args.simulate = True
    total = 0.0
    for name, fn in (("stage1", stage1), ("p9", p9), ("swarm", swarm)):
        cfg, sess, s1, s3 = setup(args, f"estimate-{name}")
        if name == "stage1":
            fn(sess, s1)
        elif name == "p9":
            fn(sess, s1[: cfg["p9"]["n_questions"]])
        else:
            fn(sess, s3[: cfg["questions"]["swarm_n"]])
        calls = Counter(json.loads(l)["model"] for l in open(Path(sess.dir) / "calls.jsonl"))
        cost = sum(n * (TOK_IN * cfg["models"][m]["price_in"] + TOK_OUT * cfg["models"][m]["price_out"]) / 1e6
                   for m, n in calls.items())
        total += cost
        print(f"{name:7s} calls by model {dict(calls)}  estimated cost ${cost:.2f}")
    print(f"total estimated cost ${total:.2f} (prices from config.yaml - verify them)")
