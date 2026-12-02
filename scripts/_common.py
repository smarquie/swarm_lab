import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_lab.core import Session, load_config, load_questions, split_questions  # noqa: E402
from swarm_lab.simulated import SimWorld  # noqa: E402


def parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=None, help="path to config.yaml")
    p.add_argument("--simulate", action="store_true", help="use simulated agents (no API calls, no cost)")
    p.add_argument("--n", type=int, default=None, help="number of questions (overrides config)")
    p.add_argument("--budget", type=float, default=None, help="override budget.max_usd for this run")
    p.add_argument("--prompt", default=None, metavar="CONDITION",
                   help="prompt condition from config.yaml prompt_conditions (e.g. B_open)")
    p.add_argument("--from-stage1", default=None, metavar="RUN",
                   help="take questions from a Stage 1 run folder ('latest' = most recent), keeping those the "
                        "models disagree on or are unsure about")
    return p


def stage1_dir(arg):
    from swarm_lab.core import ROOT
    if arg != "latest":
        return Path(arg)
    runs = sorted(d for d in (ROOT / "runs").glob("*-stage1*") if (d / "stage1.jsonl").exists())
    if not runs:
        raise SystemExit("no Stage 1 run found in runs/: run  python scripts/run_stage1.py  first")
    return runs[-1]


def informative_questions(arg, models, top_share=0.9):
    """Stage 1 questions on which the given models gave different answers, or one of them was unsure (its most
    frequent sampled answer below top_share). Disagreements come first. Returns question dicts and the folder."""
    import json
    d = stage1_dir(arg)
    f = d / "stage1.regraded.jsonl"
    f = f if f.exists() else d / "stage1.jsonl"
    rows = [r for r in (json.loads(l) for l in open(f)) if not r.get("skipped")]
    disagree, unsure = [], []
    from collections import Counter
    from swarm_lab.meaning import normalize
    for r in rows:
        ms = [r["models"][m] for m in models if m in r["models"]]
        q = {"id": r["qid"], "question": r["question"], "answer": r["gold"]}
        # rarest answer sampled by any model in Stage 1 (not anyone's answer, not the gold): for P9's
        # "implausible" arm
        samples = [t for m in r["models"].values() for t in (m["belief"] or {}).get("samples", []) if t]
        taken = {normalize(m["answer"]["text"]) for m in r["models"].values()} | {normalize(r["gold"])}
        cnt = Counter(normalize(t) for t in samples)
        rare = [t for t in samples if normalize(t) not in taken and normalize(t) and len(t.split()) <= 8]
        if rare:
            q["implausible"] = min(rare, key=lambda t: cnt[normalize(t)])
        shares = [max(m["belief"]["counts"].values()) / m["belief"]["n"] for m in ms]
        if len({m["answer"]["cluster"] for m in ms}) > 1:
            disagree.append(q)
        elif min(shares) <= top_share:
            unsure.append(q)
    print(f"Stage 1 run {d.name}: {len(disagree)} questions with disagreement, {len(unsure)} more with an unsure "
          f"model, out of {len(rows)}")
    return disagree + unsure, d


def setup(args, name):
    cfg = load_config(args.config)
    if args.budget is not None:
        cfg["budget"]["max_usd"] = args.budget
    if getattr(args, "prompt", None):
        conds = cfg.get("prompt_conditions") or {}
        if args.prompt not in conds:
            raise SystemExit(f"unknown prompt condition {args.prompt}; config.yaml has {sorted(conds)}")
        cfg["prompt"] = dict(cfg.get("prompt") or {}, **conds[args.prompt])
        cfg["prompt_name"] = args.prompt
        name = f"{name}-{args.prompt}"
    world = None
    if args.simulate:
        world = SimWorld(list(cfg["models"]), seed=1)
        qs = [{"id": f"sim{i}", "question": f"Simulated question {i}?", "answer": "Option 0"} for i in range(400)]
    else:
        try:
            qs = load_questions(cfg)
        except FileNotFoundError:
            if name != "smoke":
                raise SystemExit("data/questions.csv not found: run  python scripts/fetch_simpleqa.py  first "
                                 "(or put your own CSV with columns id, question, answer there).")
            qs = []
    sess = Session(cfg, name, simulate=args.simulate, world=world)
    s1, s3 = split_questions(cfg, qs)
    return cfg, sess, s1, s3
