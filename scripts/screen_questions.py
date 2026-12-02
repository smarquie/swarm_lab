"""Stage 3 question screening: fresh questions (never used in Stage 1, the probes or the pilot swarm) on which
DeepSeek and Qwen give different answers at temperature 0.

    python scripts/screen_questions.py --target 50 --max 220
Writes data/stage3_questions.json.
"""
import json

from _common import parser, setup
from swarm_lab.beliefs import answer
from swarm_lab.core import ROOT, load_questions
from swarm_lab.experiments import _ctx, _pmap
from swarm_lab.prompts import render_messages

if __name__ == "__main__":
    ap = parser(__doc__)
    ap.add_argument("--target", type=int, default=50)
    ap.add_argument("--max", type=int, default=220)
    args = ap.parse_args()
    cfg, sess, s1, s3 = setup(args, "screen")
    if args.simulate:
        pool = s1 + s3
    else:
        import random
        rows = load_questions(cfg)
        rng = random.Random(cfg["questions"]["seed"]); rng.shuffle(rows)
        used = cfg["questions"]["stage1_n"] + cfg["questions"]["swarm_n"]
        pool = rows[used:used + args.max]
    A = cfg["answers"]

    def run(q):
        idx = sess.index(q)
        base = render_messages(q["question"])
        out = {}
        for m in ("deepseek", "qwen"):
            a = answer(sess.clients[m], base, A["temperature_answer"], A["max_tokens"], idx, _ctx(q["id"], None),
                       tag=f"screen-{m}", mode_samples=A.get("mode_samples", 5))
            out[m] = a["cluster"]
        return {"qid": q["id"], "disagree": out["deepseek"] != out["qwen"]}

    res = _pmap(run, pool, 4)
    keep_ids = [r["qid"] for r in res if r.get("disagree")]
    keep = [q for q in pool if q["id"] in set(keep_ids)][: args.target]
    path = ROOT / "data" / ("stage3_questions_sim.json" if args.simulate else "stage3_questions.json")
    json.dump([{"id": q["id"], "question": q["question"], "answer": q["answer"]} for q in keep], open(path, "w"), indent=1)
    print(f"screened {len(pool)} fresh questions, {len(keep_ids)} with disagreement; kept {len(keep)} in {path}")
    print(sess.summary())
