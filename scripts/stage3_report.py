"""Score the Stage 3 swarms against the registered predictions and the rivals; also fit each swarm top-down.

    python scripts/stage3_report.py runs/<swarm run> ... [--registration runs/stage3-registration.json]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm_lab import stage3  # noqa: E402
from swarm_lab.analysis import _load  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--registration", default=str(ROOT / "runs" / "stage3-registration.json"))
    a = ap.parse_args()
    reg = json.load(open(a.registration))
    allrows, out = [], {}
    for d in a.runs:
        rows = _load(Path(d) / "swarm.jsonl")
        allrows += rows
        out[Path(d).name] = stage3.evaluate(rows, reg)
    out["pooled"] = stage3.evaluate(allrows, reg)
    for k, v in out.items():
        print(f"\n== {k}")
        for mode, d in v.items():
            print(f"  {mode}:")
            for name, s in d.items():
                print(f"    {name:18s} outcomes {s['outcomes']:.2f}  final answers {s['final_answers']:.2f}  "
                      f"agent-rounds {s['agent_rounds']:.2f}  (n={s['n_tasks']})")
    json.dump(out, open(ROOT / "runs" / "stage3-report.json", "w"), indent=1)
