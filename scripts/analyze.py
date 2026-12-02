"""Re-run the analysis of a run folder:   python scripts/analyze.py runs/<folder>
Pool the P9 questions of several runs:  python scripts/analyze.py --pool-p9 runs/<p9 run 1> runs/<p9 run 2>"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm_lab.analysis import p9_pooled, report  # noqa: E402

if __name__ == "__main__":
    if sys.argv[1] == "--pool-p9":
        print(json.dumps(p9_pooled(sys.argv[2:]), indent=1))
    else:
        print(json.dumps(report(sys.argv[1]), indent=1))
