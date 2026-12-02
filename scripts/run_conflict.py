"""Conflict and plausibility probes, both receivers, neutral and open prompts, in parallel.

    python scripts/run_conflict.py --qids-from runs/<p9 run> runs/<p9 run 2>

Arms (one round, the receiver sees its own answer b plus):
    own only | P1: one other model says a | two types: two models agree on a |
    C1: one model says a, another says d (a second plausible answer) | C2: same, both senders of one type |
    C3: two models agree on an implausible answer c.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qids-from", nargs="+", required=True)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    out = ROOT / "runs" / f"conflict-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    env = dict(os.environ, SWARM_RPM_SHARE="4", PYTHONUNBUFFERED="1")
    procs = {}
    for rec in ("deepseek", "qwen"):
        for prompt in ("A_neutral", "B_open"):
            cmd = [sys.executable, "-u", str(ROOT / "scripts" / "run_probes.py"), "--conflict", "--receiver", rec,
                   "--prompt", prompt, "--from-stage1", "latest", "--qids-from", *a.qids_from] \
                + (["--simulate"] if a.simulate else []) + (["--n", str(a.n)] if a.n else [])
            name = f"{rec}-{prompt}"
            log = open(out / f"{name}.log", "w")
            procs[name] = (subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env), log)
            print(f"started {name}", flush=True)
            time.sleep(2)
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs.values()):
        time.sleep(60)
        print(f"{(time.time() - t0) / 60:5.1f} min: still running "
              + ", ".join(n for n, (p, _) in procs.items() if p.poll() is None), flush=True)
    for n, (p, log) in procs.items():
        log.close()
        print(f"{n}: exit code {p.returncode}")
    print(f"\nall done. Logs in {out}. Tell Claude it has finished.")
