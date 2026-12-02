"""Five-agent ring (each agent has two neighbours), mixed DeepSeek and Qwen agents, eight rounds.

    python scripts/run_ring.py

Four swarms in parallel on the 50 Stage 3 questions (data/stage3_questions.json):
    D Q D Q D (types alternate as far as possible)   and   D D D Q Q (types in blocks),
each under the neutral (A) and the open (B) prompt. Beliefs are sampled at rounds 0, 1, 2, 4 and 8.
Predictions were registered beforehand in runs/ring-registration.json. Logs: runs/ring-<stamp>/.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D, Q = "deepseek", "qwen"
SWARMS = [([D, Q, D, Q, D], "A_neutral"), ([D, Q, D, Q, D], "B_open"),
          ([D, D, D, Q, Q], "A_neutral"), ([D, D, D, Q, Q], "B_open")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--redo-skipped", action="store_true",
                    help="rerun only the questions skipped in the latest ring runs (e.g. after a provider error)")
    a = ap.parse_args()
    sim = ["--simulate"] if a.simulate else []
    qfile = ROOT / "data" / ("stage3_questions_sim.json" if a.simulate else "stage3_questions.json")
    out = ROOT / "runs" / f"ring-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    env = dict(os.environ, SWARM_RPM_SHARE=str(len(SWARMS)), PYTHONUNBUFFERED="1")
    procs = {}
    for agents, prompt in SWARMS:
        name = "".join(x[0].upper() for x in agents) + "-" + prompt
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / "run_swarm.py"), "--agents", *agents, "--prompt", prompt,
               "--adjacency", "ring", "--rounds", "8", "--readouts", "0", "1", "2", "4", "8",
               "--questions-json", str(qfile), "--n", str(a.n)] + sim
        if a.redo_skipped:
            pat = "*-swarm-" + "".join(x[0].upper() for x in agents) + "-ring-" + prompt + ("-sim" if a.simulate else "")
            prev = sorted(d for d in (ROOT / "runs").glob(pat) if (d / "swarm.jsonl").exists())
            if not prev:
                print(f"no earlier run for {name}"); continue
            cmd += ["--redo-skipped", str(prev[-1])]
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
