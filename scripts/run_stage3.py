"""Stage 3: screen fresh questions, then run the four registered swarms in parallel.

    python scripts/run_stage3.py

1. If data/stage3_questions.json does not exist: screen fresh questions (DeepSeek vs Qwen disagreements).
2. Four swarms on those questions, complete network of 3 agents, 5 rounds:
   DeepSeek, DeepSeek, Qwen and Qwen, Qwen, DeepSeek, each under the neutral (A) and the open (B) prompt.
Predictions were registered beforehand in runs/stage3-registration.json. Logs: runs/stage3-<stamp>/.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWARMS = [(["deepseek", "deepseek", "qwen"], "A_neutral"), (["deepseek", "deepseek", "qwen"], "B_open"),
          (["qwen", "qwen", "deepseek"], "A_neutral"), (["qwen", "qwen", "deepseek"], "B_open")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    sim = ["--simulate"] if a.simulate else []
    qfile = ROOT / "data" / ("stage3_questions_sim.json" if a.simulate else "stage3_questions.json")
    out = ROOT / "runs" / f"stage3-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    py = [sys.executable, "-u"]
    if not qfile.exists():
        print("screening fresh questions ...", flush=True)
        with open(out / "screen.log", "w") as log:
            subprocess.run(py + [str(ROOT / "scripts" / "screen_questions.py"), "--target", str(a.n)] + sim,
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    import json
    print(f"{len(json.load(open(qfile)))} questions in {qfile.name}", flush=True)
    env = dict(os.environ, SWARM_RPM_SHARE=str(len(SWARMS)), PYTHONUNBUFFERED="1")
    procs = {}
    for agents, prompt in SWARMS:
        name = "".join(x[0].upper() for x in agents) + "-" + prompt
        cmd = py + [str(ROOT / "scripts" / "run_swarm.py"), "--agents", *agents, "--prompt", prompt,
                    "--questions-json", str(qfile), "--n", str(a.n)] + sim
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
