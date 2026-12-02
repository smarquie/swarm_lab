"""Stage 2 of the paper's design, with the prompt as an extra dimension.

    python scripts/run_stage2.py --qids-from runs/<p9 run> runs/<p9 run 2>

For every prompt condition (config.yaml, prompt_conditions), in parallel, one chain of runs on the same
questions:
    1. single-round probes (P1, P3-P8, two types) with DeepSeek as receiver;
    2. the same probes with Qwen as receiver;
    3. probe P9 (repetition) with Qwen as receiver (DeepSeek's P9 under every prompt is already done).
Each run gets its own folder in runs/; terminal output goes to runs/stage2-<stamp>/<condition>.log.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm_lab.core import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qids-from", nargs="+", required=True)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--stage1", default="latest")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    conds = a.conditions or list(load_config(None)["prompt_conditions"])
    out = ROOT / "runs" / f"stage2-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    py = [sys.executable, "-u"]
    common = ["--from-stage1", a.stage1, "--qids-from", *a.qids_from] + (["--simulate"] if a.simulate else []) \
        + (["--n", str(a.n)] if a.n else [])
    env = dict(os.environ, SWARM_RPM_SHARE=str(len(conds)), PYTHONUNBUFFERED="1")
    procs = {}
    for c in conds:
        steps = [py + [str(ROOT / "scripts" / "run_probes.py"), "--prompt", c, "--receiver", "deepseek"] + common,
                 py + [str(ROOT / "scripts" / "run_probes.py"), "--prompt", c, "--receiver", "qwen"] + common,
                 py + [str(ROOT / "scripts" / "run_p9.py"), "--prompt", c, "--receiver", "qwen"] + common]
        chain = " ; ".join(" ".join(f"'{x}'" for x in s) for s in steps)
        log = open(out / f"{c}.log", "w")
        procs[c] = (subprocess.Popen(["bash", "-c", chain], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env),
                    log)
        print(f"started {c}")
        time.sleep(2)
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs.values()):
        time.sleep(60)
        running = [c for c, (p, _) in procs.items() if p.poll() is None]
        print(f"{(time.time() - t0) / 60:5.1f} min: still running {', '.join(running)}", flush=True)
    for c, (p, log) in procs.items():
        log.close()
    print(f"\nall done. Logs in {out}. Tell Claude it has finished.")


if __name__ == "__main__":
    main()
