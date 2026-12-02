"""GPT line-up (30 Nov 2026): Kimi replaced by GPT. Builds data/learning_gpt without touching data/learning or any
registered file. Single-agent designs are copied unchanged; the training, pilot swarms keep their problems and seats
with every Kimi seat given to GPT (a paired comparison); the validation set is NEW (fresh problems, seed 222), with
the same eight cells, and stays untouched until registration.
    python scripts/build_gpt_lineup.py"""
import json, shutil, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from swarm_lab.learning import validate as V, problems as P
SRC, DST = ROOT / "data" / "learning", ROOT / "data" / "learning_gpt"
c = yaml.safe_load(open(ROOT / "learning_gpt.yaml"))
DST.mkdir(parents=True, exist_ok=True)
for st in ("stage0", "stage1n", "stage2r", "stage2cr"):
    if not (DST / st).exists():
        shutil.copytree(SRC / st, DST / st)
for st in ("training-m1", "training-m1b", "pilot"):
    if (DST / st).exists():
        continue
    (DST / st).mkdir()
    shutil.copy2(SRC / st / "problems.json", DST / st / "problems.json")
    jobs = json.loads((SRC / st / "jobs.json").read_text())
    for j in jobs:
        j["types"] = ["gpt" if t == "kimi" else t for t in j["types"]]
    (DST / st / "jobs.json").write_text(json.dumps(jobs))
vf = DST / c["validation"]["folder"]
if not vf.exists():
    b = c["validation"]
    ps, js = [], []
    for k, cell in enumerate(b["cells"]):
        pp, jj = V.cell_jobs(cell, c["agents"], b["n_problems"], c["seeds"][b["folder"]] + 1000 * k, "valg")
        ps += pp; js += jj
    vf.mkdir()
    P.save_problems(vf / "problems.json", ps)
    (vf / "jobs.json").write_text(json.dumps(js))
print("data/learning_gpt:", sorted(x.name for x in DST.iterdir()))
