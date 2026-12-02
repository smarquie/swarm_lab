"""Build a fresh validation set for a config (1 Dec 2026): DATA_DIR/<validation folder>/problems.json and jobs.json,
with the config's agents, cells and seed. Refuses to overwrite, and checks that no problem repeats an earlier
validation set. No API calls.
    python scripts/build_fresh_validation.py CONFIG [EARLIER_PROBLEMS_JSON ...]"""
import sys, json
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarm_lab.learning import validate as V, problems as P

c = yaml.safe_load(open(sys.argv[1]))
b = c["validation"]
vf = ROOT / c["data_dir"] / b["folder"]
if vf.exists():
    sys.exit(f"{vf} exists; not overwritten")
ps, js = [], []
for k, cell in enumerate(b["cells"]):
    pp, jj = V.cell_jobs(cell, c["agents"], b["n_problems"], c["seeds"][b["folder"]] + 1000 * k, "valr")
    ps += pp; js += jj
sig = lambda p: (tuple(sorted(cl.id for cl in (p.clues.values() if isinstance(p.clues, dict) else p.clues))), p.truth)
new = {sig(p) for p in ps}
for f in sys.argv[2:]:
    old = P.load_problems(f)
    old = old.values() if isinstance(old, dict) else old
    n = len(new & {sig(p) for p in old})
    print(f"overlap with {f}: {n} problems")
    assert n == 0, "a problem repeats an earlier validation set"
vf.mkdir(parents=True)
P.save_problems(vf / "problems.json", ps)
(vf / "jobs.json").write_text(json.dumps(js))
print(f"{vf}: {len(js)} swarms, {len(ps)} problems")
