"""Add the round-0 rule to a fitted model (1 Dec 2026). No API calls.

q0 for each type = share of its Stage 1 replies (alone with its own clues, round 0) that name a top candidate of
the fitted, evidence-based belief. Writes OUT/params.json (= PARAMS with q0 set), OUT/meta.json and OUT/q0.json.
Nothing else in the parameters changes.
    python scripts/set_round0.py PARAMS OUT STAGE1_RUN [STAGE1_RUN ...] [--data DESIGN_FOLDER]"""
import sys, json, argparse, collections
import numpy as np
sys.path.insert(0, '.')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr, model as mA
from swarm_lab.learning.runner import load_params, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument('params'); ap.add_argument('out'); ap.add_argument('runs', nargs='+')
ap.add_argument('--data', default='data/learning/stage1n')
a = ap.parse_args()
pr.set_version('ls-4')
raw = json.loads(Path(a.params).read_text())
params = load_params(a.params)
probs = P.load_problems(Path(a.data) / 'problems.json')
hit = collections.defaultdict(list)
for run in a.runs:
    for r in read_jsonl(Path(run) / 'trials.jsonl'):
        g = r['type']
        if g not in params or r.get('a') is None or r['view'].get('t', 0) != 0:
            continue
        f = mA.features(probs[r['pid']], r['view'])
        hit[g].append(float(r['a'] in mA.round0_tops(f, params[g])))
q0 = {g: float(np.mean(v)) for g, v in hit.items()}
missing = set(params) - set(q0)
assert not missing, f'no Stage 1 replies for {missing}'
out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
for g in raw:
    raw[g]['params']['q0'] = q0[g]
(out / 'params.json').write_text(json.dumps(raw, indent=1))
(out / 'q0.json').write_text(json.dumps(dict(q0=q0, n={g: len(v) for g, v in hit.items()}), indent=1))
meta_src = Path(a.params).parent / 'meta.json'
meta = json.loads(meta_src.read_text()) if meta_src.exists() else {}
meta.update(round0_rule=dict(source_params=str(a.params), stage1_runs=a.runs, q0=q0))
(out / 'meta.json').write_text(json.dumps(meta, indent=1))
rep = Path(a.params).parent / 'fit_report.json'
if rep.exists():
    (out / 'fit_report.json').write_text(rep.read_text())
print('q0:', {g: round(v, 3) for g, v in q0.items()}, '->', out)
