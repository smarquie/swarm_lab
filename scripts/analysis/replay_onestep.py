"""Model one-step rates on the Stage 4m1/4m1b replay rows (data the model was fitted on), same events as
swarm_vs_replay.py. Usage: python scripts/analysis/replay_onestep.py <fit folder name>"""
import sys, json, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D
pr.set_version('ls-2')
R = Path('real/runs/learning')
params = D.load_params(R / sys.argv[1] / 'params.json')
pairs = [('20261128-184429-swarms-training-m1-ls-2', '20261128-184839-stage4m1-ls-2', 'training-m1', 'stage4m1-ls2'),
         ('20261129-174922-swarms-training-m1b-ls-2', '20261129-180219-stage4m1b-ls-2', 'training-m1b', 'stage4m1b-ls2')]
S = collections.defaultdict(lambda: collections.defaultdict(list))
for swr, rpr, st, des in pairs:
    probs = P.load_problems(Path('real/data/learning') / des / 'problems.json')
    swp = P.load_problems(Path('real/data/learning') / st / 'problems.json')
    swarms = {s['pid']: s for s in read_jsonl(R / swr / 'swarms.jsonl')}
    rows = [r for r in read_jsonl(R / rpr / 'trials.jsonl') if r['a'] is not None]
    byc = collections.defaultdict(dict)
    for r in rows:
        byc[r['chain']][r['t']] = r
    for ch, byt in byc.items():
        for t, r in byt.items():
            if t < 2 or (t - 1) not in byt:
                continue
            pid = r['pid']; p = probs[pid] if pid in probs else swp[pid]
            sw = swarms[pid]; seat = r['design']['seat']
            A = np.array([[m['a'] for m in row] for row in sw['msgs']])
            nb = [j for j in range(len(sw['types'])) if j != seat and sw['views'][t][seat] is not None]
            adj = np.asarray(json.loads((Path('real/data/learning') / st / 'jobs.json').read_text())[0]['adj']) if False else None
            v = r['view']; rec = v['record']; prev = int(byt[t - 1]['a'])
            nbr_prev = [h[t - 1]['a'] for h in v['nbrs']]
            nbr_prev2 = [h[t - 2]['a'] for h in v['nbrs']]
            inf = D.informed(p, rec)
            g = r['type']
            if not inf and prev != p.truth and any(x == p.truth and y != p.truth for x, y in zip(nbr_prev, nbr_prev2)):
                pa, pc, nc, _ = D.model_step(p, v, params[g])
                S['not informed, a neighbour just moved to the truth: follows']['real'].append(int(r['a']) == p.truth)
                S['not informed, a neighbour just moved to the truth: follows']['model'].append(pa[p.truth])
                S['  by LLM: ' + g]['real'].append(int(r['a']) == p.truth)
                S['  by LLM: ' + g]['model'].append(pa[p.truth])
for k, v in S.items():
    print(f"{k:<62} real {np.mean(v['real']):.2f}  model {np.mean(v['model']):.2f}  (n={len(v['real'])})")
