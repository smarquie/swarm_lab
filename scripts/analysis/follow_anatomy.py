"""Anatomy of following on the replay rows: not informed, a neighbour just moved to the truth. Compares the real
reported probability of the truth and of the agent's previous answer with Model A's belief, for agents that follow
(answer = truth) and agents that do not. Usage: python scripts/analysis/follow_anatomy.py <fit folder>"""
import sys, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr, model as mA
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D
pr.set_version('ls-2')
R = Path('real/runs/learning')
params = D.load_params(R / sys.argv[1] / 'params.json')
S = collections.defaultdict(list)
for rpr, des in (('20261128-184839-stage4m1-ls-2', 'stage4m1-ls2'), ('20261129-180219-stage4m1b-ls-2', 'stage4m1b-ls2')):
    probs = P.load_problems(Path('real/data/learning') / des / 'problems.json')
    byc = collections.defaultdict(dict)
    for r in read_jsonl(R / rpr / 'trials.jsonl'):
        if r['a'] is not None and r['report'] is not None:
            byc[r['chain']][r['t']] = r
    for ch, byt in byc.items():
        for t, r in byt.items():
            if t < 2 or (t - 1) not in byt:
                continue
            p = probs[r['pid']]; v = r['view']; prev = int(byt[t - 1]['a'])
            np1 = [h[t - 1]['a'] for h in v['nbrs']]; np2 = [h[t - 2]['a'] for h in v['nbrs']]
            if D.informed(p, v['record']) or prev == p.truth:
                continue
            if not any(x == p.truth and y != p.truth for x, y in zip(np1, np2)):
                continue
            rep = np.asarray(r['report']); fol = int(r['a']) == p.truth
            th = params[r['type']]
            b = mA.belief(mA.features(p, v), th, th.degree_norm)
            k = 'follows' if fol else 'stays or other'
            S[k + ': real report on truth'].append(rep[p.truth])
            S[k + ': real report on previous answer'].append(rep[prev])
            S[k + ': truth is top of real report'].append(rep[p.truth] >= rep.max() - 1e-9)
            S[k + ': model belief on truth'].append(b[p.truth])
            S[k + ': model belief on previous answer'].append(b[prev])
            S['n ' + k].append(1)
for k in sorted(S):
    v = S[k]
    print(f'{k:<46} {np.mean(v):.2f}' if not k.startswith('n ') else f'{k:<46} {len(v)}')
