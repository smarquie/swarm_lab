"""How agents use their citation slots: with M = 3 (ls-2 development and training swarms) and M = 1 (pilot)."""
import sys, json, collections, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D
R = 'real/runs/learning/'
for lab, runs in (('M=3', [R + '20261128-145258-swarms-dev-ls-2', R + '20261128-144923-swarms-training-ls-2']),
                  ('M=1', [R + '20261128-171344-swarms-pilot-ls-2'])):
    S = collections.defaultdict(list)
    for run in runs:
        st = json.loads((Path(run) / 'meta.json').read_text())['set']
        probs = P.load_problems(Path('real/data/learning') / st / 'problems.json'); D._PROBS.update(probs)
        jobs = {j['pid']: j for j in json.loads((Path('real/data/learning') / st / 'jobs.json').read_text())}
        for sw in read_jsonl(Path(run) / 'swarms.jsonl'):
            if sw['arm'] == 'answers': continue
            sw = dict(sw); sw['adj'] = jobs[sw['pid']]['adj']; p = probs[sw['pid']]; M = sw.get('M', 3)
            for e in D.events(p, sw):
                v = sw['views'][e['t']][e['i']]
                citable = [c for c in v['record'] if p.clues[c].kind == 'elim']
                miss = {x for m in e['nb_lacks'].values() for x in m if p.clues[x].kind == 'elim'}
                if not citable:
                    S['agent-rounds with nothing citable'].append(1); continue
                S['agent-rounds with nothing citable'].append(0)
                S['slots filled (share of min(M, citable))'].append(len(e['cites']) / min(M, len(citable)))
                S['cites nothing, though something citable'].append(len(e['cites']) == 0)
                if miss:
                    S['holds news: cites nothing'].append(len(e['cites']) == 0)
                    S['holds news: at least one cited clue is news'].append(any(c in miss for c in e['cites']))
                else:
                    S['holds no news: cites nothing'].append(len(e['cites']) == 0)
    print('==', lab)
    for k, v in S.items():
        print(f'   {k:<48} {np.mean(v):.2f} (n={len(v)})')
