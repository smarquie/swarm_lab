"""Why does the model overstate the gain from full connection? (1 Dec 2026). No API calls.

On the three validation sets, cells circ8_4 (4 neighbours) and complete8 (7), real swarms vs each set's registered
model (S runs per real swarm, same problem, network, seats and rounds). Per round:
  info     share of the problem's elimination clues held by the average agent (its record)   -> aggregation
  new      clues cited for the first time in the swarm that round                            -> fresh information
  distinct distinct clues cited that round
  echo     share of agents whose cited clue is also cited by at least one neighbour that round -> redundancy
  correct  share of agents stating the truth
and per swarm: a wrong answer held by a majority at rounds 2-3, and whether a wrong majority is still there at the end.
    python scripts/analysis/density_anatomy.py 10          [BASE=real/ in the cloud copy]"""
import sys, os, json, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D

pr.set_version('ls-4')
S = int(sys.argv[1]); B = os.environ.get('BASE', '')
SETS = [('Kimi line-up', 'runs/learning/20261130-133646-swarms-validation3-ls-4', 'data/learning/validation3',
         'runs/learning/ls4-choice-fit/params.json'),
        ('GPT line-up', 'runs/learning_gpt/20261201-073326-swarms-validation3-ls-4', 'data/learning_gpt/validation3',
         'runs/learning_gpt/gptline-choice-plain-fit/params.json'),
        ('GPT + round-0 rule', 'runs/learning_gpt_r0/20261201-161410-swarms-validation3-ls-4',
         'data/learning_gpt_r0/validation3', 'runs/learning_gpt/gptline-choice-r0-fit/params.json')]
CELLS = ('circ8_4', 'complete8')
ROUNDS = (1, 2, 3, 5, 8)
rng = np.random.default_rng(11)


def measures(p, adj, msgs, views):
    A = np.array([[m['a'] for m in row] for row in msgs]); T, n = A.shape[0] - 1, A.shape[1]
    elim = [c for c, cl in p.clues.items() if cl.kind == 'elim']
    seen, out = set(), collections.defaultdict(list)
    for t in range(T + 1):
        cites = [set(m['cites']) for m in msgs[t]]
        allc = set().union(*cites)
        out['new'].append(len(allc - seen)); seen |= allc
        out['distinct'].append(len(allc))
        out['echo'].append(np.mean([bool(cites[i] & set().union(*[cites[j] for j in range(n) if adj[i][j]]))
                                    for i in range(n) if cites[i]]) if any(cites) else 0.0)
        out['info'].append(np.mean([len(set(views[t][i]['record']) & set(elim)) / max(len(elim), 1) for i in range(n)]))
        out['correct'].append(float((A[t] == p.truth).mean()))
    def wrong_major(t):
        v, c = np.unique(A[t], return_counts=True)
        return float(any(c[k] > n / 2 and v[k] != p.truth for k in range(len(v))))
    out['wrong majority, rounds 2-3'] = max(wrong_major(2), wrong_major(3))
    out['wrong majority at the end'] = wrong_major(T)
    return out


res = collections.defaultdict(lambda: collections.defaultdict(list))
for name, run, data, par in SETS:
    params = D.load_params(Path(B + par))
    probs = P.load_problems(Path(B + data) / 'problems.json')
    jobs = {j['pid']: j for j in json.loads((Path(B + data) / 'jobs.json').read_text())}
    for sw in read_jsonl(Path(B + run) / 'swarms.jsonl'):
        cell = next((c for c in CELLS if sw['cell'].endswith(c)), None)
        if cell is None:
            continue
        p, j = probs[sw['pid']], jobs[sw['pid']]; T = len(sw['msgs']) - 1
        res[(cell, 'real')]['_'].append(measures(p, j['adj'], sw['msgs'], sw['views']))
        for _ in range(S):
            s = D.simulate(p, j['adj'], j['types'], params, T, j['arm'], rng, M=j.get('M'))
            res[(cell, 'model')]['_'].append(measures(p, j['adj'], s['msgs'], s['views']))

out = {}
for k in ('info', 'new', 'distinct', 'echo', 'correct'):
    print(f'\n{k} by round ' + ''.join(f'{r:>7}' for r in ROUNDS))
    for cell in CELLS:
        for src in ('real', 'model'):
            rows = res[(cell, src)]['_']
            v = [np.mean([r[k][t] for r in rows if len(r[k]) > t]) for t in ROUNDS]
            out[f'{k}|{cell}|{src}'] = v
            print(f'  {cell:<10}{src:<7}' + ''.join(f'{x:>7.2f}' for x in v))
for k in ('wrong majority, rounds 2-3', 'wrong majority at the end'):
    print(f'\n{k}')
    for cell in CELLS:
        for src in ('real', 'model'):
            v = float(np.mean([r[k] for r in res[(cell, src)]['_']])); out[f'{k}|{cell}|{src}'] = v
            print(f'  {cell:<10}{src:<7}{v:>7.2f}')
Path(B + 'runs/learning_gpt_r0/density-anatomy.json').write_text(json.dumps(out, indent=1))
