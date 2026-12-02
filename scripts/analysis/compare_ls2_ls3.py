"""ls-2 versus ls-3 on identical problems and seats (pilot, one-slot training swarms): share of swarms ending all
correct, share of agents informed and correct by round, and how clues move (30 Nov 2026)."""
import sys, json, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D
R = Path('real/runs/learning')
SETS = {'pilot': ('20261128-171344-swarms-pilot-ls-2', '20261129-223802-swarms-pilot-ls-3'),
        'training-m1': ('20261128-184429-swarms-training-m1-ls-2', '20261129-222611-swarms-training-m1-ls-3'),
        'training-m1b': ('20261129-174922-swarms-training-m1b-ls-2', '20261129-222948-swarms-training-m1b-ls-3')}
LS4 = {'pilot': '20261130-072723-swarms-pilot-ls-4', 'training-m1': '20261130-090014-swarms-training-m1-ls-4',
       'training-m1b': '20261130-104948-swarms-training-m1b-ls-4'}


def stats(st, run):
    probs = P.load_problems(Path('real/data/learning') / st / 'problems.json')
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for sw in read_jsonl(R / run / 'swarms.jsonl'):
        p = probs[sw['pid']]; c = sw['cell'].split('-')[1] if st == 'pilot' else sw['cell'].split('-')[1]
        A = np.array([[m['a'] for m in row] for row in sw['msgs']])
        T = len(A) - 1
        inf = np.array([[D.informed(p, sw['views'][t][i]['record']) for i in range(A.shape[1])] for t in range(T + 1)])
        out[c]['all correct at end'].append(float((A[T] == p.truth).all()))
        out[c]['correct at end'].append(float((A[T] == p.truth).mean()))
        out[c]['informed at round 4'].append(float(inf[min(4, T)].mean()))
        out[c]['informed at round 8'].append(float(inf[min(8, T)].mean()))
        out[c]['correct at round 4'].append(float((A[min(4, T)] == p.truth).mean()))
        recs = [len(m['cites'] or []) and p.clues[m['cites'][0]].kind == 'elim' for row in sw['msgs'][1:] for m in row]
        out[c]['messages carrying a record'].append(float(np.mean(recs)))
    return out


for st, (r2, r3) in SETS.items():
    a, b, d = stats(st, r2), stats(st, r3), stats(st, LS4[st])
    print(f'== {st} (same problems and seats; ls-2 / ls-3 / ls-4)')
    for c in a:
        print(f'  {c}')
        for k in a[c]:
            print(f'     {k:<28} {np.mean(a[c][k]):.2f} / {np.mean(b[c][k]):.2f} / {np.mean(d[c][k]):.2f}')
