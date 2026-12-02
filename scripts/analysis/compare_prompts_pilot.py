"""Pilot under ls-2, ls-3 and ls-4 (same 45 problems and seats, one clue per message): outcomes and how clues move
(30 Nov 2026)."""
import sys, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D
R = Path('real/runs/learning')
RUNS = [('ls-2', '20261128-171344-swarms-pilot-ls-2'), ('ls-3', '20261129-223802-swarms-pilot-ls-3'),
        ('ls-4', '20261130-072723-swarms-pilot-ls-4')]
probs = P.load_problems('real/data/learning/pilot/problems.json')
res = {}
for lab, run in RUNS:
    S = collections.defaultdict(lambda: collections.defaultdict(list))
    for sw in read_jsonl(R / run / 'swarms.jsonl'):
        p = probs[sw['pid']]; cell = sw['cell'].split('-')[1]
        A = np.array([[m['a'] for m in row] for row in sw['msgs']]); T = len(A) - 1; n = A.shape[1]
        inf = np.array([[D.informed(p, sw['views'][t][i]['record']) for i in range(n)] for t in range(T + 1)])
        for c in (cell, 'all'):
            s = S[c]
            s['swarms all correct at end'].append(float((A[T] == p.truth).all()))
            s['agents correct at end'].append(float((A[T] == p.truth).mean()))
            s['agents informed at round 4'].append(float(inf[4].mean()))
            s['agents informed at round 8'].append(float(inf[8].mean()))
            s['agents informed at end'].append(float(inf[T].mean()))
            s['agents correct at round 4'].append(float((A[4] == p.truth).mean()))
            rec, rep, own, news, nh = [], [], [], [], []
            per = collections.defaultdict(set)
            for t in range(T + 1):
                for i, m in enumerate(sw['msgs'][t]):
                    cs = m['cites'] or []
                    if not cs:
                        continue
                    k = p.clues[cs[0]].kind == 'elim'
                    rec.append(k)
                    if k:
                        per[i].add(cs[0])
                        news.append(any(cs[0] not in sw['views'][t][j]['record'] for j in range(n) if j != i))
                    if t >= 1:
                        rep.append(cs[0] in (sw['msgs'][t - 1][i]['cites'] or []))
                    ow = [c for c, o in sw['views'][t][i]['record'].items() if o[0] == 'own']
                    if ow:
                        own.append(cs[0] in ow)
            s['messages carrying a record'].append(np.mean(rec))
            s['same clue as last round'].append(np.mean(rep))
            s['holds own records: gives one'].append(np.mean(own))
            s['distinct records an agent gives per game'].append(np.mean([len(v) for v in per.values()] or [0]))
            s['record given is new to another agent'].append(np.mean(news) if news else np.nan)
    res[lab] = S
for c in ('all', 'ring5', 'star5', 'mixed6'):
    print(f'== {c}' + ('  (all 45 pilot swarms)' if c == 'all' else ''))
    for k in res['ls-2'][c]:
        print(f'   {k:<42}' + ''.join(f'{lab} {np.nanmean(res[lab][c][k]):.2f}   ' for lab, _ in RUNS))
