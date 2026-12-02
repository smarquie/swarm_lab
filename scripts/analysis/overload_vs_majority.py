"""Overload or majority pressure? (1 Dec 2026). Real swarms only, the three validation sets. No API calls.

Unit: an agent at a round t >= 1 whose own record already rules out every wrong candidate ("forced"). Outcome:
it states a wrong answer anyway ("lapse"). Each lapse is classified by
  majority   the visible neighbours' latest answers: share on the single most common wrong answer > 1/2
  degree     number of visible neighbours (2, 4 or 7 for the eight-agent networks; 1, 2, 3, 4 elsewhere)
  prompt     length in characters of the round's user message, rendered exactly as sent
and a logistic regression of lapse on degree, wrong majority and prompt length (standardised) separates them.
    python scripts/analysis/overload_vs_majority.py          [BASE=real/ in the cloud copy]"""
import sys, os, json, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr
from swarm_lab.learning.runner import read_jsonl

pr.set_version('ls-4')
B = os.environ.get('BASE', '')
SETS = [('runs/learning/20261130-133646-swarms-validation3-ls-4', 'data/learning/validation3'),
        ('runs/learning_gpt/20261201-073326-swarms-validation3-ls-4', 'data/learning_gpt/validation3'),
        ('runs/learning_gpt_r0/20261201-161410-swarms-validation3-ls-4', 'data/learning_gpt_r0/validation3')]


def forced(p, record):
    alive = np.ones(p.K, bool)
    for c in record:
        if p.clues[c].kind == 'elim':
            alive &= np.asarray(p.clues[c].lam) > 0
    return alive.sum() == 1 and alive[p.truth]


rows = []
for run, data in SETS:
    probs = P.load_problems(Path(B + data) / 'problems.json')
    jobs = {j['pid']: j for j in json.loads((Path(B + data) / 'jobs.json').read_text())}
    for sw in read_jsonl(Path(B + run) / 'swarms.jsonl'):
        p, adj = probs[sw['pid']], np.array(jobs[sw['pid']]['adj'])
        A = np.array([[m['a'] for m in row] for row in sw['msgs']]); T, n = A.shape[0] - 1, A.shape[1]
        cell = sw['cell'].split('-', 1)[1] if '-' in sw['cell'] else sw['cell']
        for t in range(1, T + 1):
            for i in range(n):
                v = sw['views'][t][i]
                if not forced(p, v['record']):
                    continue
                nb = np.flatnonzero(adj[i])
                last = A[t - 1, nb]
                wrong = last[last != p.truth]
                maj = (np.bincount(wrong, minlength=p.K).max() / len(nb)) if len(wrong) else 0.0
                msgs = pr.render(p, v)
                plen = sum(len(m['content']) for m in msgs if m['role'] == 'user')
                rows.append(dict(cell=cell, t=t, deg=len(nb), wrong_major=float(maj > 0.5),
                                 maj_share=maj, plen=plen, lapse=float(A[t, i] != p.truth), type=sw['types'][i]))

print(f'{len(rows)} forced agent-rounds')
def show(title, key):
    print(f'\n{title}')
    g = collections.defaultdict(list)
    for r in rows:
        g[key(r)].append(r['lapse'])
    for k in sorted(g, key=str):
        print(f'  {str(k):<34} n={len(g[k]):>5}   lapse {np.mean(g[k]):.3f}')
show('by cell', lambda r: r['cell'])
show('eight-agent networks: degree x wrong majority visible',
     lambda r: (f"{r['cell']:<10}" + (' wrong majority visible' if r['wrong_major'] else ' no wrong majority')) if r['cell'] in ('ring8', 'circ8_4', 'complete8') else 'other cells')
q = np.quantile([r['plen'] for r in rows], [0, .25, .5, .75, 1])
show('prompt length quartile (all cells), no wrong majority visible',
     lambda r: 'majority' if r['wrong_major'] else f'Q{int(np.searchsorted(q[1:-1], r["plen"])) + 1}')

# logistic regression lapse ~ degree + wrong majority + prompt length (standardised), with round fixed effects off
X = np.array([[1.0, r['deg'], r['wrong_major'], r['plen']] for r in rows]); y = np.array([r['lapse'] for r in rows])
mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0); X[:, 1:] = (X[:, 1:] - mu) / sd
w = np.zeros(X.shape[1])
for _ in range(50):                                     # Newton steps
    pz = 1 / (1 + np.exp(-X @ w)); W = pz * (1 - pz)
    H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(len(w)); w += np.linalg.solve(H, X.T @ (y - pz))
se = np.sqrt(np.diag(np.linalg.inv(H)))
print('\nlogistic regression of a lapse (standardised predictors; coefficient, s.e., z)')
for name, b, s in zip(['intercept', 'degree', 'wrong majority visible', 'prompt length'], w, se):
    print(f'  {name:<24}{b:>8.3f}{s:>8.3f}{b / s:>8.1f}')
print('  corr(degree, prompt length) = %.2f' % np.corrcoef([r['deg'] for r in rows], [r['plen'] for r in rows])[0, 1])
Path(B + 'runs/learning_gpt_r0/overload-vs-majority.json').write_text(json.dumps(dict(
    n=len(rows), coef=dict(zip(['intercept', 'degree', 'wrong_majority', 'prompt_length'], map(float, w))),
    se=dict(zip(['intercept', 'degree', 'wrong_majority', 'prompt_length'], map(float, se)))), indent=1))
