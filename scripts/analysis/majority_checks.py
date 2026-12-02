"""Three checks on the density explanation (1 Dec 2026). No API calls.
Real swarms of the three validation sets and each set's registered model (S runs per real swarm).
 1. Lapse with the timing lag removed: agents whose record has ruled out every wrong candidate since at least the
    previous round ('settled'); share stating a wrong answer, with and without a visible wrong majority.
 2. Does the refutation of an early wrong majority get sent? Swarms where one wrong answer x is held by a majority
    at round 2 or 3: share where some agent holds at round 0 a record ruling out x; share where such a record has
    been cited by round 5; share ending on a wrong majority.
 3. All cells, real and model alike.
    python scripts/analysis/majority_checks.py 5          [BASE=real/ in the cloud copy]"""
import sys, os, json, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D

pr.set_version('ls-4')
S = int(sys.argv[1]); B = os.environ.get('BASE', '')
SETS = [('runs/learning/20261130-133646-swarms-validation3-ls-4', 'data/learning/validation3', 'runs/learning/ls4-choice-fit/params.json'),
        ('runs/learning_gpt/20261201-073326-swarms-validation3-ls-4', 'data/learning_gpt/validation3', 'runs/learning_gpt/gptline-choice-plain-fit/params.json'),
        ('runs/learning_gpt_r0/20261201-161410-swarms-validation3-ls-4', 'data/learning_gpt_r0/validation3', 'runs/learning_gpt/gptline-choice-r0-fit/params.json')]
rng = np.random.default_rng(5)


def alive(p, rec):
    a = np.ones(p.K, bool)
    for c in rec:
        if p.clues[c].kind == 'elim':
            a &= np.asarray(p.clues[c].lam) > 0
    return a


def analyse(p, adj, msgs, views, acc):
    A = np.array([[m['a'] for m in row] for row in msgs]); T, n = A.shape[0] - 1, A.shape[1]
    settled_prev = [False] * n
    for t in range(T + 1):
        for i in range(n):
            fz = alive(p, views[t][i]['record']); forced = fz.sum() == 1 and fz[p.truth]
            if t >= 1 and forced and settled_prev[i]:
                nb = np.flatnonzero(adj[i]); last = A[t - 1, nb]; wr = last[last != p.truth]
                maj = len(wr) and np.bincount(wr, minlength=p.K).max() / len(nb) > 0.5
                acc['lapse | wrong majority' if maj else 'lapse | none'].append(float(A[t, i] != p.truth))
            settled_prev[i] = forced
    xs = []
    for t in (2, 3):
        if t <= T:
            v, c = np.unique(A[t], return_counts=True); k = np.argmax(c)
            if c[k] > n / 2 and v[k] != p.truth:
                xs.append(int(v[k]))
    if not xs:
        return
    x = xs[0]
    refx = {c for c, cl in p.clues.items() if cl.kind == 'elim' and np.asarray(cl.lam)[x] == 0}
    held = any(refx & set(views[0][i]['record']) for i in range(n))
    sent = any(refx & set(msgs[t][i]['cites']) for t in range(min(T, 5) + 1) for i in range(n))
    v, c = np.unique(A[T], return_counts=True); k = np.argmax(c)
    acc['early wrong majority'].append(1.0)
    acc['  refutation held at round 0'].append(float(held))
    if held:
        acc['  refutation sent by round 5 (if held)'].append(float(sent))
    acc['  ends on a wrong majority'].append(float(c[k] > n / 2 and v[k] != p.truth))


res = collections.defaultdict(lambda: collections.defaultdict(list))
nsw = collections.Counter()
for run, data, par in SETS:
    params = D.load_params(Path(B + par))
    probs = P.load_problems(Path(B + data) / 'problems.json')
    jobs = {j['pid']: j for j in json.loads((Path(B + data) / 'jobs.json').read_text())}
    for sw in read_jsonl(Path(B + run) / 'swarms.jsonl'):
        p, j = probs[sw['pid']], jobs[sw['pid']]; T = len(sw['msgs']) - 1
        cell = sw['cell'].split('-', 1)[1]; nsw[cell] += 1
        analyse(p, np.array(j['adj']), sw['msgs'], sw['views'], res[(cell, 'real')])
        for _ in range(S):
            s = D.simulate(p, j['adj'], j['types'], params, T, j['arm'], rng, M=j.get('M'))
            analyse(p, np.array(j['adj']), s['msgs'], s['views'], res[(cell, 'model')])

keys = ['lapse | none', 'lapse | wrong majority', 'early wrong majority', '  refutation held at round 0',
        '  refutation sent by round 5 (if held)', '  ends on a wrong majority']
out = {}
for cell in sorted(nsw):
    print(f'\n== {cell} ({nsw[cell]} real swarms)')
    for k in keys:
        r, m = res[(cell, 'real')][k], res[(cell, 'model')][k]
        if k == 'early wrong majority':
            rv, mv = len(r) / nsw[cell], len(m) / (nsw[cell] * S)
            print(f'  {k:<42} real {rv:>5.2f} (n={len(r):>3})   model {mv:>5.2f}')
        else:
            rv = np.mean(r) if r else float('nan'); mv = np.mean(m) if m else float('nan')
            print(f'  {k:<42} real {rv:>5.3f} (n={len(r):>4})   model {mv:>5.3f} (n={len(m):>5})')
        out[f'{cell}|{k}'] = [float(rv), float(mv), len(r), len(m)]
Path(B + 'runs/learning_gpt_r0/majority-checks.json').write_text(json.dumps(out, indent=1))
