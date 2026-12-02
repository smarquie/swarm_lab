"""How do agents first come to state the true answer? Real swarms vs the registered model (1 Dec 2026). No API calls.

For each swarm, the FIRST agent(s) to state the truth (the discoverers) and, separately, every agent's first
statement of the truth. At that moment we record:
  open    number of rival candidates its own record does NOT yet eliminate (0 = logically forced)
  informed  its record makes the truth the unique Bayesian top (learning_diagnose.informed)
  copied  some neighbour stated the truth at the previous round
The model is simulated S times per real swarm on the same problem, network, seats and rounds.

    python scripts/analysis/discovery_anatomy.py gpt 10        # GPT line-up, registered gptline-choice
    python scripts/analysis/discovery_anatomy.py kimi 10       # Kimi line-up, registered ls4-choice
    python scripts/analysis/discovery_anatomy.py r0 10         # GPT line-up with the round-0 rule, gptline-choice-r0
Paths: run from the repository root; data under runs/ and data/ (set BASE=real/ in the cloud copy)."""
import sys, os, json, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D

pr.set_version('ls-4')
line, S = sys.argv[1], int(sys.argv[2])
B = os.environ.get('BASE', '')
if line == 'gpt':
    R, DD = Path(B + 'runs/learning_gpt'), Path(B + 'data/learning_gpt/validation3')
    params = D.load_params(R / 'gptline-choice-plain-fit' / 'params.json')
    run = R / '20261201-073326-swarms-validation3-ls-4'
elif line == 'r0':
    R, DD = Path(B + 'runs/learning_gpt_r0'), Path(B + 'data/learning_gpt_r0/validation3')
    params = D.load_params(Path(B + 'runs/learning_gpt/gptline-choice-r0-fit/params.json'))
    run = R / '20261201-161410-swarms-validation3-ls-4'
else:
    R, DD = Path(B + 'runs/learning'), Path(B + 'data/learning/validation3')
    params = D.load_params(R / 'ls4-choice-fit' / 'params.json')
    run = R / '20261130-133646-swarms-validation3-ls-4'
probs = P.load_problems(DD / 'problems.json')
jobs = {j['pid']: j for j in json.loads((DD / 'jobs.json').read_text())}
rng = np.random.default_rng(2026)


def open_rivals(p, record):
    alive = np.ones(p.K, bool)
    for c in record:
        if p.clues[c].kind == 'elim':
            alive &= np.asarray(p.clues[c].lam) > 0
    alive[p.truth] = False
    return int(alive.sum())


def anatomy(p, adj, msgs, views):
    A = np.array([[x['a'] for x in row] for row in msgs]); T, n = len(A) - 1, A.shape[1]
    first = {}
    for t in range(T + 1):
        for i in range(n):
            if i not in first and A[t, i] == p.truth:
                first[i] = t
    ev = []
    if not first:
        return ev, None
    t0 = min(first.values())
    for i, t in first.items():
        rec = views[t][i]['record']
        nb = [j for j in range(n) if adj[i][j]]
        copied = t > 0 and any(A[t - 1, j] == p.truth for j in nb)
        ev.append(dict(t=t, disc=(t == t0), open=open_rivals(p, rec), informed=bool(D.informed(p, rec)), copied=bool(copied)))
    return ev, t0


tab = collections.defaultdict(lambda: collections.defaultdict(list))
for sw in read_jsonl(run / 'swarms.jsonl'):
    p, j, c = probs[sw['pid']], jobs[sw['pid']], sw['cell']
    T = len(sw['msgs']) - 1
    for src, runs_ in (('real', [sw]), ('model', [D.simulate(p, j['adj'], j['types'], params, T, j['arm'], rng, M=j.get('M')) for _ in range(S)])):
        for s in runs_:
            ev, t0 = anatomy(p, j['adj'], s['msgs'], s['views'])
            tab[src]['swarm found truth'].append(t0 is not None)
            A0 = [x['a'] for x in s['msgs'][0]]
            tab[src]['round 0: distinct answers per swarm'].append(len(set(A0)))
            tab[src]['round 0: agent states its own Bayesian top'].extend(
                [float(np.argmax(D.posterior(p, s['views'][0][i]['record'])) == a) for i, a in enumerate(A0)])
            tab[src]['round 0: agent states the truth'].extend([float(a == p.truth) for a in A0])
            tab[src]['truth stated at round 0'].append(t0 == 0)
            if t0 is not None:
                tab[src]['round of first statement'].append(t0)
            for e in ev:
                k = 'discoverer' if e['disc'] else 'later adopter'
                tab[src][k + ': rivals still open'].append(e['open'])
                tab[src][k + ': logically forced (0 open)'].append(e['open'] == 0)
                tab[src][k + ': informed'].append(e['informed'])
                tab[src][k + ': neighbour said it last round'].append(e['copied'])

keys = ['swarm found truth', 'truth stated at round 0', 'round 0: distinct answers per swarm',
        'round 0: agent states its own Bayesian top', 'round 0: agent states the truth', 'round of first statement',
        'discoverer: rivals still open', 'discoverer: logically forced (0 open)', 'discoverer: informed',
        'discoverer: neighbour said it last round',
        'later adopter: rivals still open', 'later adopter: logically forced (0 open)', 'later adopter: informed',
        'later adopter: neighbour said it last round']
print(f'== {line} line-up, validation set, {S} model runs per real swarm')
print(f"{'':<46}{'real':>8}{'model':>8}")
out = {}
for k in keys:
    r, m = np.mean(tab['real'][k]), np.mean(tab['model'][k])
    out[k] = [float(r), float(m), len(tab['real'][k]), len(tab['model'][k])]
    print(f'{k:<46}{r:>8.2f}{m:>8.2f}')
for src in ('real', 'model'):
    h = collections.Counter(tab[src]['discoverer: rivals still open'])
    tot = sum(h.values())
    print(f'{src:>5} discoverers by rivals open: ' + '  '.join(f'{k}:{h[k] / tot:.2f}' for k in sorted(h)))
Path(R / f'discovery-anatomy-{line}.json').write_text(json.dumps(out, indent=1))
