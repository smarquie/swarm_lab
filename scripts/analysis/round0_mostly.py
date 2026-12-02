"""'Mostly the top' at round 0 (1 Dec 2026). Development check, no API calls, registered code untouched.

Rule: at round 0 an agent of type g names the top candidate of its own belief with probability q_g (ties broken at
random); otherwise it answers as the model does now, conditioned on not naming the top. Its clue (and report) are
the model's, given that answer (exact conditional sampling: the model's decision is redrawn until its answer
matches). From round 1 on, nothing changes. q_g is measured on Stage 1 (single agents alone with their clues): the
share of real replies naming the top of the fitted belief.
Compared on the development swarms of the GPT line-up (pilot, training-m1, training-m1b), S model runs per swarm:
real, current model, mostly-top model.
    python scripts/analysis/round0_mostly.py 10            [BASE=real/ in the cloud copy]"""
import sys, os, json, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr, model as mA
from swarm_lab.learning.runner import read_jsonl
from swarm_lab.learning.swarm import Swarm
import learning_diagnose as D

pr.set_version('ls-4')
S = int(sys.argv[1]); B = os.environ.get('BASE', '')
TOP_WITH_OFFSET = False   # the top is that of the agent's evidence-based belief
VARIANTS = (('model now', False, True), ('no offset', False, False), ('mostly top', True, True))
G = Path(B + 'runs/learning_gpt'); DG = Path(B + 'data/learning_gpt')
params = D.load_params(G / 'gptline-choice-plain-fit' / 'params.json')

# ---- q_g from Stage 1 ----------------------------------------------------------------------------------------------
p1 = P.load_problems(Path(B + 'data/learning/stage1n/problems.json'))
cnt = collections.defaultdict(list)
for run in (Path(B + 'runs/learning/20261130-080135-stage1n-ls-4'), G / '20261130-182627-stage1n-ls-4'):
    for r in read_jsonl(run / 'trials.jsonl'):
        g = r['type']
        if g in params and r.get('a') is not None:
            p = p1[r['pid']]
            bel = mA.belief(mA.features(p, r['view']), params[g], params[g].degree_norm)
            top = np.flatnonzero(bel >= bel.max() - 1e-12)
            cnt[g].append(float(r['a'] in top))
q = {g: float(np.mean(v)) for g, v in cnt.items()}
print('q (Stage 1, share naming own belief top):', {g: round(v, 2) for g, v in q.items()})


def act0(rng, p, view, th, off, qg):
    bel = mA.belief(mA.features(p, view), th, th.degree_norm, off if TOP_WITH_OFFSET else None)
    top = np.flatnonzero(bel >= bel.max() - 1e-12)
    want_top = rng.random() < qg
    target = int(rng.choice(top)) if want_top else None
    for _ in range(400):
        d = mA.act(rng, p, view, th, offset=off)
        if (want_top and d.a == target) or (not want_top and d.a not in top):
            return d
    return d


def simulate(p, adj, types, T, arm, rng, M, mostly, use_off=True):
    sw = Swarm(p, adj, arm, rng=rng, M=M)
    off = {g: rng.normal(0.0, params[g].sigma, p.K) if (params[g].sigma and use_off) else None for g in sorted(set(types))}
    for t in range(T + 1):
        vs = [sw.view(i) for i in range(sw.N)]
        ds = []
        for i in range(sw.N):
            g = types[i]
            d = act0(rng, p, vs[i], params[g], off[g], q[g]) if (mostly and t == 0) else \
                mA.act(rng, p, vs[i], params[g], offset=off[g])
            ds.append(dict(a=d.a, cites=d.cites, report=d.report))
        sw.commit(ds)
    return sw.msgs


def stats(p, msgs):
    A = np.array([[x['a'] for x in row] for row in msgs]); T = len(A) - 1
    in0 = bool((A[0] == p.truth).any()); later = bool((A[1:] == p.truth).any())
    return dict(distinct0=len(set(A[0])), truth0=float(in0), discovery=float((not in0) and later),
                collective=float((not in0) and (A[T] == p.truth).mean() > 0.5),
                complete=float((not in0) and (A[T] == p.truth).all()),
                curve=(A == p.truth).mean(1))


rng = np.random.default_rng(31)
res = collections.defaultdict(lambda: collections.defaultdict(list))
for folder, run in (('pilot', '20261130-183821-swarms-pilot-ls-4'), ('training-m1', '20261130-182911-swarms-training-m1-ls-4'),
                    ('training-m1b', '20261130-183219-swarms-training-m1b-ls-4')):
    probs = P.load_problems(DG / folder / 'problems.json')
    jobs = {j['pid']: j for j in json.loads((DG / folder / 'jobs.json').read_text())}
    for sw in read_jsonl(G / run / 'swarms.jsonl'):
        p, j, c = probs[sw['pid']], jobs[sw['pid']], sw['cell']
        T = len(sw['msgs']) - 1
        res[c]['real'].append(stats(p, sw['msgs']))
        for lab, mostly, uo in VARIANTS:
            for _ in range(S):
                res[c][lab].append(stats(p, simulate(p, j['adj'], j['types'], T, j['arm'], rng, j.get('M'), mostly, uo)))

keys = ['distinct0', 'truth0', 'discovery', 'collective', 'complete']
out = dict(q=q, cells={})
print(f"\n{'cell':<24}{'':<12}" + ''.join(f'{k:>11}' for k in keys) + f"{'curve err':>11}")
tot = collections.defaultdict(lambda: collections.defaultdict(list))
for c in sorted(res):
    rc = np.mean([s['curve'] for s in res[c]['real']], 0)
    out['cells'][c] = {}
    for lab in ('real',) + tuple(v[0] for v in VARIANTS):
        v = {k: float(np.mean([s[k] for s in res[c][lab]])) for k in keys}
        mc = np.mean([s['curve'] for s in res[c][lab]], 0)
        v['curve_err'] = float(np.mean(np.abs(mc - rc))) if lab != 'real' else 0.0
        out['cells'][c][lab] = v
        for k in keys + ['curve_err']:
            tot[lab][k].append(v[k])
        print(f"{c if lab == 'real' else '':<24}{lab:<12}" + ''.join(f'{v[k]:>11.2f}' for k in keys) +
              (f"{v['curve_err']:>11.3f}" if lab != 'real' else ''))
print(f"\n{'mean over cells':<24}")
for lab in ('real',) + tuple(v[0] for v in VARIANTS):
    print(f"{'':<24}{lab:<12}" + ''.join(f'{np.mean(tot[lab][k]):>11.2f}' for k in keys) +
          (f"{np.mean(tot[lab]['curve_err']):>11.3f}" if lab != 'real' else ''))
Path(G / 'round0-mostly-dev.json').write_text(json.dumps(out, indent=1))
