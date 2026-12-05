"""Saturating model gptline-sat (4 Dec 2026): paths point to runs/learning_gpt_sat and its fresh validation set.
MODEL sat uses the registered parameters with the saturating form applied (sat_model.activate); MODEL lean simulates the
lean-r0 model on the same swarms for comparison (criteria 2-3 and the curve error only; 1, 4, 5 need its validation).
Pre-stated skeleton criteria on validation3 (learning.yaml validation.criteria), for one registered model.
Criteria 1, 4, 5 are read from the validate output; 2 and 3 need the final all-correct share and the share of agents
informed at round 8, which are simulated here for the model (S runs per real problem, same network, seats, rounds).
Usage: python scripts/analysis/validation_criteria.py MODEL S        (MODEL in core, choice, full)"""
import sys, json, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.path.insert(0, 'scripts/topology')
from pathlib import Path
from scipy.stats import spearmanr
from swarm_lab.learning import problems as P, protocol as pr
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D
pr.set_version('ls-4')
m, S = sys.argv[1], int(sys.argv[2])
R = Path('real/runs/learning_gpt_sat')
import sat_model as RM
if m == 'sat':
    RM.activate(); params = RM.load_params_rho(Path('real/runs/learning_gpt_sat/sat-fit/params.json'))
else:
    params = D.load_params(Path('real/runs/learning_gpt/lean-r0-fit/params.json'))
probs = P.load_problems('real/data/learning_gpt_sat/validation3/problems.json')
jobs = {j['pid']: j for j in json.loads(Path('real/data/learning_gpt_sat/validation3/jobs.json').read_text())}
rng = np.random.default_rng(2026)
real = collections.defaultdict(lambda: collections.defaultdict(list))
mod = collections.defaultdict(lambda: collections.defaultdict(list))
for sw in read_jsonl(R / '20261204-134904-swarms-validation3-ls-4' / 'swarms.jsonl'):
    p = probs[sw['pid']]; j = jobs[sw['pid']]; c = sw['cell']
    A = np.array([[x['a'] for x in row] for row in sw['msgs']]); T = len(A) - 1
    real[c]['all correct at end'].append(float((A[T] == p.truth).all()))
    real[c]['informed at round 8'].append(float(np.mean([D.informed(p, v['record']) for v in sw['views'][8]])))
    for _ in range(S):
        s = D.simulate(p, j['adj'], j['types'], params, T, j['arm'], rng, M=j.get('M'))
        Am = np.array([[x['a'] for x in row] for row in s['msgs']])
        mod[c]['all correct at end'].append(float((Am[T] == p.truth).all()))
        mod[c]['informed at round 8'].append(float(np.mean([D.informed(p, v['record']) for v in s['views'][8]])))
        mod[c]['curve'].append((Am == p.truth).mean(1))
    real[c]['curve'].append((A == p.truth).mean(1))
cells = ['v3-ring5', 'v3-star5', 'v3-mixed6', 'v3-ring8', 'v3-circ8_4', 'v3-complete8', 'v3-ring10', 'v3-ring5-deep']
V = {x['cell']: x for x in json.loads((R / 'validation-gptline-sat.json').read_text())['cells']}
MSE = {c: float(np.mean((np.mean(real[c]['curve'], 0) - np.mean(mod[c]['curve'], 0)) ** 2)) for c in real}
print('mean squared curve error by cell:', {c: round(v, 4) for c, v in MSE.items()}, 'mean %.4f' % np.mean(list(MSE.values())))
out = dict(model=m, sims=S, cells={}, curve_mse=MSE)
print(f'== {m} ({S} simulated runs per real swarm)')
print(f"{'cell':<15}{'n':>3}  {'all correct real/model':>24}  {'informed r8 real/model':>24}  {'log model / best rival':>24}  {'curve model / best rival':>26}  R3")
c1 = c4 = c5 = 0
for c in cells:
    v = V[c]; ls = v['rule1']['log_scores']; ce = v['rule2']['curve_error']
    br_ls = max(val for k, val in ls.items() if k != 'model')
    br_ce = min(val for k, val in ce.items() if k != 'model')
    ok1 = all(ls['model'] > val for k, val in ls.items() if k != 'model')
    ok4 = ce['model'] <= br_ce + 0.02
    ok5 = v['rule3']['passed']
    c1 += ok1; c4 += ok4; c5 += ok5
    ra, ma = np.mean(real[c]['all correct at end']), np.mean(mod[c]['all correct at end'])
    ri, mi = np.mean(real[c]['informed at round 8']), np.mean(mod[c]['informed at round 8'])
    out['cells'][c] = dict(n=len(real[c]['all correct at end']), all_correct=[ra, ma], informed8=[ri, mi], log=[ls['model'], br_ls],
                           curve=[ce['model'], br_ce, min(ce, key=lambda k: 9 if k == 'model' else ce[k])], c1=ok1, c4=ok4, c5=ok5)
    print(f"{c:<15}{len(real[c]['all correct at end']):>3}  {ra:>11.2f} / {ma:<10.2f}  {ri:>11.2f} / {mi:<10.2f}  {ls['model']:>11.3f} / {br_ls:<10.3f}  {ce['model']:>11.3f} / {br_ce:.3f} ({min(ce, key=lambda k: 9 if k == 'model' else ce[k])})  {'y' if ok5 else 'n'}")
r2a = spearmanr([out['cells'][c]['all_correct'][0] for c in cells], [out['cells'][c]['all_correct'][1] for c in cells])[0]
r2i = spearmanr([out['cells'][c]['informed8'][0] for c in cells], [out['cells'][c]['informed8'][1] for c in cells])[0]
dens = ['v3-ring8', 'v3-circ8_4', 'v3-complete8']
sg = lambda x: np.sign(np.round(x, 3))
signs = []
for key in ('all_correct', 'informed8'):
    for a, b in ((dens[0], dens[1]), (dens[1], dens[2]), (dens[0], dens[2])):
        dr = out['cells'][b][key][0] - out['cells'][a][key][0]; dm = out['cells'][b][key][1] - out['cells'][a][key][1]
        signs.append((key, a[3:], b[3:], round(dr, 2), round(dm, 2), bool(sg(dr) == sg(dm))))
print('\nCriterion 1 (log score beats every rival, every cell):', f'{c1}/8', 'PASS' if c1 == 8 else 'FAIL')
print('Criterion 2 (rank correlation >= 0.7): all correct %.2f, informed r8 %.2f' % (r2a, r2i), 'PASS' if min(r2a, r2i) >= 0.7 else 'FAIL')
print('Criterion 3 (density signs):')
for s in signs:
    print('   ', s)
print('   ', 'PASS' if all(s[-1] for s in signs) else f"{sum(s[-1] for s in signs)}/{len(signs)} signs agree")
print('Criterion 4 (curve within 0.02 of best rival, >= 6/8):', f'{c4}/8', 'PASS' if c4 >= 6 else 'FAIL')
print('Criterion 5 (discovery rates in 95% interval, >= 5/8):', f'{c5}/8', 'PASS' if c5 >= 5 else 'FAIL')
out.update(rank_all_correct=r2a, rank_informed8=r2i, density=signs, c1=c1, c4=c4, c5=c5)
Path(R / f'criteria-gptline-sat-{m}.json').write_text(json.dumps(out, indent=1, default=float))
