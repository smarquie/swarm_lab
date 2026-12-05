"""Every candidate model against every set of real swarms collected so far (topology paper, 7.9). No API calls.
Development comparison: all these swarms have been looked at, so nothing here is validation.

    python scripts/topology/eval_all_real.py NAME=PARAMS:VARIANT ... [--S 10] [--Sv 5] [--out FILE]

Sets: two validation sets of 5-10 agents (lean's seed 444, rho's seed 555); 16-agent swarms: the first check
(40: Qwen and mixed, complete graph) and the rho check (60: Qwen complete, Qwen degree 8, mixed complete, valid runs).
Measures: mean squared curve error over the 8 cells of each small set; for the 16-agent cells the share of swarms with
a wrong majority at round 20 and the Brier score of per-swarm predicted probabilities against the real outcomes."""
import sys, json, argparse, collections
import numpy as np
sys.path[:0] = ['.', 'scripts', 'scripts/topology']
from pathlib import Path
import eval_variants as E
import variant_forms as VF
import learning_diagnose as D
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import read_jsonl
from run_composition import simulate_phases

SMALL = {'val-444': ('runs/learning_gpt_lean/20261202-142904-swarms-validation3-ls-4', 'data/learning_gpt_lean/validation3'),
         'val-555': ('runs/learning_gpt_rho/20261204-065545-swarms-validation3-ls-4', 'data/learning_gpt_rho/validation3')}
BIG = [('check1', 'runs/topocheck/20261203-073943-swarms-pilot-ls-4', 'data/topocheck/pilot', None),
       ('check2', 'runs/learning_gpt_rho/20261203-210515-swarms-pilot-ls-4', 'data/learning_gpt_rho/pilot', {'K16-qwen16', 'D8-qwen16'}),
       ('check2', 'runs/learning_gpt_rho/20261204-081843-swarms-pilot-ls-4', 'data/learning_gpt_rho/pilot', {'K16-mixed'})]


def big(params, S, rng):
    res = collections.defaultdict(lambda: dict(real=[], p=[]))
    for name, run, data, only in BIG:
        probs = P.load_problems(Path(data) / 'problems.json')
        jobs = {j['key']: j for j in json.loads((Path(data) / 'jobs.json').read_text())}
        for sw in read_jsonl(Path(run) / 'swarms.jsonl'):
            j = jobs[sw['key']]
            if only and j['cell'] not in only:
                continue
            p = probs[sw['pid']]; T = 20
            A = np.array([[x['a'] for x in row] for row in sw['msgs']])
            real = E.summarise(A, p.truth, T)['stuck']
            ps = []
            for _ in range(S):
                s = simulate_phases(p, [(0, np.array(j['adj']))], j['types'], params, T, rng)
                Am = np.array([[x['a'] for x in row] for row in s['msgs']])
                ps.append(E.summarise(Am, p.truth, T)['stuck'])
            key = f"{name}:{j['cell']}"
            res[key]['real'].append(real); res[key]['p'].append(float(np.mean(ps)))
    out = {k: dict(n=len(v['real']), real=float(np.mean(v['real'])), model=float(np.mean(v['p'])),
                   brier=float(np.mean((np.array(v['p']) - np.array(v['real'])) ** 2))) for k, v in res.items()}
    allr = [x for v in res.values() for x in v['real']]; allp = [x for v in res.values() for x in v['p']]
    out['_brier_all'] = float(np.mean((np.array(allp) - np.array(allr)) ** 2))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('models', nargs='+')
    ap.add_argument('--S', type=int, default=10); ap.add_argument('--Sv', type=int, default=5); ap.add_argument('--out', required=True); ap.add_argument('--skip-big', action='store_true')
    a = ap.parse_args()
    q0 = {g: v['params']['q0'] for g, v in json.loads(E.Q0.read_text()).items()}
    results = {}
    for spec in a.models:
        name, rest = spec.split('='); path, var = (rest.split(':') + ['plain'])[:2]
        VF.apply(var)
        params = D.load_params(Path(path)); raw = json.loads(Path(path).read_text())
        for g in params:
            params[g].q0 = q0[g]
            params[g].rho = float(raw[g].get('rho', 0.0) or 0.0)
            params[g].K = float(raw[g]['K']) if raw[g].get('K') else None
        rng = np.random.default_rng(2026)
        r = dict(params=path, variant=var)
        for k, (run, data) in SMALL.items():
            v = E.validation3(params, a.Sv, rng, run=run, data=data)
            r[k] = v
        r['big'] = {'_brier_all': float('nan')} if a.skip_big else big(params, a.S, rng)
        results[name] = r
        print(f"{name:12s} small: val-444 {r['val-444']['_mean_curve_mse']:.4f}  val-555 {r['val-555']['_mean_curve_mse']:.4f}  "
              f"| 16 agents Brier {r['big']['_brier_all']:.3f}  " +
              '  '.join(f"{k.split(':')[1]}@{k.split(':')[0][-1]} {v['model']:.2f}/{v['real']:.2f}" for k, v in sorted(r['big'].items()) if not k.startswith('_')), flush=True)
    VF.reset()
    Path(a.out).write_text(json.dumps(results, indent=1, default=float))


if __name__ == '__main__':
    main()
