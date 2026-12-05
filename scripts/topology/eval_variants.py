"""Compare model variants against real swarms (topology paper, section 7.5). No API calls.

    python scripts/topology/eval_variants.py NAME=PARAMS[:VARIANT] ... [--S 20] [--Sv 5]

For each named parameter file (VARIANT plain or share, as in variant_fit.py):
  (a) the 40 real 16-agent swarms of the topology check: wrong majority and all correct at round 20, wrong
      unanimity at some round, and the share of agents correct at the end among swarms that passed through it;
  (b) the 240 real swarms of the fourth validation set (5 to 10 agents): mean squared error of the share of
      correct agents by round, per cell, and the share of swarms all correct at the end.
q0 (the round-0 rule) is taken from the lean-r0 fit for every variant."""
import sys, json, argparse, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.path.insert(0, 'scripts/topology')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr, model as mA
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D
import variant_forms as VF
from run_composition import simulate_phases

pr.set_version('ls-4')
TC_RUN = Path('runs/topocheck/20261203-073943-swarms-pilot-ls-4')
TC_DATA = Path('data/topocheck/pilot')
V3_RUN = Path('runs/learning_gpt_lean/20261202-142904-swarms-validation3-ls-4')
V3_DATA = Path('data/learning_gpt_lean/validation3')
Q0 = Path('runs/learning_gpt/lean-r0-fit/params.json')


def summarise(A, truth, T):
    last = A[T]
    v, c = np.unique(last, return_counts=True); k = int(np.argmax(c))
    wu = any(len(set(A[t])) == 1 and A[t, 0] != truth for t in range(1, T + 1))
    return dict(stuck=float(c[k] > len(last) / 2 and v[k] != truth), cc=float((last == truth).all()),
                wu=float(wu), acc=float((last == truth).mean()))


def topocheck(params, S, rng, real=False, run=None, data=None, only=None):
    run, data = Path(run or TC_RUN), Path(data or TC_DATA)
    probs = P.load_problems(data / 'problems.json')
    jobs = {j['key']: j for j in json.loads((data / 'jobs.json').read_text())}
    out = collections.defaultdict(list)
    for sw in read_jsonl(run / 'swarms.jsonl'):
        if only and jobs[sw['key']]['cell'] not in only:
            continue
        j = jobs[sw['key']]; p = probs[sw['pid']]
        if real:
            A = np.array([[x['a'] for x in row] for row in sw['msgs']])
            out[j['cell']].append(summarise(A, p.truth, 20))
            continue
        for _ in range(S):
            s = simulate_phases(p, [(0, np.array(j['adj']))], j['types'], params, 20, rng)
            A = np.array([[x['a'] for x in row] for row in s['msgs']])
            out[j['cell']].append(summarise(A, p.truth, 20))
    res = {}
    for c, xs in out.items():
        rec = [x['acc'] for x in xs if x['wu']]
        res[c] = dict(stuck=np.mean([x['stuck'] for x in xs]), cc=np.mean([x['cc'] for x in xs]),
                      wu=np.mean([x['wu'] for x in xs]), acc_after_wu=float(np.mean(rec)) if rec else None)
    return res


def validation3(params, S, rng, run=None, data=None):
    run, data = Path(run or V3_RUN), Path(data or V3_DATA)
    probs = P.load_problems(data / 'problems.json')
    jobs = {j['key']: j for j in json.loads((data / 'jobs.json').read_text())}
    real = collections.defaultdict(list); mod = collections.defaultdict(list)
    rcc = collections.defaultdict(list); mcc = collections.defaultdict(list)
    for sw in read_jsonl(run / 'swarms.jsonl'):
        j = jobs[sw['key']]; p = probs[sw['pid']]; c = sw['cell']
        A = np.array([[x['a'] for x in row] for row in sw['msgs']]); T = len(A) - 1
        real[c].append((A == p.truth).mean(1)); rcc[c].append(float((A[T] == p.truth).all()))
        for _ in range(S):
            s = D.simulate(p, j['adj'], j['types'], params, T, j['arm'], rng, M=j.get('M'))
            Am = np.array([[x['a'] for x in row] for row in s['msgs']])
            mod[c].append((Am == p.truth).mean(1)); mcc[c].append(float((Am[T] == p.truth).all()))
    out = {}
    for c in sorted(real):
        r = np.mean(real[c], 0); m = np.mean(mod[c], 0)
        out[c] = dict(curve_mse=float(np.mean((r - m) ** 2)), real_cc=float(np.mean(rcc[c])), model_cc=float(np.mean(mcc[c])))
    out['_mean_curve_mse'] = float(np.mean([v['curve_mse'] for k, v in out.items() if not k.startswith('_')]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('models', nargs='+')
    ap.add_argument('--S', type=int, default=20); ap.add_argument('--Sv', type=int, default=5)
    ap.add_argument('--out', default='/tmp/variants/eval.json')
    a = ap.parse_args()
    q0 = {g: v['params']['q0'] for g, v in json.loads(Q0.read_text()).items()}
    results = {'real': {'topocheck': topocheck(None, 0, None, real=True)}}
    for spec in a.models:
        name, rest = spec.split('=')
        path, var = (rest.split(':') + ['plain'])[:2]
        VF.apply(var)
        params = D.load_params(Path(path))
        raw = json.loads(Path(path).read_text())
        for g in params:
            params[g].q0 = q0[g]
            if 'rho' in raw[g]:
                params[g].rho = float(raw[g]['rho'])
            if raw[g].get('K'):
                params[g].K = float(raw[g]['K'])
        rng = np.random.default_rng(2026)
        results[name] = dict(params=path, variant=var, topocheck=topocheck(params, a.S, rng),
                             validation3=validation3(params, a.Sv, rng))
        print(name, json.dumps(results[name]['topocheck'], default=float))
        print(name, 'validation3 mean curve MSE %.4f' % results[name]['validation3']['_mean_curve_mse'], flush=True)
    VF.reset()
    Path(a.out).write_text(json.dumps(results, indent=1, default=float))
    print('real', json.dumps(results['real']['topocheck'], default=float))


if __name__ == '__main__':
    main()
