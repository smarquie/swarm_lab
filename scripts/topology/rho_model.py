"""The neighbour-scaling model 'gptline-rho': fresh 16-agent design, registration, validation, evaluation.
Topology paper, section 7.6. Steps 1, 2, 4 and 5 make no API calls; the swarms (step 3) are paid.

  1. python scripts/topology/rho_model.py design      16-agent design data/learning_gpt_rho/pilot + model predictions
  2. python scripts/topology/rho_model.py register    registration runs/learning_gpt_rho/registrations/gptline-rho.json
  3. (paid) python scripts/learning.py --config learning_gpt_rho.yaml swarms --set validation3
            python scripts/learning.py --config learning_gpt_rho.yaml swarms --set pilot
  4. python scripts/topology/rho_model.py validate --swarms RUN_DIR      official validation (criteria C1-C5)
  5. python scripts/topology/rho_model.py check16 --swarms RUN_DIR       16-agent rules R1-R2

The model is the 10-parameter lean model with, for each type, the testimony terms and the disagreement count divided
by n^rho (n = neighbours whose answers the agent sees); rho and q0 are read from the parameter file. The change is
applied in memory by scripts/topology/variant_fit.py ('scale'); both scripts are hashed in the registration."""
import sys, json, hashlib, argparse, importlib.util, multiprocessing as mp
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'scripts/topology'))
import variant_fit as VF
from swarm_lab.learning import problems as P, protocol as pr, runner as R, validate as V, model as mA
import learning_diagnose as D

CONFIG = ROOT / 'learning_gpt_rho.yaml'
PARAMS = ROOT / 'runs/learning_gpt_rho/rho-fit/params.json'
LEAN = ROOT / 'runs/learning_gpt/lean-r0-fit/params.json'
DATA16 = ROOT / 'data/learning_gpt_rho/pilot'
PRED16 = ROOT / 'runs/learning_gpt_rho/predictions16.json'
REG = ROOT / 'runs/learning_gpt_rho/registrations/gptline-rho.json'
T16, N16, NPROB16, REPS = 20, 16, 20, 40
CELLS16 = ['K16-qwen16', 'K16-mixed', 'D8-qwen16']
TYPES = ['deepseek', 'qwen', 'glm', 'gpt']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_LOAD = R.load_params


def load_params_rho(path):
    params = _LOAD(path)
    raw = json.loads(Path(path).read_text())
    for g in params:
        params[g].rho = float(raw[g].get('rho', 0.0))
    return params


def activate():
    """The neighbour-scaling form, for every path through the model (simulation, one-step probabilities)."""
    VF.apply('scale')
    R.load_params = load_params_rho
    D.load_params = load_params_rho


def learning_module():
    spec = importlib.util.spec_from_file_location('learning_cli', ROOT / 'scripts/learning.py')
    L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
    return L


# ---- 16-agent design and predictions ------------------------------------------------------------------------------

def adj16(cell):
    import networkx as nx
    from swarm_lab.topology.families import circulant
    return nx.to_numpy_array(circulant(N16, 15 if cell.startswith('K16') else 8), nodelist=range(N16), dtype=int).tolist()


def types16(cell, j):
    if cell.endswith('mixed'):
        return [TYPES[(s + j) % 4] for s in range(N16)]
    return ['qwen'] * N16


def summarise(A, truth, T):
    last = A[T]
    v, c = np.unique(last, return_counts=True); k = int(np.argmax(c))
    return dict(stuck=bool(c[k] > len(last) / 2 and v[k] != truth),
                wrong_unanimity=bool(any(len(set(A[t])) == 1 and A[t, 0] != truth for t in range(1, T + 1))),
                all_correct=bool((last == truth).all()), final_acc=float((last == truth).mean()))


def _predict(args):
    job, p, which = args
    from run_composition import simulate_phases
    pr.set_version('ls-4')
    activate()
    params = load_params_rho(PARAMS if which == 'rho' else LEAN)
    rng = np.random.default_rng([job['seed'], 0 if which == 'rho' else 1])
    out = []
    for _ in range(REPS):
        s = simulate_phases(p, [(0, np.array(job['adj']))], job['types'], params, T16, rng)
        A = np.array([[x['a'] for x in row] for row in s['msgs']])
        out.append(summarise(A, p.truth, T16))
    return which, job['key'], out


def cmd_design(a):
    if (DATA16 / 'jobs.json').exists() or PRED16.exists():
        sys.exit(f'{DATA16} or {PRED16} exists: designs and predictions are never regenerated')
    rng = np.random.default_rng(2027)
    probs = [P.generate(rng, K=int(rng.choice([6, 7])), N=N16, depth=int(rng.choice([2, 3])), pid=f'rho16-{j:03d}')
             for j in range(NPROB16)]
    jobs = []
    for ci, cell in enumerate(CELLS16):
        for j, p in enumerate(probs):
            jobs.append(dict(key=f'rho16-{cell}-{j:03d}', pid=p.pid, cell=cell, network=cell.split('-')[0],
                             adj=adj16(cell), types=types16(cell, j), T=T16, arm='full', M=1,
                             seed=int(np.random.default_rng([31, ci, j]).integers(2 ** 31))))
    DATA16.mkdir(parents=True, exist_ok=True)
    P.save_problems(DATA16 / 'problems.json', probs)
    (DATA16 / 'jobs.json').write_text(json.dumps(jobs))
    pmap = {p.pid: p for p in probs}
    with mp.Pool(a.workers) as pool:
        res = pool.map(_predict, [(jb, pmap[jb['pid']], w) for w in ('rho', 'lean') for jb in jobs])
    per = {'rho': {}, 'lean': {}}
    for w, k, o in res:
        per[w][k] = o
    pred = {}
    for w in ('rho', 'lean'):
        pred[w] = {}
        for cell in CELLS16:
            keys = [jb['key'] for jb in jobs if jb['cell'] == cell]
            cp = {}
            for m in ('stuck', 'wrong_unanimity', 'all_correct', 'final_acc'):
                draws = [float(np.mean([per[w][k][r][m] for k in keys])) for r in range(REPS)]
                cp[m] = dict(mean=float(np.mean(draws)), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)))
            cp['p_stuck_by_job'] = {k: float(np.mean([x['stuck'] for x in per[w][k]])) for k in keys}
            pred[w][cell] = cp
    PRED16.parent.mkdir(parents=True, exist_ok=True)
    PRED16.write_text(json.dumps(dict(T=T16, reps=REPS, cells=CELLS16, predictions=pred), indent=1))
    for cell in CELLS16:
        r_, l_ = pred['rho'][cell]['stuck'], pred['lean'][cell]['stuck']
        print(f"{cell:12s} wrong majority at {T16}: rho {r_['mean']:.2f} [{r_['lo']:.2f}, {r_['hi']:.2f}]   lean {l_['mean']:.2f} [{l_['lo']:.2f}, {l_['hi']:.2f}]")
    print(f'wrote {DATA16} and {PRED16}')


# ---- registration, validation, 16-agent evaluation ----------------------------------------------------------------

def cmd_register(a):
    L = learning_module()
    c = L.cfg_of(argparse.Namespace(config=str(CONFIG)))
    vf = L.ddir(c, L.vfolder(c))
    files = sorted((ROOT / 'swarm_lab' / 'learning').glob('*.py')) + [
        ROOT / 'scripts/learning.py', CONFIG, PARAMS, vf / 'problems.json', vf / 'jobs.json',
        ROOT / 'scripts/topology/variant_fit.py', ROOT / 'scripts/topology/rho_model.py',
        ROOT / 'scripts/topology/run_composition.py', DATA16 / 'problems.json', DATA16 / 'jobs.json', PRED16]
    V.register(REG, [str(f) for f in files], dict(
        name='gptline-rho', params=str(PARAMS), prompt_version=pr.PROMPT_VERSION,
        sims_per_problem=c['validation']['sims_per_problem'], bootstrap=c['validation']['bootstrap'],
        rule3_interval=c['validation'].get('rule3_interval', 0.95), cells=c['validation']['cells'],
        validation_folder=L.vfolder(c),
        model='lean 10-parameter model + neighbour-scaling exponent rho per type (variant_fit.py scale)',
        rules=dict(validation3='criteria C1-C5 as for gptline-lean-r0 (scripts/analysis/validation_criteria_*.py), '
                               'and mean curve error over the 8 cells below that of gptline-lean-r0 on the same swarms',
                   R1='16-agent cells: each real share of swarms with a wrong majority at round 20 lies in the rho '
                      'model 95% predictive interval (predictions16.json)',
                   R2='16-agent cells: over the 60 swarms, the Brier score of the per-swarm probability of a wrong '
                      'majority is lower under rho than under lean')))
    print(f'registered {REG}')


def cmd_validate(a):
    activate()
    L = learning_module()
    sys.argv = ['learning.py', '--config', str(CONFIG), 'validate', '--registration', str(REG), '--swarms'] + a.swarms
    L.main()


def cmd_check16(a):
    reg = V.verify(REG)
    pred = json.loads(PRED16.read_text())
    jobs = {j['key']: j for j in json.loads((DATA16 / 'jobs.json').read_text())}
    probs = P.load_problems(DATA16 / 'problems.json')
    real = {}
    for rd in a.swarms:
        for line in open(Path(rd) / 'swarms.jsonl'):
            r = json.loads(line)
            if r['key'] in jobs:
                A = np.array([[m['a'] for m in row] for row in r['msgs']])
                real[r['key']] = summarise(A, probs[r['pid']].truth, T16)
    out = dict(registration=str(REG), runs=a.swarms, cells={})
    brier = {'rho': [], 'lean': []}
    for cell in CELLS16:
        keys = [k for k, j in jobs.items() if j['cell'] == cell and k in real]
        if not keys:
            continue
        share = float(np.mean([real[k]['stuck'] for k in keys]))
        pr_ = pred['predictions']['rho'][cell]['stuck']
        for w in ('rho', 'lean'):
            brier[w] += [(pred['predictions'][w][cell]['p_stuck_by_job'][k] - real[k]['stuck']) ** 2 for k in keys]
        out['cells'][cell] = dict(n=len(keys), real_wrong_majority=share,
                                  real_wrong_unanimity=float(np.mean([real[k]['wrong_unanimity'] for k in keys])),
                                  real_all_correct=float(np.mean([real[k]['all_correct'] for k in keys])),
                                  rho=pred['predictions']['rho'][cell]['stuck'], lean=pred['predictions']['lean'][cell]['stuck'],
                                  R1=bool(pr_['lo'] - 1e-9 <= share <= pr_['hi'] + 1e-9))
    out['brier'] = {w: float(np.mean(v)) for w, v in brier.items() if v}
    out['R1'] = all(c['R1'] for c in out['cells'].values())
    out['R2'] = out['brier'].get('rho', 1) < out['brier'].get('lean', 0)
    fn = Path(a.swarms[0]) / 'check16-gptline-rho.json'
    if fn.exists():
        sys.exit(f'{fn} exists: results are never overwritten')
    fn.write_text(json.dumps(out, indent=1))
    for cell, c in out['cells'].items():
        print(f"{cell:12s} n={c['n']}  real wrong majority {c['real_wrong_majority']:.2f}  rho {c['rho']['mean']:.2f} "
              f"[{c['rho']['lo']:.2f}, {c['rho']['hi']:.2f}]  lean {c['lean']['mean']:.2f}  R1 {c['R1']}")
    print('Brier', out['brier'], '| R1', out['R1'], 'R2', out['R2'])
    print(f'wrote {fn}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('design'); s.add_argument('--workers', type=int, default=2); s.set_defaults(f=cmd_design)
    s = sub.add_parser('register'); s.set_defaults(f=cmd_register)
    s = sub.add_parser('validate'); s.add_argument('--swarms', nargs='+', required=True); s.set_defaults(f=cmd_validate)
    s = sub.add_parser('check16'); s.add_argument('--swarms', nargs='+', required=True); s.set_defaults(f=cmd_check16)
    a = ap.parse_args()
    pr.set_version('ls-4')
    a.f(a)


if __name__ == '__main__':
    main()
