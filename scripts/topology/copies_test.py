"""Real-swarm test of redundancy: do mixed 16-agent swarms fail less when every decisive record is held by two agents?

Hypothesis (topology paper, sections 5.7 and 7.4): real mixed 16-agent swarms end on a wrong majority mostly because a
single holder (usually a GPT agent) never sends a decisive record; giving each record to a second agent removes most of
these failures, whatever the density of the network.

  1. python scripts/topology/copies_test.py design      problems, jobs and model predictions (no API calls)
  2. python scripts/topology/copies_test.py register    registration (hashes every file the test depends on)
  3. (paid) python scripts/provider_check.py
            python scripts/learning.py --config learning_gpt_copies.yaml swarms --set pilot
  4. python scripts/topology/copies_test.py evaluate --swarms RUN_DIR

Design: 30 new problems for 16 agents (K = 6 or 7, 2 or 3 holders, each record held by one agent), mixed line-up
(DeepSeek, Qwen, GLM, GPT rotating over seats), T = 20 rounds, four cells:
  K16-c1  complete network, one copy of each record        K16-c2  complete network, two copies
  D8-c1   8-regular circulant, one copy                    D8-c2   8-regular circulant, two copies
The c2 problem is the c1 problem with each holder's block of records also given to one agent that held none (drawn at
random, the same draw in both networks). Problems, seats, LLM types and seeds are otherwise identical across cells, so
every comparison is paired by problem. 120 swarms.

Model predictions (filed with the registration, 50 runs per swarm): the final model (gptline-sat), and the same model
with the four GPT seats silent (they never send a record they were dealt; they still relay), as in section 5.7."""
import sys, json, argparse, importlib.util, multiprocessing as mp, copy
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'scripts/topology')]
from swarm_lab.learning import problems as P, protocol as pr, validate as V
from swarm_lab.topology import propagation as PG

CONFIG = ROOT / 'learning_gpt_copies.yaml'
PARAMS = ROOT / 'runs/learning_gpt_sat/sat-fit/params.json'
DATA = ROOT / 'data/learning_gpt_copies/pilot'
PRED = ROOT / 'runs/learning_gpt_copies/predictions.json'
REG = ROOT / 'runs/learning_gpt_copies/registrations/copies-test.json'
T, N, NPROB, REPS = 20, 16, 30, 50
CELLS = ['K16-c1', 'K16-c2', 'D8-c1', 'D8-c2']
TYPES = ['deepseek', 'qwen', 'glm', 'gpt']
MODELS = ['sat', 'sat-gpt-silent']


def adj(cell):
    import networkx as nx
    from swarm_lab.topology.families import circulant
    return nx.to_numpy_array(circulant(N, 15 if cell.startswith('K16') else 8), nodelist=range(N), dtype=int).tolist()


def types_for(j):
    return [TYPES[(s + j) % 4] for s in range(N)]


def with_copy(p, rng):
    """p with each holder's block of records also given to one seat that held no record."""
    q = copy.deepcopy(p)
    E = set(p.elim_ids())
    free = [i for i in range(N) if not any(c in E for c in p.seats[i])]
    rng.shuffle(free)
    copies = {}
    for h, bl in sorted(PG.blocks(p).items()):
        s = int(free.pop())
        q.seats[s] = list(q.seats[s]) + list(bl)
        copies[int(h)] = s
    return q, copies


def outcome(p, msgs):
    A = np.array([[m['a'] for m in row] for row in msgs])
    last = A[-1]
    v, c = np.unique(last, return_counts=True); k = int(np.argmax(c))
    E = set(p.elim_ids())
    sent = {x for row in msgs for m in row for x in m['cites']}
    return dict(stuck=bool(c[k] > N / 2 and v[k] != p.truth), all_correct=bool((last == p.truth).all()),
                final_acc=float((last == p.truth).mean()), never_sent=len(E - sent), records=len(E))


def _predict(args):
    job, p, which = args
    import run_rich as RR
    RR.PARAMS = str(PARAMS)
    params = RR.setup()
    assert all(getattr(x, 'K', None) for x in params.values()), 'not the saturating model'
    rng = np.random.default_rng([job['seed'], MODELS.index(which)])
    silent = {i: 'own' for i, g in enumerate(job['types']) if g == 'gpt'} if which == 'sat-gpt-silent' else {}
    out = []
    for _ in range(REPS):
        msgs, _v = RR.simulate(p, job['adj'], job['types'], params, T, rng, silent)
        out.append(outcome(p, msgs))
    return which, job['key'], out


def cmd_design(a):
    if (DATA / 'jobs.json').exists() or PRED.exists():
        sys.exit(f'{DATA} or {PRED} exists: designs and predictions are never regenerated')
    rng = np.random.default_rng(2029)
    base = [P.generate(rng, K=int(rng.choice([6, 7])), N=N, depth=int(rng.choice([2, 3])), pid=f'cp16-{j:03d}')
            for j in range(NPROB)]
    probs, copies = [], {}
    for j, p in enumerate(base):
        q, cp = with_copy(p, np.random.default_rng([2029, j]))
        q.pid = p.pid + '-c2'
        probs += [p, q]
        copies[q.pid] = cp
    jobs = []
    for ci, cell in enumerate(CELLS):
        for j, p in enumerate(base):
            pid = p.pid + ('-c2' if cell.endswith('c2') else '')
            jobs.append(dict(key=f'cp16-{cell}-{j:03d}', pid=pid, cell=cell, network=cell.split('-')[0],
                             adj=adj(cell), types=types_for(j), T=T, arm='full', M=1,
                             seed=int(np.random.default_rng([41, j]).integers(2 ** 31))))   # same seed in all cells
    DATA.mkdir(parents=True, exist_ok=True)
    P.save_problems(DATA / 'problems.json', probs)
    (DATA / 'jobs.json').write_text(json.dumps(jobs))
    (DATA / 'copies.json').write_text(json.dumps(copies, indent=1))
    pmap = {p.pid: p for p in probs}
    with mp.Pool(a.workers) as pool:
        res = pool.map(_predict, [(jb, pmap[jb['pid']], w) for w in MODELS for jb in jobs])
    per = {w: {} for w in MODELS}
    for w, k, o in res:
        per[w][k] = o
    pred = {}
    for w in MODELS:
        pred[w] = {}
        for cell in CELLS:
            keys = [jb['key'] for jb in jobs if jb['cell'] == cell]
            cp = {}
            for m in ('stuck', 'all_correct', 'final_acc', 'never_sent'):
                draws = [float(np.mean([per[w][k][r][m] for k in keys])) for r in range(REPS)]
                cp[m] = dict(mean=float(np.mean(draws)), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)))
            cp['p_stuck_by_job'] = {k: float(np.mean([x['stuck'] for x in per[w][k]])) for k in keys}
            pred[w][cell] = cp
    PRED.parent.mkdir(parents=True, exist_ok=True)
    PRED.write_text(json.dumps(dict(T=T, reps=REPS, cells=CELLS, predictions=pred), indent=1))
    for cell in CELLS:
        print(f"{cell:8s} wrong majority at {T}: " + '   '.join(
            f"{w} {pred[w][cell]['stuck']['mean']:.2f} [{pred[w][cell]['stuck']['lo']:.2f}, {pred[w][cell]['stuck']['hi']:.2f}]" for w in MODELS))
    print(f'wrote {DATA} and {PRED}')


def cmd_register(a):
    files = sorted((ROOT / 'swarm_lab' / 'learning').glob('*.py')) + sorted((ROOT / 'swarm_lab' / 'topology').glob('*.py')) + [
        ROOT / 'scripts/learning.py', CONFIG, PARAMS, ROOT / 'runs/learning_gpt/lean-r0-fit/params.json',
        ROOT / 'scripts/topology/variant_forms.py', ROOT / 'scripts/topology/run_rich.py',
        ROOT / 'scripts/topology/run_topology_sat.py', ROOT / 'scripts/topology/copies_test.py',
        DATA / 'problems.json', DATA / 'jobs.json', DATA / 'copies.json', PRED]
    V.register(REG, [str(f) for f in files], dict(
        name='copies-test', prompt_version=pr.PROMPT_VERSION, cells=CELLS, T=T, problems=NPROB, model_runs=REPS,
        hypothesis='a second copy of every decisive record reduces how often real mixed 16-agent swarms end on a '
                   'wrong majority',
        rules=dict(
            H1='primary: over both networks (60 problem-network pairs), the share of swarms with a wrong majority at '
               'round 20 is lower with two copies than with one; one-sided paired permutation test over problems '
               '(10,000 sign flips of the per-problem difference summed over the two networks), p < 0.05',
            H1_mechanism='the share of records that no agent ever sends is lower with two copies than with one, '
                         'pooled over both networks (one-sided paired permutation test, p < 0.05)',
            H2='secondary, direction only: with one copy, the complete network ends on a wrong majority at least as '
               'often as the 8-regular network',
            model='reported, not tested: the real share in each cell compared with the predictions of the final model '
                  'and of the final model with the GPT seats silent (predictions.json); the real one-copy shares are '
                  'expected to lie between the two')))
    print(f'registered {REG}')


def perm_test(d, n=10000, seed=0):
    """One-sided paired permutation test of mean(d) > 0 by random sign flips."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    obs = d.mean()
    flips = rng.choice([-1, 1], size=(n, len(d)))
    return float(obs), float(((flips * d).mean(1) >= obs).mean())


def cmd_evaluate(a):
    V.verify(Path(a.reg) if a.reg else REG)
    probs = P.load_problems(DATA / 'problems.json')
    jobs = {jb['key']: jb for jb in json.loads((DATA / 'jobs.json').read_text())}
    pred = json.loads(PRED.read_text())['predictions']
    real = {}
    for line in open(Path(a.swarms) / 'swarms.jsonl'):
        r = json.loads(line)
        if r['key'] in jobs:
            real[r['key']] = outcome(probs[r['pid']], r['msgs'])
    res = dict(n_swarms=len(real), cells={})
    for cell in CELLS:
        ks = [k for k in jobs if jobs[k]['cell'] == cell and k in real]
        res['cells'][cell] = dict(n=len(ks), stuck=float(np.mean([real[k]['stuck'] for k in ks])),
                                  all_correct=float(np.mean([real[k]['all_correct'] for k in ks])),
                                  never_sent_share=float(np.sum([real[k]['never_sent'] for k in ks]) / np.sum([real[k]['records'] for k in ks])),
                                  model={w: pred[w][cell]['stuck'] for w in MODELS})
    def per_problem(metric, cell1, cell2):
        out = []
        for j in range(NPROB):
            k1, k2 = f'cp16-{cell1}-{j:03d}', f'cp16-{cell2}-{j:03d}'
            if k1 in real and k2 in real:
                f = (lambda x: x['never_sent'] / x['records']) if metric == 'never_sent' else (lambda x: float(x[metric]))
                out.append((j, f(real[k1]) - f(real[k2])))
        return dict(out)
    dK, dD = per_problem('stuck', 'K16-c1', 'K16-c2'), per_problem('stuck', 'D8-c1', 'D8-c2')
    d = [dK[j] + dD[j] for j in dK if j in dD]
    m, p = perm_test(d)
    res['H1'] = dict(mean_reduction_per_problem=m, p=p, n_pairs=len(d), passed=bool(p < 0.05 and m > 0))
    nK, nD = per_problem('never_sent', 'K16-c1', 'K16-c2'), per_problem('never_sent', 'D8-c1', 'D8-c2')
    d2 = [nK[j] + nD[j] for j in nK if j in nD]
    m2, p2 = perm_test(d2, seed=1)
    res['H1_mechanism'] = dict(mean_reduction=m2, p=p2, passed=bool(p2 < 0.05 and m2 > 0))
    c = res['cells']
    res['H2'] = dict(complete=c['K16-c1']['stuck'], regular8=c['D8-c1']['stuck'],
                     passed=bool(c['K16-c1']['stuck'] >= c['D8-c1']['stuck']))
    out = Path(a.swarms) / 'evaluation-copies-test.json'
    if out.exists():
        sys.exit(f'{out} exists: results are never overwritten')
    out.write_text(json.dumps(res, indent=1))
    for cell in CELLS:
        x = c[cell]
        print(f"{cell:8s} n={x['n']:2d} wrong majority {x['stuck']:.2f}  all correct {x['all_correct']:.2f}  records never sent "
              f"{x['never_sent_share']:.2f}  | model {x['model']['sat']['mean']:.2f}, GPT silent {x['model']['sat-gpt-silent']['mean']:.2f}")
    print(f"H1 {'PASS' if res['H1']['passed'] else 'FAIL'} (p = {p:.4f}); mechanism {'PASS' if res['H1_mechanism']['passed'] else 'FAIL'} "
          f"(p = {p2:.4f}); H2 {'PASS' if res['H2']['passed'] else 'FAIL'}")
    print(f'wrote {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['design', 'register', 'evaluate'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--swarms'); ap.add_argument('--reg')
    a = ap.parse_args()
    {'design': cmd_design, 'register': cmd_register, 'evaluate': cmd_evaluate}[a.cmd](a)


if __name__ == '__main__':
    main()
