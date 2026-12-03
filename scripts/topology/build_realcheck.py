"""Real-swarm check of the composition results (topology paper, section 7.3, checks 5-7). Builds the design, computes
the model's predictions for exactly these swarms and writes a registration BEFORE any paid run. No API calls.

    python scripts/topology/build_realcheck.py [--reps 40] [--workers 2]

Writes
  data/topocheck/pilot/problems.json, jobs.json   (the folder is named 'pilot' so that the existing command
                                                    `learning.py --config topocheck.yaml swarms --set pilot` runs it)
  runs/topocheck/registrations/realcheck1.json    (design hashes, model predictions, evaluation rules)
Cells (20 swarms each, the first 20 problems of the topology study, 20 rounds, one citation per message):
  K16-qwen16        complete graph, 16 Qwen
  K16-mixed         complete graph, the four types in rotation (as in the main study)
  K16-qwen8gpt8     complete graph, 8 Qwen + 8 GPT, seats at random
  D8-qwen16         circulant of degree 8, 16 Qwen
  D8-qwen14glm2     circulant of degree 8, 14 Qwen + 2 GLM, seats at random"""
import sys, os, json, hashlib, argparse, multiprocessing as mp
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.path.insert(0, 'scripts/topology')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr
from swarm_lab.topology.families import circulant
import learning_diagnose as D
from run_composition import simulate_phases, adj_of, TYPES
from run_topology import measures

PARAMS = os.environ.get('TOPO_PARAMS', 'runs/learning_gpt/lean-r0-fit/params.json')
T, NPROB, N = 20, 20, 16
DATA = Path('data/topocheck/pilot')
REG = Path('runs/topocheck/registrations/realcheck1.json')
CELLS = ['K16-qwen16', 'K16-mixed', 'K16-qwen8gpt8', 'D8-qwen16', 'D8-qwen14glm2']


def types_for(cell, j):
    rng = np.random.default_rng([7, j])
    if cell.endswith('qwen16'):
        return ['qwen'] * N
    if cell.endswith('mixed'):
        return [TYPES[(s + j) % 4] for s in range(N)]
    if cell.endswith('qwen8gpt8'):
        seats = rng.permutation(N); out = ['gpt'] * N
        for s in seats[:8]:
            out[s] = 'qwen'
        return [str(x) for x in out]
    if cell.endswith('qwen14glm2'):
        seats = rng.permutation(N); out = ['qwen'] * N
        for s in seats[:2]:
            out[s] = 'glm'
        return [str(x) for x in out]
    raise ValueError(cell)


def adj_for(cell):
    return adj_of(circulant(N, 15 if cell.startswith('K16') else 8)).tolist()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict(args):
    job, p, reps = args
    pr.set_version('ls-4')
    params = D.load_params(Path(PARAMS))
    rng = np.random.default_rng(job['seed'])
    out = []
    for r in range(reps):
        s = simulate_phases(p, [(0, np.array(job['adj']))], job['types'], params, T, rng)
        m = measures(p, s['msgs'], s['views'], T)
        out.append(dict(stuck=m['stuck'], wrong_cons=m['wrong_cons'], cc=m['cc'], final_acc=m['correct'][-1],
                        tau=m['tau']))
    return job['key'], job['cell'], out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=40); ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    if REG.exists():
        sys.exit(f'{REG} exists: a registration is never overwritten')
    probs = list(P.load_problems('runs/topology/main/problems.json').values())[:NPROB]
    jobs = []
    for cell in CELLS:
        for j, p in enumerate(probs):
            jobs.append(dict(key=f'topo-{cell}-{j:03d}', pid=p.pid, cell=cell, network=cell.split('-')[0],
                             adj=adj_for(cell), types=types_for(cell, j), T=T, arm='full',
                             seed=int(np.random.default_rng([11, CELLS.index(cell), j]).integers(2 ** 31)), M=1))
    DATA.mkdir(parents=True, exist_ok=True)
    if (DATA / 'jobs.json').exists():
        sys.exit(f'{DATA} exists: the design is never regenerated')
    P.save_problems(DATA / 'problems.json', probs)
    (DATA / 'jobs.json').write_text(json.dumps(jobs))
    pmap = {p.pid: p for p in probs}
    with mp.Pool(a.workers) as pool:
        res = pool.map(predict, [(jb, pmap[jb['pid']], a.reps) for jb in jobs])
    per_job = {k: o for k, _, o in res}
    pred = {}
    for cell in CELLS:
        keys = [jb['key'] for jb in jobs if jb['cell'] == cell]
        cellpred = {}
        for meas in ('stuck', 'wrong_cons', 'cc', 'final_acc', 'tau'):
            # predictive distribution of the cell mean over 20 swarms: one model run per swarm, per replication
            draws = [float(np.mean([per_job[k][r][meas] for k in keys])) for r in range(a.reps)]
            cellpred[meas] = dict(mean=float(np.mean(draws)), lo=float(np.percentile(draws, 2.5)),
                                  hi=float(np.percentile(draws, 97.5)))
        cellpred['p_stuck_by_job'] = {k: float(np.mean([x['stuck'] for x in per_job[k]])) for k in keys}
        pred[cell] = cellpred
    code = ['swarm_lab/learning/model.py', 'swarm_lab/learning/swarm.py', 'swarm_lab/learning/protocol.py',
            'scripts/topology/run_composition.py', 'scripts/topology/run_topology.py', 'scripts/topology/build_realcheck.py']
    reg = dict(
        name='realcheck1', created='2026-12-03', T=T, problems=NPROB, cells=CELLS, model_reps=a.reps,
        params=PARAMS, hashes={**{f: sha(f) for f in code}, 'params': sha(PARAMS),
                               'jobs.json': sha(DATA / 'jobs.json'), 'problems.json': sha(DATA / 'problems.json')},
        predictions=pred,
        rules=dict(
            primary='wrong majority at round 20 (more than 8 of 16 agents on the same wrong answer)',
            R1='K16-qwen16 share of wrong majorities exceeds K16-mixed (one-sided Fisher exact test, p < 0.05)',
            R2='K16-qwen8gpt8 share exceeds K16-mixed (same test)',
            R3='D8-qwen16 share exceeds D8-qwen14glm2 (same test)',
            R4='each real cell share lies within the model 95% predictive interval for that cell',
            verdict='the lock-in prediction stands if R1 holds; the composition results stand if R2 and R3 also hold; '
                    'R4 measures calibration, not direction'))
    REG.parent.mkdir(parents=True, exist_ok=True)
    REG.write_text(json.dumps(reg, indent=1))
    for cell in CELLS:
        s = pred[cell]['stuck']; w = pred[cell]['wrong_cons']
        print(f"{cell:15s} wrong majority at 20: {s['mean']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]  "
              f"wrong consensus: {w['mean']:.2f}  all correct: {pred[cell]['cc']['mean']:.2f}")
    print(f'wrote {DATA} and {REG}')


if __name__ == '__main__':
    main()
