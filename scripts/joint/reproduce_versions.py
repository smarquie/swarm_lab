"""Reproduce the development table (doc section 8): simulate named model versions on the real swarms' jobs and print
the share right at the last round per cell, next to the real swarms. No API calls.

    python scripts/joint/reproduce_versions.py [--versions jx-2,jx-3,jx-4,jx-5] [--sims 10] [--workers N]

Broadcast cells from runs/joint/20261207-075243-swarms-bal, targeted cells from the targeted design."""
import sys, json, argparse, os
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BAL_RUN = ROOT / 'runs/joint/20261207-075243-swarms-bal'
TGT_RUN = ROOT / 'runs/joint/20261207-185703-swarms-targeted'


def sim(args):
    version, design, job, sims, seed = args
    from swarm_lab.learning import protocol as pr
    from swarm_lab.joint import problems as J, swarm as S, modelx as X, versions as V
    pr.set_version('ls-4')
    TH = V.load(version)
    p = J.load_problems(Path(design) / 'problems.json')[job['pid']]
    rng = np.random.default_rng(seed)
    tgt = job.get('protocol') == 'targeted'
    ends = []
    for _ in range(sims):
        sw = (S.JSwarmT if tgt else S.JSwarm)(p, np.array(job['adj']), node_of_seat=job['node_of_seat'], rng=rng)
        offs = {g: rng.normal(0.0, TH[g].sigma, p.K) if TH[g].sigma else None for g in set(job['types'])}
        for t in range(job['T'] + 1):
            ds = []
            for i in range(sw.N):
                th = TH[job['types'][i]]
                if tgt:
                    d = X.xact_targeted(rng, p, sw.model_view(i), th, offset=offs[job['types'][i]])
                    ds.append(dict(report=d.report, a=d.a, send_to={sw.order[i][n]: c for n, c in d.send_to.items()}))
                else:
                    d = X.xact(rng, p, sw.model_view(i), th, offset=offs[job['types'][i]])
                    ds.append(dict(report=d.report, a=d.a, send=d.cites))
            sw.commit(ds)
        ends.append(np.mean([m['a'] == p.truth for m in sw.msgs[-1]]))
    return version, job['cell'], float(np.mean(ends))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--versions', default='jx-2,jx-3,jx-4,jx-5'); ap.add_argument('--sims', type=int, default=10)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2); ap.add_argument('--cells')
    a = ap.parse_args()
    designs = [(ROOT / 'data/joint/swarms-bal', BAL_RUN), (ROOT / 'data/joint/swarms-targeted', TGT_RUN)]
    tasks, real = [], {}
    for design, run in designs:
        jobs = {j['key']: j for j in json.loads((design / 'jobs.json').read_text())}
        for line in open(run / 'swarms.jsonl'):
            r = json.loads(line)
            if a.cells and r['cell'] not in a.cells.split(','):
                continue
            if r['cell'] == 'isolated-orig':
                continue
            real.setdefault(r['cell'], []).append(r['outcomes']['accuracy'][-1])
            for k, v in enumerate(a.versions.split(',')):
                tasks.append((v, str(design), jobs[r['key']], a.sims, 1000 * k + len(tasks)))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(sim, tasks))
    cells = list(real)
    print(f"{'version':8s} " + ' '.join(f'{c:>14s}' for c in cells))
    for v in a.versions.split(','):
        print(f'{v:8s} ' + ' '.join(f"{np.mean([x for vv, c, x in res if vv == v and c == cc]):14.2f}" for cc in cells))
    print(f"{'real':8s} " + ' '.join(f'{np.mean(real[c]):14.2f}' for c in cells))


if __name__ == '__main__':
    main()
