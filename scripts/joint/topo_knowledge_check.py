"""Step 1 of the Paper 4 design: are the model's knowledge measures right? (no API calls)

Simulates the 160 swarms of registered test 1 (fresh puzzles, 8 cells) with a frozen model version and compares,
cell by cell and round by round, the knowledge measures of swarm_lab.joint.topo.knowledge on simulated and real
swarms: best agent's share of rivals it can rule out, share of agents with a full proof, new records per agent, and
how switches to x* are made (with or without a proof).

    python scripts/joint/topo_knowledge_check.py --run runs/joint/20261209-071039-swarms-test [--sims 5] [--workers N]

Writes RUN/knowledge_check_<version>.json and prints a summary.
"""
import sys, json, argparse, os, time
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.joint import problems as J, topo as TP

DATA = ROOT / 'data/joint/swarms-test'


def _sim(args):
    job, sims, seed, version = args
    from swarm_lab.learning import protocol as pr
    from swarm_lab.joint import modelx as X, versions as V, swarm as S
    pr.set_version('ls-4')
    TH = V.load(version)
    p = J.load_problems(DATA / 'problems.json')[job['pid']]
    rng = np.random.default_rng(seed)
    tgt = job.get('protocol') == 'targeted'
    out = []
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
        out.append(TP.knowledge(p, sw.msgs, job['adj'], job['node_of_seat']))
    return job['key'], job['cell'], out


def summarise(items):
    """items: list of knowledge dicts -> mean curves and switch shares."""
    keys = ('acc', 'best', 'full', 'new', 'dup')
    s = {k: np.nanmean(np.array([d[k] for d in items], float), axis=0).round(3).tolist() for k in keys}
    ev = sum(d['switch_evidence'] for d in items)
    te = sum(d['switch_testimony'] for d in items)
    s['switches'] = ev + te
    s['evidence_first'] = round(ev / (ev + te), 3) if ev + te else None
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--sims', type=int, default=5)
    ap.add_argument('--version', default='jx-5')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    run = Path(a.run)
    jobs = {j['key']: j for j in json.loads((DATA / 'jobs.json').read_text())}
    P = J.load_problems(DATA / 'problems.json')
    real = {}
    for line in open(run / 'swarms.jsonl'):
        r = json.loads(line)
        job = jobs[r['key']]
        real.setdefault(r['cell'], []).append(TP.knowledge(P[r['pid']], r['msgs'], job['adj'], job['node_of_seat']))
    t0 = time.time()
    sim = {}
    args = [(j, a.sims, 7000 + k, a.version) for k, j in enumerate(jobs.values())]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context('spawn')) as ex:
        for key, cell, out in ex.map(_sim, args, chunksize=2):
            sim.setdefault(cell, []).extend(out)
    res = {}
    for cell in real:
        res[cell] = dict(real=summarise(real[cell]), model=summarise(sim[cell]))
    out = dict(version=a.version, sims=a.sims, seconds=round(time.time() - t0), cells=res)
    (run / f'knowledge_check_{a.version}.json').write_text(json.dumps(out, indent=1))
    for cell, v in res.items():
        print(cell)
        for k in ('best', 'full', 'new', 'acc'):
            print(f"  {k:5s} real  {' '.join(f'{x:.2f}' for x in v['real'][k])}")
            print(f"  {'':5s} model {' '.join(f'{x:.2f}' for x in v['model'][k])}")
        print(f"  switches to x* made with a full proof: real {v['real']['evidence_first']} "
              f"({v['real']['switches']}), model {v['model']['evidence_first']} ({v['model']['switches']})")
    print(f"{out['seconds']} s")


if __name__ == '__main__':
    main()
