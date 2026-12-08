"""Model predictions for a joint-reasoning design BEFORE its real swarms run (no real data read). No API calls.

    python scripts/joint/model_predict.py --design DIR --extra X.json [--sims 50] --out FILE

Simulates the extended model on every job of the design (its problem, network, placement, line-up and protocol)
and writes, per cell, the predicted share right by round, the share of right majorities and the share of swarms
all right, with the file's SHA-256 printed so the prediction can be filed before the real swarms run."""
import sys, json, argparse, hashlib, os, time
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/joint'))


def one(args):
    job, design, params, extra, sims, seed = args
    import collections
    from model_sim import _load
    from swarm_lab.learning import protocol as pr
    from swarm_lab.joint import problems as J, swarm as S, modelx as X
    pr.set_version('ls-4')
    TH = _load(params, extra)
    p = J.load_problems(Path(design) / 'problems.json')[job['pid']]
    rng = np.random.default_rng(seed)
    curves, maj, alls = [], [], []
    tgt = job.get('protocol') == 'targeted'
    for _ in range(sims):
        Eng = S.JSwarmT if tgt else S.JSwarm
        sw = Eng(p, np.array(job['adj']), node_of_seat=job['node_of_seat'], rng=rng)
        types = job['types']
        offs = {g: rng.normal(0.0, TH[g].sigma, p.K) if TH[g].sigma else None for g in set(types)}
        for t in range(job['T'] + 1):
            ds = []
            for i in range(sw.N):
                if tgt:
                    d = X.xact_targeted(rng, p, sw.model_view(i), TH[types[i]], offset=offs[types[i]])
                    ds.append(dict(report=d.report, a=d.a, send_to={sw.order[i][n]: c for n, c in d.send_to.items()}))
                else:
                    d = X.xact(rng, p, sw.model_view(i), TH[types[i]], offset=offs[types[i]])
                    ds.append(dict(report=d.report, a=d.a, send=d.cites))
            sw.commit(ds)
        A = np.array([[m['a'] for m in row] for row in sw.msgs])
        acc = (A == p.truth).mean(1)
        curves.append(acc.tolist())
        top = collections.Counter(A[-1]).most_common(1)[0][0]
        maj.append(bool(top == p.truth and acc[-1] > 0.5)); alls.append(bool(acc[-1] == 1))
    return dict(key=job['key'], cell=job['cell'], pid=job['pid'], curve=np.mean(curves, 0).tolist(),
                majority=float(np.mean(maj)), all=float(np.mean(alls)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--design', required=True); ap.add_argument('--extra', required=True)
    ap.add_argument('--params', default=str(ROOT / 'runs/learning_gpt_sat/sat-fit/params.json'))
    ap.add_argument('--sims', type=int, default=50); ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    D = Path(a.design)
    jobs = json.loads((D / 'jobs.json').read_text())
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(one, [(j, str(D), a.params, a.extra, a.sims, 9100 + k) for k, j in enumerate(jobs)]))
    cells = {}
    for c in dict.fromkeys(r['cell'] for r in res):
        rs = [r for r in res if r['cell'] == c]
        cells[c] = dict(curve=np.mean([r['curve'] for r in rs], 0).tolist(), majority=float(np.mean([r['majority'] for r in rs])),
                        all=float(np.mean([r['all'] for r in rs])), n=len(rs))
        print(f"{c:15s} predicted share right by round: " + ' '.join(f'{x:.2f}' for x in cells[c]['curve'])
              + f"   right majorities {cells[c]['majority']:.2f}")
    out = dict(design=str(D.name), extra=json.loads(Path(a.extra).read_text()), sims=a.sims,
               made=time.strftime('%Y-%m-%d %H:%M:%S'), cells=cells, swarms=res)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print('sha256', hashlib.sha256(Path(a.out).read_bytes()).hexdigest(), a.out)


if __name__ == '__main__':
    main()
