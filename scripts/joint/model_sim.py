"""Simulate the extended agent model (swarm_lab/joint/modelx.py) on the jobs of a joint-reasoning swarm run, and
compare with the real swarms. No API calls.

    python scripts/joint/model_sim.py --run RUN_DIR [--params P.json] [--extra X.json] [--sims 50] [--workers 8]
                                      [--cells a,b] [--tag NAME]

params: fitted values of the validated model (default runs/learning_gpt_sat/sat-fit/params.json).
extra:  {"deepseek": {"psi": .., "phi": .., "nu": ..}, ...}; without it psi = 1, phi = 0, nu = 0 (neutral values:
        an inference from L records counts as much as one record, fitting a rule counts for nothing).
Each simulated swarm uses the real swarm's problem, network, placement and line-up; the persistent reading is drawn
once per LLM and problem, as in the validated model. Writes RUN_DIR/model_<tag>.json and prints, per cell, the real
and simulated share right by round, right majorities and the lone-agent level."""
import sys, json, argparse, os, collections
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _load(params_path, extra_path):
    from swarm_lab.learning import model as mA
    params = json.loads(Path(params_path).read_text())
    extra = json.loads(Path(extra_path).read_text()) if extra_path else {}
    TH = {}
    for g, v in params.items():
        th = mA.Params.from_dict(v['params'])
        th.K = float(v['K'])
        for k, x in extra.get(g, {}).items():
            setattr(th, k, float(x))
        if 'betaR' in extra.get(g, {}):
            th.betaC = th.betaR                   # testimony weights are tied in the validated model
        TH[g] = th
    return TH


def sim_job(args):
    job, design, params_path, extra_path, sims, seed = args
    from swarm_lab.learning import protocol as pr
    from swarm_lab.joint import problems as J, swarm as S, modelx as X
    pr.set_version('ls-4')
    TH = _load(params_path, extra_path)
    p = J.load_problems(Path(design) / 'problems.json')[job['pid']]
    rng = np.random.default_rng(seed)
    curves, majors, alls = [], [], []
    for _ in range(sims):
        sw = S.JSwarm(p, np.array(job['adj']), node_of_seat=job['node_of_seat'], rng=rng)
        types = job['types']
        by_type = {g: rng.normal(0.0, TH[g].sigma, p.K) if TH[g].sigma else None for g in sorted(set(types))}
        for t in range(job['T'] + 1):
            ds = []
            for i in range(sw.N):
                d = X.xact(rng, p, sw.model_view(i), TH[types[i]], offset=by_type[types[i]])
                ds.append(dict(report=d.report, a=d.a, send=d.cites))
            sw.commit(ds)
        A = np.array([[m['a'] for m in row] for row in sw.msgs])
        acc = (A == p.truth).mean(1)
        curves.append(acc.tolist())
        fin = collections.Counter(A[-1]).most_common(1)[0]
        majors.append(bool(fin[0] == p.truth and acc[-1] > 0.5))
        alls.append(bool(acc[-1] == 1.0))
    return dict(key=job['key'], cell=job['cell'], pid=job['pid'], curve=np.mean(curves, 0).tolist(),
                majority=float(np.mean(majors)), all=float(np.mean(alls)), sims=sims)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--params', default=str(ROOT / 'runs/learning_gpt_sat/sat-fit/params.json'))
    ap.add_argument('--extra'); ap.add_argument('--sims', type=int, default=50)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--cells'); ap.add_argument('--tag', default='neutral'); ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    meta = json.loads((Path(a.run) / 'meta.json').read_text())
    design = ROOT / 'data/joint' / Path(meta.get('design', 'data/joint/swarms')).name
    jobs = {j['key']: j for j in json.loads((design / 'jobs.json').read_text())}
    real = [json.loads(l) for l in open(Path(a.run) / 'swarms.jsonl')]
    if a.cells:
        real = [r for r in real if r['cell'] in a.cells.split(',')]
    if a.limit:
        real = real[: a.limit]
    todo = [(jobs[r['key']], str(design), a.params, a.extra, a.sims, 7000 + k) for k, r in enumerate(real)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        sims = list(ex.map(sim_job, todo))
    simd = {s['key']: s for s in sims}
    out = {}
    print(f"{'cell':15s} {'':6s} share right by round")
    for c in dict.fromkeys(r['cell'] for r in real):
        rs = [r for r in real if r['cell'] == c]
        rc = np.mean([r['outcomes']['accuracy'] for r in rs], 0)
        sc = np.mean([simd[r['key']]['curve'] for r in rs], 0)
        rm = np.mean([collections.Counter(m['a'] for m in r['msgs'][-1]).most_common(1)[0][0] == J_truth(design, r['pid'])
                      and r['outcomes']['accuracy'][-1] > 0.5 for r in rs])
        sm = np.mean([simd[r['key']]['majority'] for r in rs])
        out[c] = dict(real=rc.tolist(), model=sc.tolist(), real_majority=float(rm), model_majority=float(sm),
                      err=float(np.mean(np.abs(rc - sc))))
        print(f'{c:15s} real   ' + ' '.join(f'{x:.2f}' for x in rc) + f'   right majorities {rm:.2f}')
        print(f'{"":15s} model  ' + ' '.join(f'{x:.2f}' for x in sc) + f'   right majorities {sm:.2f}   '
              f'mean |gap| {out[c]["err"]:.3f}')
    (Path(a.run) / f'model_{a.tag}.json').write_text(json.dumps(dict(summary=out, swarms=sims), indent=1))


_TRUTH = {}


def J_truth(design, pid):
    if design not in _TRUTH:
        from swarm_lab.joint import problems as J
        _TRUTH[design] = {q: p.truth for q, p in J.load_problems(Path(design) / 'problems.json').items()}
    return _TRUTH[design][pid]


if __name__ == '__main__':
    main()
