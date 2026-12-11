"""Stage 2 of the Paper 4 design (stage 1: topo_sweep.py, untouched). Same model (jx-5), same simulation code.
No API calls. Design doc: "Paper 4 design: Topology and the Distribution of Evidence in Joint-Reasoning Swarms".

    python scripts/joint/topo_sweep_stage2.py design               # once -> data/joint/topo-stage2
    python scripts/joint/topo_sweep_stage2.py run [--workers N]    # resumable -> runs/joint/<ts>-topo-stage2/jobs/*.json
    python scripts/joint/topo_sweep_stage2.py run --resume RUN_DIR
    python scripts/joint/topo_analyse.py --run RUN_DIR --data data/joint/topo-stage2

Design (agreed with SM 10 Dec 2026, sized to run overnight):
 A. 16 agents, rounds 0-30: the stage-1 jobs (same puzzles, placements, agents, keys and seeds) on the 17 two-way
    networks that had not finished by round 15 (all but the complete network and 8 neighbours), random and
    second-copy distributions, both protocols, 5 simulations each. Rounds 0-15 are an independent replication of
    stage 1 (stage-1 workers had unfixed hash seeds, so its draws cannot be repeated exactly; stage 2 fixes them).
 B. 32 agents, 40 candidates, rounds 0-30, 10 new puzzles: targeted on 6 networks (ring, 4 and 8 neighbours, random
    4-regular, 4-neighbour ring with 8 shortcuts, 4 cliques of 8 with 4 bridges between adjacent cliques), random and
    second copy, 10 simulations; broadcast (much slower) on ring, 4 neighbours and random 4-regular, random placement,
    5 puzzles, 3 simulations.
"""
import sys, json, argparse, os, time, hashlib, zlib
for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')              # one thread per worker: 15 workers must not each start 15 threads
# Fixed string hashing in every worker: the model visits sets of record ids, whose order depends on Python's hash
# seed, so without this a simulation is a valid draw but cannot be repeated bit for bit (found 10 Dec 2026: stage 1
# ran with a different hash seed in each worker). Spawned workers inherit this setting.
os.environ['PYTHONHASHSEED'] = '0'
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.joint import problems as J, topo as TP

DATA = ROOT / 'data/joint/topo-stage2'
STAGE1 = ROOT / 'data/joint/topo-stage1'
VERSION = 'jx-5'
SEED = 9092
N_PUZZLES, SIMS, T = 10, 10, 30
TYPES = ['deepseek', 'qwen', 'glm', 'gpt']
PROTOCOLS = ('broadcast', 'targeted')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- design
def cmd_design(a):
    if (DATA / 'jobs.json').exists():
        sys.exit(f'{DATA}/jobs.json exists; the design is made once (move the folder aside to remake it)')
    import networkx as nx
    from swarm_lab.topology import families as F
    DATA.mkdir(parents=True, exist_ok=True)
    probs = J.load_problems(STAGE1 / 'problems.json')
    jobs = []
    # A: stage-1 jobs extended to 30 rounds
    for j in json.loads((STAGE1 / 'jobs.json').read_text()):
        A = np.asarray(j['adj'])
        if (j['N'] == 16 and not (A != A.T).any() and j['network'] not in ('circulant d=15', 'circulant d=8')
                and j['distribution'] in ('random', 'second copy')):
            jobs.append(dict(j, T=30, sims=5, part='A'))
    # B: 32 agents
    rng = np.random.default_rng(SEED)
    base = []
    k = 0
    while len(base) < N_PUZZLES:
        p = TP.grown_puzzle(rng, 32, pid=f'topo-N32-{k:03d}')
        k += 1
        if p is not None:
            base.append(p); probs[p.pid] = p
    N = 32
    adj = lambda G: nx.to_numpy_array(G, nodelist=range(N)).astype(int)
    nets = [('density', 'circulant d=2', 2, adj(F.circulant(N, 2))), ('density', 'circulant d=4', 4, adj(F.circulant(N, 4))),
            ('density', 'circulant d=8', 8, adj(F.circulant(N, 8))),
            ('heterogeneity', 'random 4-regular', 0, adj(F.random_regular(N, 4, 11))),
            ('distance', 'shortcuts r=8', 8, adj(F.shortcuts(N, 4, 8, 801))),
            ('modularity', '4 cliques of 8, 4 bridges between adjacent cliques', 4, adj(F.caveman_ring(N, 4, 4)))]
    bc_nets = ('circulant d=2', 'circulant d=4', 'random 4-regular')
    for fam, lab, pos, A in nets:
        for dist in ('random', 'second copy'):
            for pi, p in enumerate(base):
                q, nos = TP.distribute(p, A, dist, rng)
                probs.setdefault(q.pid, q)
                ideal = TP.ideal_assembly(q, A, nos)
                types = [TYPES[i % 4] for i in range(N)]
                types = [types[int(i)] for i in rng.permutation(N)]
                for proto in PROTOCOLS:
                    if proto == 'broadcast' and not (lab in bc_nets and dist == 'random' and pi < 5):
                        continue
                    key = f'{N}|{lab}|{dist}|{proto}|{p.pid}'
                    jobs.append(dict(key=key, N=N, family=fam, network=lab, position=pos, distribution=dist,
                                     protocol=proto, pid=q.pid, base_pid=p.pid, adj=A.tolist(),
                                     node_of_seat=[int(x) for x in nos], types=types, T=30,
                                     sims=3 if proto == 'broadcast' else 10, part='B',
                                     ideal=None if not np.isfinite(ideal) else ideal,
                                     seed=int(zlib.crc32(key.encode()))))
    J.save_problems(DATA / 'problems.json', list(probs.values()))
    (DATA / 'jobs.json').write_text(json.dumps(jobs))
    from collections import Counter
    c = Counter((j['part'], j['N'], j['protocol']) for j in jobs)
    (DATA / 'design.json').write_text(json.dumps(dict(version=VERSION, seed=SEED, n_jobs=len(jobs),
                                                      counts={'|'.join(map(str, k)): v for k, v in c.items()},
                                                      swarms=sum(j['sims'] for j in jobs)), indent=1))
    print(dict(c), sum(j['sims'] for j in jobs), 'simulated swarms ->', DATA)


# ---------------------------------------------------------------- simulation
def _sim_job(job, version):
    from swarm_lab.learning import protocol as pr
    from swarm_lab.joint import modelx as X, versions as V, swarm as S
    pr.set_version('ls-4')
    TH = V.load(version)
    P = _sim_job.P if hasattr(_sim_job, 'P') else None
    if P is None:
        P = _sim_job.P = J.load_problems(DATA / 'problems.json')
    p = P[job['pid']]
    rng = np.random.default_rng(job['seed'])
    tgt = job['protocol'] == 'targeted'
    adj = np.array(job['adj'])
    out = []
    t0 = time.time()
    for s in range(job.get('sims', SIMS)):
        sw = (S.JSwarmT if tgt else S.JSwarm)(p, adj, node_of_seat=job['node_of_seat'], rng=rng)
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
        k = TP.knowledge(p, sw.msgs, adj, job['node_of_seat'])
        A = np.array([[m['a'] for m in row] for row in sw.msgs])
        vals, cnt = np.unique(A[-1], return_counts=True)
        top = int(vals[cnt.argmax()])
        k['right_majority'] = bool(k['acc'][-1] > 0.5)
        k['wrong_majority'] = bool(top != p.truth and cnt.max() > sw.N / 2)
        k['first_proof'] = next((t for t, x in enumerate(k['full']) if x > 0), None)
        k['first_right_majority'] = next((t for t, x in enumerate(k['acc']) if x > 0.5), None)
        out.append(k)
    return dict(key=job['key'], sims=out, seconds=round(time.time() - t0, 1))


def cmd_run(a):
    jobs = json.loads((DATA / 'jobs.json').read_text())
    if a.resume:
        run = Path(a.resume)
    else:
        run = ROOT / 'runs/joint' / (time.strftime('%Y%m%d-%H%M%S') + '-topo-stage2')
        run.mkdir(parents=True)
        files = ['swarm_lab/joint/modelx.py', 'swarm_lab/joint/swarm.py', 'swarm_lab/joint/topo.py',
                 'swarm_lab/joint/versions.py', 'swarm_lab/joint/problems.py', 'scripts/joint/topo_sweep_stage2.py']
        from swarm_lab.joint import versions as V
        v = V.VERSIONS[VERSION]
        meta = dict(version=VERSION, design=str(DATA), started=time.strftime('%Y-%m-%d %H:%M:%S'), pythonhashseed='0',
                    code_sha256={f: sha(ROOT / f) for f in files},
                    params_sha256=sha(ROOT / v['extra']), validated_params_sha256=sha(ROOT / V.VALIDATED),
                    design_sha256={k: sha(DATA / k) for k in ('problems.json', 'jobs.json')})
        (run / 'meta.json').write_text(json.dumps(meta, indent=1))
    res_dir = run / 'jobs'                       # one small file per finished job, written whole then renamed
    res_dir.mkdir(exist_ok=True)
    done = set()
    for f in res_dir.glob('*.json'):
        try:
            done.add(json.loads(f.read_text())['key'])
        except Exception:
            print(f'unreadable result file {f.name} (job will be rerun)', flush=True)
    def directed(j):
        A = np.asarray(j['adj'])
        return bool((A != A.T).any())
    na = [j for j in jobs if j['protocol'] == 'targeted' and directed(j)]
    if na:   # the targeted protocol is defined on two-way networks only (each neighbour must be able to answer back)
        print(f'{len(na)} targeted jobs on one-way networks are not applicable and are skipped', flush=True)
        (run / 'not_applicable.json').write_text(json.dumps(sorted(j['key'] for j in na), indent=0))
    skip = {j['key'] for j in na}
    todo = [j for j in jobs if j['key'] not in done and j['key'] not in skip]
    # slowest first (dense broadcast), so the run does not end on one long job
    todo.sort(key=lambda j: -(j['N'] ** 2 * np.asarray(j['adj']).sum() / j['N'] * j.get('sims', SIMS)
                              * (3 if j['protocol'] == 'broadcast' else 0.1)))
    print(f'{len(done)} jobs done, {len(todo)} to run, {a.workers} workers -> {run}', flush=True)
    print('The first jobs are the slowest (32 agents, broadcast: up to an hour each); one line per finished job.',
          flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context('spawn')) as ex:
        futs = {ex.submit(_sim_job, j, VERSION): j for j in todo}
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                r = fu.result()
            except Exception as e:           # a failing job is logged and skipped; it never stops the run
                j = futs[fu]
                print(f"FAILED {j['key']}: {type(e).__name__}: {e}", flush=True)
                with open(run / 'failed.jsonl', 'a') as fe:
                    fe.write(json.dumps(dict(key=j['key'], error=f'{type(e).__name__}: {e}')) + '\n')
                continue
            name = f"{zlib.crc32(r['key'].encode()):08x}.json"
            tmp = res_dir / (name + '.tmp')
            with open(tmp, 'w') as fh:
                fh.write(json.dumps(r)); fh.flush(); os.fsync(fh.fileno())
            os.replace(tmp, res_dir / name)
            el = time.time() - t0
            j = futs[fu]
            print(f"{time.strftime('%H:%M:%S')}  {len(done) + n}/{len(jobs)} jobs  ({j['N']} agents, {j['network']}, "
                  f"{j['protocol']}, {r['seconds']:.0f} s)  {el / 60:.0f} min elapsed"
                  + (f", about {el / n * (len(todo) - n) / 60:.0f} min left" if n >= 20 else ''), flush=True)
    print(f'done: {len(list(res_dir.glob("*.json")))} job files in {res_dir}')


def cmd_summary(a):
    jobs = {j['key']: j for j in json.loads((DATA / 'jobs.json').read_text())}
    rows = {}
    for f in sorted((Path(a.run) / 'jobs').glob('*.json')):
        r = json.loads(f.read_text())
        j = jobs[r['key']]
        k = (j['N'], j['family'], j['network'], j['distribution'], j['protocol'])
        rows.setdefault(k, []).append((j, r['sims']))
    print(f"{'N':>3} {'family':14s} {'network':34s} {'distribution':12s} {'protocol':9s} "
          f"{'right@8':>7} {'right@15':>8} {'maj':>5} {'proof':>5} {'ideal':>5}")
    for k in sorted(rows):
        sims = [s for _, ss in rows[k] for s in ss]
        ideal = [j['ideal'] for j, _ in rows[k]]
        ideal = np.mean([x for x in ideal if x is not None]) if any(x is not None for x in ideal) else float('nan')
        fp = [s['first_proof'] for s in sims if s['first_proof'] is not None]
        print(f"{k[0]:>3} {k[1]:14s} {k[2]:34s} {k[3]:12s} {k[4]:9s} "
              f"{np.mean([s['acc'][8] for s in sims]):7.2f} {np.mean([s['acc'][-1] for s in sims]):8.2f} "
              f"{np.mean([s['right_majority'] for s in sims]):5.2f} "
              f"{(np.mean(fp) if fp else float('nan')):5.1f} {ideal:5.1f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('design')
    r = sub.add_parser('run')
    r.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument('--resume')
    s = sub.add_parser('summary')
    s.add_argument('--run', required=True)
    a = ap.parse_args()
    {'design': cmd_design, 'run': cmd_run, 'summary': cmd_summary}[a.cmd](a)


if __name__ == '__main__':
    main()
