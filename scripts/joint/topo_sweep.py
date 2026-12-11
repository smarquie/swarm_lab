"""Stage 1 of the Paper 4 design: the theoretical model (frozen version jx-5) on many network topologies.
No API calls. Design doc: "Paper 4 design: Topology and the Distribution of Evidence in Joint-Reasoning Swarms".

    python scripts/joint/topo_sweep.py design                      # once: puzzles and jobs -> data/joint/topo-stage1
    python scripts/joint/topo_sweep.py run [--workers N]           # simulate; resumable; -> runs/joint/<ts>-topo-stage1/jobs/*.json
    python scripts/joint/topo_sweep.py run --resume RUN_DIR        # continue an interrupted run
    python scripts/joint/topo_sweep.py summary --run RUN_DIR       # quick table (the analysis is written separately)

Design: 22 networks of 16 agents (one or two members of each Paper 2 family) and the 3 real networks of 8 agents
(anchors), x 3 distributions of evidence (random, far, second copy) x 2 protocols (broadcast, targeted) x 10 puzzles,
10 simulations each, rounds 0-15: 1,500 jobs, 15,000 simulated swarms. Puzzles: H3-K10-bal grown with the swarm
(20 candidates for 16 agents, 10 for 8), so every agent starts with 4-5 records. Agents: equal shares of the four
LLMs, assigned to nodes at random per job.
"""
import sys, json, argparse, os, time, hashlib, zlib
for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')              # one thread per worker: 15 workers must not each start 15 threads
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.joint import problems as J, topo as TP

DATA = ROOT / 'data/joint/topo-stage1'
VERSION = 'jx-5'
SEED = 9091
N_PUZZLES, SIMS, T = 10, 10, 15
TYPES = ['deepseek', 'qwen', 'glm', 'gpt']
PROTOCOLS = ('broadcast', 'targeted')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- design
def cmd_design(a):
    if (DATA / 'jobs.json').exists():
        sys.exit(f'{DATA}/jobs.json exists; the design is made once (move the folder aside to remake it)')
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    probs = {}
    base = {}
    for N in (16, 8):
        base[N] = []
        k = 0
        while len(base[N]) < N_PUZZLES:
            p = TP.grown_puzzle(rng, N, pid=f'topo-N{N}-{k:03d}')
            k += 1
            if p is None:
                continue
            base[N].append(p)
            probs[p.pid] = p
    nets = [(16,) + n for n in TP.stage1_networks(16)] + [(8,) + n for n in TP.anchor_networks(8)]
    jobs = []
    for N, fam, lab, pos, A in nets:
        for dist in TP.DISTRIBUTIONS_STAGE1:
            for p in base[N]:
                q, nos = TP.distribute(p, A, dist, rng)
                if q.pid not in probs:
                    probs[q.pid] = q
                ideal = TP.ideal_assembly(q, A, nos)
                types = [TYPES[i % 4] for i in range(N)]
                types = [types[int(i)] for i in rng.permutation(N)]
                for proto in PROTOCOLS:
                    key = f'{N}|{lab}|{dist}|{proto}|{p.pid}'
                    jobs.append(dict(key=key, N=N, family=fam, network=lab, position=pos, distribution=dist,
                                     protocol=proto, pid=q.pid, base_pid=p.pid, adj=np.asarray(A).astype(int).tolist(),
                                     node_of_seat=[int(x) for x in nos], types=types, T=T,
                                     ideal=None if not np.isfinite(ideal) else ideal,
                                     seed=int(zlib.crc32(key.encode()))))
    J.save_problems(DATA / 'problems.json', list(probs.values()))
    (DATA / 'jobs.json').write_text(json.dumps(jobs))
    nets_desc = [dict(N=N, family=fam, network=lab, position=pos, edges=int(np.asarray(A).sum()),
                      directed=bool((np.asarray(A) != np.asarray(A).T).any())) for N, fam, lab, pos, A in nets]
    (DATA / 'design.json').write_text(json.dumps(dict(version=VERSION, seed=SEED, puzzles=N_PUZZLES, sims=SIMS, T=T,
                                                      networks=nets_desc, distributions=TP.DISTRIBUTIONS_STAGE1,
                                                      protocols=PROTOCOLS, n_jobs=len(jobs)), indent=1))
    print(f'{len(probs)} puzzles ({sum(len(v) for v in base.values())} base), {len(nets)} networks, {len(jobs)} jobs, '
          f'{len(jobs) * SIMS} simulated swarms -> {DATA}')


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
    for s in range(SIMS):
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
        run = ROOT / 'runs/joint' / (time.strftime('%Y%m%d-%H%M%S') + '-topo-stage1')
        run.mkdir(parents=True)
        files = ['swarm_lab/joint/modelx.py', 'swarm_lab/joint/swarm.py', 'swarm_lab/joint/topo.py',
                 'swarm_lab/joint/versions.py', 'swarm_lab/joint/problems.py', 'scripts/joint/topo_sweep.py']
        from swarm_lab.joint import versions as V
        v = V.VERSIONS[VERSION]
        meta = dict(version=VERSION, design=str(DATA), started=time.strftime('%Y-%m-%d %H:%M:%S'),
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
    todo.sort(key=lambda j: -(np.asarray(j['adj']).sum() / j['N'] * (3 if j['protocol'] == 'broadcast' else 0.3)))
    print(f'{len(done)} jobs done, {len(todo)} to run, {a.workers} workers -> {run}', flush=True)
    print('The first jobs are the slowest (16 agents, fully connected, broadcast: about 10-15 min each); '
          'one line per finished job.', flush=True)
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
