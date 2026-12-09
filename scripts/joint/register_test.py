"""Registered test of the extended agent model (version jx-5) on fresh joint-reasoning problems.

    python scripts/joint/register_test.py design                 new problems and swarm jobs (no API calls)
    python scripts/joint/register_test.py register [--workers N] model predictions + criteria, written once (no API)
    python scripts/joint/swarm_test.py run --design test         the real swarms (PAID, about $50)
    python scripts/joint/register_test.py evaluate --run RUN_DIR  scores the registration against the real swarms

Design: 20 new balanced problems (level H3-K10-bal, seed 6061, never seen by any fit); rounds 0-8; 8 agents, 2 of
each LLM. Cells (20 swarms each, the same 20 problems):
  bc-complete, bc-circ4-far, bc-ring-far       broadcast protocol (as the development runs)
  tg-complete, tg-circ4-far, tg-ring-far       targeted protocol
  lone                                         hears no one
  bc-complete-conf                             CONTROL: broadcast + the targeted protocol's confidence instruction
160 swarms.

Registration: the code hash (modelx, swarm, versions, problems, this file), the version's parameter file hash, and,
per cell, the model's predictions from 50 simulations per real swarm: share right by round, right-majority rate,
and 95% intervals of the cell's end share and number of right majorities (from the 50 replicate cells: replicate s
takes simulation s of every swarm). The model has no term for the confidence instruction, so it predicts the control
cell as bc-complete. Criteria, fixed here before any swarm runs:
  C1  every cell: mean |real - model| share right over rounds 0-8 <= 0.10
  C2  ordering: within each protocol, the real end shares are ordered complete > circulant > ring >= lone wherever the
      model's intervals for the two cells do not overlap (pairs that overlap are not tested)
  C3  every cell: the real number of right majorities lies in the model's 95% interval
  C4  lone agents: real end share <= 0.20 and no right majority
  C5  bc-complete minus tg-complete, real end share: within the model's 95% interval for that difference
  C6  (control, reported not counted) bc-complete-conf minus bc-complete: within the model's interval (centred on 0)
The test passes if C1-C5 all pass. Writes data/joint/swarms-test/registration.json (never overwritten)."""
import sys, json, argparse, hashlib, os, time
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.joint import problems as J, swarm as S

DATA = ROOT / 'data/joint/swarms-test'
VERSION = 'jx-5'
SEED, N_PROBLEMS, T, SIMS = 6061, 20, 8, 50
TYPES = ['deepseek', 'qwen', 'glm', 'gpt']
CELLS = {  # cell: (network, placement, protocol, confidence instruction)
    'bc-complete': ('complete', 'random', 'broadcast', False),
    'bc-circ4-far': ('circulant4', 'far', 'broadcast', False),
    'bc-ring-far': ('ring', 'far', 'broadcast', False),
    'tg-complete': ('complete', 'random', 'targeted', False),
    'tg-circ4-far': ('circulant4', 'far', 'targeted', False),
    'tg-ring-far': ('ring', 'far', 'targeted', False),
    'lone': ('isolated', 'random', 'broadcast', False),
    'bc-complete-conf': ('complete', 'random', 'broadcast', True),
}
CODE = ['swarm_lab/joint/modelx.py', 'swarm_lab/joint/swarm.py', 'swarm_lab/joint/versions.py',
        'swarm_lab/joint/problems.py', 'scripts/joint/register_test.py', 'scripts/topology/variant_forms.py',
        'swarm_lab/learning/model.py']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cmd_design(a):
    if (DATA / 'jobs.json').exists():
        sys.exit(f'{DATA} exists: a design is never regenerated')
    rng = np.random.default_rng(SEED)
    probs = []
    for j in range(N_PROBLEMS):
        p = J.generate_level(rng, 'H3-K10-bal', pid=f'test-{j:03d}')
        assert p is not None and J.check(p)['ok']
        probs.append(p)
    jobs = []
    for cell, (net, how, proto, conf) in CELLS.items():
        adj = S.network(net)
        for p in probs:
            node_of_seat, g = S.place(p, adj, how, rng)
            job = dict(key=f'{cell}:{p.pid}', cell=cell, network=net, placement=how, pid=p.pid, adj=adj.tolist(),
                       node_of_seat=node_of_seat, gather=g, types=[TYPES[k % 4] for k in rng.permutation(8)], T=T,
                       seed=int(rng.integers(2 ** 31)))
            if proto == 'targeted':
                job['protocol'] = 'targeted'
            if conf:
                job['conf_instr'] = True
            jobs.append(job)
    DATA.mkdir(parents=True, exist_ok=True)
    J.save_problems(DATA / 'problems.json', probs)
    (DATA / 'jobs.json').write_text(json.dumps(jobs))
    print(f'{len(probs)} problems, {len(jobs)} swarms -> {DATA}')


def _sim(args):
    job, sims, seed = args
    from swarm_lab.learning import protocol as pr
    from swarm_lab.joint import modelx as X, versions as V
    import collections
    pr.set_version('ls-4')
    TH = V.load(VERSION)
    p = J.load_problems(DATA / 'problems.json')[job['pid']]
    rng = np.random.default_rng(seed)
    tgt = job.get('protocol') == 'targeted'
    curves, majs = [], []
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
        A = np.array([[m['a'] for m in row] for row in sw.msgs])
        acc = (A == p.truth).mean(1)
        top = collections.Counter(A[-1]).most_common(1)[0][0]
        curves.append(acc.tolist()); majs.append(bool(top == p.truth and acc[-1] > 0.5))
    return job['key'], job['cell'], curves, majs


def cmd_register(a):
    out = DATA / 'registration.json'
    if out.exists():
        sys.exit(f'{out} exists: a registration is never overwritten')
    from swarm_lab.joint import versions as V
    jobs = json.loads((DATA / 'jobs.json').read_text())
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(_sim, [(j, SIMS, 7700 + k) for k, j in enumerate(jobs)]))
    cells = {}
    for c in CELLS:
        rs = [r for r in res if r[1] == c]
        C = np.array([r[2] for r in rs])            # (swarms, sims, rounds)
        Mj = np.array([r[3] for r in rs])           # (swarms, sims)
        rep_end = C[:, :, -1].mean(0)               # replicate cells: end share
        rep_maj = Mj.sum(0)                         # replicate cells: number of right majorities
        cells[c] = dict(curve=C.mean((0, 1)).tolist(), end=float(C[:, :, -1].mean()),
                        end_interval=[float(np.percentile(rep_end, 2.5)), float(np.percentile(rep_end, 97.5))],
                        majorities=float(Mj.mean() * len(rs)),
                        majorities_interval=[float(np.percentile(rep_maj, 2.5)), float(np.percentile(rep_maj, 97.5))],
                        replicate_end=rep_end.tolist(), replicate_majorities=rep_maj.tolist())
    d5 = np.array(cells['bc-complete']['replicate_end']) - np.array(cells['tg-complete']['replicate_end'])
    d6 = np.array(cells['bc-complete-conf']['replicate_end']) - np.array(cells['bc-complete']['replicate_end'])
    reg = dict(made=time.strftime('%Y-%m-%d %H:%M:%S %Z'), version=VERSION, sims=SIMS,
               version_files={k: v for k, v in V.VERSIONS[VERSION].items() if k != 'set'},
               params_sha256=sha(ROOT / V.VERSIONS[VERSION]['extra']),
               validated_params_sha256=sha(ROOT / V.VALIDATED),
               code_sha256={c: sha(ROOT / c) for c in CODE},
               design_sha256={'problems': sha(DATA / 'problems.json'), 'jobs': sha(DATA / 'jobs.json')},
               cells=cells,
               C5_interval=[float(np.percentile(d5, 2.5)), float(np.percentile(d5, 97.5))],
               C6_interval=[float(np.percentile(d6, 2.5)), float(np.percentile(d6, 97.5))],
               criteria=__doc__.split('Criteria, fixed here before any swarm runs:')[1].split('Writes')[0].strip(),
               seconds=time.time() - t0)
    out.write_text(json.dumps(reg, indent=1))
    print(f'registered {out}\nsha256 {sha(out)}')
    for c, v in cells.items():
        print(f"  {c:17s} end {v['end']:.2f} [{v['end_interval'][0]:.2f}, {v['end_interval'][1]:.2f}]   right majorities "
              f"{v['majorities']:.1f} [{v['majorities_interval'][0]:.0f}, {v['majorities_interval'][1]:.0f}] of 20")
    print(f"  C5 bc - tg complete: [{reg['C5_interval'][0]:+.2f}, {reg['C5_interval'][1]:+.2f}];  C6 control: "
          f"[{reg['C6_interval'][0]:+.2f}, {reg['C6_interval'][1]:+.2f}]")


def cmd_evaluate(a):
    import collections
    reg = json.loads((DATA / 'registration.json').read_text())
    probs = J.load_problems(DATA / 'problems.json')
    rows = [json.loads(l) for l in open(Path(a.run) / 'swarms.jsonl')]
    real = {}
    for c in CELLS:
        rs = [r for r in rows if r['cell'] == c]
        if not rs:
            continue
        curve = np.mean([r['outcomes']['accuracy'] for r in rs], 0)
        maj = sum(1 for r in rs if collections.Counter(m['a'] for m in r['msgs'][-1]).most_common(1)[0][0] ==
                  probs[r['pid']].truth and r['outcomes']['accuracy'][-1] > 0.5)
        real[c] = dict(n=len(rs), curve=curve.tolist(), end=float(curve[-1]), majorities=maj)
    res, ok = {}, True
    gaps = {c: float(np.mean(np.abs(np.array(real[c]['curve']) - np.array(reg['cells'][c]['curve'])))) for c in real}
    res['C1'] = dict(gaps=gaps, passed=all(g <= 0.10 for c, g in gaps.items() if c != 'bc-complete-conf'))
    pairs = []
    for pre in ('bc-', 'tg-'):
        chain = [pre + 'complete', pre + 'circ4-far', pre + 'ring-far', 'lone']
        for u, v in zip(chain, chain[1:]):
            iu, iv = reg['cells'][u]['end_interval'], reg['cells'][v]['end_interval']
            if iu[0] > iv[1]:
                pairs.append(dict(pair=f'{u} > {v}', real=[real[u]['end'], real[v]['end']],
                                  passed=real[u]['end'] > real[v]['end'] if v != 'lone' else real[u]['end'] >= real[v]['end']))
    res['C2'] = dict(pairs=pairs, passed=all(p['passed'] for p in pairs))
    c3 = {c: dict(real=real[c]['majorities'], interval=reg['cells'][c]['majorities_interval'],
                  passed=reg['cells'][c]['majorities_interval'][0] <= real[c]['majorities'] <= reg['cells'][c]['majorities_interval'][1])
          for c in real if c != 'bc-complete-conf'}
    res['C3'] = dict(cells=c3, passed=all(v['passed'] for v in c3.values()))
    res['C4'] = dict(end=real['lone']['end'], majorities=real['lone']['majorities'],
                     passed=real['lone']['end'] <= 0.20 and real['lone']['majorities'] == 0)
    d5 = real['bc-complete']['end'] - real['tg-complete']['end']
    res['C5'] = dict(real=d5, interval=reg['C5_interval'], passed=reg['C5_interval'][0] <= d5 <= reg['C5_interval'][1])
    if 'bc-complete-conf' in real:
        d6 = real['bc-complete-conf']['end'] - real['bc-complete']['end']
        res['C6 (control, not counted)'] = dict(real=d6, interval=reg['C6_interval'],
                                                inside=reg['C6_interval'][0] <= d6 <= reg['C6_interval'][1])
    passed = all(res[k]['passed'] for k in ('C1', 'C2', 'C3', 'C4', 'C5'))
    out = dict(registration_sha256=sha(DATA / 'registration.json'), real=real, criteria=res, passed=passed)
    (Path(a.run) / 'evaluation.json').write_text(json.dumps(out, indent=1))
    for k, v in res.items():
        print(k, json.dumps(v, default=lambda x: round(x, 3) if isinstance(x, float) else x))
    print('TEST PASSED' if passed else 'TEST FAILED')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['design', 'register', 'evaluate'])
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2); ap.add_argument('--run')
    a = ap.parse_args()
    {'design': cmd_design, 'register': cmd_register, 'evaluate': cmd_evaluate}[a.cmd](a)


if __name__ == '__main__':
    main()
