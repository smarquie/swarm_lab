"""Stage C of the joint-reasoning design: real swarms on joint-reasoning problems. PAID unless --dry.

    python scripts/joint/swarm_test.py design                     problems, placements and swarm jobs (no API calls)
    python scripts/joint/swarm_test.py run --pilot [--dry]         the pilot: 2 swarms in each of 3 cells
    python scripts/joint/swarm_test.py run [--dry]                 every swarm (resumable with --resume RUN_DIR)
    python scripts/joint/swarm_test.py report --run RUN_DIR

Question: agents alone cannot find the culprit (one-seat trials: 3-15%, chance); can a swarm, and under which
network and which placement of the records? Every swarm carries its own baseline: at round 0 no message has been
sent, so round-0 answers are the agents alone.

Design: level H3-K10 (10 candidates; each rival cleared only by a chain of 3 records held by 3 different agents).
8 agents, 2 of each LLM (DeepSeek, Qwen, GLM, GPT), seats assigned to LLMs at random per swarm. Rounds 0-8.
Each agent reasons privately in writing each round, then sends up to 3 records (verbatim) with its answer.
Cells (20 swarms each, the same 20 problems in every cell):
  complete          every agent hears every other (placement irrelevant)
  circ4-far         each agent hears 4; chains placed as far apart as possible
  ring-near         each agent hears 2; chains placed close together
  ring-far          each agent hears 2; chains placed far apart
  oneway-far        each agent hears only the previous one (information goes one way round); chains far apart
Data: data/joint/swarms/{problems.json, jobs.json}; runs: runs/joint/<stamp>-swarms/swarms.jsonl.

--design bal (step 1 and 2 after the main run, 7 Dec 2026):
  The generator gave x* a record showing it fits a rule on 70% of attributes, rivals rarely (2.2 such records for
  x* against 0.5 per rival), so "fits a rule" pointed to x*. Level H3-K10-bal gives every candidate exactly 2 such
  records (each kept apart from its rule's chain) and has about the same number of records (37).
  Cells, 20 new balanced problems each: complete, circ4-far, ring-far, and isolated (8 agents who hear no one,
  same prompt and 9 rounds: the individual with its own share and time to think). Plus isolated on the 20
  problems of the main run. 100 swarms. Data: data/joint/swarms-bal; runs: runs/joint/<stamp>-swarms-bal.

--design long: the balanced run's circ4-far and ring-far swarms (same problems, placements, line-ups, seeds) with
  rounds 0-14. 40 swarms. Data: data/joint/swarms-long; runs: runs/joint/<stamp>-swarms-long."""
import sys, json, time, argparse, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.joint import problems as J, swarm as S
from swarm_lab.learning import protocol as pr, runner as R

DATA = ROOT / 'data/joint/swarms'
DATA_BAL = ROOT / 'data/joint/swarms-bal'
DATA_LONG = ROOT / 'data/joint/swarms-long'
DATA_TGT = ROOT / 'data/joint/swarms-targeted'
DATA_TEST = ROOT / 'data/joint/swarms-test'      # registered test: scripts/joint/register_test.py
PILOT_TGT = [('complete', 2), ('ring-far', 1)]
T_LONG = 14
CELLS_BAL = {'complete': ('complete', 'random'), 'circ4-far': ('circulant4', 'far'), 'ring-far': ('ring', 'far'),
             'isolated': ('isolated', 'random')}
PILOT_BAL = [('complete', 2), ('isolated', 1)]
RUNS = ROOT / 'runs/joint'
CONFIG = ROOT / 'learning_gpt_sat.yaml'
LEVEL, N_PROBLEMS, T, SEED, BUDGET = 'H3-K10', 20, 8, 4041, 120.0
CELLS = {'complete': ('complete', 'random'), 'circ4-far': ('circulant4', 'far'), 'ring-near': ('ring', 'near'),
         'ring-far': ('ring', 'far'), 'oneway-far': ('oneway-ring', 'far')}
PILOT = [('complete', 2), ('ring-far', 2), ('oneway-far', 2)]
TYPES = ['deepseek', 'qwen', 'glm', 'gpt']


def data_dir(a):
    return {'bal': DATA_BAL, 'long': DATA_LONG, 'targeted': DATA_TGT, 'test': DATA_TEST}.get(a.design, DATA)


def cmd_design(a):
    if a.design == 'bal':
        return design_bal()
    if a.design == 'long':
        return design_long()
    if a.design == 'targeted':
        return design_targeted()
    if a.design == 'test':
        sys.exit('the test design is made by scripts/joint/register_test.py design')
    if (DATA / 'jobs.json').exists():
        sys.exit(f'{DATA} exists: a design is never regenerated')
    rng = np.random.default_rng(SEED)
    probs = []
    for j in range(N_PROBLEMS):
        p = J.generate_level(rng, LEVEL, pid=f'sw-{LEVEL}-{j:03d}')
        assert p is not None and J.check(p)['ok']
        probs.append(p)
    jobs = []
    for cell, (net, how) in CELLS.items():
        adj = S.network(net)
        for p in probs:
            node_of_seat, g = S.place(p, adj, how, rng)
            types = [TYPES[k % 4] for k in rng.permutation(8)]
            jobs.append(dict(key=f'{cell}:{p.pid}', cell=cell, network=net, placement=how, pid=p.pid,
                             adj=adj.tolist(), node_of_seat=node_of_seat, gather=g, types=types, T=T,
                             seed=int(rng.integers(2 ** 31))))
    DATA.mkdir(parents=True, exist_ok=True)
    J.save_problems(DATA / 'problems.json', probs)
    (DATA / 'jobs.json').write_text(json.dumps(jobs))
    print(f'{len(probs)} problems, {len(jobs)} swarms -> {DATA}')
    for cell in CELLS:
        g = [j['gather'] for j in jobs if j['cell'] == cell]
        print(f'  {cell:11s} mean rounds needed to gather a chain (lower bound): {np.mean(g):.2f}')


def design_bal():
    D = DATA_BAL
    if (D / 'jobs.json').exists():
        sys.exit(f'{D} exists: a design is never regenerated')
    rng = np.random.default_rng(SEED + 7)
    probs = []
    for j in range(N_PROBLEMS):
        p = J.generate_level(rng, 'H3-K10-bal', pid=f'sw-H3-K10-bal-{j:03d}')
        assert p is not None and J.check(p)['ok']
        probs.append(p)
    orig = list(J.load_problems(DATA / 'problems.json').values())        # the main run's problems, for isolated
    jobs = []
    for cell, (net, how) in CELLS_BAL.items():
        adj = S.network(net)
        for p in probs:
            node_of_seat, g = S.place(p, adj, how, rng)
            jobs.append(dict(key=f'{cell}:{p.pid}', cell=cell, network=net, placement=how, pid=p.pid, adj=adj.tolist(),
                             node_of_seat=node_of_seat, gather=g, types=[TYPES[k % 4] for k in rng.permutation(8)],
                             T=T, seed=int(rng.integers(2 ** 31))))
    adj = S.network('isolated')
    for p in orig:
        node_of_seat, g = S.place(p, adj, 'random', rng)
        jobs.append(dict(key=f'isolated-orig:{p.pid}', cell='isolated-orig', network='isolated', placement='random',
                         pid=p.pid, adj=adj.tolist(), node_of_seat=node_of_seat, gather=g,
                         types=[TYPES[k % 4] for k in rng.permutation(8)], T=T, seed=int(rng.integers(2 ** 31))))
    D.mkdir(parents=True, exist_ok=True)
    J.save_problems(D / 'problems.json', probs + orig)
    (D / 'jobs.json').write_text(json.dumps(jobs))
    print(f'{len(probs)} balanced problems (+{len(orig)} from the main run), {len(jobs)} swarms -> {D}')


def design_long():
    """The balanced run's circ4-far and ring-far swarms again, same problems, placements, line-ups and seeds, with
    rounds 0-14 instead of 0-8: do sparse networks fail, or are they slow?"""
    D = DATA_LONG
    if (D / 'jobs.json').exists():
        sys.exit(f'{D} exists: a design is never regenerated')
    bal = json.loads((DATA_BAL / 'jobs.json').read_text())
    jobs = [dict(j, key='long-' + j['key'], cell=j['cell'] + '-long', T=T_LONG) for j in bal
            if j['cell'] in ('circ4-far', 'ring-far')]
    probs = J.load_problems(DATA_BAL / 'problems.json')
    keep = sorted({j['pid'] for j in jobs})
    D.mkdir(parents=True, exist_ok=True)
    J.save_problems(D / 'problems.json', [probs[q] for q in keep])
    (D / 'jobs.json').write_text(json.dumps(jobs))
    print(f'{len(jobs)} swarms, rounds 0-{T_LONG} -> {D}')


def design_targeted():
    """The balanced run's complete, circ4-far and ring-far swarms again (same problems, placements, line-ups, seeds,
    rounds 0-8) under the targeted protocol: each agent sends each neighbour at most one record chosen for it, and
    states its confidence as defined in the prompt (100% only with every rival ruled out)."""
    D = DATA_TGT
    if (D / 'jobs.json').exists():
        sys.exit(f'{D} exists: a design is never regenerated')
    bal = json.loads((DATA_BAL / 'jobs.json').read_text())
    jobs = [dict(j, key='tgt-' + j['key'], cell=j['cell'] + '-tgt', protocol='targeted') for j in bal
            if j['cell'] in ('complete', 'circ4-far', 'ring-far')]
    probs = J.load_problems(DATA_BAL / 'problems.json')
    keep = sorted({j['pid'] for j in jobs})
    D.mkdir(parents=True, exist_ok=True)
    J.save_problems(D / 'problems.json', [probs[q] for q in keep])
    (D / 'jobs.json').write_text(json.dumps(jobs))
    print(f'{len(jobs)} swarms, targeted protocol, rounds 0-{T} -> {D}')


class DryClient:
    """Random but well-formed replies: names a candidate, sends random records it holds."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def generate(self, msgs, temperature, max_tokens, tag=''):
        u = msgs[1]['content']
        names = u.split('Candidates: ')[1].split('\n')[0].rstrip('.').split(', ')
        ids = [l.split('[')[1][:4] for l in u.split('Your verified records:')[1].split('\n') if '[' in l]
        class Rep: pass
        rep = Rep()
        send = list(self.rng.choice(ids, min(3, len(ids)), replace=False)) if ids else []
        if 'Your neighbours this round:' in u:                 # targeted protocol: one record per neighbour
            labs = [x.strip().rstrip('.') for x in u.split('Your neighbours this round:')[1].split('\n')[0].split(',')]
            send = {lab: (str(self.rng.choice(ids)) if ids and self.rng.random() < 0.8 else 'none') for lab in labs}
        else:
            send = [str(x) for x in send]
        rep.text = ('Reasoning...\n' + json.dumps({'probabilities': {n: 1 / len(names) for n in names},
                    'answer': str(self.rng.choice(names)), 'send': send, 'ruled_out': {}}))
        return rep


def run_one(job, p, clients, temperature, inner=8):
    Eng = S.JSwarmT if job.get('protocol') == 'targeted' else S.JSwarm
    sw = Eng(p, np.array(job['adj']), node_of_seat=job['node_of_seat'], rng=np.random.default_rng(job['seed']))
    sw.conf = bool(job.get('conf_instr'))
    rng = np.random.default_rng(job['seed'] + 1)
    for t in range(job['T'] + 1):
        def turn(i):
            try:
                return S.call_agent(clients[job['types'][i]], sw, i, f"{job['key']}:t{t}:a{i}", temperature)
            except Exception as e:
                return dict(report=None, a=None, send=[], ruled_out={}, status=[f'error:{type(e).__name__}'],
                            raw=str(e)[:300])
        with ThreadPoolExecutor(max_workers=inner) as ex:
            outs = list(ex.map(turn, range(sw.N)))
        ds = []
        for i, o in enumerate(outs):
            if o['report'] is None or o['a'] is None:           # unreadable after one retry: repeat the last answer
                prev = sw.msgs[-1][i] if sw.msgs else None
                rep = np.array(prev['report']) if prev else np.full(p.K, 1 / p.K)
                a_ = prev['a'] if prev else int(rng.integers(p.K))
                o = dict(o, report=rep, a=a_, send=[], send_to={}, filled=True)
            ds.append(o)
        sw.commit(ds)
    return dict(key=job['key'], cell=job['cell'], pid=p.pid, types=job['types'], node_of_seat=job['node_of_seat'],
                gather=job['gather'], T=job['T'], msgs=sw.msgs, outcomes=S.outcomes(sw))


def cmd_run(a):
    cfg = R.load_ls_config(CONFIG)
    pr.set_version('ls-4')
    D = data_dir(a)
    probs = J.load_problems(D / 'problems.json')
    jobs = json.loads((D / 'jobs.json').read_text())
    if a.pilot:
        pick = []
        for cell, n in {'bal': PILOT_BAL, 'targeted': PILOT_TGT}.get(a.design, PILOT):
            pick += [j for j in jobs if j['cell'] in (cell, cell + '-tgt')][:n]
        jobs = pick
    if a.resume:
        rdir = Path(a.resume)
    else:
        rdir = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}-swarms{'-' + a.design if a.design != 'main' else ''}{'-pilot' if a.pilot else ''}{'-dry' if a.dry else ''}"
        rdir.mkdir(parents=True)
        (rdir / 'meta.json').write_text(json.dumps(dict(design=str(D), level=LEVEL, T=T, M=S.M_SEND, pilot=a.pilot, dry=a.dry,
                                                        temperature=cfg['temperature'], max_tokens=S.MAX_TOKENS)))
    if a.dry:
        clients = {g: DryClient(i) for i, g in enumerate(TYPES)}
    else:
        agents, ledger = R.make_agents(dict(cfg, agents=TYPES, budget_usd=12.0 if a.pilot else (70.0 if a.design == 'test' else 60.0 if a.design in ('bal', 'long', 'targeted') else BUDGET)), False, rdir)
        clients = {g: agents[g].client for g in TYPES}
    fn = rdir / 'swarms.jsonl'
    done = {json.loads(l)['key'] for l in open(fn)} if fn.exists() else set()
    todo = [j for j in jobs if j['key'] not in done]
    print(f'{len(jobs)} swarms, {len(todo)} to run -> {rdir}')
    lock = threading.Lock()

    def one(job):
        try:
            r = run_one(job, probs[job['pid']], clients, cfg['temperature'])
        except Exception as e:
            print(f"  {job['key']}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            return
        with lock:
            with open(fn, 'a') as f:
                f.write(json.dumps(r) + '\n')
        o = r['outcomes']
        print(f"  {job['key']}: correct share round 0 {o['accuracy'][0]:.2f} -> round {job['T']} {o['accuracy'][-1]:.2f}",
              flush=True)

    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        list(ex.map(one, todo))
    print(f'done: {rdir}')


def cmd_report(a):
    rows = [json.loads(l) for l in open(Path(a.run) / 'swarms.jsonl')]
    cells = list(dict.fromkeys(r['cell'] for r in rows))
    res = {}
    print(f"{'cell':11s} {'n':>3s} {'alone':>6s} {'final':>6s} {'major.':>6s} {'all':>5s} {'gather':>6s} "
          f"{'synth':>6s} {'bad':>5s} {'filled':>6s}")
    for c in cells:
        rs = [r for r in rows if r['cell'] == c]
        acc0 = np.mean([r['outcomes']['accuracy'][0] for r in rs])
        accT = np.mean([r['outcomes']['accuracy'][-1] for r in rs])
        maj = np.mean([r['outcomes']['majority'][-1] for r in rs])
        allc = np.mean([r['outcomes']['all_correct'] for r in rs])
        could = np.mean([r['outcomes']['could_all'][-1] for r in rs])
        syn = np.mean([sum(r['outcomes']['synthesis']) for r in rs])
        bad = np.mean([r['outcomes']['invalid_claims'] for r in rs])
        filled = np.mean([sum(m.get('filled', False) for row in r['msgs'] for m in row) for r in rs])
        curve = np.mean([r['outcomes']['accuracy'] for r in rs], axis=0)
        res[c] = dict(n=len(rs), alone=acc0, final=accT, majority=maj, all_correct=allc, someone_could_all=could,
                      synthesis=syn, invalid=bad, filled=filled, curve=curve.tolist())
        print(f'{c:11s} {len(rs):3d} {acc0:6.2f} {accT:6.2f} {maj:6.2f} {allc:5.2f} {could:6.2f} {syn:6.1f} {bad:5.1f} '
              f'{filled:6.1f}')
        print(f"{'':11s} share correct by round: " + ' '.join(f'{x:.2f}' for x in curve))
    print('\nalone = share stating x* at round 0 (no messages yet); final = at the last round; major. = a majority '
          'right at the end;\nall = every agent right at the end; gather = some agent holds every record needed to '
          'clear every rival;\nsynth = rivals validly ruled out using a record received from another agent; bad = '
          'invalid elimination claims; filled = unreadable replies.')
    (Path(a.run) / 'report.json').write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['design', 'run', 'report'])
    ap.add_argument('--dry', action='store_true'); ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--resume'); ap.add_argument('--run'); ap.add_argument('--parallel', type=int, default=6)
    ap.add_argument('--design', choices=['main', 'bal', 'long', 'targeted', 'test'], default='main')
    a = ap.parse_args()
    {'design': cmd_design, 'run': cmd_run, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
