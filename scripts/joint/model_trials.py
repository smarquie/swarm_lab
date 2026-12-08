"""Planted single-agent trials for the extended agent model (design doc, section 6.4). PAID unless --dry.

    python scripts/joint/model_trials.py design
    python scripts/joint/model_trials.py run [--dry] [--types a,b] [--resume RUN_DIR]
    python scripts/joint/model_trials.py report --run RUN_DIR

One trial = one agent, one call, in exactly the swarm prompt (swarm_lab/joint/swarm.py), at round t = 1, 2 or 3 of a
planted situation: its own seat's records, records planted as received from 1 to 4 neighbours (sent by them in
earlier rounds), the neighbours' planted answers and confidences, and the agent's own planted earlier messages.
The planted records are built so that the record holds a controlled number of complete combinations ruling out
rivals (0 to all), incomplete combinations, and unrelated records; neighbours' answers are x*, a rival the record
rules out, a rival it does not, or the witnesses' favourite. The reply gives the report, the answer and the records
sent: what psi (inference from L records), phi (fitting a rule) and nu (sending pieces) are estimated from, with
every other parameter fixed at the validated model's values.

Design: 1,200 trials (the same for every LLM): 600 on level H3-K10-bal (chains of 3), 300 on H4-K10 (chains of 4,
fitting records not balanced), 300 on L2-d4 (chains of 2, 7 candidates). 20% held out. Data: data/joint/model_trials;
runs: runs/joint/<stamp>-model-trials."""
import sys, json, time, argparse, threading, collections
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.joint import problems as J, swarm as S
from swarm_lab.learning import protocol as pr, runner as R

DATA = ROOT / 'data/joint/model_trials'
RUNS = ROOT / 'runs/joint'
CONFIG = ROOT / 'learning_gpt_sat.yaml'
SEED, BUDGET = 5051, 40.0
PLAN = [('H3-K10-bal', 30, 20), ('H4-K10', 15, 20), ('L2-d4', 15, 20)]     # level, problems, trials per problem
TYPES = ['deepseek', 'qwen', 'glm', 'gpt']
N_NODES = 8


def plant(p, rng):
    """One planted situation: returns a JSwarm whose agent 0 is the trial agent, ready for messages(0)."""
    t = int(rng.integers(1, 4))
    n = int(rng.integers(1, 5))
    seat = int(rng.integers(p.N))
    # network: agent 0 hears nodes 1..n
    adj = np.zeros((N_NODES, N_NODES), int)
    adj[0, 1:n + 1] = 1
    others = [s for s in range(p.N) if s != seat]
    rng.shuffle(others)
    node_of_seat = [0] * p.N
    node_of_seat[seat] = 0
    for k, s in enumerate(others):
        node_of_seat[s] = k + 1
    sw = S.JSwarm(p, adj, node_of_seat=node_of_seat, rng=rng)
    own = set(p.seats[seat])
    combos = [list(c) for c in p.meta['combos']]
    rng.shuffle(combos)
    n_complete = int(rng.integers(0, len(combos) + 1))
    planted = []
    for c in combos[:n_complete]:
        planted += [x for x in c if x not in own]
    for c in combos[n_complete:]:                      # some incomplete combinations
        if rng.random() < 0.4:
            missing = [x for x in c if x not in own]
            if len(missing) >= 2:
                keep = list(rng.choice(missing, int(rng.integers(1, len(missing))), replace=False))
                planted += keep
    pool = [c for c in p.verified_ids() if c not in own and c not in planted]
    planted += list(rng.choice(pool, min(len(pool), int(rng.integers(0, 5))), replace=False))
    planted = list(dict.fromkeys(str(x) for x in planted))
    rng.shuffle(planted)
    # who sent what when: each neighbour sends at most 3 records per round
    slots = [(s, k) for s in range(t) for k in range(1, n + 1) for _ in range(3)]
    rng.shuffle(slots)
    sent = collections.defaultdict(list)
    kept = []
    for c, (s, k) in zip(planted, slots):
        sent[(s, k)].append(c)
        kept.append(c)
    # answers: x*, a rival the final record rules out, a rival it does not, or the witnesses' favourite
    rec_ids = list(own) + kept
    out = J.eliminated(p, rec_ids)
    alive = [y for y in range(p.K) if y not in out and y != p.truth]
    G = np.zeros(p.K)
    for c in p.shared:
        G += np.log(np.asarray(p.clues[c].lam, float))
    fav = int(np.argmax(G))

    def answer():
        u = rng.random()
        if u < 0.25:
            return p.truth
        if u < 0.5 and out:
            return int(rng.choice(sorted(out)))
        if u < 0.8 and alive:
            return int(rng.choice(alive))
        return fav
    rows = []
    for s in range(t):
        row = []
        for node in range(N_NODES):
            if 1 <= node <= n:
                a = answer()
                send = sent.get((s, node), [])
            elif node == 0:
                a = int(rng.integers(p.K))
                send = list(rng.choice(sorted(own), min(len(own), int(rng.integers(0, 4))), replace=False)) if own else []
            else:
                a, send = 0, []
            kap = float(rng.choice([0.25, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9]))
            rep = np.full(p.K, (1 - kap) / (p.K - 1)); rep[a] = kap
            row.append(dict(a=int(a), kappa=kap, send=[str(x) for x in send], report=rep.tolist(), ruled_out={},
                            could=[], status=None, raw='', filled=False))
        rows.append(row)
    # the agent's record: own, shared, and what it received (labels follow sw.order[0])
    sw.msgs = rows
    lab = {j: k for k, j in enumerate(sw.order[0], start=1)}
    for s in range(t):
        for j in sw.order[0]:
            for c in rows[s][j]['send']:
                if c not in sw.record[0]:
                    sw.record[0][c] = ['relayed', s, lab[j]]
    return sw, dict(t=t, n=n, seat=seat, n_complete=n_complete, planted=kept)


def state_of(sw):
    return dict(adj=sw.adj.tolist(), node_of_seat=sw.node_of_seat, order=[[int(x) for x in o] for o in sw.order],
                cand_order=[[int(x) for x in o] for o in sw.cand_order], record0=sw.record[0],
                msgs=[[dict(m, report=list(m['report'])) for m in row] for row in sw.msgs])


def restore(p, st):
    sw = S.JSwarm(p, np.array(st['adj']), node_of_seat=st['node_of_seat'], rng=np.random.default_rng(0))
    sw.order = [list(o) for o in st['order']]
    sw.cand_order = [list(o) for o in st['cand_order']]
    sw.record[0] = {c: list(o) for c, o in st['record0'].items()}
    sw.msgs = st['msgs']
    return sw


def cmd_design(a):
    if (DATA / 'trials.json').exists():
        sys.exit(f'{DATA} exists: a design is never regenerated')
    rng = np.random.default_rng(SEED)
    probs, trials = [], []
    for level, n_p, n_t in PLAN:
        for j in range(n_p):
            p = J.generate_level(rng, level, K=7, N=8, pid=f'mt-{level}-{j:03d}')
            assert p is not None and J.check(p)['ok']
            probs.append(p)
            for k in range(n_t):
                sw, info = plant(p, rng)
                trials.append(dict(key=f'{p.pid}:{k:02d}', pid=p.pid, level=level, holdout=bool(rng.random() < 0.2),
                                   **info, state=state_of(sw)))
    DATA.mkdir(parents=True, exist_ok=True)
    J.save_problems(DATA / 'problems.json', probs)
    (DATA / 'trials.json').write_text(json.dumps(trials))
    nc = [t['n_complete'] for t in trials]
    print(f'{len(probs)} problems, {len(trials)} trials -> {DATA}; complete combinations per trial: '
          f'mean {np.mean(nc):.1f}, range {min(nc)}-{max(nc)}')


class Dry:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def generate(self, msgs, temperature, max_tokens, tag=''):
        u = msgs[1]['content']
        names = u.split('Candidates: ')[1].split('\n')[0].rstrip('.').split(', ')
        ids = [l.split('[')[1][:4] for l in u.split('Your verified records:')[1].split('\n') if '[' in l]
        class Rep: pass
        r = Rep()
        r.text = 'thinking\n' + json.dumps({'probabilities': {x: 1 / len(names) for x in names},
                                            'answer': str(self.rng.choice(names)),
                                            'send': [str(x) for x in self.rng.choice(ids, min(2, len(ids)), replace=False)] if ids else [],
                                            'ruled_out': {}})
        return r


def cmd_run(a):
    cfg = R.load_ls_config(CONFIG)
    pr.set_version('ls-4')
    probs = J.load_problems(DATA / 'problems.json')
    trials = json.loads((DATA / 'trials.json').read_text())
    types = a.types.split(',') if a.types else TYPES
    if a.resume:
        rdir = Path(a.resume)
    else:
        rdir = RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}-model-trials{'-dry' if a.dry else ''}"
        rdir.mkdir(parents=True)
        (rdir / 'meta.json').write_text(json.dumps(dict(design=str(DATA), types=types, dry=a.dry,
                                                        temperature=cfg['temperature'], max_tokens=S.MAX_TOKENS)))
    if a.dry:
        clients = {g: Dry(i) for i, g in enumerate(types)}
    else:
        agents, _ = R.make_agents(dict(cfg, agents=types, budget_usd=BUDGET), False, rdir)
        clients = {g: agents[g].client for g in types}
    fn = rdir / 'replies.jsonl'
    done = {json.loads(l)['key'] for l in open(fn)} if fn.exists() else set()
    jobs = [(g, t) for t in trials for g in types if f"{g}:{t['key']}" not in done]
    print(f'{len(trials)} trials x {len(types)} LLMs, {len(jobs)} calls to make -> {rdir}', flush=True)
    lock = threading.Lock()
    count = [0]

    def one(job):
        g, t = job
        p = probs[t['pid']]
        sw = restore(p, t['state'])
        try:
            out = S.call_agent(clients[g], sw, 0, f"{g}:{t['key']}", cfg['temperature'])
            err = None
        except Exception as e:
            out, err = dict(report=None, a=None, send=[], ruled_out={}, status=['error'], raw=''), f'{type(e).__name__}: {str(e)[:200]}'
        row = dict(key=f"{g}:{t['key']}", type=g, trial=t['key'], pid=t['pid'], level=t['level'], t=t['t'],
                   holdout=t['holdout'], report=None if out['report'] is None else [float(x) for x in out['report']],
                   a=out['a'], send=out.get('send') or [], ruled_out={str(k): v for k, v in (out.get('ruled_out') or {}).items()},
                   status=out.get('status'), retried=bool(out.get('retried')), raw=out.get('raw', ''), error=err)
        with lock:
            with open(fn, 'a') as f:
                f.write(json.dumps(row) + '\n')
            count[0] += 1
            if count[0] % 200 == 0:
                print(f'  {count[0]} / {len(jobs)}', flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, jobs))
    print(f'done: {rdir}')


def cmd_report(a):
    probs = J.load_problems(DATA / 'problems.json')
    trials = {t['key']: t for t in json.loads((DATA / 'trials.json').read_text())}
    rows = list({r['key']: r for r in (json.loads(l) for l in open(Path(a.run) / 'replies.jsonl'))}.values())
    ok = [r for r in rows if r['a'] is not None]
    print(f'{len(rows)} replies, {len(rows) - len(ok)} unreadable or failed')
    res = {}
    for g in sorted({r['type'] for r in ok}):
        rs = [r for r in ok if r['type'] == g]
        by_level = collections.defaultdict(list)
        send_kind = collections.Counter(); send_in = [0, 0]; n_send = []
        right_by_n = collections.defaultdict(list)
        for r in rs:
            p, t = probs[r['pid']], trials[r['trial']]
            st = t['state']
            ids = list(st['record0'])
            out = J.eliminated(p, ids)
            share = len(out) / (p.K - 1)
            right_by_n[min(4, int(share * 4))].append(r['a'] == p.truth)
            by_level[r['level']].append(r['a'] == p.truth)
            from swarm_lab.joint import modelx as X
            combos, _ = X.combos_joint(p, ids)
            inc = set().union(*[c[0] for c in combos if c[2] >= 2]) if combos else set()
            sends = [c for c in r['send'] if c in st['record0']]
            n_send.append(len(sends))
            for c in sends:
                send_kind[p.clues[c].kind] += 1
                send_in[0 if c in inc else 1] += 1
        res[g] = dict(n=len(rs), right_by_share={k: float(np.mean(v)) for k, v in right_by_n.items()},
                      sends_mean=float(np.mean(n_send)), send_kind=dict(send_kind), send_in_combo=send_in)
        print(f'\n{g} ({len(rs)} trials): right share by share of rivals the record rules out '
              f"(0-25%, 25-50%, 50-75%, 75-99%, all): " +
              ' '.join(f'{np.mean(right_by_n[k]):.2f}' if right_by_n[k] else ' -  ' for k in range(5)))
        print(f'   records sent per reply {np.mean(n_send):.2f}; kinds {dict(send_kind)}; '
              f'in a complete combination {send_in[0]}, not {send_in[1]}')
    (Path(a.run) / 'report.json').write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['design', 'run', 'report'])
    ap.add_argument('--dry', action='store_true'); ap.add_argument('--types'); ap.add_argument('--resume')
    ap.add_argument('--run'); ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    {'design': cmd_design, 'run': cmd_run, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
