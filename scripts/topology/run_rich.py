"""Richer topology experiments under the final model (gptline-sat). No API calls.

    python scripts/topology/run_rich.py EXPERIMENT OUT [--runs R] [--T 30] [--workers W] [--quick]

EXPERIMENT is one of
  optimise   E1: for a fixed number of links among 16 agents, search for the network that reaches the truth fastest
             (mean share of agents stating x* over rounds 1..T, common random numbers), then re-evaluate the best
             networks and the benchmarks on all problems.
  evidence   E2: the same networks with the record holders placed differently (same community or spread, on bridges
             or inside communities, close together or far apart).
  silent     E3: some agents never send the records they were dealt (they still relay records they receive), with
             1, 2 or 3 copies of each record in the swarm.
  directed   E4: one-way and hierarchical organisations (who hears whom is not symmetric): trees with a decider,
             one-way stars, listen-only observers, directed rings and circulants, teams with leaders.

The model is the registered gptline-sat (lean 10 parameters per type, saturating influence with K = 5, q0 of the
lean-r0 fit), exactly as in run_topology_sat.py. Problems: the main study's 60 problems (--problems, default
runs/topology/main/problems.json). Each experiment writes OUT/<experiment>/conditions.json and
runs.jsonl (one line per run) and is resumable: conditions already in runs.jsonl are skipped.
In a directed network adj[i][j] = 1 means that agent i sees agent j's messages."""
import sys, os, json, copy, zlib, argparse, itertools, multiprocessing as mp
import numpy as np, networkx as nx
sys.path[:0] = ['.', 'scripts', 'scripts/topology']
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr, model as mA
from swarm_lab.topology import families as FA
from swarm_lab.topology import propagation as PG
from swarm_lab.learning.swarm import Swarm

PARAMS = os.environ.get('TOPO_PARAMS', 'runs/learning_gpt_sat/sat-fit/params.json')
TYPES = ['deepseek', 'qwen', 'glm', 'gpt']
N = 16

# ---------------------------------------------------------------- model set-up (identical to run_topology_sat.py)
_SILENT = {'mode': None}


def setup():
    import variant_forms as VF
    import run_topology_sat as S
    VF.apply('sat')
    pr.set_version('ls-4')
    orig = mA.choice_probs

    def choice_probs_silent(base, opts, th):
        p = orig(base, opts, th)
        m = _SILENT['mode']
        if m is None:
            return p
        bad = opts.nO > 0 if m == 'own' else (opts.nO + opts.nR) > 0
        if bad.all():
            return p
        q = np.where(bad, 0.0, p)
        if q.sum() <= 0:                                    # every allowed option had ~0 probability: uniform on them
            q = (~bad).astype(float)
        return q / q.sum()

    mA.choice_probs = choice_probs_silent
    return S.load_params_sat(PARAMS)


def simulate(p, adj, types, params, T, rng, silent=()):
    """As learning_diagnose.simulate (one clue per message), with optional silent agents."""
    sw = Swarm(p, adj, 'full', rng=rng, M=1)
    by_type = {g: rng.normal(0.0, params[g].sigma, p.K) if params[g].sigma else None for g in sorted(set(types))}
    views = []
    silent = dict(silent) if not isinstance(silent, dict) else silent
    for _ in range(T + 1):
        vs = [sw.view(i) for i in range(sw.N)]
        ds = []
        for i in range(sw.N):
            _SILENT['mode'] = silent.get(i)
            d = mA.act(rng, p, vs[i], params[types[i]], offset=by_type[types[i]])
            ds.append(dict(a=d.a, cites=d.cites, report=d.report))
        _SILENT['mode'] = None
        sw.commit(ds)
        views.append(vs)
    return sw.msgs, views


def measures(p, msgs, views, T, groups=None):
    A = np.array([[m['a'] for m in row] for row in msgs]); n = A.shape[1]
    inf = np.array([[PG.is_informed(p, views[t][i]['record']) for i in range(n)] for t in range(T + 1)])
    first = lambda v: int(np.argmax(v)) if v.any() else T + 1
    allc = (A == p.truth).all(1)
    t_cons = None
    if allc[T]:
        t_cons = T
        while t_cons > 0 and allc[t_cons - 1]:
            t_cons -= 1
    v, c = np.unique(A[T], return_counts=True); k = int(np.argmax(c))
    corr = (A == p.truth).mean(1)
    out = dict(tau=first(inf.all(1)), tau50=first(inf.mean(1) >= 0.5), correct=corr.round(4).tolist(),
               auc=float(corr[1:].mean()), cc=bool(allc[T]), t_cons=t_cons, majority=bool(c[k] > n / 2 and v[k] == p.truth),
               stuck=bool(c[k] > n / 2 and v[k] != p.truth), final=float(corr[T]))
    for name, idx in (groups or {}).items():           # e.g. the decider of a tree, the observers
        out[f'{name}_final'] = float((A[T, idx] == p.truth).mean())
        out[f'{name}_auc'] = float((A[1:, idx] == p.truth).mean())
    return out


def types_for(j):
    return [TYPES[(s + j) % 4] for s in range(N)]


def adj_of(G, directed=False):
    if directed:
        return nx.to_numpy_array(G, nodelist=range(N), dtype=int).tolist()   # row i: whom i hears
    return nx.to_numpy_array(G, nodelist=range(N), dtype=int).tolist()


# ---------------------------------------------------------------- evidence placement helpers
def holders_of(p):
    E = set(p.elim_ids())
    return {c: [i for i, s in enumerate(p.seats) if c in s] for c in E}


def move_blocks(p, new_holders):
    """Copy of p whose holder blocks (PG.blocks, sorted by old holder) sit on new_holders, in order."""
    B = PG.blocks(p)
    assert len(new_holders) == len(B) and len(set(new_holders)) == len(B), (new_holders, len(B))
    q = copy.deepcopy(p)
    E = set(p.elim_ids())
    base = [[c for c in s if c not in E] for s in p.seats]
    for h_new, (h_old, bl) in zip(new_holders, sorted(B.items())):
        base[h_new] = base[h_new] + bl
    q.seats = base
    return q


def add_copies(p, copies, rng, avoid=()):
    """Copy of p in which every record is held by `copies` distinct seats: its holder plus copies - 1 seats that
    hold no record yet (drawn at random), so redundancy grows without making any seat decisive alone."""
    if copies <= 1:
        return p
    q = copy.deepcopy(p)
    E = set(p.elim_ids())
    free = [i for i in range(N) if not any(c in E for c in q.seats[i]) and i not in avoid]
    rng.shuffle(free)
    for h, bl in sorted(PG.blocks(p).items()):
        for _ in range(copies - 1):
            s = free.pop()
            q.seats[s] = q.seats[s] + list(bl)
    return q


def communities(G):
    from networkx.algorithms.community import greedy_modularity_communities
    return [sorted(c) for c in greedy_modularity_communities(G)]


def placement(G, p, how, rng):
    """Holder seats for the blocks of p under a placement rule."""
    d = len(PG.blocks(p))
    nodes = list(range(N))
    comm = communities(G)
    cid = {v: k for k, c in enumerate(comm) for v in c}
    bridge = [v for v in nodes if any(cid[u] != cid[v] for u in G.neighbors(v))]
    interior = [v for v in nodes if v not in bridge]
    dist = dict(nx.all_pairs_shortest_path_length(G))
    if how == 'random':
        return [int(x) for x in rng.choice(N, d, replace=False)]
    if how in ('together', 'together-interior'):
        big = [c for c in comm if len(c) >= d]
        c = list(big[rng.integers(len(big))])
        if how == 'together-interior':
            ci = [v for v in c if v in interior]
            c = ci if len(ci) >= d else c
        return [int(x) for x in rng.choice(c, d, replace=False)]
    if how in ('spread', 'spread-bridge', 'spread-interior'):
        # one holder per community, communities in random order; with fewer communities than holders the order
        # wraps round, always on distinct nodes
        order = list(rng.permutation(len(comm)))
        out = []
        for k in itertools.islice(itertools.cycle(order), 4 * N):
            if len(out) == d:
                break
            c = [v for v in comm[k] if v not in out]
            if how == 'spread-bridge':
                c = [v for v in c if v in bridge] or c
            elif how == 'spread-interior':
                c = [v for v in c if v in interior] or c
            if c:
                out.append(int(rng.choice(c)))
        assert len(out) == d
        return out
    if how in ('near', 'far'):
        sets = list(itertools.combinations(nodes, d))
        tot = np.array([sum(dist[a][b] for a, b in itertools.combinations(S, 2)) for S in sets])
        target = tot.min() if how == 'near' else tot.max()
        cand = [S for S, t in zip(sets, tot) if t == target]   # every set at the extreme, one drawn at random
        return [int(x) for x in cand[rng.integers(len(cand))]]
    raise ValueError(how)


# ---------------------------------------------------------------- networks
def named_networks():
    F = {lab: G for fam, lab, pos, G in FA.families(N)}
    return {
        'cycle': F['circulant d=2'],
        'circulant 4': F['circulant d=4'],
        'circulant 8': F['circulant d=8'],
        'complete': F['circulant d=15'],
        'star': F['hub-ring k=1'],
        'small-world (4 shortcuts)': F['shortcuts r=4 #1'],
        'random 4-regular': F['random 4-regular #1'],
        'preferential attachment': F['preferential attachment #1'],
        'core 5 + periphery': F['core 5 + periphery x2'],
        '4 cliques of 4, 1 bridge': F['4 cliques of 4, 1 bridge per pair'],
        '4 cliques of 4, 2 bridges': F['4 cliques of 4, 2 bridges per pair'],
        '2 cliques of 8': F['2 cliques of 8, 4 bridges'],
    }


def directed_networks():
    """(label, DiGraph with edge i -> j meaning i hears j, groups to report separately)."""
    D = {}
    def dg(edges):
        G = nx.DiGraph(); G.add_nodes_from(range(N)); G.add_edges_from(edges); return G
    # a tree of 16: root 0, three children 1-3, each with four leaves (4-7, 8-11, 12-15) ... 1+3+12 = 16
    parent = {c: 0 for c in (1, 2, 3)}
    for k, c in enumerate((1, 2, 3)):
        for l in range(4 + 4 * k, 8 + 4 * k):
            parent[l] = c
    up = [(par, ch) for ch, par in parent.items()]          # the parent hears the child
    down = [(ch, par) for ch, par in parent.items()]        # the child hears the parent
    D['tree, two-way'] = (dg(up + down), {'decider': [0]})
    D['tree, reports up only'] = (dg(up), {'decider': [0]})
    D['tree, up + decider broadcasts to all'] = (dg(up + [(v, 0) for v in range(1, N)]), {'decider': [0]})
    D['tree, down only'] = (dg(down), {'decider': [0]})
    D['star, two-way'] = (dg([(0, v) for v in range(1, N)] + [(v, 0) for v in range(1, N)]), {'hub': [0]})
    D['star, hub listens only'] = (dg([(0, v) for v in range(1, N)]), {'hub': [0]})
    D['star, hub broadcasts only'] = (dg([(v, 0) for v in range(1, N)]), {'hub': [0]})
    D['cycle, two-way'] = (dg([(i, (i + 1) % N) for i in range(N)] + [((i + 1) % N, i) for i in range(N)]), {})
    D['cycle, one-way'] = (dg([(i, (i + 1) % N) for i in range(N)]), {})
    D['circulant 4, two-way'] = (dg([(i, (i + k) % N) for i in range(N) for k in (1, 2, N - 1, N - 2)]), {})
    D['circulant 4, one-way (hears 4 ahead)'] = (dg([(i, (i + k) % N) for i in range(N) for k in (1, 2, 3, 4)]), {})
    # observers: 12 participants on a two-way circulant of degree 4; 4 observers each hear 4 participants, unheard
    part = list(range(12))
    E = [(part[i], part[(i + k) % 12]) for i in range(12) for k in (1, 2, 11, 10)]
    E += [(12 + o, part[(3 * o + q) % 12]) for o in range(4) for q in range(4)]
    D['12 on circulant 4 + 4 listen-only observers'] = (dg(E), {'observers': [12, 13, 14, 15], 'participants': part})
    # teams: four teams of four, complete inside; leaders 0, 4, 8, 12 form a complete core
    team = [list(range(4 * k, 4 * k + 4)) for k in range(4)]
    inside = [(a, b) for t in team for a in t for b in t if a != b]
    leaders = [t[0] for t in team]
    core = [(a, b) for a in leaders for b in leaders if a != b]
    D['teams, leaders two-way'] = (dg(inside + core), {'leaders': leaders})
    # leaders hear each other and their team; members hear only the other members (leader does not speak down)
    inside_up = [(a, b) for t in team for a in t for b in t if a != b and not (b == t[0])]
    D['teams, leaders listen only to their team'] = (dg(inside_up + core), {'leaders': leaders})
    return D


def check_directed():
    D = directed_networks()
    for lab, (G, g) in D.items():
        print(f'{lab:45s} edges {G.number_of_edges():3d}  in-degree of 0: {G.out_degree(0)}  '
              f'weakly connected {nx.is_weakly_connected(G)}')


# ---------------------------------------------------------------- jobs
def job(args):
    try:
        return _job(args)
    except Exception:
        import traceback
        return [dict(cond=args[0]['id'], error=traceback.format_exc())]


def _job(args):
    cond, problems, runs, T = args
    params = setup()
    rng = np.random.default_rng(zlib.crc32(cond['id'].encode()))
    adj = cond['adj']
    out = []
    for j, p in enumerate(problems):
        prng = np.random.default_rng(1000 + j)
        if cond.get('placement') and cond['placement'] != 'random':
            G = nx.Graph(); G.add_nodes_from(range(N)); G.add_edges_from(cond['edges'])
            p = move_blocks(p, placement(G, p, cond['placement'], prng))
        if cond.get('holders_in'):
            p = move_blocks(p, list(prng.choice(cond['holders_in'], len(PG.blocks(p)), replace=False)))
        silent = {}
        if cond.get('copies', 1) > 1:
            p = add_copies(p, cond['copies'], prng)
        types = types_for(j)
        sil = cond.get('silent')
        if sil == 'gpt':
            silent = {i: 'own' for i in range(N) if types[i] == 'gpt'}
        elif sil == 'one-holder-per-record':
            H = holders_of(p)
            silent = {int(prng.choice(hs)): 'own' for hs in H.values()}
        elif sil == 'one-copy-per-block':
            # one seat silent for each block of records: with c copies, c - 1 copies of every block still send
            E = set(p.elim_ids())
            groups = {}
            for i in range(N):
                key = frozenset(c for c in p.seats[i] if c in E)
                if key:
                    groups.setdefault(key, []).append(i)
            silent = {int(prng.choice(g)): 'own' for g in groups.values()}
        elif sil and sil.startswith('random'):
            k = int(sil.split('-')[1])
            silent = {int(i): 'own' for i in prng.choice(N, k, replace=False)}
        for r in range(runs):
            msgs, views = simulate(p, adj, types, params, T, rng, silent)
            out.append(dict(cond=cond['id'], problem=p.pid, run=r, n_silent=len(silent),
                            silent_holders=sum(1 for i in silent if any(c in set(p.elim_ids()) for c in p.seats[i])),
                            **measures(p, msgs, views, T, cond.get('groups'))))
    return out


def run_conditions(conds, problems, out, runs, T, workers):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'conditions.json').write_text(json.dumps(conds))
    fn = out / 'runs.jsonl'
    done = {json.loads(l)['cond'] for l in open(fn)} if fn.exists() else set()
    tasks = [(c, problems, runs, T) for c in conds if c['id'] not in done]
    print(f'{len(conds)} conditions, {len(tasks)} to run, {len(problems)} problems x {runs} runs', flush=True)
    with mp.Pool(workers) as pool, open(fn, 'a') as f, open(out / 'errors.log', 'a') as ferr:
        for i, res in enumerate(pool.imap_unordered(job, tasks)):
            if res and 'error' in res[0]:                       # the condition failed: logged, not saved
                ferr.write(f"=== {res[0]['cond']}\n{res[0]['error']}\n"); ferr.flush()
                print(f'  {i + 1}/{len(tasks)} {res[0]["cond"]}  FAILED (see errors.log)', flush=True)
                continue
            for r in res:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(f'  {i + 1}/{len(tasks)} {res[0]["cond"]}', flush=True)


def und(G):
    return dict(edges=[[int(u), int(v)] for u, v in G.edges()], adj=adj_of(G))


def exp_evidence(nets):
    conds = []
    for lab in ('4 cliques of 4, 1 bridge', '4 cliques of 4, 2 bridges', '2 cliques of 8', 'core 5 + periphery',
                'circulant 4', 'small-world (4 shortcuts)'):
        G = nets[lab]
        comm = communities(G)
        pls = ['random', 'near', 'far']
        if len(comm) >= 3:
            pls += ['together', 'together-interior', 'spread', 'spread-bridge', 'spread-interior']
        elif len(comm) == 2:
            pls += ['together', 'spread', 'spread-bridge', 'spread-interior']
        for pl in pls:
            conds.append(dict(id=f'{lab}|{pl}', network=lab, placement=pl, n_communities=len(comm), **und(G)))
    return conds


def exp_silent(nets):
    conds = []
    for lab in ('cycle', 'circulant 4', 'circulant 8', 'complete', 'star', 'small-world (4 shortcuts)',
                '4 cliques of 4, 1 bridge', 'core 5 + periphery'):
        for copies in (1, 2, 3):
            for sil in ('none', 'gpt', 'one-holder-per-record', 'one-copy-per-block'):
                if sil == 'one-copy-per-block' and copies == 1:
                    continue                                # identical to 'all holders' with one copy
                if sil == 'one-holder-per-record' and copies == 1:
                    sil_id = 'all holders'                  # with one copy, one silent holder per record = all of them
                else:
                    sil_id = sil
                conds.append(dict(id=f'{lab}|copies {copies}|silent {sil_id}', network=lab, copies=copies,
                                  silent=None if sil == 'none' else sil, **und(nets[lab])))
    return conds


def exp_directed():
    conds = []
    for lab, (G, groups) in directed_networks().items():
        adj = nx.to_numpy_array(G, nodelist=range(N), dtype=int).tolist()
        heard = [v for v in range(N) if G.in_degree(v) > 0]     # someone hears v
        c = dict(id=lab, network=lab, adj=adj, edges=[[int(u), int(v)] for u, v in G.edges()], groups=groups,
                 directed=True)
        conds.append(dict(c, id=f'{lab}|holders anywhere'))
        if 3 <= len(heard) < N:                               # problems have up to 3 holders
            conds.append(dict(c, id=f'{lab}|holders among the heard', holders_in=heard))
    return conds


# ---------------------------------------------------------------- E1: optimisation
def score_graph(args):
    edges, problems, seeds, T = args
    params = setup()
    G = nx.Graph(); G.add_nodes_from(range(N)); G.add_edges_from(edges)
    adj = adj_of(G)
    s = []
    for j, (p, sd) in enumerate(zip(problems, seeds)):
        rng = np.random.default_rng(sd)
        msgs, views = simulate(p, adj, types_for(j), params, T, rng)
        A = np.array([[m['a'] for m in row] for row in msgs])
        s.append((A[1:] == p.truth).mean())
    return float(np.mean(s))


def anneal(args):
    try:
        return _anneal(args)
    except Exception:
        import traceback
        return dict(m=args[0], chain=args[6], error=traceback.format_exc())


def _anneal(args):
    """One search chain: edge moves (remove one link, add one non-link, stay connected), accepted if the score on
    the chain's fixed problems and seeds rises, or with probability exp(gain / temp)."""
    m, start, problems, seeds, T, steps, chain, temp0 = args
    params = setup()
    rng = np.random.default_rng(10_000 + 97 * m + chain)
    if start == 'random':
        G = FA.erdos_renyi(N, m, 500 + 31 * m + chain)
    else:                                                   # a circulant-like start with exactly m links
        G = nx.circulant_graph(N, [1]); extra = [(i, (i + k) % N) for k in range(2, N // 2 + 1) for i in range(N)]
        for e in extra:
            if G.number_of_edges() >= m:
                break
            if not G.has_edge(*e):
                G.add_edge(*e)
    def sc(G):
        return score_graph(([list(e) for e in G.edges()], problems, seeds, T))
    cur = sc(G); best, bestG = cur, G.copy()
    trace = [cur]
    for k in range(steps):
        temp = temp0 * (1 - k / steps)
        H = G.copy()
        E = list(H.edges()); NE = [e for e in itertools.combinations(range(N), 2) if not H.has_edge(*e)]
        H.remove_edge(*E[rng.integers(len(E))]); H.add_edge(*NE[rng.integers(len(NE))])
        if not nx.is_connected(H):
            trace.append(cur); continue
        s = sc(H)
        if s >= cur or (temp > 0 and rng.random() < np.exp((s - cur) / temp)):
            G, cur = H, s
            if cur > best:
                best, bestG = cur, G.copy()
        trace.append(cur)
    return dict(m=m, chain=chain, start=start, best=best, edges=[[int(u), int(v)] for u, v in bestG.edges()], trace=trace)


def describe(G):
    deg = [d for _, d in G.degree()]
    return dict(m=G.number_of_edges(), diameter=nx.diameter(G), mean_dist=nx.average_shortest_path_length(G),
                lambda2=float(sorted(nx.laplacian_spectrum(G))[1]), deg_min=min(deg), deg_max=max(deg),
                deg_sd=float(np.std(deg)), clustering=nx.average_clustering(G),
                modularity=float(nx.algorithms.community.modularity(G, communities(G))),
                girth=nx.girth(G))


def exp_optimise(problems, out, a):
    out.mkdir(parents=True, exist_ok=True)
    budgets = [24, 32, 48, 64] if not a.quick else [32]
    train = problems[:a.train]                                   # search problems; all 60 for the final evaluation
    seeds = [7000 + j for j in range(len(train))]
    tasks = []
    fn = out / 'chains.jsonl'
    done = {(json.loads(l)['m'], json.loads(l)['chain']) for l in open(fn)} if fn.exists() else set()
    for m in budgets:
        for ch in range(a.chains):
            if (m, ch) not in done:
                tasks.append((m, 'random' if ch % 2 == 0 else 'lattice', train, seeds, a.T, a.steps, ch, a.temp))
    print(f'{len(tasks)} chains to run ({a.steps} steps, {len(train)} problems each)', flush=True)
    with mp.Pool(a.workers) as pool, open(fn, 'a') as f, open(out / 'errors.log', 'a') as ferr:
        for res in pool.imap_unordered(anneal, tasks):
            if 'error' in res:
                ferr.write(f"=== chain m={res['m']} #{res['chain']}\n{res['error']}\n"); ferr.flush()
                print(f"  m={res['m']} chain {res['chain']} FAILED (see errors.log)", flush=True)
                continue
            f.write(json.dumps(res) + '\n'); f.flush()
            print(f"  m={res['m']} chain {res['chain']} ({res['start']}): best {res['best']:.4f} from {res['trace'][0]:.4f}", flush=True)
    # final evaluation: the best network of each budget against benchmarks with the same number of links
    chains = [json.loads(l) for l in open(fn)]
    if len(chains) < len(budgets) * a.chains:
        print(f'only {len(chains)} of {len(budgets) * a.chains} chains finished: see errors.log; not evaluating', flush=True)
        return
    conds = []
    for m in budgets:
        cs = sorted([c for c in chains if c['m'] == m], key=lambda c: -c['best'])
        for k, c in enumerate(cs[:2]):
            G = nx.Graph(); G.add_nodes_from(range(N)); G.add_edges_from(c['edges'])
            conds.append(dict(id=f'optimised m={m} #{k + 1}', m=m, kind='optimised', describe=describe(G), **und(G)))
        bench = {24: [('circulant 3 (ring + diameters)', nx.circulant_graph(N, [1, 8]))],
                 32: [('circulant 4', FA.circulant(N, 4)), ('random 4-regular', FA.random_regular(N, 4, 11)),
                      ('small-world (4 shortcuts)', FA.shortcuts(N, 4, 4, 401))],
                 48: [('circulant 6', FA.circulant(N, 6)), ('random 6-regular', FA.random_regular(N, 6, 12))],
                 64: [('circulant 8', FA.circulant(N, 8)), ('random 8-regular', FA.random_regular(N, 8, 13))]}[m]
        bench += [(f'random G(16,{m})', FA.erdos_renyi(N, m, 21))]
        for lab, G in bench:
            assert G.number_of_edges() == m, (lab, G.number_of_edges())
            conds.append(dict(id=f'{lab} (m={m})', m=m, kind='benchmark', describe=describe(G), **und(G)))
    run_conditions(conds, problems, out, a.runs, a.T, a.workers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('experiment', choices=['optimise', 'evidence', 'silent', 'directed', 'check'])
    ap.add_argument('out')
    ap.add_argument('--problems', default='runs/topology/main/problems.json')
    ap.add_argument('--runs', type=int, default=10); ap.add_argument('--T', type=int, default=30)
    ap.add_argument('--workers', type=int, default=2); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n-problems', type=int, default=60)
    ap.add_argument('--chains', type=int, default=4); ap.add_argument('--steps', type=int, default=150)
    ap.add_argument('--train', type=int, default=20); ap.add_argument('--temp', type=float, default=0.004)
    a = ap.parse_args()
    if a.experiment == 'check':
        check_directed(); return
    problems = list(P.load_problems(Path(a.problems)).values())[:a.n_problems]
    out = Path(a.out) / a.experiment
    if a.experiment == 'optimise':
        exp_optimise(problems, out, a); return
    conds = {'evidence': lambda: exp_evidence(named_networks()), 'silent': lambda: exp_silent(named_networks()),
             'directed': exp_directed}[a.experiment]()
    if a.quick:
        conds = conds[:3]
    run_conditions(conds, problems, out, a.runs, a.T, a.workers)


if __name__ == '__main__':
    main()
