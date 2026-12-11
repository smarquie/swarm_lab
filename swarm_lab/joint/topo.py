"""Topology and distribution-of-evidence study for joint-reasoning swarms (Paper 4 design, 9 Dec 2026).

Model-only: networks, evidence distributions, grown puzzles, the ideal assembly time, and knowledge measures that
read the same way on real and simulated swarms. Nothing here changes the model (modelx) or the engine (swarm).

Design doc: "Paper 4 design: Topology and the Distribution of Evidence in Joint-Reasoning Swarms".
"""
import copy
import numpy as np
import networkx as nx

from swarm_lab.joint import problems as J
from swarm_lab.topology import families as F

# ---------------------------------------------------------------- puzzles grown with the swarm
# H3-K10-bal with the number of candidates grown so that each agent starts with 4-5 records (SM decision A).
GROWN = {8: dict(K=10, n_attr=3, n_stray=2), 16: dict(K=20, n_attr=3, n_stray=2), 32: dict(K=40, n_attr=4, n_stray=4)}


def grown_puzzle(rng, N, pid):
    g = GROWN[N]
    if g['K'] > len(J.NAMES) + len(getattr(J, 'EXTRA_NAMES', [])):
        raise ValueError(f"{g['K']} candidates need more names than problems.NAMES holds ({len(J.NAMES)})")
    p = J.generate(rng, K=g['K'], N=N, chain=3, n_attr=g['n_attr'], n_distract=0, use_time=True, pid=pid,
                   neg=0.4, near=True, n_consistent=0, n_stray=g['n_stray'], fit_balance=2, max_tries=200)
    if p is not None:
        p.meta['level'] = f"H3-K{g['K']}-bal-N{N}"
    return p


# ---------------------------------------------------------------- networks
def _adj(G, N):
    return nx.to_numpy_array(G, nodelist=range(N)).astype(int)


def oneway_ring(N):
    A = np.zeros((N, N), int)
    for i in range(N):
        A[i, (i - 1) % N] = 1          # i hears i-1 only
    return A


def tree(N, direction, branching=3):
    """Rooted tree (root 0). 'up': a parent hears its children (reports flow up); 'down': a child hears its parent
    (orders flow down); 'both': undirected. A[i, j] = 1 means i hears j."""
    T = nx.full_rary_tree(branching, N)
    A = np.zeros((N, N), int)
    for u, v in T.edges():                     # u parent, v child (full_rary_tree numbers parents first)
        if direction in ('up', 'both'):
            A[u, v] = 1
        if direction in ('down', 'both'):
            A[v, u] = 1
    return A


def stage1_networks(N=16):
    """About 22 networks, one or two members per family position (Paper 2 families at 16 agents)."""
    assert N == 16
    nets = []
    for d in (2, 4, 8, 15):
        nets.append(('density', f'circulant d={d}', d, _adj(F.circulant(N, d), N)))
    for r in (0, 4, 12):
        nets.append(('distance', f'shortcuts r={r}', r, _adj(F.shortcuts(N, 4, r, 100 * r + 1), N)))
    for k in (1, 4, 16):
        nets.append(('centralization', f'hub-ring k={k}', k, _adj(F.hub_ring(N, k), N)))
    for j in (0, 9, 15):
        nets.append(('absorption', f'star-to-cycle j={j}', j, _adj(F.absorption(N, j), N)))
    for b in (1, 4):
        nets.append(('modularity', f'4 cliques of 4, {b} bridge(s) per pair', b, _adj(F.caveman_ring(N, 4, b), N)))
    nets.append(('heterogeneity', 'random 4-regular', 0, _adj(F.random_regular(N, 4, 11), N)))
    nets.append(('heterogeneity', 'random G(16,32)', 1, _adj(F.erdos_renyi(N, 32, 21), N)))
    nets.append(('heterogeneity', 'preferential attachment', 2, _adj(F.pref_attach(N, 2, 31), N)))
    nets.append(('heterogeneity', 'core 5 + periphery x2', 3, _adj(F.core_periphery(N, 5, 2), N)))
    nets.append(('direction', 'one-way ring', 0, oneway_ring(N)))
    nets.append(('direction', 'tree, reports up', 1, tree(N, 'up')))
    nets.append(('direction', 'tree, orders down', 2, tree(N, 'down')))
    for fam, lab, pos, A in nets:
        assert A.shape == (N, N) and not np.diag(A).any(), lab
    return nets


def anchor_networks(N=8):
    from swarm_lab.joint import swarm as S
    return [('anchor', 'complete', 7, S.network('complete', N)), ('anchor', 'circulant d=4', 4, S.network('circulant4', N)),
            ('anchor', 'ring', 2, S.network('ring', N))]


# ---------------------------------------------------------------- distributions of evidence
def hops(A):
    """D[h, v]: rounds for a record held by agent-node h to reach node v if forwarded at every round
    (A[i, j] = 1 means i hears j, so a record moves j -> i in one round)."""
    from swarm_lab.joint import swarm as S
    return S._hops(np.asarray(A))


def needed_records(p):
    """The records of the combinations that rule out rivals (one combination per rival in these puzzles)."""
    return sorted(set(c for S_ in p.meta['combos'] for c in S_))


def holders_of(p):
    h = {}
    for s, ids in enumerate(p.seats):
        for c in ids:
            h.setdefault(c, set()).add(s)
    return h


def ideal_assembly(p, A, node_of_seat):
    """Fewest rounds after which some agent could hold a complete combination against every rival, if every agent
    forwarded every record at every round. A property of network and distribution alone; a lower bound for any swarm."""
    D = hops(A)
    h = holders_of(p)
    need = needed_records(p)
    best = np.inf
    for v in range(p.N):
        tv = max(min(D[node_of_seat[s], v] for s in h[c]) for c in need)
        best = min(best, tv)
    return float(best)


def second_copy(p, rng, tries=200):
    """Every needed record also given to a second agent, chosen at random among agents that would still be unable to
    rule out any rival alone. Returns a new problem (the original is not changed)."""
    q = copy.deepcopy(p)
    h = holders_of(q)
    for c in needed_records(q):
        cands = [s for s in rng.permutation(q.N) if s not in h[c]]
        for s in cands:
            trial = list(q.seats[int(s)]) + [c]
            if not J.eliminated(q, trial):          # still cannot rule out anyone alone
                q.seats[int(s)] = trial
                h[c].add(int(s))
                break
    q.pid = p.pid + '-copy2'
    q.meta['distribution'] = 'second copy'
    return q


def placement(p, A, how, rng, tries=3000):
    """'random', 'far' (the three holders of each chain as far apart as possible) or 'near'. Uses the engine's rule."""
    from swarm_lab.joint import swarm as S
    return S.place(p, A, how, rng, tries=tries)


DISTRIBUTIONS_STAGE1 = ('random', 'far', 'second copy')


def distribute(p, A, dist, rng):
    """(problem, node_of_seat) for a distribution of stage 1."""
    if dist == 'second copy':
        q = second_copy(p, rng)
        nos, _ = placement(q, A, 'random', rng)
        return q, nos
    nos, _ = placement(p, A, dist, rng)
    return p, nos


# ---------------------------------------------------------------- knowledge measures (real and simulated alike)
def knowledge(p, msgs, adj, node_of_seat):
    """Knowledge measures from the messages alone, so real swarms (swarms.jsonl) and simulated ones (sw.msgs) are
    read the same way. msgs[t][i] is agent-node i's message at round t ('a', 'could', and 'send' or 'send_to').
    Per round: share right; best agent's share of rivals it can rule out; share of agents that can rule out every
    rival; mean share; new records reaching an agent (mean over agents) and the share of deliveries already held.
    Over the run: switches to x* made with a full proof (evidence first) or without (testimony first)."""
    adj = np.asarray(adj)
    N, T = adj.shape[0], len(msgs)
    x, rivals = p.truth, p.K - 1
    seat_of_node = {n: s for s, n in enumerate(node_of_seat)}
    rec = [set(p.seats[seat_of_node[i]]) for i in range(N)]
    acc, best, full, mean_share, new, dup = [], [], [], [], [], []
    for t in range(T):
        row = msgs[t]
        acc.append(float(np.mean([m['a'] == x for m in row])))
        sh = [len(m.get('could') or []) / rivals for m in row]
        best.append(float(max(sh))); mean_share.append(float(np.mean(sh)))
        full.append(float(np.mean([s >= 1.0 for s in sh])))
        tot = nov = 0
        for i in range(N):
            for j in np.flatnonzero(adj[i]):
                if j == i:
                    continue
                m = row[j]
                if 'send_to' in m and m['send_to'] is not None:
                    st = m['send_to']
                    c1 = st.get(str(i), st.get(int(i)))
                    sent = [c1] if c1 else []
                else:
                    sent = m.get('send') or []
                for c in sent:
                    if c not in p.clues:
                        continue
                    tot += 1
                    if c not in rec[i]:
                        nov += 1
                        rec[i].add(c)
        new.append(nov / N)
        dup.append(1 - nov / tot if tot else float('nan'))
    ev = te = 0
    for t in range(1, T):
        for i in range(N):
            if msgs[t][i]['a'] == x and msgs[t - 1][i]['a'] != x:
                if len(msgs[t][i].get('could') or []) >= rivals:
                    ev += 1
                else:
                    te += 1
    return dict(acc=acc, best=best, full=full, mean_share=mean_share, new=new, dup=dup,
                switch_evidence=ev, switch_testimony=te)
