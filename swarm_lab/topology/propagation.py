"""Exact bounds and the ideal relay (topology paper, section 3), and placement of the evidence."""
import copy
import math
import networkx as nx
import numpy as np


def elim_ids(p):
    return [c for c, cl in p.clues.items() if cl.kind == "elim"]


def alive(p, record):
    a = np.ones(p.K, bool)
    for c in record:
        if p.clues[c].kind == "elim":
            a &= np.asarray(p.clues[c].lam) > 0
    return a


def is_informed(p, record):
    a = alive(p, record)
    return bool(a.sum() == 1 and a[p.truth])


def blocks(p):
    """holder -> its elimination records."""
    E = set(elim_ids(p))
    return {h: [c for c in p.seats[h] if c in E] for h in range(len(p.seats)) if any(c in E for c in p.seats[h])}


def lower_bound(G, p):
    """LB_i = max(Prop. 2 over the other holders, Prop. 3); returns (LB, per-node array)."""
    B = blocks(p); M = len(elim_ids(p)); dist = dict(nx.all_pairs_shortest_path_length(G))
    out = []
    for i in G.nodes():
        own = len(B.get(i, []))
        b2 = max([dist[h][i] + len(bl) - 1 for h, bl in B.items() if h != i] or [0])
        b3 = math.ceil((M - own) / G.degree(i))
        out.append(max(b2, b3))
    out = np.array(out)
    return int(out.max()), out


def ideal_relay(G, p, T=40, rng=None):
    """Every agent sends the record missing from the most neighbours (ties: fewest holders in the swarm, then
    random). Returns the round at which each agent is informed (T + 1 if never) and the swarm's informing time."""
    rng = rng or np.random.default_rng(0)
    E = set(elim_ids(p)); n = G.number_of_nodes(); nb = [list(G.neighbors(i)) for i in range(n)]
    R = [set(c for c in p.seats[i] if c in E) for i in range(n)]
    tau = np.full(n, T + 1)
    for t in range(T + 1):
        for i in range(n):
            if tau[i] > T and len(R[i]) == len(E):
                tau[i] = t
        if (tau <= T).all():
            break
        count = {c: sum(c in r for r in R) for c in E}
        sent = []
        for i in range(n):
            if not R[i]:
                sent.append(None); continue
            sc = [(sum(c not in R[j] for j in nb[i]), -count[c], rng.random(), c) for c in R[i]]
            sent.append(max(sc)[3])
        R = [R[i] | {sent[j] for j in nb[i] if sent[j] is not None} for i in range(n)]
    return tau, int(tau.max())


def place_holders(p, G, where, rng):
    """A copy of problem p whose evidence blocks sit on the d highest-degree ('central') or lowest-degree
    ('peripheral') nodes, ties at random; the other seats keep no records."""
    B = blocks(p); d = len(B)
    deg = np.array([G.degree(i) for i in range(G.number_of_nodes())], float) + rng.random(G.number_of_nodes()) * 1e-3
    order = np.argsort(-deg) if where == "central" else np.argsort(deg)
    new = [int(x) for x in order[:d]]
    q = copy.deepcopy(p)
    E = set(elim_ids(p))
    base = [[c for c in s if c not in E] for s in p.seats]
    for h_new, (h_old, bl) in zip(new, sorted(B.items())):
        base[h_new] = base[h_new] + bl
    q.seats = base
    q.meta = dict(p.meta, holders=new, placement=where)
    return q
