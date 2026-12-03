"""Families of connected networks on n nodes, each varying one structural property (topology paper, section 2).

Every function returns a networkx Graph on nodes 0..n-1. Random families take an explicit seed, so every graph of
the study is reproducible. FAMILIES lists the members used in the study, in order along each family's path.
"""
import networkx as nx
import numpy as np


def hub_ring(n, k):
    """k hubs on a cycle (a single edge if k = 2), the other n - k nodes spread evenly as leaves of the hubs.
    k = 1 is the star, k = n the cycle; the number of edges stays n - 1 or n along the path."""
    assert n % k == 0, "k must divide n"
    G = nx.empty_graph(n)
    hubs = list(range(k))
    if k == 2:
        G.add_edge(0, 1)
    elif k >= 3:
        G.add_edges_from((hubs[i], hubs[(i + 1) % k]) for i in range(k))
    leaves = list(range(k, n))
    per = (n - k) // k
    for i, h in enumerate(hubs):
        G.add_edges_from((h, l) for l in leaves[i * per:(i + 1) * per])
    return G


def absorption(n, j):
    """Star whose centre lies on a cycle through j further nodes; the other n - 1 - j nodes are leaves of the centre.
    j = 0 is the star, j = n - 1 the cycle; n - 1 or n edges along the path."""
    G = nx.empty_graph(n)
    loop = [0] + list(range(1, j + 1))
    if j >= 2:
        G.add_edges_from((loop[i], loop[(i + 1) % len(loop)]) for i in range(len(loop)))
    elif j == 1:
        G.add_edge(0, 1)
    G.add_edges_from((0, l) for l in range(j + 1, n))
    return G


def circulant(n, d):
    """Each node linked to its d nearest on a circle (d even), or the complete graph when d = n - 1."""
    if d >= n - 1:
        return nx.complete_graph(n)
    assert d % 2 == 0
    return nx.circulant_graph(n, list(range(1, d // 2 + 1)))


def shortcuts(n, d, r, seed):
    """Small-world path: the circulant of degree d after r degree-preserving swaps that each replace two lattice
    edges by two long-range edges (endpoints at ring distance > d/2). Degrees stay exactly d; only distances
    change. Connectedness is kept."""
    rng = np.random.default_rng(seed)
    G = circulant(n, d)
    ringd = lambda a, b: min(abs(a - b), n - abs(a - b))
    done, tries = 0, 0
    while done < r and tries < 100000:
        tries += 1
        (a, b), (c, e) = [tuple(x) for x in rng.permutation(list(G.edges()))[:2]]
        if len({a, b, c, e}) < 4 or ringd(a, b) > d // 2 or ringd(c, e) > d // 2:
            continue
        if rng.random() < 0.5:
            c, e = e, c
        if G.has_edge(a, c) or G.has_edge(b, e) or ringd(a, c) <= d // 2 or ringd(b, e) <= d // 2:
            continue
        H = G.copy()
        H.remove_edges_from([(a, b), (c, e)]); H.add_edges_from([(a, c), (b, e)])
        if nx.is_connected(H):
            G = H; done += 1
    assert done == r, f"only {done} swaps"
    return G


def caveman_ring(n, c, b):
    """c complete communities of n/c nodes on a ring of communities, each adjacent pair joined by b bridges
    between distinct nodes."""
    s = n // c
    G = nx.empty_graph(n)
    comm = [list(range(i * s, (i + 1) * s)) for i in range(c)]
    for cm in comm:
        G.add_edges_from((u, v) for i, u in enumerate(cm) for v in cm[i + 1:])
    for i in range(c):
        A, B = comm[i], comm[(i + 1) % c]
        for q in range(b):
            G.add_edge(A[(q + s - 1) % s], B[q % s])
    return G


def core_periphery(n, core, links):
    """A complete core of `core` nodes; every other node linked to `links` core nodes, in rotation."""
    G = nx.complete_graph(core)
    G.add_nodes_from(range(core, n))
    for i, v in enumerate(range(core, n)):
        G.add_edges_from((v, (i * links + q) % core) for q in range(links))
    return G


def random_regular(n, d, seed):
    while True:
        G = nx.random_regular_graph(d, n, seed=int(seed))
        if nx.is_connected(G):
            return nx.convert_node_labels_to_integers(G)
        seed += 1000


def erdos_renyi(n, m, seed):
    while True:
        G = nx.gnm_random_graph(n, m, seed=int(seed))
        if nx.is_connected(G):
            return G
        seed += 1000


def pref_attach(n, m_each, seed):
    return nx.barabasi_albert_graph(n, m_each, seed=int(seed))


def families(n=16):
    """The study's networks: (family, member label, path position, graph)."""
    F = []
    for k in (1, 2, 4, 8, 16):
        F.append(("centralization", f"hub-ring k={k}", k, hub_ring(n, k)))
    for j in (0, 3, 6, 9, 12, 15):
        F.append(("absorption", f"star-to-cycle j={j}", j, absorption(n, j)))
    for d in (2, 4, 6, 8, 10, 12, 15):
        F.append(("density", f"circulant d={d}", d, circulant(n, d)))
    for r in (0, 2, 4, 8, 12):
        for s in (1, 2, 3):
            F.append(("distance", f"shortcuts r={r} #{s}", r, shortcuts(n, 4, r, 100 * r + s)))
    for b in (1, 2, 4):
        F.append(("modularity", f"4 cliques of 4, {b} bridge{'s' if b > 1 else ''} per pair", b, caveman_ring(n, 4, b)))
    F.append(("modularity", "2 cliques of 8, 4 bridges", 0, caveman_ring(n, 2, 2)))
    for s in (1, 2, 3):
        F.append(("heterogeneity", f"random 4-regular #{s}", 0, random_regular(n, 4, 10 + s)))
        F.append(("heterogeneity", f"random G(16,32) #{s}", 1, erdos_renyi(n, 32, 20 + s)))
        F.append(("heterogeneity", f"preferential attachment #{s}", 2, pref_attach(n, 2, 30 + s)))
    F.append(("heterogeneity", "core 5 + periphery x2", 3, core_periphery(n, 5, 2)))
    return F
