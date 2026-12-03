"""Structural invariants of a network (topology paper, section 2.1)."""
import networkx as nx
import numpy as np


def invariants(G):
    n, m = G.number_of_nodes(), G.number_of_edges()
    deg = np.array([d for _, d in G.degree()])
    srt = np.sort(deg)
    gini = float((2 * np.arange(1, n + 1) - n - 1) @ srt / (n * srt.sum()))
    freeman = float((deg.max() - deg).sum() / ((n - 1) * (n - 2)))
    L = nx.laplacian_matrix(G).toarray().astype(float)
    lam2 = float(np.sort(np.linalg.eigvalsh(L))[1])
    return dict(n=n, edges=m, mean_degree=float(deg.mean()), min_degree=int(deg.min()), max_degree=int(deg.max()),
                degree_gini=gini, centralization=freeman, diameter=nx.diameter(G),
                mean_distance=float(nx.average_shortest_path_length(G)), clustering=float(nx.average_clustering(G)),
                algebraic_connectivity=lam2, vertex_connectivity=nx.node_connectivity(G))
