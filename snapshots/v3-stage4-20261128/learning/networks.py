"""Networks of the validation cells (section 9.1), as symmetric 0/1 adjacency matrices."""
from __future__ import annotations

import numpy as np


def _from_edges(n, edges):
    a = np.zeros((n, n), int)
    for u, v in edges:
        a[u, v] = a[v, u] = 1
    return a


def ring(n):
    return _from_edges(n, [(i, (i + 1) % n) for i in range(n)])


def complete(n):
    return np.ones((n, n), int) - np.eye(n, dtype=int)


def star(n):
    return _from_edges(n, [(0, i) for i in range(1, n)])


def mixed6():
    """Six agents, degrees 4, 2, 2, 2, 3, 1: two triangles sharing a hub (0), and agent 5 attached to agent 4."""
    return _from_edges(6, [(0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4), (4, 5)])


def get(name: str) -> np.ndarray:
    """'ring5', 'ring10', 'star5', 'complete4', 'mixed6', 'ring3', 'ring6', or a CSV path."""
    if name == "mixed6":
        return mixed6()
    for pre, f in (("ring", ring), ("star", star), ("complete", complete)):
        if name.startswith(pre) and name[len(pre):].isdigit():
            return f(int(name[len(pre):]))
    a = np.loadtxt(name, delimiter=",", dtype=int)
    assert (a == a.T).all()
    return a


def neighbours(adj, i):
    return [int(j) for j in np.flatnonzero(np.asarray(adj)[i])]


def degrees(adj):
    return np.asarray(adj).sum(1)
