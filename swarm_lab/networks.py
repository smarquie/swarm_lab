"""Network topologies as adjacency matrices."""
from __future__ import annotations

import numpy as np


def complete(n):
    return np.ones((n, n), int) - np.eye(n, dtype=int)


def ring(n):
    a = np.zeros((n, n), int)
    for i in range(n):
        a[i, (i + 1) % n] = a[(i + 1) % n, i] = 1
    return a


def line(n):
    a = np.zeros((n, n), int)
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = 1
    return a


def prism():
    a = np.zeros((6, 6), int)
    for u, v in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4), (2, 5)]:
        a[u, v] = a[v, u] = 1
    return a


def mixed6():
    """Six agents with degrees 4, 2, 2, 2, 3, 1: a hub, two triangles through it, and a pendant agent."""
    a = np.zeros((6, 6), int)
    for u, v in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (3, 4), (4, 5)]:
        a[u, v] = a[v, u] = 1
    return a


def get(spec: str, n: int) -> np.ndarray:
    if spec == "mixed6":
        assert n == 6, "mixed6 has six agents"
        return mixed6()
    if spec == "complete":
        return complete(n)
    if spec == "ring":
        return ring(n)
    if spec == "line":
        return line(n)
    if spec == "prism":
        assert n == 6, "the prism has six agents"
        return prism()
    a = np.loadtxt(spec, delimiter=",", dtype=int)
    assert a.shape == (n, n) and (a == a.T).all(), "adjacency must be square and symmetric"
    return a
