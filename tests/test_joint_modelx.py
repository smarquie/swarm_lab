"""Extended model: combinations agree with exact deduction; the vectorised options equal the loop version."""
import numpy as np
from swarm_lab.joint import problems as J, modelx as X
from swarm_lab.learning import model as mA, protocol as pr


def test_combinations_match_exact_deduction():
    rng = np.random.default_rng(1)
    for lev in ['H3-K10', 'H3-K10-bal', 'H4-K10', 'L3-d4']:
        p = J.generate_level(rng, lev, K=7, pid='t')
        V = p.verified_ids()
        for _ in range(30):
            ids = list(rng.choice(V, int(rng.integers(1, len(V) + 1)), replace=False))
            combos, F = X.combos_joint(p, ids)
            el = set().union(*[c[1] for c in combos]) if combos else set()
            assert el == J.eliminated(p, ids)
            assert set(np.flatnonzero(F > 0)) == J.matched(p, ids)


def test_vectorised_options_equal_loop():
    pr.set_version('ls-4')
    rng = np.random.default_rng(3)
    th = mA.Params(); th.K = 5.0
    for _ in range(25):
        p = J.generate_level(rng, 'H3-K10-bal', pid='x')
        V = p.verified_ids()
        sub = list(rng.choice(V, int(rng.integers(3, 12)), replace=False))
        rec = {c: ['own'] if rng.random() < .5 else ['relayed', 0, 1] for c in sub}
        rec.update({c: ['shared'] for c in p.shared})
        t = int(rng.integers(0, 4))
        nb = [[{'a': int(rng.integers(p.K)), 'kappa': 0.6, 'cites': list(rng.choice(V, 2, replace=False))}
               for s in range(t)] for _ in range(int(rng.integers(1, 5)))]
        me = [{'a': int(rng.integers(p.K)), 'kappa': .5, 'cites': [sub[0]]} for s in range(t)]
        f = X.xfeatures(p, dict(pid='x', t=t, K=p.K, own=[], record=rec, nbrs=nb, me=me), th)
        o1, o2 = X._xoptions_slow(f), X.xoptions(f)
        key = lambda o: sorted(zip([tuple(sorted(c)) for c in o.C], o.a.tolist(), np.round(o.U, 9).tolist(),
                                   o.nO.tolist(), o.ncomp.tolist()))
        assert key(o1) == key(o2)
