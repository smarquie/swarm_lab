"""Joint-reasoning swarm engine: records travel only along the network, in the right direction, and the deduction
log matches the record."""
import numpy as np
from swarm_lab.joint import problems as J, swarm as S


def _round(sw, rng, send_all=True):
    ds = []
    for i in range(sw.N):
        own = [c for c in sw.record[i] if sw.p.clues[c].kind != 'graded']
        ds.append(dict(report=np.full(sw.p.K, 1 / sw.p.K), a=int(rng.integers(sw.p.K)),
                       send=list(rng.choice(own, min(3, len(own)), replace=False)) if own else []))
    return sw.commit(ds)


def test_oneway_ring_moves_records_forward_only():
    rng = np.random.default_rng(0)
    p = J.generate_level(rng, 'H3-K10', pid='s')
    sw = S.JSwarm(p, S.network('oneway-ring'), rng=rng)
    row = _round(sw, rng)
    for i in range(sw.N):
        got = {c for c, o in sw.record[i].items() if o[0] == 'relayed'}
        assert got == set(row[(i - 1) % sw.N]['send']) - set(p.seats[i])


def test_complete_swarm_can_gather_everything():
    rng = np.random.default_rng(1)
    p = J.generate_level(rng, 'H3-K10', pid='s')
    sw2 = S.JSwarm(p, S.network('complete'), rng=rng, M=100)
    ds = [dict(report=np.full(p.K, 0.1), a=0, send=list(p.seats[i])) for i in range(8)]   # every agent sends all
    sw2.commit(ds)
    ds = [dict(report=np.full(p.K, 0.1), a=0, send=[]) for i in range(8)]
    row = sw2.commit(ds)
    assert all(len(m['could']) == p.K - 1 for m in row)
    assert all(len(m['could']) < p.K - 1 for m in sw2.msgs[0])


def test_sending_unheld_records_is_refused():
    rng = np.random.default_rng(2)
    p = J.generate_level(rng, 'H3-K10', pid='s')
    sw = S.JSwarm(p, S.network('ring'), rng=rng)
    other = p.seats[(0 + 4) % 8][0]
    row = sw.commit([dict(report=np.full(p.K, 0.1), a=0, send=[other] if i == 0 else []) for i in range(8)])
    assert row[0]['send'] == [] and row[0]['dropped'] == 1
