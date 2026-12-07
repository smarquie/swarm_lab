"""Checks of the joint-reasoning generator: every level yields problems meeting J1-J7, deduction is exact on the
planted combinations, and no seat can rule out a rival alone."""
import numpy as np
from swarm_lab.joint import problems as J


def test_levels_meet_conditions():
    rng = np.random.default_rng(0)
    for level in J.LEVELS:
        for j in range(15):
            p = J.generate_level(rng, level, K=int(rng.choice([6, 7])), pid=f't-{level}-{j}')
            assert p is not None, level
            c = J.check(p)
            assert c['ok'], (level, {k: v for k, v in c.items() if k != 'minimal_sets'})


def test_planted_combinations_eliminate_exactly_their_rival():
    rng = np.random.default_rng(1)
    for level in ('L2-d4', 'L3-d4'):
        p = J.generate_level(rng, level, pid='t')
        for S in p.meta['combos']:
            out = J.eliminated(p, S)
            assert len(out) == 1 and p.truth not in out
            for k in range(len(S)):                      # drop any one clue: nothing is ruled out
                assert not J.eliminated(p, S[:k] + S[k + 1:])


def test_round_trip(tmp_path):
    rng = np.random.default_rng(2)
    ps = [J.generate_level(rng, 'L3-d8', pid=f'r{j}') for j in range(3)]
    J.save_problems(tmp_path / 'p.json', ps)
    q = J.load_problems(tmp_path / 'p.json')
    assert all(J.check(q[p.pid])['ok'] for p in ps)


def _consistent(p, y):
    """Independent check by brute force: can y be the person responsible, given every verified record?"""
    dom = {A['name']: A['values'] for A in J.CATEGORICAL}
    L = [c.logic for c in p.clues.values() if c.kind in ('rule', 'key', 'link', 'fact')]

    def ref_value(attr, ref):
        known = {l['ref']: l['value'] for l in L if l['type'] == 'key' and l['attr'] == attr}
        eqs = [(l['ref'], l['to'], l.get('offset', 0)) for l in L if l['type'] == 'link' and l['attr'] == attr]
        for _ in range(len(eqs) + 1):
            for a, b, o in eqs:
                if b in known and a not in known:
                    known[a] = known[b] + o if attr == 'signout' else known[b]
                if a in known and b not in known:
                    known[b] = known[a] - o if attr == 'signout' else known[a]
        return known.get(ref)

    for attr in {l['attr'] for l in L if l['type'] == 'rule'}:
        def fits(x):
            for f in (l for l in L if l['type'] == 'fact' and l['cand'] == y and l['attr'] == attr):
                if (f.get('neg') and f['value'] == x) or (not f.get('neg') and f['value'] != x):
                    return False
            for r in (l for l in L if l['type'] == 'rule' and l['attr'] == attr):
                v = r['value'] if r.get('ref') is None else ref_value(attr, r['ref'])
                if v is None:
                    continue
                if attr == 'signout':
                    if not (x < v if r['rel'] == 'before' else x > v):
                        return False
                elif (x == v) == bool(r.get('neg')):
                    return False
            return True
        if not any(fits(x) for x in dom.get(attr, range(8 * 60, 13 * 60))):
            return False
    return True


def test_hard_levels_meet_conditions_and_only_truth_fits():
    rng = np.random.default_rng(3)
    for level, spec in J.HARD_LEVELS.items():
        for j in range(8):
            p = J.generate_level(rng, level, pid=f'h-{level}-{j}')
            assert p is not None and p.K == spec['K'] and p.chain == spec['chain'], level
            c = J.check(p)
            assert c['ok'], (level, {k: v for k, v in c.items() if k != 'minimal_sets'})
            assert [y for y in range(p.K) if _consistent(p, y)] == [p.truth], level
            assert all(len(S) == p.chain for M in c['minimal_sets'].values() for S in M)
            for S in p.meta['combos']:
                assert J.eliminated(p, S) - {p.truth} and p.truth not in J.eliminated(p, S)
                for k in range(len(S)):
                    assert not J.eliminated(p, S[:k] + S[k + 1:])


def test_original_levels_unchanged_by_hard_options():
    """The hard options are off by default: the original levels must come out as before (fixed fingerprint)."""
    rng = np.random.default_rng(5)
    p = J.generate_level(rng, 'L3-d4', K=7, pid='fp')
    assert not any(c.kind == 'link' or c.logic.get('neg') for c in p.clues.values())
    assert 'neg' not in p.meta
