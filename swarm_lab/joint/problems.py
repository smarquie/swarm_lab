"""Joint-reasoning problems (design: "A Joint-Reasoning Task for LLM Swarms", sections 2 and 3).

The setting of the hidden-profile task is kept (invented world, K candidates, one true answer x*, shared witness
statements that rank x* last), but the verified evidence no longer rules anything out on its own. It comes as

  rule   a property of the person responsible            "The person responsible wore a red visitor badge."
  key    the value of a reference that a rule points to   "The night contractors were issued red badges."
  fact   a property of one candidate                      "Orrin's visitor badge was blue."

and a candidate is eliminated only by a combination:

  chain of length 2   rule (attribute = v)            + fact (y has w != v)
  chain of length 3   rule (attribute = that of ref)  + key (ref has v)  + fact (y has w != v)

for categorical attributes, and the same with "before / after a time" for a time attribute. Distractor facts (about
attributes no rule mentions, or consistent with a rule) make the whole clue set harder to read without changing what
it implies.

Every clue carries a machine-readable `logic` dict, and `eliminated(problem, clue_ids)` computes exactly which
candidates a set of clues rules out. The checks J1 to J7 of the design are computed from it.
"""
from __future__ import annotations

import itertools
import json
import string
from dataclasses import dataclass, field, asdict

import numpy as np

from swarm_lab.learning.problems import NAMES, TOWNS, ATTRIBUTES, RELIABILITIES

EXTRA_NAMES = ['Ashby', 'Brennan', 'Calloway', 'Darrow', 'Esker', 'Farrant', 'Gilmour', 'Hartley', 'Ingram', 'Jarrold',
               'Kinross', 'Lindell', 'Mercer', 'Norland', 'Oakes', 'Prentice', 'Radley', 'Severn', 'Tolland', 'Upton']

# categorical attributes: name, values, rule text (direct), fact text, reference wording for chains of length 3
CATEGORICAL = [
    dict(name='badge', values=['red', 'blue', 'green', 'yellow', 'white'],
         rule='The person responsible wore a {v} visitor badge.',
         rule_ref='The person responsible wore the badge colour issued to {r}.',
         key='{R} were issued {v} visitor badges that day.',
         fact="{y}'s visitor badge was {v}.",
         link='{R} were issued the same badge colour as {r2}.',
         rule_neg='The person responsible did not wear a {v} visitor badge.',
         rule_ref_neg='The person responsible did not wear the badge colour issued to {r}.',
         fact_neg="{y}'s visitor badge was not {v}.",
         refs=['the night contractors', 'the catering staff', 'the auditors', 'the delivery drivers']),
    dict(name='wing', values=['north', 'south', 'east', 'west', 'river'],
         rule='The person responsible was working in the {v} wing that morning.',
         rule_ref='The person responsible was working in the same wing as {r} that morning.',
         key='{R} worked in the {v} wing that morning.',
         fact='{y} was working in the {v} wing that morning.',
         link='{R} worked in the same wing as {r2} that morning.',
         rule_neg='The person responsible was not working in the {v} wing that morning.',
         rule_ref_neg='The person responsible was not working in the same wing as {r} that morning.',
         fact_neg='{y} was not working in the {v} wing that morning.',
         refs=['the duty archivist', 'the night porter', 'the visiting inspector', 'the cleaning crew']),
    dict(name='coat', values=['grey', 'black', 'brown', 'navy', 'green'],
         rule='The person responsible wore a {v} coat.',
         rule_ref='The person responsible wore a coat of the same colour as {r}.',
         key='{R} wore a {v} coat.',
         fact='{y} wore a {v} coat.',
         link='{R} wore a coat of the same colour as {r2}.',
         rule_neg='The person responsible did not wear a {v} coat.',
         rule_ref_neg='The person responsible did not wear a coat of the same colour as {r}.',
         fact_neg='{y} did not wear a {v} coat.',
         refs=['the man seen at the gate', 'the courier', 'the second caller', 'the woman in the lobby']),
    dict(name='car', values=['in a van', 'on a bicycle', 'on the bus', 'in a taxi', 'on foot'],
         rule='The person responsible left the site {v}.',
         rule_ref='The person responsible left the site the same way as {r}.',
         key='{R} left the site {v}.',
         fact='{y} left the site {v}.',
         link='{R} left the site the same way as {r2}.',
         rule_neg='The person responsible did not leave the site {v}.',
         rule_ref_neg='The person responsible did not leave the site the same way as {r}.',
         fact_neg='{y} did not leave the site {v}.',
         refs=['the night porter', 'the visiting inspector', 'the courier', 'the second caller']),
]
# time attribute: candidates' sign-out times; rule says before or after a threshold
TIME = dict(name='signout',
            rule='The person responsible signed out {rel} {t}.',
            rule_ref='The person responsible signed out {rel} {r}.',
            key='{R} at {t}.',
            link='{R} {m} minutes {rel} {r2}.',
            fact='{y} signed out at {t}.',
            refs=[('the fire alarm sounded', 'The fire alarm sounded'), ('the shift change', 'The shift change was'),
                  ('the power cut', 'The power cut began'), ('the last bus left', 'The last bus left')])
DISTRACT_FACTS = ['{y} parked in the east car park.', '{y} had a meeting at noon.', '{y} arrived by train.',
                  '{y} ordered lunch from the canteen.', '{y} borrowed a ladder from the stores.',
                  '{y} signed the visitor book in blue ink.', '{y} used the service lift.',
                  '{y} made two phone calls from the lobby.']


def _tid(rng, used):
    while True:
        s = ''.join(rng.choice(list(string.ascii_uppercase + string.digits), 4))
        if s not in used and not s.isdigit():
            used.add(s)
            return s


def _hhmm(minutes):
    return f'{minutes // 60}:{minutes % 60:02d}'


@dataclass
class JClue:
    id: str
    kind: str          # 'graded', 'rule', 'key', 'fact', 'distractor'
    text: str
    logic: dict        # machine-readable content
    lam: list | None = None   # graded clues only: likelihood vector


@dataclass
class JProblem:
    pid: str
    K: int
    candidates: list
    truth: int
    clues: dict        # id -> JClue
    shared: list       # ids of shared graded clues
    seats: list        # per seat: ids of its private verified clues
    chain: int         # 2 or 3
    scenario: str
    meta: dict = field(default_factory=dict)

    @property
    def N(self):
        return len(self.seats)

    def verified_ids(self):
        return [c for c, v in self.clues.items() if v.kind in ('rule', 'key', 'link', 'fact', 'distractor')]

    def G(self):
        g = np.zeros(self.K)
        for c in self.shared:
            g += np.log(np.asarray(self.clues[c].lam, float))
        return g

    def to_dict(self):
        d = asdict(self)
        d['clues'] = {k: asdict(v) for k, v in self.clues.items()}
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d['clues'] = {k: JClue(**v) for k, v in d['clues'].items()}
        return JProblem(**d)


def save_problems(path, problems):
    with open(path, 'w') as f:
        json.dump([p.to_dict() for p in problems], f)


def load_problems(path):
    with open(path) as f:
        return {d['pid']: JProblem.from_dict(d) for d in json.load(f)}


# ---------------------------------------------------------------- deduction
LOGICAL = ('rule', 'key', 'link', 'fact')


def _values(L):
    """Reference values implied by keys and links (a link says ref = to + offset; it is used in both directions)."""
    vals = {(l['attr'], l['ref']): l['value'] for l in L if l['type'] == 'key'}
    links = [l for l in L if l['type'] == 'link']
    changed = True
    while changed:
        changed = False
        for l in links:
            a, off = l['attr'], l.get('offset', 0)
            if (a, l['to']) in vals and (a, l['ref']) not in vals:
                v = vals[(a, l['to'])]
                vals[(a, l['ref'])] = v + off if a == 'signout' else v
                changed = True
            elif (a, l['ref']) in vals and (a, l['to']) not in vals:
                v = vals[(a, l['ref'])]
                vals[(a, l['to'])] = v - off if a == 'signout' else v
                changed = True
    return vals


def _rules(L):
    vals = _values(L)
    for r in (l for l in L if l['type'] == 'rule'):
        v = vals.get((r['attr'], r['ref'])) if r.get('ref') is not None else r['value']
        if v is not None:
            yield r, v


def _verdict(r, v, f):
    """'out' if fact f contradicts rule r (whose value is v), 'in' if it shows the candidate satisfies r, else None."""
    if r['attr'] == 'signout':
        if r['rel'] == 'before':
            return 'out' if f['value'] >= v else 'in'
        return 'out' if f['value'] <= v else 'in'
    rneg, fneg, same = bool(r.get('neg')), bool(f.get('neg')), f['value'] == v
    if not rneg and not fneg:
        return 'in' if same else 'out'
    if not rneg and fneg:          # culprit = v, y != w
        return 'out' if same else None
    if rneg and not fneg:          # culprit != v, y = w
        return 'out' if same else 'in'
    return 'in' if same else None  # culprit != v, y != v


def eliminated(p: JProblem, ids) -> set:
    """Candidates ruled out by the clues `ids` (exact; graded clues and distractors ignored)."""
    L = [p.clues[c].logic for c in ids if p.clues[c].kind in LOGICAL]
    facts = [l for l in L if l['type'] == 'fact']
    out = set()
    for r, v in _rules(L):
        for f in facts:
            if f['attr'] == r['attr'] and _verdict(r, v, f) == 'out':
                out.add(f['cand'])
    return out


def matched(p: JProblem, ids) -> set:
    """Candidates that the clues `ids` show to satisfy some rule about the person responsible (positive evidence:
    not a proof, since other candidates may satisfy it too, but a strong pointer)."""
    L = [p.clues[c].logic for c in ids if p.clues[c].kind in LOGICAL]
    facts = [l for l in L if l['type'] == 'fact']
    out = set()
    for r, v in _rules(L):
        for f in facts:
            if f['attr'] == r['attr'] and _verdict(r, v, f) == 'in':
                out.add(f['cand'])
    return out


def minimal_sets(p: JProblem, y: int, max_size=3) -> list:
    """Every minimal set of verified clues (size <= max_size) that rules out candidate y."""
    yf = [c for c in p.verified_ids() if p.clues[c].kind == 'fact' and p.clues[c].logic['cand'] == y]
    attrs = {p.clues[c].logic['attr'] for c in yf}
    # only clues that can matter for y: facts about y, and rules, keys and links on the same attributes
    pool = yf + [c for c in p.verified_ids() if p.clues[c].kind in ('rule', 'key', 'link')
                 and p.clues[c].logic['attr'] in attrs]
    found = []
    for k in range(1, max_size + 1):
        for S in itertools.combinations(pool, k):
            if any(set(m) <= set(S) for m in found):
                continue
            if y in eliminated(p, S):
                found.append(S)
    return found


def owner(p: JProblem):
    o = {}
    for i, s in enumerate(p.seats):
        for c in s:
            o.setdefault(c, set()).add(i)
    return o


def check(p: JProblem) -> dict:
    """J1-J7 of the design."""
    V = p.verified_ids()
    rivals = [y for y in range(p.K) if y != p.truth]
    j1 = all(not eliminated(p, [c]) for c in V)
    j2 = all(not (eliminated(p, s) & set(rivals)) for s in p.seats)
    g = p.G()
    order = np.argsort(-g)
    j7 = bool(order[-1] == p.truth and g[p.truth] < np.sort(g)[1] - 1e-9)
    # J3: each seat's own evidence (graded only, since J2 means nothing is eliminated) favours a non-x* candidate
    j3 = (j2 and int(np.argmax(g)) != p.truth and np.sum(g >= g.max() - 1e-9) == 1
          and all(p.truth not in matched(p, s) for s in p.seats))
    allv = eliminated(p, V)
    j4 = allv == set(rivals) and p.truth not in allv
    own = owner(p)
    j5, j6 = True, True
    mins = {}
    for y in rivals:
        M = minimal_sets(p, y, max_size=max(3, p.chain))
        mins[y] = M
        for S in M:
            holders = [own.get(c, set()) for c in S]
            # some seat holding every clue of S would break J5
            if set.intersection(*holders) if holders else False:
                j5 = False
            if len(S) < p.chain:
                j6 = False
    return dict(J1=j1, J2=bool(j2), J3=bool(j3), J4=bool(j4), J5=j5, J6=j6, J7=j7,
                ok=all([j1, j2, j3, j4, j5, j6, j7]), minimal_sets={int(k): [list(s) for s in v] for k, v in mins.items()})


# ---------------------------------------------------------------- generator
def generate(rng, K=6, N=8, chain=2, n_attr=2, n_distract=4, use_time=True, pid='jr-000', max_tries=200, **hard):
    """One problem meeting J1-J7, or None after max_tries. Rivals are split over n_attr attributes; each rival is
    eliminated by exactly one combination of `chain` clues (plus any the distractors happen to add, which are checked).
    `hard` options (all off by default, which reproduces the original levels draw for draw): neg, near, n_consistent,
    n_stray; see _draw.
    """
    for _ in range(max_tries):
        p = _draw(rng, K, N, chain, n_attr, n_distract, use_time, pid, **hard)
        if p is None:
            continue
        c = check(p)
        if c['ok']:
            p.meta['checks'] = {k: v for k, v in c.items() if k != 'minimal_sets'}
            p.meta['minimal_sets'] = c['minimal_sets']
            return p
    return None


def _draw(rng, K, N, chain, n_attr, n_distract, use_time, pid, neg=0.0, near=False, n_consistent=0, n_stray=0,
          fit_balance=None):
    """chain 2: rule + fact; 3: rule (about a reference) + key + fact; 4: rule + link (reference = another
    reference, or so many minutes before or after it) + key + fact.
    neg           probability that a categorical rule, and separately each eliminating fact under a positive rule,
                  is stated in the negative ("did not wear a red badge", "Orrin's badge was not red")
    near          sign-out times 5 or 10 minutes from the threshold, instead of 5 to 40
    n_consistent  facts that match a rule (about rivals eliminated on another attribute, or about x*): they rule
                  nothing out but must be checked
    n_stray       keys for references no rule uses
    fit_balance   m: every candidate gets exactly m records showing it satisfies a rule (x* on m of the attributes,
                  each rival on m of the attributes it is not eliminated on), each dealt apart from that rule's chain;
                  then "fits a rule" carries no information about who is responsible (otherwise x* gets a fitting
                  record on 70% of attributes and rivals only through n_consistent). Replaces n_consistent."""
    used = set()
    # more than 24 candidates (topology stage 2, 32 agents): extra names, used only then, so every puzzle with K <= 24
    # is drawn exactly as before
    names = list(rng.choice(NAMES if K <= len(NAMES) else list(NAMES) + EXTRA_NAMES, K, replace=False))
    truth = int(rng.integers(K))
    rivals = [y for y in range(K) if y != truth]
    clues = {}
    has = set()        # (candidate, attribute) pairs that already have a fact

    def add(kind, text, logic, lam=None):
        cid = _tid(rng, used)
        clues[cid] = JClue(cid, kind, text, logic, lam)
        if logic.get('type') == 'fact':
            has.add((logic['cand'], logic['attr']))
        return cid

    def cap(x):
        return x[0].upper() + x[1:]

    def tstep():
        return int(rng.integers(1, 3)) * 5 if near else int(rng.integers(1, 9)) * 5

    # ---- attributes and the rivals each one eliminates
    cats = list(rng.choice(len(CATEGORICAL), n_attr - (1 if use_time else 0), replace=False))
    attrs = [('cat', int(i)) for i in cats] + ([('time', None)] if use_time else [])
    rng.shuffle(attrs)
    split = np.array_split(rng.permutation(rivals), len(attrs))
    combos = []        # list of clue-id tuples, one decisive combination per rival
    apart = []         # combinations that must also be split across seats (rule + matching fact about x*)
    plan = []          # per attribute: what a consistent fact must satisfy, and the references in use
    for (kind, ai), grp in zip(attrs, split):
        grp = [int(y) for y in grp]
        if kind == 'cat':
            A = CATEGORICAL[ai]
            vals = list(rng.permutation(A['values']))
            v_true, others = vals[0], vals[1:]
            rneg = bool(neg and rng.random() < neg)
            k = l = None
            if chain >= 3:
                if chain == 4:
                    ref, ref2 = (str(x) for x in rng.choice(A['refs'], 2, replace=False))
                else:
                    ref, ref2 = str(rng.choice(A['refs'])), None
                r = add('rule', A['rule_ref_neg' if rneg else 'rule_ref'].format(r=ref),
                        dict(type='rule', attr=A['name'], ref=ref, value=None, neg=rneg))
                kref = ref2 or ref
                k = add('key', A['key'].format(R=cap(kref), v=v_true), dict(type='key', attr=A['name'], ref=kref, value=v_true))
                if chain == 4:
                    l = add('link', A['link'].format(R=cap(ref), r2=ref2),
                            dict(type='link', attr=A['name'], ref=ref, to=ref2, offset=0))
                refs_used = {ref, ref2}
            else:
                r = add('rule', A['rule_neg' if rneg else 'rule'].format(v=v_true),
                        dict(type='rule', attr=A['name'], ref=None, value=v_true, neg=rneg))
                refs_used = set()
            chain_ids = tuple(c for c in (r, l, k) if c)
            # v_true is the rule's value: the culprit has it (positive rule) or does not (negative rule)
            for y in grp:
                if rneg:
                    f = add('fact', A['fact'].format(y=names[y], v=v_true), dict(type='fact', attr=A['name'], cand=y, value=v_true))
                elif neg and rng.random() < neg:
                    f = add('fact', A['fact_neg'].format(y=names[y], v=v_true),
                            dict(type='fact', attr=A['name'], cand=y, value=v_true, neg=True))
                else:
                    w = str(rng.choice(others))
                    f = add('fact', A['fact'].format(y=names[y], v=w), dict(type='fact', attr=A['name'], cand=y, value=w))
                combos.append(chain_ids + (f,))
            # a consistent fact about x* (true value) as a distractor that matches the rule
            if fit_balance is None and rng.random() < 0.7:
                w = str(rng.choice(others)) if rneg else v_true
                f = add('fact', A['fact'].format(y=names[truth], v=w), dict(type='fact', attr=A['name'], cand=truth, value=w))
                apart.append(chain_ids + (f,))
            plan.append(dict(kind='cat', A=A, v=v_true, others=others, rneg=rneg, chain_ids=chain_ids, refs=refs_used, grp=grp))
        else:
            rel = str(rng.choice(['before', 'after']))
            thr = int(rng.integers(9 * 60 + 30, 11 * 60)) // 5 * 5
            k = l = None
            if chain >= 3:
                if chain == 4:
                    i1, i2 = (int(x) for x in rng.choice(len(TIME['refs']), 2, replace=False))
                else:
                    i1, i2 = int(rng.integers(len(TIME['refs']))), None
                ref, refcap = TIME['refs'][i1]
                r = add('rule', TIME['rule_ref'].format(rel=rel, r=ref), dict(type='rule', attr='signout', ref=ref, value=None, rel=rel))
                if chain == 4:
                    ref2, refcap2 = TIME['refs'][i2]
                    off = int(rng.choice([-1, 1])) * int(rng.integers(2, 9)) * 5     # ref = ref2 + off
                    k = add('key', TIME['key'].format(R=refcap2, t=_hhmm(thr - off)),
                            dict(type='key', attr='signout', ref=ref2, value=thr - off))
                    l = add('link', TIME['link'].format(R=refcap, m=abs(off), rel='after' if off > 0 else 'before', r2=ref2),
                            dict(type='link', attr='signout', ref=ref, to=ref2, offset=off))
                    refs_used = {ref, ref2}
                else:
                    k = add('key', TIME['key'].format(R=refcap, t=_hhmm(thr)), dict(type='key', attr='signout', ref=ref, value=thr))
                    refs_used = {ref}
            else:
                r = add('rule', TIME['rule'].format(rel=rel, t=_hhmm(thr)), dict(type='rule', attr='signout', ref=None, value=thr, rel=rel))
                refs_used = set()
            chain_ids = tuple(c for c in (r, l, k) if c)
            for y in grp:
                t = thr + tstep() if rel == 'before' else thr - tstep()
                f = add('fact', TIME['fact'].format(y=names[y], t=_hhmm(t)), dict(type='fact', attr='signout', cand=y, value=t))
                combos.append(chain_ids + (f,))
            if fit_balance is None and rng.random() < 0.7:
                t = thr - tstep() if rel == 'before' else thr + tstep()
                f = add('fact', TIME['fact'].format(y=names[truth], t=_hhmm(t)), dict(type='fact', attr='signout', cand=truth, value=t))
                apart.append(chain_ids + (f,))
            plan.append(dict(kind='time', rel=rel, thr=thr, chain_ids=chain_ids, refs=refs_used, grp=grp))
    # ---- distractors: facts no rule uses
    pairs = [(y, t) for y in range(K) for t in range(len(DISTRACT_FACTS))]
    for j in rng.choice(len(pairs), min(n_distract, len(pairs)), replace=False):
        y, t = pairs[int(j)]
        add('distractor', DISTRACT_FACTS[t].format(y=names[y]), dict(type='distractor', cand=int(y)))
    # ---- balanced fitting records: the same number for every candidate
    if fit_balance:
        def fit(P_, y):
            if P_['kind'] == 'cat':
                A = P_['A']
                w = str(rng.choice(P_['others'])) if P_['rneg'] else P_['v']
                return add('fact', A['fact'].format(y=names[y], v=w), dict(type='fact', attr=A['name'], cand=y, value=w))
            t = P_['thr'] - tstep() if P_['rel'] == 'before' else P_['thr'] + tstep()
            return add('fact', TIME['fact'].format(y=names[y], t=_hhmm(t)), dict(type='fact', attr='signout', cand=y, value=t))
        for y in range(K):
            opts = [a for a, P_ in enumerate(plan) if y not in P_['grp']]
            for a in rng.choice(opts, min(fit_balance, len(opts)), replace=False):
                f = fit(plan[int(a)], y)
                apart.append(plan[int(a)]['chain_ids'] + (f,))
    # ---- consistent facts: satisfy a rule, so rule nothing out (about x*, they must be dealt apart from the chain)
    if n_consistent:
        slots = [(y, a) for y in range(K) for a in range(len(plan))]
        rng.shuffle(slots)
        n = 0
        for y, a in slots:
            if n >= n_consistent:
                break
            P_ = plan[a]
            aname = P_['A']['name'] if P_['kind'] == 'cat' else 'signout'
            if (y, aname) in has:
                continue
            if P_['kind'] == 'cat':
                A = P_['A']
                if P_['rneg']:      # culprit != v: "y has w != v" or "y was not v"
                    if neg and rng.random() < 0.5:
                        f = add('fact', A['fact_neg'].format(y=names[y], v=P_['v']),
                                dict(type='fact', attr=A['name'], cand=y, value=P_['v'], neg=True))
                    else:
                        w = str(rng.choice(P_['others']))
                        f = add('fact', A['fact'].format(y=names[y], v=w), dict(type='fact', attr=A['name'], cand=y, value=w))
                else:               # culprit = v: "y has v" or "y was not w != v"
                    if neg and rng.random() < 0.5:
                        w = str(rng.choice(P_['others']))
                        f = add('fact', A['fact_neg'].format(y=names[y], v=w),
                                dict(type='fact', attr=A['name'], cand=y, value=w, neg=True))
                    else:
                        f = add('fact', A['fact'].format(y=names[y], v=P_['v']),
                                dict(type='fact', attr=A['name'], cand=y, value=P_['v']))
            else:
                t = P_['thr'] - tstep() if P_['rel'] == 'before' else P_['thr'] + tstep()
                f = add('fact', TIME['fact'].format(y=names[y], t=_hhmm(t)), dict(type='fact', attr='signout', cand=y, value=t))
            if y == truth:
                apart.append(P_['chain_ids'] + (f,))
            n += 1
    # ---- stray keys: values of references no rule uses
    if n_stray:
        opts = []
        for P_ in plan:
            if P_['kind'] == 'cat':
                opts += [('cat', P_['A'], x) for x in P_['A']['refs'] if x not in P_['refs']]
            else:
                opts += [('time', None, x) for x in TIME['refs'] if x[0] not in P_['refs']]
        for j in rng.choice(len(opts), min(n_stray, len(opts)), replace=False):
            kind, A, x = opts[int(j)]
            if kind == 'cat':
                v = str(rng.choice(A['values']))
                add('key', A['key'].format(R=cap(x), v=v), dict(type='key', attr=A['name'], ref=x, value=v))
            else:
                t = int(rng.integers(9 * 60 + 30, 11 * 60)) // 5 * 5
                add('key', TIME['key'].format(R=x[1], t=_hhmm(t)), dict(type='key', attr='signout', ref=x[0], value=t))
    # ---- shared witness statements ranking x* last, a decoy first
    # x* has none of the three attributes, the decoy all three, every other rival one or two: x* is strictly last
    # and the decoy strictly first on the witnesses (J7, and J3 given J2)
    decoy = int(rng.choice(rivals))
    hold = {decoy: {0, 1, 2}, truth: set()}
    for y in rivals:
        if y != decoy:
            hold[y] = set(int(a) for a in rng.choice(3, int(rng.integers(1, 3)), replace=False))
    shared = []
    for ai, a in enumerate(rng.choice(len(ATTRIBUTES), 3, replace=False)):
        desc, plural = ATTRIBUTES[int(a)]
        rel = float(rng.choice(RELIABILITIES))
        lam = [rel if ai in hold[x] else 1 - rel for x in range(K)]
        shared.append(add('graded', f'A witness who is right {int(round(rel * 100))}% of the time says the person '
                                    f'responsible {desc}.', dict(type='graded', attr=desc), lam))
    # ---- deal verified clues to seats: the clues of each decisive combination go to different seats
    seats = [[] for _ in range(N)]
    verified = [c for c in clues if clues[c].kind != 'graded']
    combo_of = {}
    for S in combos + apart:
        for c in S:
            combo_of.setdefault(c, []).append(S)
    order = list(rng.permutation(verified))
    for c in order:
        banned = set()
        for S in combo_of.get(c, []):
            for o in S:
                for i in range(N):
                    if o in seats[i]:
                        banned.add(i)
        free = [i for i in range(N) if i not in banned]
        if not free:
            return None
        loads = np.array([len(seats[i]) for i in free])
        cand = [free[j] for j in np.flatnonzero(loads == loads.min())]
        seats[int(rng.choice(cand))].append(str(c))
    town = str(rng.choice(TOWNS))
    scenario = (f'One morning at the records office in {town}, a box of archived files went missing. Exactly one '
                f'of the {K} people who were on the site is responsible.')
    return JProblem(pid=pid, K=K, candidates=[str(n) for n in names], truth=truth, clues=clues, shared=shared,
                    seats=seats, chain=chain, scenario=scenario,
                    meta=dict(decoy=decoy, n_attr=n_attr, n_distract=n_distract, combos=[list(s) for s in combos],
                              **(dict(neg=neg, near=near, n_consistent=n_consistent, n_stray=n_stray)
                                 if (neg or near or n_consistent or n_stray) else {}),
                              **(dict(fit_balance=fit_balance) if fit_balance else {})))


LEVELS = {  # name: (chain, n_distract)
    'L2-d0': (2, 0), 'L2-d4': (2, 4), 'L2-d8': (2, 8),
    'L3-d0': (3, 0), 'L3-d4': (3, 4), 'L3-d8': (3, 8),
}
# harder levels for agents that reason in writing (calibration with a scratchpad gave 88-100% on LEVELS)
HARD_LEVELS = {
    'H3-K10': dict(K=10, chain=3, n_attr=3, n_distract=12, neg=0.4, near=True, n_consistent=6, n_stray=2),
    'H4-K10': dict(K=10, chain=4, n_attr=3, n_distract=12, neg=0.4, near=True, n_consistent=6, n_stray=2),
    'H3-K12': dict(K=12, chain=3, n_attr=4, n_distract=20, neg=0.4, near=True, n_consistent=10, n_stray=3),
    'H4-K12': dict(K=12, chain=4, n_attr=4, n_distract=20, neg=0.4, near=True, n_consistent=10, n_stray=3),
    # as H3-K10, but every candidate has exactly 2 records showing it fits a rule (no cue in favour of x*)
    # (no distractor facts: the fitting records take their place, so the record count matches H3-K10, about 37)
    'H3-K10-bal': dict(K=10, chain=3, n_attr=3, n_distract=0, neg=0.4, near=True, n_consistent=0, n_stray=2,
                       fit_balance=2),
}


def generate_level(rng, level, K=6, N=8, pid='jr-000'):
    if level in HARD_LEVELS:
        h = dict(HARD_LEVELS[level])
        p = generate(rng, K=h.pop('K'), N=N, chain=h.pop('chain'), n_attr=h.pop('n_attr'),
                     n_distract=h.pop('n_distract'), use_time=True, pid=pid, **h)
    else:
        chain, nd = LEVELS[level]
        p = generate(rng, K=K, N=N, chain=chain, n_attr=2, n_distract=nd, use_time=True, pid=pid)
    if p is not None:
        p.meta['level'] = level
    return p


def render_all(p: JProblem, include_shared=True) -> str:
    """Every clue of the problem as one block of text (for the single-agent, all-clues baseline)."""
    lines = [p.scenario, '', 'Candidates: ' + ', '.join(p.candidates), '']
    if include_shared:
        lines += ['Witness statements:'] + [f'- [{c}] {p.clues[c].text}' for c in p.shared] + ['']
    ids = [c for s in p.seats for c in s]
    lines += ['Verified records:'] + [f'- [{c}] {p.clues[c].text}' for c in sorted(set(ids))]
    return '\n'.join(lines)
