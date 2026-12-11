"""Model A extended to records that rule candidates out only in combination (design doc, section 6).

A strict generalisation of the validated model (gptline-sat): the same game, beliefs, choice and report, with every
fitted value per LLM. Three new parameters per LLM, read from the Params object if present (else neutral values):

    psi   synthesis discount: a combination of L records counts psi^(L-1) times an elimination by one record
    phi   weight of "fits a rule": + phi per rule the record shows the candidate satisfying
    nu    value of sending a record that belongs to a combination of 2 or more records ruling out some candidate
    nuG   value of sending a general record (a statement not about one candidate: a rule about the person
          responsible, a reference value, a link between references); added 7 Dec 2026 after the first fit, see
          the design doc, section 6.8. Zero in the hidden-profile task, which has no such records.
    nuC   value per combination the sent records complete for a neighbour (all its other records are known to be
          held by that neighbour), whatever it rules out. For single-record eliminations it would count records
          sent to neighbours who do not hold them; kept at 0 there (not part of the validated model).

Everything is computed from a list of COMBINATIONS: (records, candidates they rule out together, L). For the
hidden-profile task each elimination record is a combination of one record (combos_hp), and the generic code here
reproduces the registered model exactly (checked by scripts/joint/reduction_check.py on Paper 1's data). For the
joint-reasoning task the combinations are built from rules, keys, links and facts (combos_joint).

The registered code is not modified: the saturating form is used through scripts/topology/variant_forms.py, whose
functions are called directly (not applied as a patch).
"""
from __future__ import annotations

import dataclasses
import importlib.util
import itertools
from pathlib import Path

import numpy as np

from swarm_lab.learning import model as mA
from . import problems as J

_VF_PATH = Path(__file__).resolve().parents[2] / 'scripts/topology/variant_forms.py'
_spec = importlib.util.spec_from_file_location('_vf_for_modelx', _VF_PATH)
VF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(VF)

M_SEND = 3


def xp(th, name, default):
    v = getattr(th, name, None)
    return default if v is None else float(v)


# ---------------------------------------------------------------- combinations
def combos_hp(problem, view):
    """Hidden-profile task: each elimination record in the record is a combination of one record."""
    out = []
    for cid, origin in view['record'].items():
        c = problem.clues[cid]
        if c.kind == 'elim':
            out.append((frozenset([cid]), frozenset(int(x) for x in c.elim), 1, origin[0] == 'own'))
    return out


def _derivations(L, attr, ref, depth=2, seen=()):
    """Ways the records L (id -> logic) give the value of reference `ref` on attribute `attr`: list of
    (frozenset of record ids, value). A key gives it directly; a link to another reference whose value is derived
    gives it through that reference (up to `depth` links)."""
    out = []
    for cid, l in L.items():
        if l['type'] == 'key' and l['attr'] == attr and l['ref'] == ref:
            out.append((frozenset([cid]), l['value']))
    if depth > 0:
        for cid, l in L.items():
            if l['type'] != 'link' or l['attr'] != attr:
                continue
            off = l.get('offset', 0)
            if l['ref'] == ref and l['to'] not in seen:          # ref = to + off
                for ids, v in _derivations(L, attr, l['to'], depth - 1, seen + (ref,)):
                    if cid not in ids:
                        out.append((ids | {cid}, v + off if attr == 'signout' else v))
            elif l['to'] == ref and l['ref'] not in seen:        # to = ref - off
                for ids, v in _derivations(L, attr, l['ref'], depth - 1, seen + (ref,)):
                    if cid not in ids:
                        out.append((ids | {cid}, v - off if attr == 'signout' else v))
    return out


def combos_joint(p, ids, own=None):
    """Joint-reasoning task: every combination rule + (records giving its reference value) + fact that rules the
    fact's candidate out, and F[x] = number of rules the records show x satisfying.
    Returns (combos, F); combos as in combos_hp (own = every record in it is the agent's own)."""
    L = {c: p.clues[c].logic for c in ids if c in p.clues and p.clues[c].kind in J.LOGICAL}
    own = set(own or ())
    combos, fits = [], [set() for _ in range(p.K)]
    facts = [(c, l) for c, l in L.items() if l['type'] == 'fact']
    for rid, r in L.items():
        if r['type'] != 'rule':
            continue
        derivs = [(frozenset(), r['value'])] if r.get('ref') is None else _derivations(L, r['attr'], r['ref'])
        for dids, v in derivs:
            for fid, f in facts:
                if f['attr'] != r['attr']:
                    continue
                verdict = J._verdict(r, v, f)
                if verdict == 'out':
                    S = dids | {rid, fid}
                    combos.append((S, frozenset([int(f['cand'])]), len(S), S <= own))
                elif verdict == 'in':
                    fits[int(f['cand'])].add(rid)
    # keep distinct combinations only (two derivations can give the same set)
    seen, out = set(), []
    for cmb in combos:
        if (cmb[0], cmb[1]) not in seen:
            seen.add((cmb[0], cmb[1]))
            out.append(cmb)
    return out, np.array([len(s) for s in fits], float)


# ---------------------------------------------------------------- features
class _JAdapter:
    """A JProblem seen by the registered feature code: only the shared witness statements, as graded clues."""
    def __init__(self, p):
        self.K = p.K
        self._p = p
        self.clues = {c: dataclasses.replace(p.clues[c], kind='graded') for c in p.shared}

    def G(self):
        g = np.zeros(self.K)
        for c in self._p.shared:
            g += np.log(np.asarray(self._p.clues[c].lam, float))
        return g


def is_joint(problem):
    return isinstance(problem, J.JProblem)


def xfeatures(problem, view, th):
    """Registered features, with the elimination counts and the sendable records replaced by their generalisation.
    Extra attributes: combos, F, known (per visible neighbour: records it is known to hold), joint."""
    joint = is_joint(problem)
    if joint:
        v2 = dict(view, record={c: o for c, o in view['record'].items() if c in problem.shared})
        f = mA.features(_JAdapter(problem), v2)
        own = [c for c, o in view['record'].items() if o[0] == 'own']
        combos, F = combos_joint(problem, list(view['record']), own)
        sendable = [c for c in view['record'] if problem.clues[c].kind != 'graded']
        f.cite_ids = sendable
        f.cite_own = [view['record'][c][0] == 'own' for c in sendable]
        f.cite_new = [view['record'][c][0] == 'relayed' and len(view['record'][c]) > 1 and
                      int(view['record'][c][1]) == view['t'] - 1 for c in sendable]
        f.cite_shared = [False] * len(sendable)
        f.cite_supp = [None] * len(sendable)
        f.cite_masks = [0] * len(sendable)
    else:
        f = mA.features(problem, view)
        combos, F = combos_hp(problem, view), np.zeros(problem.K)
    psi = xp(th, 'psi', 1.0)
    nP, nR = np.zeros(problem.K), np.zeros(problem.K)
    for S, out, Lc, is_own in combos:
        w = psi ** (Lc - 1)
        for x in out:
            if is_own or joint:          # joint: one count (own and relayed weights are equal in the final model)
                nP[x] += w
            else:
                nR[x] += w
    f.nP, f.nR = nP, nR
    # what each visible neighbour is known to hold: records it has sent (shown rounds) and the shared statements.
    # Joint task, broadcast protocol (8 Dec 2026, design doc 6.11): also everything broadcast to this agent and
    # everything it broadcast itself, on the assumption that its neighbours hear what it hears ("common audience").
    known = []
    first = max(0, view['t'] - mA.HISTORY) if mA.JUSTIFY else 0
    common = set()
    if joint and view.get('arm') != 'targeted' and xp(th, 'ca', 1.0) > 0:     # ca = 0: model versions jx-0..jx-4
        common = {c for c, o in view['record'].items() if o[0] == 'relayed'}
        for m in view['me']:
            common |= set(m.get('cites') or [])
    for hist in view['nbrs']:
        last = hist[view['t'] - 1] if view['t'] >= 1 and len(hist) >= view['t'] else None
        if last is None or last.get('a') is None:
            continue
        held = set(getattr(problem, 'shared', [])) | common
        for s, m in enumerate(hist[:view['t']]):
            if s >= first and m.get('cites'):
                held |= set(m['cites'])
        known.append(frozenset(held))
    f.combos, f.F, f.known, f.joint = combos, F, known, joint
    f.general = {c for c in view['record'] if joint and problem.clues[c].kind in ('rule', 'key', 'link')}
    f.problem = problem if joint else None
    f.ca = xp(th, 'ca', 1.0) > 0
    # news gate (kNg, candidate for version jx-6, 9 Dec 2026): a record that has just arrived keeps its news value
    # kN only for neighbours the sender cannot assume already hold it. kNg = 0 (every earlier version): no gate.
    return apply_news_gate(f, th)


def apply_news_gate(f, th):
    """Set the news gate (kNg) on computed features: f.held_by_all[k] is True when every visible neighbour is assumed
    to hold sendable record k (then it carries no news value). Separate so that a fit can switch it on features
    computed once."""
    f.news_gate = bool(getattr(f, 'joint', False)) and xp(th, 'kNg', 0.0) > 0
    known = getattr(f, 'known', None) or []
    ids = list(getattr(f, 'cite_ids', []) or [])
    f.held_by_all = [bool(known) and all(c in k for k in known) for c in ids] if f.news_gate else None
    return f


def usefulness(f, b, known=None):
    """How useful each sendable record is against a neighbour's answer b (design doc, section 6.10). Three columns,
    each 0 or 1 per record:
      A  (sender's knowledge) the record belongs to a combination in the sender's record that rules b out;
      S  (sender's knowledge) the record is about b (a fact about b on an attribute some rule in the record
         concerns), or a rule, or a reference value / link that a rule in the record needs;
      O  (ORACLE, diagnostic only: uses the whole puzzle, hence the truth) the record belongs to some combination of
         the full puzzle that rules b out; 0 for every record when b is the true answer.
    Returns an (m, 3) array over f.cite_ids. Zero in the hidden-profile task."""
    m = len(f.cite_ids)
    out = np.zeros((m, 3))
    if not f.joint or b is None or m == 0:
        return out
    p = f.problem
    against = set()
    for S_, o, Lc, _ in f.combos:
        if b in o:
            against |= S_
    rec = set(f.cite_ids)
    L = {c: p.clues[c].logic for c in rec | set(p.shared) if p.clues[c].kind in J.LOGICAL}
    rules = [l for l in L.values() if l['type'] == 'rule']
    rule_attrs = {r['attr'] for r in rules}
    refs = set()
    for r in rules:                       # references a held rule needs, directly or through one link
        if r.get('ref') is not None:
            refs.add((r['attr'], r['ref']))
    for l in L.values():
        if l['type'] == 'link':
            if (l['attr'], l['ref']) in refs:
                refs.add((l['attr'], l['to']))
            if (l['attr'], l['to']) in refs:
                refs.add((l['attr'], l['ref']))
    full = set()
    for S_ in p.meta['combos']:
        if J.eliminated(p, list(S_)) & {b}:
            full |= set(S_)
    for k, c in enumerate(f.cite_ids):
        l = p.clues[c].logic
        kind = p.clues[c].kind
        out[k, 0] = c in against
        if kind == 'rule':
            out[k, 1] = 1
        elif kind == 'key':
            out[k, 1] = (l['attr'], l['ref']) in refs
        elif kind == 'link':
            out[k, 1] = (l['attr'], l['ref']) in refs or (l['attr'], l['to']) in refs
        elif kind == 'fact':
            out[k, 1] = int(l['cand']) == b and l['attr'] in rule_attrs
        out[k, 2] = c in full
    if known and getattr(f, 'ca', True):          # introduced with the common audience (version jx-5)
        for k, c in enumerate(f.cite_ids):
            if c in known:                  # a record the neighbour already holds cannot help it
                out[k, :] = 0.0
    return out


def use_weights(th):
    return np.array([xp(th, 'uA', 0.0), xp(th, 'uS', 0.0), xp(th, 'uO', 0.0)])


def xlog_belief(f, th, offset=None):
    phi = xp(th, 'phi', 0.0)
    off = (0.0 if offset is None else offset) + (phi * f.F if phi else 0.0)
    return VF.log_belief_th(f, th, th.degree_norm, off if (offset is not None or phi) else None)


def xbelief(f, th, offset=None):
    return np.exp(xlog_belief(f, th, offset))


# ---------------------------------------------------------------- options and utilities
def _xoptions_slow(f, M=None):
    """Feasible (a, C) with the generalised explanation of disagreements and the component count nComp.
    Hidden-profile under ls-4: exactly one citable clue per answer, as registered. Joint task: 0 to M records."""
    K = f.K
    m = len(f.cite_ids)
    if f.joint:
        M = M_SEND if M is None else M
        subsets = [()]
        if f.t >= 0:
            for r in range(1, min(M, m) + 1):
                subsets += list(itertools.combinations(range(m), r))
    elif mA.JUSTIFY and m:
        subsets = [(k,) for k in range(m)]
    else:
        M = f.M if M is None else M
        subsets = [()]
        if f.t >= 1:
            for r in range(1, min(M, m) + 1):
                subsets += list(itertools.combinations(range(m), r))
    b = np.array(f.b, int)
    kap = np.array(f.kap, float)
    bit = {cid: 1 << k for k, cid in enumerate(f.cite_ids)}
    # per visible neighbour j: the combinations ruling out its answer, as (records j lacks, records of S) bitmasks
    # over the sendable records; C explains b_j if it holds every record j lacks and at least one record of S
    need = []
    for j, bj in enumerate(b):
        kj = f.known[j] if j < len(f.known) else frozenset()
        reqs = []
        for S, out, Lc, _ in f.combos:
            if int(bj) in out:
                lack = S - kj
                if all(c in bit for c in lack):
                    reqs.append((sum(bit[c] for c in lack), sum(bit.get(c, 0) for c in S)))
        need.append(reqs)
    in_combo = set()
    for S, out, Lc, _ in f.combos:
        if Lc >= 2:
            in_combo |= S
    shared = f.cite_shared or [False] * m
    supp = f.cite_supp or [None] * m
    own = f.own_history
    keep_case = own and f.t >= 2 and f.prev_a is not None
    declined = [own and f.t >= 2 and f.prev_a is not None and f.cite_ids[k] not in f.prev_cites
                and not (f.cite_new and f.cite_new[k]) for k in range(m)]
    rows = {k: [] for k in ('A', 'C', 'U', 'N', 'NO', 'NRL', 'NH', 'SA', 'CH', 'ND', 'NN', 'JW', 'NCMP')}
    for C in subsets:
        C_ids = frozenset(f.cite_ids[c] for c in C)
        cm = 0
        for c in C:
            cm |= 1 << c
        expl = np.array([any((lack & ~cm) == 0 and (sm & cm) for lack, sm in reqs) for reqs in need], bool) \
            if len(b) else np.zeros(0, bool)
        no = sum(1 for c in C if f.cite_own[c])
        nrl = sum(1 for c in C if not f.cite_own[c] and not shared[c])
        nh = sum(1 for c in C if f.cite_ids[c] in f.prev_cites) if own else 0
        nd = sum(1 for c in C if declined[c])
        nn = sum(1 for c in C if own and f.cite_new and f.cite_new[c]
                 and not (getattr(f, 'news_gate', False) and f.held_by_all[c]))
        ncmp = sum(1 for c in C if f.cite_ids[c] in in_combo)
        diff = C_ids != f.prev_cites
        for a in range(K):
            dis = (b != a) & ~expl if len(b) else np.zeros(0, bool)
            rows['A'].append(a); rows['C'].append(C); rows['U'].append(float(kap[dis].sum()) if len(b) else 0.0)
            rows['N'].append(len(C)); rows['NO'].append(no); rows['NRL'].append(nrl); rows['NH'].append(nh)
            rows['SA'].append(1.0 if f.prev_a is not None and a == f.prev_a else 0.0)
            rows['CH'].append(1.0 if keep_case and a == f.prev_a and diff else 0.0)
            rows['ND'].append(float(nd)); rows['NN'].append(float(nn)); rows['NCMP'].append(float(ncmp))
            rows['JW'].append(float(sum(supp[c][a] for c in C if supp[c] is not None)))
    A = np.array(rows['A'])
    o = mA.Options(A, rows['C'], np.array(rows['U']), np.array(rows['N'], float), np.array(rows['NO'], float),
                   np.array(rows['NRL'], float), np.array(rows['NH'], float), np.array(rows['SA'], float),
                   -A.astype(float), np.array(rows['CH'], float), np.array(rows['ND'], float),
                   np.array(rows['NN'], float), np.array(rows['JW'], float))
    o.nvis = int(f.nvis)
    o.ncomp = np.array(rows['NCMP'], float)
    return o


def _subsets(m, M, joint, t):
    """Index arrays of the feasible record sets, grouped by size."""
    if joint:
        sizes = range(0, min(M, m) + 1)
    elif mA.JUSTIFY and m:
        sizes = [1]
    else:
        sizes = [0] + (list(range(1, min(M, m) + 1)) if t >= 1 else [])
    return [np.zeros((1, 0), int) if r == 0 else np.array(list(itertools.combinations(range(m), r)), int)
            for r in sizes]


def xoptions(f, M=None):
    """Vectorised xoptions (same output as _xoptions_slow, which the tests compare it with)."""
    K, m = f.K, len(f.cite_ids)
    M = (M_SEND if f.joint else f.M) if M is None else M
    groups = _subsets(m, M, f.joint, f.t)
    own = f.own_history
    shared = np.array(f.cite_shared or [False] * m, bool)
    cown = np.array(f.cite_own, bool) if m else np.zeros(0, bool)
    cnew = np.array(f.cite_new or [False] * m, bool) if m else np.zeros(0, bool)
    cnew_nn = cnew & ~np.array(f.held_by_all, bool) if (m and getattr(f, 'news_gate', False)) else cnew
    prev = np.array([c in f.prev_cites for c in f.cite_ids], bool) if m else np.zeros(0, bool)
    declined = np.array([own and f.t >= 2 and f.prev_a is not None and not prev[k] and not cnew[k]
                         for k in range(m)], bool) if m else np.zeros(0, bool)
    in_combo = set()
    for S, out, Lc, _ in f.combos:
        if Lc >= 2:
            in_combo |= S
    comp = np.array([c in in_combo for c in f.cite_ids], bool) if m else np.zeros(0, bool)
    gen = np.array([c in f.general for c in f.cite_ids], bool) if m else np.zeros(0, bool)
    supp = f.cite_supp or [None] * m
    SUPP = np.array([s_ if s_ is not None else np.zeros(K) for s_ in supp], float).reshape(m, K)
    b = np.array(f.b, int)
    kap = np.array(f.kap, float)
    idx = {cid: k for k, cid in enumerate(f.cite_ids)}
    need = []
    for j, bj in enumerate(b):
        kj = f.known[j] if j < len(f.known) else frozenset()
        reqs = []
        for S, out, Lc, _ in f.combos:
            if int(bj) in out:
                lack = S - kj
                if all(c in idx for c in lack):
                    reqs.append(([idx[c] for c in lack], [idx[c] for c in S if c in idx]))
        need.append(reqs)
    # combinations the agent could complete for a neighbour: every combination in the agent's record (whatever it
    # rules out) whose records the neighbour is not known to hold are all in C (nuC counts these, per neighbour)
    lacks = []
    for j in range(len(b)):
        kj = f.known[j] if j < len(f.known) else frozenset()
        for S_, out_, Lc, _ in f.combos:
            lack = S_ - kj
            if lack and all(c in idx for c in lack):
                lacks.append([idx[c] for c in lack])
    USE = np.stack([usefulness(f, int(bj), f.known[j] if j < len(f.known) else None) for j, bj in enumerate(b)], 0) \
        if len(b) else np.zeros((0, m, 3))                                                                # (J, m, 3)
    DISA = (b[:, None] != np.arange(K)[None, :]).astype(float) if len(b) else np.zeros((0, K))     # (J, K)
    prev_set = f.prev_cites
    keep_case = own and f.t >= 2 and f.prev_a is not None
    cols = {k: [] for k in ('C', 'U', 'N', 'NO', 'NRL', 'NH', 'CH', 'ND', 'NN', 'NCMP', 'NGEN', 'NCPL', 'JW',
                            'UA', 'US', 'UO')}
    Cs = []
    for G_ in groups:
        n_s = G_.shape[0]
        if n_s == 0:
            continue
        r = G_.shape[1]
        member = np.zeros((n_s, m), bool)
        if r:
            member[np.arange(n_s)[:, None], G_] = True
        expl = np.zeros((n_s, len(b)), bool)
        for j, reqs in enumerate(need):
            for lack, S_idx in reqs:
                ok = member[:, lack].all(1) if lack else np.ones(n_s, bool)
                ok &= member[:, S_idx].any(1) if S_idx else np.zeros(n_s, bool)
                expl[:, j] |= ok
        dis = (b[None, None, :] != np.arange(K)[None, :, None]) & ~expl[:, None, :] if len(b) else None
        U = (dis * kap[None, None, :]).sum(2) if len(b) else np.zeros((n_s, K))
        f_no = (member & cown).sum(1).astype(float)
        f_nrl = (member & ~cown & ~shared).sum(1).astype(float)
        f_nh = (member & prev).sum(1).astype(float) if own else np.zeros(n_s)
        f_nd = (member & declined).sum(1).astype(float)
        f_nn = (member & cnew_nn).sum(1).astype(float) if own else np.zeros(n_s)
        f_cmp = (member & comp).sum(1).astype(float)
        f_gen = (member & gen).sum(1).astype(float)
        f_cpl = np.zeros(n_s)
        for lack in lacks:
            f_cpl += member[:, lack].all(1)
        # usefulness against each neighbour that disagrees with the answer a: (n_s, K) per column
        if len(b) and m:
            Mj = np.einsum('sm,jmu->sju', member.astype(float), USE)            # (n_s, J, 3)
            UF = np.einsum('sju,ja->sau', Mj, DISA)                            # (n_s, K, 3)
        else:
            UF = np.zeros((n_s, K, 3))
        for u, key in enumerate(('UA', 'US', 'UO')):
            cols[key].append(UF[:, :, u].reshape(-1))
        jw = member.astype(float) @ SUPP if m else np.zeros((n_s, K))
        same = np.array([frozenset(f.cite_ids[c] for c in row) == prev_set for row in G_], bool)
        for k in range(n_s):
            Cs.extend([tuple(int(x) for x in G_[k])] * K)
        cols['U'].append(U.reshape(-1))
        for key, v in (('N', np.full(n_s, float(r))), ('NO', f_no), ('NRL', f_nrl), ('NH', f_nh), ('ND', f_nd),
                       ('NN', f_nn), ('NCMP', f_cmp), ('NGEN', f_gen), ('NCPL', f_cpl)):
            cols[key].append(np.repeat(v, K))
        cols['JW'].append(jw.reshape(-1))
        ch = np.zeros((n_s, K))
        if keep_case and f.prev_a is not None:
            ch[:, f.prev_a] = (~same).astype(float)
        cols['CH'].append(ch.reshape(-1))
        cols['C'].append(np.tile(np.arange(K), n_s))
    A = np.concatenate(cols['C'])
    cat = {k: np.concatenate(v) for k, v in cols.items() if k != 'C'}
    SA = (A == f.prev_a).astype(float) if f.prev_a is not None else np.zeros(len(A))
    o = mA.Options(A, Cs, cat['U'], cat['N'], cat['NO'], cat['NRL'], cat['NH'], SA, -A.astype(float), cat['CH'],
                   cat['ND'], cat['NN'], cat['JW'])
    o.nvis = int(f.nvis)
    o.ncomp = cat['NCMP']
    o.ngen = cat['NGEN']
    o.ncpl = cat['NCPL']
    o.use = np.stack([cat['UA'], cat['US'], cat['UO']], 1)
    return o


def xutilities(p_for_choice, opts, th):
    u = VF.utilities_th(p_for_choice, opts, th)
    nu, nuG = xp(th, 'nu', 0.0), xp(th, 'nuG', 0.0)
    if nu:
        u = u + nu * opts.ncomp
    if nuG and getattr(opts, 'ngen', None) is not None:
        u = u + nuG * opts.ngen
    nuC = xp(th, 'nuC', 0.0)
    if nuC and getattr(opts, 'ncpl', None) is not None:
        u = u + nuC * opts.ncpl
    w = use_weights(th)
    if w.any() and getattr(opts, 'use', None) is not None:
        u = u + opts.use @ w
    return u


def xchoice_probs(p_for_choice, opts, th):
    u = xutilities(p_for_choice, opts, th)
    if np.isinf(th.eta):
        best = np.flatnonzero(u >= u.max() - 1e-12)
        if len(best) > 1:
            best = best[np.argsort(opts.n[best], kind='stable')][:1]
        pr = np.zeros(len(u)); pr[best] = 1.0
        return pr
    v = th.eta * u
    v = v - v.max()
    e = np.exp(v)
    return e / e.sum()


def xact(rng, problem, view, th, offset=None):
    """One round of one agent, as mA.act under the saturating form, with the generalised beliefs and options."""
    f = xfeatures(problem, view, th)
    p = xbelief(f, th, offset)
    opts = xoptions(f)
    tau = th.tau if th.tau_call is None else th.tau_call
    with np.errstate(divide='ignore'):
        lq = np.where(p > 0, th.gamma * np.log(np.where(p > 0, p, 1.0)), -np.inf)
    q = np.exp(lq - lq[np.isfinite(lq)].max()); q = q / q.sum()
    rep = q.copy() if np.isinf(tau) else mA.dirichlet_report(rng, q, tau, grid=mA.REPORT_GRID if th.tau_call is not None else None)
    base = rep if th.Rprime else p
    pr = xchoice_probs(base, opts, th)
    if th.q0 and view.get('t', None) == 0:
        p0 = xbelief(f, th)                      # evidence-based belief, without the persistent reading
        tops = np.flatnonzero(p0 >= p0.max() - 1e-12)
        keep = np.isin(opts.a, tops) if rng.random() < th.q0 else ~np.isin(opts.a, tops)
        if keep.any() and pr[keep].sum() > 0:
            if np.isin(opts.a, tops)[keep].all():
                a_t = int(rng.choice(tops))
                keep = keep & (opts.a == a_t)
            pr = np.where(keep, pr, 0.0)
            pr = pr / pr.sum() if pr.sum() > 0 else keep / keep.sum()
    o = int(rng.choice(len(pr), p=pr)) if not np.isinf(th.eta) else int(np.argmax(pr))
    return mA.Decision(int(opts.a[o]), [f.cite_ids[c] for c in opts.C[o]], rep, p)


# ---------------------------------------------------------------- targeted protocol (one record per neighbour)
def targeted_parts(f, view, th):
    """Per recipient n (index in view['nbrs']): its latest answer and confidence (if any), the records it is known to
    hold (shared statements, records it sent this agent, records this agent sent it in the rounds shown), and the
    record last sent to it."""
    t = view['t']
    out = []
    shared = set(f.combos and [] or [])
    for n, hist in enumerate(view['nbrs']):
        last = hist[t - 1] if t >= 1 and len(hist) >= t else None
        b = None if last is None or last.get('a') is None else int(last['a'])
        kap = 0.0 if last is None or last.get('kappa') is None else float(last['kappa'])
        held = {c for c, o in view['record'].items() if o[0] == 'shared'}
        held |= {c for c, o in view['record'].items() if o[0] == 'relayed' and len(o) > 2 and int(o[2]) == n + 1}
        prev = None
        for s, m in enumerate(view['me']):
            c = (m.get('sent_to') or {}).get(n)
            if c:
                held.add(c)
                if s == t - 1:
                    prev = c
        out.append(dict(b=b, kap=kap, known=frozenset(held), prev=prev))
    return out


def targeted_probs(f, view, th, base):
    """Answer probabilities and, per recipient, the probabilities of each record (or none) given each answer.
    The utility is the validated one with the disagreement term and the record terms taken neighbour by neighbour:
    u(a, c_1..c_R) = base(a) + c 1[a = previous answer]
                     + sum_n [ -D s(n) kappa_n 1[b_n != a and c_n does not let n rule out b_n] + w_n(c_n) ],
    w_n(c) = -kO own(c) - kR relayed(c) + h 1[c = record last sent to n] + kN new(c) + nu comp(c) + nuG gen(c)
             + nuC (combinations c completes for n). It is separable across recipients given a, so the logit over
    whole actions factorises: P(a) proportional to exp(eta (base(a) + c 1[a = prev])) prod_n Z_n(a)."""
    K, m = f.K, len(f.cite_ids)
    eta = th.eta
    sc = VF._th_factor(th, f.nvis)
    parts = targeted_parts(f, view, th)
    in_combo = set()
    for S_, o, Lc, _ in f.combos:
        if Lc >= 2:
            in_combo |= S_
    own = np.array(f.cite_own, bool) if m else np.zeros(0, bool)
    new = np.array(f.cite_new or [False] * m, bool) if m else np.zeros(0, bool)
    comp = np.array([c in in_combo for c in f.cite_ids], float) if m else np.zeros(0)
    gen = np.array([c in f.general for c in f.cite_ids], float) if m else np.zeros(0)
    nu, nuG, nuC = xp(th, 'nu', 0.0), xp(th, 'nuG', 0.0), xp(th, 'nuC', 0.0)
    w0 = (-th.kO * own - th.kR * (~own) + th.kN * new + nu * comp + nuG * gen) if m else np.zeros(0)
    logA = eta * (np.asarray(base, float) + (th.c * (np.arange(K) == f.prev_a) if f.prev_a is not None else 0.0))
    per = []
    for P_ in parts:
        kn = P_['known']
        cpl = np.zeros(m); expl = np.zeros((m, K), bool)
        for k, cid in enumerate(f.cite_ids):
            for S_, o, Lc, _ in f.combos:
                if cid in S_ and (S_ - {cid}) <= kn and not S_ <= kn:
                    cpl[k] += 1
                    for x in o:
                        expl[k, x] = True
        w = w0 + nuC * cpl + (th.h * np.array([cid == P_['prev'] for cid in f.cite_ids], float) if m else 0.0)
        if m and getattr(f, 'news_gate', False):            # no news value towards a neighbour known to hold it
            w = w - th.kN * (new & np.array([cid in kn for cid in f.cite_ids], bool))
        # options: index 0 = none, 1..m = records; utility per answer a
        U = np.zeros((K, m + 1))
        if P_['b'] is not None:
            pen = th.D * sc * P_['kap']
            dis = (np.arange(K) != P_['b'])                       # disagreement with this neighbour's answer
            U[:, 0] -= pen * dis
            if m:
                U[:, 1:] = w[None, :] - pen * (dis[:, None] & ~expl[:, P_['b']][None, :])
        elif m:
            U[:, 1:] = w[None, :]
        wu = use_weights(th)
        if P_['b'] is not None and m and wu.any():          # usefulness against this neighbour, if it disagrees with a
            dis_b = (np.arange(K) != P_['b']).astype(float)
            U[:, 1:] += dis_b[:, None] * (usefulness(f, P_['b'], P_['known']) @ wu)[None, :]
        V = eta * U
        mx = V.max(1, keepdims=True)
        lZ = mx[:, 0] + np.log(np.exp(V - mx).sum(1))
        logA = logA + lZ
        per.append(np.exp(V - lZ[:, None]))                     # P(option | a), shape (K, m + 1)
    pa = np.exp(logA - logA.max()); pa = pa / pa.sum()
    return pa, per


def xact_targeted(rng, problem, view, th, offset=None):
    f = xfeatures(problem, view, th)
    p = xbelief(f, th, offset)
    tau = th.tau if th.tau_call is None else th.tau_call
    with np.errstate(divide='ignore'):
        lq = np.where(p > 0, th.gamma * np.log(np.where(p > 0, p, 1.0)), -np.inf)
    q = np.exp(lq - lq[np.isfinite(lq)].max()); q = q / q.sum()
    rep = q.copy() if np.isinf(tau) else mA.dirichlet_report(rng, q, tau, grid=mA.REPORT_GRID if th.tau_call is not None else None)
    base = rep if th.Rprime else p
    pa, per = targeted_probs(f, view, th, base)
    if th.q0 and view.get('t', None) == 0:
        p0 = xbelief(f, th)
        pa = mA.round0_mix(pa, np.flatnonzero(p0 >= p0.max() - 1e-12), th.q0)
    a = int(rng.choice(len(pa), p=pa))
    send_to = {}
    for n, P_ in enumerate(per):
        o = int(rng.choice(P_.shape[1], p=P_[a]))
        if o > 0:
            send_to[n] = f.cite_ids[o - 1]
    d = mA.Decision(a, sorted(set(send_to.values())), rep, p)
    d.send_to = send_to
    return d
