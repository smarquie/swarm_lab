"""Model A extended to records that rule candidates out only in combination (design doc, section 6).

A strict generalisation of the validated model (gptline-sat): the same game, beliefs, choice and report, with every
fitted value per LLM. Three new parameters per LLM, read from the Params object if present (else neutral values):

    psi   synthesis discount: a combination of L records counts psi^(L-1) times an elimination by one record
    phi   weight of "fits a rule": + phi per rule the record shows the candidate satisfying
    nu    value of sending a record that belongs to a combination of 2 or more records ruling out some candidate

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
    # what each visible neighbour is known to hold: records it has sent (shown rounds) and the shared statements
    known = []
    first = max(0, view['t'] - mA.HISTORY) if mA.JUSTIFY else 0
    for hist in view['nbrs']:
        last = hist[view['t'] - 1] if view['t'] >= 1 and len(hist) >= view['t'] else None
        if last is None or last.get('a') is None:
            continue
        held = set(getattr(problem, 'shared', []))
        for s, m in enumerate(hist[:view['t']]):
            if s >= first and m.get('cites'):
                held |= set(m['cites'])
        known.append(frozenset(held))
    f.combos, f.F, f.known, f.joint = combos, F, known, joint
    return f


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
        nn = sum(1 for c in C if own and f.cite_new and f.cite_new[c])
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
    prev = np.array([c in f.prev_cites for c in f.cite_ids], bool) if m else np.zeros(0, bool)
    declined = np.array([own and f.t >= 2 and f.prev_a is not None and not prev[k] and not cnew[k]
                         for k in range(m)], bool) if m else np.zeros(0, bool)
    in_combo = set()
    for S, out, Lc, _ in f.combos:
        if Lc >= 2:
            in_combo |= S
    comp = np.array([c in in_combo for c in f.cite_ids], bool) if m else np.zeros(0, bool)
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
    prev_set = f.prev_cites
    keep_case = own and f.t >= 2 and f.prev_a is not None
    cols = {k: [] for k in ('C', 'U', 'N', 'NO', 'NRL', 'NH', 'CH', 'ND', 'NN', 'NCMP', 'JW')}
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
        f_nn = (member & cnew).sum(1).astype(float) if own else np.zeros(n_s)
        f_cmp = (member & comp).sum(1).astype(float)
        jw = member.astype(float) @ SUPP if m else np.zeros((n_s, K))
        same = np.array([frozenset(f.cite_ids[c] for c in row) == prev_set for row in G_], bool)
        for k in range(n_s):
            Cs.extend([tuple(int(x) for x in G_[k])] * K)
        cols['U'].append(U.reshape(-1))
        for key, v in (('N', np.full(n_s, float(r))), ('NO', f_no), ('NRL', f_nrl), ('NH', f_nh), ('ND', f_nd),
                       ('NN', f_nn), ('NCMP', f_cmp)):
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
    return o


def xutilities(p_for_choice, opts, th):
    u = VF.utilities_th(p_for_choice, opts, th)
    nu = xp(th, 'nu', 0.0)
    return u + nu * opts.ncomp if nu else u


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
