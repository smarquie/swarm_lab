"""Model A: beliefs, utility, choice and report of one agent (specification, sections 2-4).

Everything here is a function of a *view*: the information an agent has at a round (section 2.4), stored as a
plain dict so that the same object drives Model A, the prompts of Model B, the planted trials and the likelihood.

    view = {"pid": str, "t": int, "arm": "full" | "answers" | "evidence", "K": int,
            "own":    [clue ids of the agent's own elimination clues],
            "record": {clue id: origin}, origin = ["shared"] | ["own"] | ["relayed", s, k]
                      (first seen because neighbour k, 1-based label, cited it at round s),
            "nbrs":   [[{"a": int|None, "kappa": float|None, "cites": [ids]|None} for s in 0..t-1] per neighbour],
            "me":     [{"a": int, "kappa": float, "cites": [ids]} for s in 0..t-1]}

A hidden field (the arm hides answers or citations) is None. Displayed confidences are already rounded to 5%.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, asdict, fields

import numpy as np

M_CITE = 3                    # citation limit M
JUSTIFY = False               # ls-3 rules (set by protocol.set_version): every answer comes with exactly one clue
                              # from the record (shared witness statements included), from round 0; the last
                              # HISTORY rounds of messages are shown
HISTORY = 2
FLOOR = 0.005                 # probability floor of reports
PARAM_NAMES = ["alpha", "omegaP", "omegaR", "betaT", "betaR", "lam", "betaF", "betaM", "betaC", "gamma", "tau", "eta",
               "D", "kO", "kR", "h", "c", "lamc", "kC", "kD", "kN", "jW"]
REPORT_GRID = 0.05            # simulated reports are written on this grid, as the LLMs write theirs (section 3.6)
FEW = 2                       # "few candidates left": the record rules out all but this many (betaC)


@dataclass
class Params:
    alpha: float = 1.0        # weight on graded clues
    omegaP: float = 6.0       # weight of an own elimination clue (np.inf = perfect)
    omegaR: float = 4.0       # weight of a relayed elimination clue
    betaT: float = 0.5        # weight on what is new in a neighbour's message
    betaR: float = 0.1        # re-counting of an unchanged message
    lam: float = 0.0          # prior: weight on the position of a candidate in the list (first = 0, second = -1, ...)
    betaF: float = 0.0        # fresh testimony: extra weight on a neighbour's latest message when it changed answer
    betaM: float = 0.0        # self-testimony: weight on the agent's own last message (answer and confidence)
    betaC: float = 0.0        # testimony as a tie-break: extra weight on neighbours' last messages when the agent's own
                              # record leaves at most two candidates standing
    gamma: float = 1.0        # flattening of the report: its mean is the belief raised to gamma, renormalised
    tau: float = 30.0         # precision of the probability report (all departures from the belief formula)
    eta: float = 20.0         # decisiveness (np.inf = best response)
    D: float = 0.3            # cost of an unexplained disagreement with a fully confident neighbour
    kO: float = 0.02          # cost per cited clue of the agent's own (negative: citing is liked)
    kR: float = 0.02          # cost per cited relayed clue (received from a neighbour)
    h: float = 0.0            # consistency of justification: value of citing again a clue cited in one's last message
    c: float = 0.0            # consistency of answer: value of stating again one's last answer
    lamc: float = 0.0         # list order in the choice: value of an answer listed early (breaks ties in the report)
    kC: float = 0.0           # cost of changing one's case: citing a different list while keeping the same answer
    kD: float = 0.0           # cost of citing a clue one held at one's last message and did not cite then ("declined")
    kN: float = 0.0           # news: value of passing on a clue that arrived at the last round (own history only)
    jW: float = 0.0           # ls-3: value of justifying the answer with a witness statement that supports it (+1 if
                              # the answer is among the candidates the witness names, -1 if not; 0 for records)
    tau_call: float = None    # precision of call-to-call report noise (simulation); None = tau
    sigma: float = 0.0        # sd of the persistent reading of a problem in the report (log-odds per candidate)
    Rprime: bool = False      # alternative R': choice made from the realised report
    degree_norm: bool = False # alternative form: testimony divided by the number of visible neighbours
    q0: float = 0.0           # round 0 (alone, no messages yet): probability of naming the top of the evidence-based
                              # belief; otherwise the model's own choice among the other answers. 0 = rule off.
                              # Measured on Stage 1 after the fit, like sigma (section 9.8, 11.2).

    def vector(self, names=PARAM_NAMES):
        return np.array([getattr(self, n) for n in names], float)

    @staticmethod
    def from_vector(v, Rprime=False, degree_norm=False, names=PARAM_NAMES):
        return Params(**{n: float(x) for n, x in zip(names, v)}, Rprime=Rprime, degree_norm=degree_norm)

    def to_dict(self):
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, float) and np.isinf(v):
                v = None
            elif isinstance(v, np.ndarray):
                v = [float(x) for x in v]
            out[f.name] = v
        return out

    @staticmethod
    def from_dict(d):
        d = dict(d)
        if "k" in d and "kO" not in d:                       # files written before the own/relayed split
            d["kO"] = d["kR"] = d.pop("k")
        for n in ("omegaP", "omegaR", "eta"):
            if d.get(n) is None:
                d[n] = np.inf
        return Params(**{f.name: d[f.name] for f in fields(Params) if f.name in d})


def clip_kappa(kappa, K):
    return float(min(max(kappa, 1.0 / K + 0.01), 0.99))


def log_q(a, kappa, K):
    """log q_j(x) of a message (section 3.3): kappa~ on the answer, the rest spread evenly."""
    kt = clip_kappa(kappa, K)
    v = np.full(K, np.log((1 - kt) / (K - 1)))
    v[a] = np.log(kt)
    return v


def round5(x):
    return float(np.round(x * 20) / 20)


@dataclass
class Feat:
    """Regressors of Lemma 1 and the ingredients of the utility, for one view."""
    K: int
    G: np.ndarray             # graded evidence
    nP: np.ndarray            # own elimination clues eliminating x
    nR: np.ndarray            # relayed elimination clues in the record eliminating x
    ST: np.ndarray            # sum_j log q_j^{t-1}(x)
    SR: np.ndarray            # sum_j sum_{s<t} log q_j^s(x)
    QT: np.ndarray            # mean_j q_j^{t-1}(x) (for the linear-pooling alternative)
    QR: np.ndarray            # mean_{j,s<t} q_j^s(x)
    nvis: int                 # number of neighbours whose answers are visible
    b: list                   # neighbours' latest visible answers (round t-1)
    kap: list                 # their displayed confidences
    cite_ids: list            # elimination clues in the record (citable)
    cite_masks: list          # bitmask of candidates each eliminates
    cite_own: list            # True for the agent's own clues, False for relayed ones
    t: int
    pos: np.ndarray = None    # position prior regressor: 0 for the first-listed candidate, -1 for the second, ...
    prev_cites: frozenset = frozenset()   # clues the agent cited in its own last message
    prev_a: int = None        # the agent's own last answer
    SF: np.ndarray = None     # sum of log q_j^{t-1}(x) over neighbours whose answer at t-1 differs from their answer at t-2
    SM: np.ndarray = None     # log q_self^{t-1}(x): the agent's own last answer and confidence
    NC: np.ndarray = None     # ST when the agent's record leaves at most two candidates standing, else 0
    cite_new: list = None     # True for relayed clues that arrived in the last round (cited by a neighbour at t-1)
    M: int = M_CITE           # citation limit shown to the agent (view["M"], default 3)
    cite_shared: list = None  # ls-3: True for shared clues (witness statements held by all), citable as justification
    cite_supp: list = None    # ls-3: per citable clue, +1/-1/0 per candidate: does the clue support that answer
    own_history: bool = True  # the agent's earlier messages are its own (False in planted trials: the habit terms
                              # h, kC, kD, which concern one's own past citations, are then switched off)


def features(problem, view) -> Feat:
    K, t = problem.K, view["t"]
    G = problem.G()
    nP, nR = np.zeros(K), np.zeros(K)
    cite_ids, cite_masks, cite_own, cite_new = [], [], [], []
    cite_shared, cite_supp = [], []
    for cid, origin in view["record"].items():
        c = problem.clues[cid]
        if c.kind != "elim":
            if JUSTIFY:                                     # a witness statement may justify an answer
                lam = np.asarray(c.lam, float)
                cite_ids.append(cid); cite_masks.append(0); cite_own.append(False)
                cite_new.append(False); cite_shared.append(True)
                cite_supp.append(np.where(lam >= lam.max() - 1e-12, 1.0, -1.0))
            continue
        e = np.zeros(K)
        e[list(c.elim)] = 1
        if origin[0] == "own":
            nP += e
        elif origin[0] == "relayed":
            nR += e
        cite_ids.append(cid)
        cite_masks.append(sum(1 << x for x in c.elim))
        cite_own.append(origin[0] == "own")
        cite_new.append(origin[0] == "relayed" and len(origin) > 1 and int(origin[1]) == t - 1)
        cite_shared.append(origin[0] == "shared")
        cite_supp.append(np.zeros(K))
    ST, SR, SF, NC = np.zeros(K), np.zeros(K), np.zeros(K), np.zeros(K)
    QT, QR, nT, nRr = np.zeros(K), np.zeros(K), 0, 0
    b, kap = [], []
    first = max(0, t - HISTORY) if JUSTIFY else 0       # ls-3 shows only the last HISTORY rounds
    for hist in view["nbrs"]:
        for s, m in enumerate(hist[:t]):
            if m.get("a") is None or s < first:
                continue
            lq = log_q(m["a"], m["kappa"], K)
            SR += lq
            QR += np.exp(lq); nRr += 1
            if s == t - 1:
                ST += lq
                QT += np.exp(lq); nT += 1
                b.append(int(m["a"])); kap.append(float(m["kappa"]))
                if s >= 1 and hist[s - 1].get("a") is not None and hist[s - 1]["a"] != m["a"]:
                    SF += lq
    QT = QT / nT if nT else np.full(K, 1.0 / K)
    QR = QR / nRr if nRr else np.full(K, 1.0 / K)
    me = view.get("me") or []
    prev = me[t - 1] if t >= 1 and len(me) >= t else None
    NC = ST.copy() if int(((nP + nR) == 0).sum()) <= FEW else np.zeros(K)
    SM = np.zeros(K)
    if prev and prev.get("a") is not None and prev.get("kappa") is not None:
        SM = log_q(int(prev["a"]), float(prev["kappa"]), K)
    return Feat(K, G, nP, nR, ST, SR, QT, QR, nT, b, kap, cite_ids, cite_masks, cite_own, t,
                pos=-np.arange(K, dtype=float),
                prev_cites=frozenset(prev["cites"] or []) if prev else frozenset(),
                prev_a=int(prev["a"]) if prev and prev.get("a") is not None else None, SF=SF, SM=SM,
                cite_new=cite_new, own_history=not view.get("planted", False), NC=NC,
                cite_shared=cite_shared, cite_supp=cite_supp,
                M=int(view.get("M", M_CITE)))


def _weighted(w, n):
    """-w * n with the convention that an infinite weight on a zero count contributes nothing."""
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, -w * n, 0.0)


def log_belief(f: Feat, th: Params, degree_norm=False, offset=None) -> np.ndarray:
    """Lemma 1, with the prior of section 3.2: log pi_0(x) = lam * pos(x) + epsilon(x), epsilon the agent's
    persistent reading of the problem (zero in estimation, drawn once per agent and problem in simulation).
    Returns log p^t (normalised); -inf for candidates eliminated with an infinite weight."""
    sc = 1.0 / max(f.nvis, 1) if degree_norm else 1.0
    s = th.alpha * f.G + _weighted(th.omegaP, f.nP) + _weighted(th.omegaR, f.nR) \
        + sc * (th.betaT * f.ST + th.betaR * f.SR + th.betaF * f.SF + th.betaC * f.NC) + th.betaM * f.SM + th.lam * f.pos
    if offset is not None:
        s = s + offset
    if not np.isfinite(s).any():
        s = np.zeros_like(s)
    m = s[np.isfinite(s)].max()
    return s - (m + np.log(np.exp(s - m).sum()))


def belief(f: Feat, th: Params, degree_norm=False, offset=None) -> np.ndarray:
    return np.exp(log_belief(f, th, degree_norm, offset))


def floor_norm(p, floor=FLOOR):
    """Observed reports: entries floored at 0.005 and renormalised (section 3.6)."""
    q = np.maximum(np.asarray(p, float), floor)
    return q / q.sum()


SMOOTH = 0.001


def soft_floor(p, floor=FLOOR, eps=SMOOTH):
    """The floor applied to a belief before it is used as a Dirichlet mean: a smooth version of max(p, floor)
    (they differ by at most eps/2 near the floor), so that the likelihood is differentiable."""
    p = np.asarray(p, float)
    return 0.5 * (p + floor + np.sqrt((p - floor) ** 2 + eps ** 2))


def soft_floor_grad(p, floor=FLOOR, eps=SMOOTH):
    return 0.5 * (1 + (p - floor) / np.sqrt((p - floor) ** 2 + eps ** 2))


def dirichlet_mean(p):
    q = soft_floor(p)
    return q / q.sum(-1, keepdims=True)


@dataclass
class Options:
    a: np.ndarray             # answer of each feasible action
    C: list                   # tuple of indices into Feat.cite_ids
    U: np.ndarray             # confidence-weighted count of unexplained disagreements
    n: np.ndarray             # |C|
    nO: np.ndarray            # own clues in C
    nR: np.ndarray            # relayed clues in C
    nH: np.ndarray            # clues in C the agent also cited in its last message
    sA: np.ndarray            # 1 if a is the agent's last answer
    pos: np.ndarray = None    # minus the place of a in the displayed list
    chg: np.ndarray = None    # 1 if the case changes: same answer as last time, a different citation list (t >= 2)
    nD: np.ndarray = None     # number of cited clues held at the last message and not cited then (t >= 2)
    nN: np.ndarray = None     # number of cited clues that arrived at the last round (own history only)
    jw: np.ndarray = None     # ls-3: support of the answer by the cited witness statement (+1, -1; 0 for records)


def options(f: Feat, M=None) -> Options:
    """Feasible set A_i^t = {(a, C): C subset of the citable record, |C| <= M} (section 4.2); C empty at round 0."""
    K = f.K
    M = f.M if M is None else M
    m = len(f.cite_ids)
    subsets = [()]
    if JUSTIFY and m:
        subsets = [(k,) for k in range(m)]                 # exactly one justifying clue, from round 0
    elif f.t >= 1:
        for r in range(1, min(M, m) + 1):
            subsets += list(itertools.combinations(range(m), r))
    b = np.array(f.b, int)
    kap = np.array(f.kap, float)
    A, Cs, U, N, NO, NH, SA, CH, ND, NN, NRL, JW = [], [], [], [], [], [], [], [], [], [], [], []
    shared = f.cite_shared or [False] * m
    supp = f.cite_supp or [None] * m
    own = f.own_history
    keep_case = own and f.t >= 2 and f.prev_a is not None
    declined = [own and f.t >= 2 and f.prev_a is not None and f.cite_ids[k] not in f.prev_cites
                and not (f.cite_new and f.cite_new[k]) for k in range(len(f.cite_ids))]
    for C in subsets:
        ref = 0
        for c in C:
            ref |= f.cite_masks[c]
        refuted = np.array([(ref >> int(x)) & 1 for x in b], bool) if len(b) else np.zeros(0, bool)
        no = sum(1 for c in C if f.cite_own[c])
        nrl = sum(1 for c in C if not f.cite_own[c] and not shared[c])
        nh = sum(1 for c in C if f.cite_ids[c] in f.prev_cites) if own else 0
        nd = sum(1 for c in C if declined[c])
        nn = sum(1 for c in C if own and f.cite_new and f.cite_new[c])
        diff = frozenset(f.cite_ids[c] for c in C) != f.prev_cites
        for a in range(K):
            dis = (b != a) & ~refuted if len(b) else np.zeros(0, bool)
            A.append(a); Cs.append(C); U.append(float(kap[dis].sum()) if len(b) else 0.0); N.append(len(C))
            NO.append(no); NH.append(nh); SA.append(1.0 if f.prev_a is not None and a == f.prev_a else 0.0)
            CH.append(1.0 if keep_case and a == f.prev_a and diff else 0.0)
            ND.append(float(nd))
            NN.append(float(nn))
            NRL.append(float(nrl))
            JW.append(float(sum(supp[c][a] for c in C if supp[c] is not None)))
    N, NO = np.array(N, float), np.array(NO, float)
    A = np.array(A)
    return Options(A, Cs, np.array(U), N, NO, np.array(NRL, float), np.array(NH, float), np.array(SA, float),
                   -A.astype(float), np.array(CH, float), np.array(ND, float), np.array(NN, float), np.array(JW, float))


def utilities(p_for_choice, opts: Options, th: Params):
    return (p_for_choice[opts.a] - th.D * opts.U - th.kO * opts.nO - th.kR * opts.nR
            + th.h * opts.nH + th.c * opts.sA + th.lamc * opts.pos - th.kC * opts.chg - th.kD * opts.nD + th.kN * opts.nN
            + th.jW * opts.jw)


def choice_probs(p_for_choice, opts: Options, th: Params):
    u = utilities(p_for_choice, opts, th)
    if np.isinf(th.eta):
        best = np.flatnonzero(u >= u.max() - 1e-12)
        if len(best) > 1:                                   # ties: fewest citations, then lowest index
            best = best[np.argsort(opts.n[best], kind="stable")][:1]
        pr = np.zeros(len(u)); pr[best] = 1.0
        return pr
    v = th.eta * u
    v = v - v.max()
    e = np.exp(v)
    return e / e.sum()


def dirichlet_report(rng, p, tau, grid=None):
    """A simulated report: a Dirichlet draw around the belief, floored, and (if grid) written on that grid as the
    LLMs write theirs, so that ties at the top occur as they do in real reports."""
    a = tau * dirichlet_mean(p)
    x = floor_norm(rng.dirichlet(a))
    if grid:
        x = np.round(x / grid) * grid
        if x.sum() <= 0:
            x = floor_norm(rng.dirichlet(a))
        x = floor_norm(x / x.sum())
    return x


@dataclass
class Decision:
    a: int
    cites: list               # clue ids
    report: np.ndarray
    belief: np.ndarray


def round0_tops(f: Feat, th: Params) -> np.ndarray:
    """Candidates at the top of the evidence-based belief (no persistent reading), for the round-0 rule."""
    p0 = belief(f, th, th.degree_norm)
    return np.flatnonzero(p0 >= p0.max() - 1e-12)


def round0_mix(pa: np.ndarray, tops: np.ndarray, q0: float) -> np.ndarray:
    """Answer distribution under the round-0 rule: q0 spread evenly over the top(s); 1 - q0 over the other answers
    in proportion to the model's own probabilities pa (all on the tops if the model gives the others nothing)."""
    out = np.zeros_like(pa, dtype=float)
    out[tops] = q0 / len(tops)
    rest = pa.astype(float).copy(); rest[tops] = 0.0
    if rest.sum() > 0:
        out += (1.0 - q0) * rest / rest.sum()
    else:
        out[tops] += (1.0 - q0) / len(tops)
    return out


def act(rng, problem, view, th: Params, fixed_kappa=None, offset=None) -> Decision:
    """One agent's round: update (Lemma 1), choose (logit over (a, C)), report (Dirichlet).

    fixed_kappa: if given, the report is not drawn and the confidence shown to neighbours is this value
    (simplification E of Annex A); the report returned is then the belief itself.
    offset: the agent's persistent reading of the problem (section 3.6), kept for the whole run."""
    f = features(problem, view)
    p = belief(f, th, th.degree_norm, offset)          # the persistent reading enters the prior (section 3.4)
    opts = options(f)
    tau = th.tau if th.tau_call is None else th.tau_call
    # the report's mean is the belief raised to gamma (gamma = 1 in the specification)
    with np.errstate(divide="ignore"):
        lq = np.where(p > 0, th.gamma * np.log(np.where(p > 0, p, 1.0)), -np.inf)
    q = np.exp(lq - lq[np.isfinite(lq)].max()); q = q / q.sum()
    if fixed_kappa is not None or np.isinf(tau):
        rep = q.copy()
    else:
        rep = dirichlet_report(rng, q, tau, grid=REPORT_GRID if th.tau_call is not None else None)
    base = rep if th.Rprime else p
    pr = choice_probs(base, opts, th)
    if th.q0 and view.get("t", None) == 0:
        # round-0 rule: with probability q0 the answer is a top candidate of the evidence-based belief (ties at
        # random); otherwise one of the others. The clue is the model's own, given that answer.
        tops = round0_tops(f, th)
        keep = np.isin(opts.a, tops) if rng.random() < th.q0 else ~np.isin(opts.a, tops)
        if keep.any() and pr[keep].sum() > 0:
            if np.isin(opts.a, tops)[keep].all():               # a top was drawn: pick which one, then its clue
                a_t = int(rng.choice(tops))
                keep = keep & (opts.a == a_t)
            pr = np.where(keep, pr, 0.0)
            if pr.sum() > 0:
                pr = pr / pr.sum()
            else:
                pr = keep / keep.sum()
    o = int(rng.choice(len(pr), p=pr)) if not np.isinf(th.eta) else int(np.argmax(pr))
    cites = [f.cite_ids[c] for c in opts.C[o]]
    return Decision(int(opts.a[o]), cites, rep, p)
