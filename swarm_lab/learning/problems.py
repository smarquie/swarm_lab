"""Hidden-profile problems (specification, sections 1 and 6.2).

A problem has K candidates, a set of shared graded clues (witness statements with a stated reliability) and a set of
unique elimination clues (verified records that rule one or more candidates out). Every clue carries its likelihood
vector lambda_c, computed by the generator and never estimated. The generator deals the elimination clues to seats so
that the problem has a chosen depth, and checks H1, H2 (eliminating form) and H3 by computation.

Conventions: candidates are indexed 0..K-1; `truth` is the index of x*; clue identifiers are random four-character
strings so that a clue cannot be cited by guessing.
"""
from __future__ import annotations

import itertools
import json
import string
from dataclasses import dataclass, field, asdict

import numpy as np

NAMES = ["Alder", "Birch", "Corran", "Dunmore", "Ellery", "Fenwick", "Garrow", "Halden", "Iverson", "Jessop",
         "Kestrel", "Lomax", "Marlow", "Nethery", "Orrin", "Pellow", "Quarry", "Rendell", "Sallow", "Thorne",
         "Ulric", "Varga", "Whitlow", "Yarrow"]
TOWNS = ["Westerholm", "Calder Rise", "Mossbank", "Fallowmere", "Greyhaven", "Lindqvist Bay", "Ostrava Vale",
         "Penrick", "Saltmarsh", "Tamberly"]
# attributes for witness clues: (description of the attribute, plural label for holders)
ATTRIBUTES = [("has a beard", "with a beard"), ("walks with a limp", "who walk with a limp"),
              ("drives a red car", "who drive a red car"), ("owns a dog", "who own a dog"),
              ("wears glasses", "who wear glasses"), ("is left-handed", "who are left-handed"),
              ("has a tattoo on the hand", "with a tattoo on the hand"), ("smokes", "who smoke"),
              ("speaks French", "who speak French"), ("carries a green umbrella", "who carry a green umbrella")]
PLACES = ["at a conference in another city", "in hospital after a minor operation", "on a ferry to the islands",
          "giving evidence at the county court", "at a wedding two hundred miles away", "on a night shift at the port",
          "at a trade fair abroad", "on a hiking trip in the mountains", "visiting family overseas",
          "in police custody for an unrelated traffic matter"]
RELIABILITIES = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85]


@dataclass
class Clue:
    id: str
    kind: str                 # "graded" or "elim"
    text: str
    lam: list                 # lambda_c(x) for x = 0..K-1

    @property
    def elim(self) -> frozenset:
        return frozenset(x for x, v in enumerate(self.lam) if v == 0)


@dataclass
class Problem:
    pid: str
    K: int
    candidates: list
    truth: int
    clues: dict               # id -> Clue
    shared: list              # ids of shared graded clues
    seats: list               # per seat: list of ids of its unique elimination clues
    depth: int
    scenario: str
    meta: dict = field(default_factory=dict)

    # ---- derived quantities -------------------------------------------------------------------------------------
    @property
    def N(self) -> int:
        return len(self.seats)

    def G(self) -> np.ndarray:
        """Graded evidence G(x) = sum over shared graded clues of log lambda_c(x)."""
        g = np.zeros(self.K)
        for c in self.shared:
            g += np.log(np.asarray(self.clues[c].lam, float))
        return g

    def elim_ids(self) -> list:
        return [c for c, v in self.clues.items() if v.kind == "elim"]

    def log_post(self, ids) -> np.ndarray:
        """Ideal log posterior (section 1.2) given a set of clue ids, uniform prior; -inf where eliminated."""
        lp = np.zeros(self.K)
        for c in ids:
            with np.errstate(divide="ignore"):
                lp = lp + np.log(np.asarray(self.clues[c].lam, float))
        m = lp.max()
        return lp - (m + np.log(np.exp(lp - m).sum()))

    def post(self, ids) -> np.ndarray:
        return np.exp(self.log_post(ids))

    def seat_ids(self, i) -> list:
        return list(self.shared) + list(self.seats[i])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["clues"] = {k: asdict(v) for k, v in self.clues.items()}
        return d

    @staticmethod
    def from_dict(d: dict) -> "Problem":
        d = dict(d)
        d["clues"] = {k: Clue(**v) for k, v in d["clues"].items()}
        return Problem(**d)


def save_problems(path, problems):
    with open(path, "w") as f:
        json.dump([p.to_dict() for p in problems], f)


def load_problems(path) -> dict:
    with open(path) as f:
        return {d["pid"]: Problem.from_dict(d) for d in json.load(f)}


# ---- checks (section 1.3) ---------------------------------------------------------------------------------------

def strict_argmax(v, tol=1e-9):
    """Index of the unique maximiser of v, or None if the maximum is tied."""
    m = np.max(v)
    idx = np.flatnonzero(v >= m - tol)
    return int(idx[0]) if len(idx) == 1 else None


def depth_of(p: Problem) -> int | None:
    """Smallest number of seats whose pooled clues make x* the strict argmax of the joint posterior (H3)."""
    for k in range(1, p.N + 1):
        for coal in itertools.combinations(range(p.N), k):
            ids = list(p.shared) + [c for i in coal for c in p.seats[i]]
            if strict_argmax(p.log_post(ids)) == p.truth:
                return k
    return None


def check(p: Problem, eps=0.05) -> dict:
    """H1: every seat alone is misled (unique private argmax, not x*). H2: the pooled clues eliminate every rival
    (so the pooled posterior is 1 >= 1 - eps on x*). H3: the depth equals the intended depth."""
    priv = [strict_argmax(p.log_post(p.seat_ids(i))) for i in range(p.N)]
    h1 = all(a is not None and a != p.truth for a in priv)
    pooled = set().union(*[p.clues[c].elim for c in p.elim_ids()]) if p.elim_ids() else set()
    h2 = pooled == set(range(p.K)) - {p.truth} and p.post(list(p.clues))[p.truth] >= 1 - eps
    d = depth_of(p)
    return dict(H1=h1, H2=h2, H3=(d == p.depth), depth=d, private_answers=priv,
                truth_never_eliminated=all(p.truth not in p.clues[c].elim for c in p.elim_ids()))


# ---- generator (section 6.2) ------------------------------------------------------------------------------------

def _new_id(rng, used):
    alphabet = string.ascii_uppercase.replace("O", "").replace("I", "") + "23456789"
    while True:
        s = "".join(rng.choice(list(alphabet), 4))
        if s not in used:
            used.add(s)
            return s


def _witness_text(attr, rel, cands, holders):
    yes = [cands[x] for x in holders]
    no = [cands[x] for x in range(len(cands)) if x not in holders]
    r10 = int(round(rel * 20))
    times = f"{r10 // 2} times out of 10" if r10 % 2 == 0 else f"{r10} times out of 20"
    return (f"A witness who is right {times} says the person responsible {attr[0]}. "
            f"Candidates {attr[1]}: {', '.join(yes) if yes else 'none'}. Candidates not: {', '.join(no) if no else 'none'}.")


def _elim_text(rng, names):
    place = PLACES[int(rng.integers(len(PLACES)))]
    if len(names) == 1:
        return (f"Verified record: {names[0]} was {place} for the whole day of the theft, "
                f"so {names[0]} cannot be responsible.")
    return (f"Verified record: {' and '.join(names)} were together {place} for the whole day of the theft, "
            f"so neither of them can be responsible.")


def graded_clues(rng, K, truth, n_graded, strict=True, max_tries=10000):
    """Draw n_graded binary witness clues whose summed log-likelihood G puts x* strictly last (and, if strict,
    gives every candidate a distinct value). Returns (list of (attr, rel, holders, lam), G)."""
    attrs = rng.permutation(len(ATTRIBUTES))[:n_graded]
    for _ in range(max_tries):
        rels = rng.choice(RELIABILITIES, n_graded, replace=False)
        pres = rng.random((n_graded, K)) < 0.5
        lam = np.where(pres, rels[:, None], 1 - rels[:, None])
        G = np.log(lam).sum(0)
        others = np.delete(G, truth)
        if not (G[truth] < others.min() - 1e-9):
            continue
        if strict and len(np.unique(np.round(G, 9))) < K:
            continue
        if (pres.sum(1) == 0).any() or (pres.sum(1) == K).any():
            continue                                   # every witness statement must discriminate
        out = [(ATTRIBUTES[attrs[w]], float(rels[w]), [x for x in range(K) if pres[w, x]], lam[w].tolist())
               for w in range(n_graded)]
        return out, G
    raise RuntimeError("could not draw graded clues with x* last")


def generate(rng, K=4, N=5, depth=2, n_graded=None, holders=None, pair_prob=0.0, pid="p", strict=True,
             max_tries=200, require=("H1", "H2", "H3")) -> Problem:
    """One valid hidden profile.

    Elimination clues: one per rival of x* (with probability pair_prob two rivals share one clue). They are
    partitioned among `depth` holder seats, each holding at least one; the other seats hold only the shared clues.
    Because x* is strictly last under the graded clues, any coalition missing one holder leaves a rival standing
    that beats x*, so the depth is exactly `depth`. `holders` fixes the holder seats (else drawn at random).
    `require` lists the checks a problem must pass; Stage 1 clue banks (one witness, ties allowed) need only H2.
    """
    if n_graded is None:
        n_graded = max(2, int(np.ceil(np.log2(K))))
    for _ in range(max_tries):
        cands = list(rng.choice(NAMES, K, replace=False))
        truth = int(rng.integers(K))
        used = set()
        wit, G = graded_clues(rng, K, truth, n_graded, strict=strict)
        clues, shared = {}, []
        for attr, rel, hold, lam in wit:
            cid = _new_id(rng, used)
            clues[cid] = Clue(cid, "graded", _witness_text(attr, rel, cands, hold), lam)
            shared.append(cid)
        rivals = [x for x in rng.permutation(K) if x != truth]
        groups, j = [], 0
        while j < len(rivals):
            if j + 1 < len(rivals) and rng.random() < pair_prob:
                groups.append(rivals[j:j + 2]); j += 2
            else:
                groups.append(rivals[j:j + 1]); j += 1
        if len(groups) < depth:
            continue
        elim_ids = []
        for g in groups:
            cid = _new_id(rng, used)
            lam = [0.0 if x in g else 1.0 for x in range(K)]
            clues[cid] = Clue(cid, "elim", _elim_text(rng, [cands[x] for x in g]), lam)
            elim_ids.append(cid)
        hs = list(holders) if holders is not None else list(rng.choice(N, depth, replace=False))
        assert len(hs) == depth
        order = list(rng.permutation(len(elim_ids)))
        cuts = sorted(rng.choice(np.arange(1, len(elim_ids)), depth - 1, replace=False)) if depth > 1 else []
        blocks = np.split(np.array(order), cuts)
        seats = [[] for _ in range(N)]
        for h, b in zip(hs, blocks):
            seats[h] = [elim_ids[int(i)] for i in b]
        town = TOWNS[int(rng.integers(len(TOWNS)))]
        scen = (f"A rare manuscript disappeared from the town archive of {town}. Exactly one of the {K} candidates "
                f"listed below is responsible. The clues are true statements; witness statements can be mistaken, "
                f"verified records cannot.")
        p = Problem(pid, K, cands, truth, clues, shared, seats, depth, scen,
                    meta=dict(n_graded=n_graded, holders=[int(h) for h in hs], pair_prob=pair_prob))
        c = check(p)
        if all(c[h] for h in require) and c["truth_never_eliminated"]:
            p.meta["private_answers"] = c["private_answers"]
            p.meta["decoy_order"] = [int(x) for x in np.argsort(-G)]
            return p
    raise RuntimeError("no valid hidden profile found; relax the design")


def annex_problem() -> Problem:
    """The problem of Annex A: K = 4, one witness w with lambda (d, d2, o, x*) = (0.8, 0.6, 0.4, 0.2), and three
    elimination clues c_d, c_d2, c_o. Candidates: 0 = d, 1 = d2, 2 = o, 3 = x*. Seats are filled by the caller."""
    cands = ["Dunmore", "Ellery", "Orrin", "Thorne"]
    clues = {"WWWW": Clue("WWWW", "graded", "witness", [0.8, 0.6, 0.4, 0.2]),
             "CD00": Clue("CD00", "elim", "c_d", [0, 1, 1, 1]),
             "CD02": Clue("CD02", "elim", "c_d2", [1, 0, 1, 1]),
             "CO00": Clue("CO00", "elim", "c_o", [1, 1, 0, 1])}
    return Problem("annex", 4, cands, 3, clues, ["WWWW"], [], 3, "Annex A problem")
