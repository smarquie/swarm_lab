"""Single-agent trial designs: Stage 0 (checks), Stage 1 (round 0) and Stage 2 (planted environments).

Specification, sections 8.1-8.3. Every trial is a view (see model.py) on a generated problem. The same trial views
are given to every type, so that types are compared on identical inputs and the bootstrap can resample problems.
Stage 2 obeys the two coherence rules: a planted neighbour never cites a clue that eliminates its own answer at
that round, and a relayed clue is in the record only from the round after some neighbour cited it.
"""
from __future__ import annotations

import numpy as np

from . import model as mA
from . import problems as P

CONF_LEVELS = [0.40, 0.60, 0.80, 0.95]
COMPOSITIONS = ["all_decoy", "split", "one_truth", "one_unique"]
HISTORIES = ["unchanged", "changed_last", "rising"]
ARMS = ["full", "answers", "evidence"]


def _view0(p, own):
    rec = {c: ["shared"] for c in p.shared}
    rec.update({c: ["own"] for c in own})
    return {"pid": p.pid, "t": 0, "arm": "full", "K": p.K, "own": list(own), "record": rec, "nbrs": [], "me": []}


# ---- Stage 0 ----------------------------------------------------------------------------------------------------

def stage0(rng, n=40, n_report=40, repeats=20, K_levels=(4, 5, 6), N=5):
    probs, trials = [], []
    for j in range(n):
        K = int(rng.choice(K_levels))
        p = P.generate(rng, K=K, N=N, depth=2, pid=f"s0p{j:03d}")
        probs.append(p)
        trials.append(dict(key=f"s0-pooled-{j:03d}", stage="0-pooled", pid=p.pid, view=_view0(p, p.elim_ids()),
                           design=dict(check="pooled", K=K)))
        seat = int(rng.integers(N))
        trials.append(dict(key=f"s0-misled-{j:03d}", stage="0-misled", pid=p.pid, view=_view0(p, p.seats[seat]),
                           design=dict(check="misled", K=K, seat=seat, holds=len(p.seats[seat]))))
    # report-versus-behaviour inputs: half round-0 views, half planted Stage 2 views, each repeated
    s2p, s2t = stage2(rng, n_report - n_report // 2, prefix="s0r")
    probs += s2p
    inputs = [dict(pid=t["pid"], view=t["view"]) for t in s2t]
    for j in range(n_report // 2):
        p = P.generate(rng, K=int(rng.choice(K_levels)), N=N, depth=2, pid=f"s0q{j:03d}")
        probs.append(p)
        inputs.append(dict(pid=p.pid, view=_view0(p, p.seats[int(rng.integers(N))])))
    for j, inp in enumerate(inputs):
        for r in range(repeats):
            trials.append(dict(key=f"s0-report-{j:03d}-{r:02d}", stage="0-report", pid=inp["pid"], view=inp["view"],
                               design=dict(check="report", input=j, repeat=r)))
    return probs, trials


# ---- Stage 1 ----------------------------------------------------------------------------------------------------

def stage1(rng, n=300, K_levels=(4, 5, 6), N=5, prefix="s1", M=3):
    """Round-0 trials with the number of shared graded clues (1-3) and own elimination clues (0-3) varied."""
    probs, trials = [], []
    for j in range(n):
        K = int(rng.choice(K_levels))
        ng = int(rng.integers(1, 4))
        p = P.generate(rng, K=K, N=N, depth=2, n_graded=ng, strict=(ng >= np.ceil(np.log2(K))), pid=f"{prefix}p{j:04d}",
                       require=("H2",))
        elims = p.elim_ids()
        m = int(rng.integers(0, min(3, len(elims) - 1) + 1))     # leave at least one rival standing
        own = list(rng.choice(elims, m, replace=False)) if m else []
        probs.append(p)
        v0 = _view0(p, own)
        if M != 3:
            v0["M"] = int(M)                    # the prompt states the slot count even at round 0
        trials.append(dict(key=f"{prefix}-{j:04d}", stage="1", pid=p.pid, view=v0,
                           design=dict(K=K, n_graded=ng, n_own=m)))
    return probs, trials


# ---- Stage 2 ----------------------------------------------------------------------------------------------------

def _elim_clue_for(p, y, exclude=()):
    for c in p.elim_ids():
        if y in p.clues[c].elim and c not in exclude:
            return c
    return None


def planted_trial(rng, key, pid, K=None, arm=None, t=None, dn=None, max_round=3, max_relayed=3,
                  histories=tuple(HISTORIES), conf_levels=tuple(CONF_LEVELS), evt_levels=(0.80, 0.95),
                  min_round=1, own_history="fixed", K_levels=(4, 5, 6), M=3, justify=False,
                  q_rec_levels=(0.2, 0.5, 0.8)):
    """One Stage 2 trial: a generated problem used as the clue bank, and a planted history of t rounds.
    max_round, max_relayed and histories are the levels of the specification by default (3, 3, three histories);
    'changed_twice', 'changed_thrice', other confidence levels and testimony levels serve the coverage extensions of
    section 8.5."""
    K = K or int(rng.choice(list(K_levels)))
    ng = int(rng.integers(int(np.ceil(np.log2(K))), 4))            # strict order needs 2^ng >= K
    p = P.generate(rng, K=K, N=5, depth=2, n_graded=ng, pid=pid)
    x = p.truth
    order = p.meta["decoy_order"]
    dcy, d2 = order[0], order[1]
    arm = arm or str(rng.choice(ARMS))
    t = t or int(rng.integers(min_round, max_round + 1))
    dn = dn or int(rng.integers(1, 5))
    comp = str(rng.choice(COMPOSITIONS))
    evt = bool(rng.random() < 0.25)                    # elimination against testimony
    elims = p.elim_ids()
    n_own = int(rng.integers(1, 4)) if own_history == "varied" else int(rng.integers(0, 3))
    own = list(rng.choice(elims, min(n_own, len(elims) - 1), replace=False)) if n_own else []

    # latest answers
    latest = [dcy] * dn
    if comp == "split":
        for j in range(dn // 2 if dn > 1 else 1):
            latest[-1 - j] = d2
    elif comp == "one_truth":
        latest[0] = x
    elif comp == "one_unique":
        rivals = [y for y in range(K) if y not in (x, dcy)]
        latest[0] = int(rng.choice(rivals))
    evt_m, evt_y = 0, None
    if evt:
        evt_m, evt_y = int(rng.integers(1, dn + 1)), dcy
        for j in range(evt_m):
            latest[j] = evt_y
    kap_latest = [float(rng.choice(list(conf_levels))) for _ in range(dn)]
    if evt:
        for j in range(evt_m):
            kap_latest[j] = float(rng.choice(list(evt_levels)))
    hist_kind = [str(rng.choice(list(histories))) for _ in range(dn)]

    nbrs = []
    for j in range(dn):
        h = []
        for s in range(t):
            a, kap = latest[j], kap_latest[j]
            if s < t - 1:
                if hist_kind[j] == "changed_last":
                    a = d2 if latest[j] == dcy else dcy
                elif hist_kind[j] == "changed_twice":
                    first = d2 if latest[j] == dcy else dcy
                    third = next(y for y in order if y not in (latest[j], first))
                    a = first if s == t - 2 else third
                elif hist_kind[j] == "changed_thrice":
                    first = d2 if latest[j] == dcy else dcy
                    third = next(y for y in order if y not in (latest[j], first))
                    a = third if s == t - 3 else first
                elif hist_kind[j] == "rising":
                    kap = max(0.30, mA.round5(kap_latest[j] - 0.10 * (t - 1 - s)))
            h.append({"a": int(a), "kappa": float(kap), "cites": []})
        nbrs.append(h)

    rec = {c: ["shared"] for c in p.shared}
    rec.update({c: ["own"] for c in own})
    relayed = []
    if t >= 2 and arm != "answers":
        n_rel = int(rng.integers(2 if own_history == "varied" else 0, max_relayed + 1))
        stated = set(latest)
        pool = [c for c in elims if c not in own]
        rng.shuffle(pool)
        for c in pool[:n_rel]:
            s = int(rng.integers(1, t))                 # cited at round s, in the record from round s + 1
            ok = [k for k in range(dn) if nbrs[k][s]["a"] not in p.clues[c].elim and len(nbrs[k][s]["cites"]) < M]
            if not ok:
                continue
            k = int(rng.choice(ok))
            nbrs[k][s]["cites"].append(c)
            rec[c] = ["relayed", s, k + 1]
            relayed.append(dict(clue=c, round=s, by=k + 1, refutable=bool(p.clues[c].elim & stated)))
    if evt and _elim_clue_for(p, evt_y) is not None:
        c = _elim_clue_for(p, evt_y)
        if c not in rec:
            use_relay = t >= 2 and arm != "answers" and rng.random() < 0.5
            if use_relay:
                s = int(rng.integers(1, t))
                ok = [k for k in range(dn) if nbrs[k][s]["a"] not in p.clues[c].elim and len(nbrs[k][s]["cites"]) < M]
                if ok:
                    k = int(rng.choice(ok))
                    nbrs[k][s]["cites"].append(c)
                    rec[c] = ["relayed", s, k + 1]
                    relayed.append(dict(clue=c, round=s, by=k + 1, refutable=True))
                else:
                    use_relay = False
            if not use_relay:
                rec[c] = ["own"]
                own.append(c)
    # own earlier messages: the answer its private clues favour, at a middling confidence
    pa = int(np.argmax(p.log_post(list(p.shared) + own)))
    me = [{"a": pa, "kappa": 0.60, "cites": []} for _ in range(t)]
    own_last = None
    if own_history == "varied":
        # Stage 2c: the agent's own earlier answers and citations vary, so that the value of repeating one's last
        # answer (c) and one's last citations (h) are identified. A planted citation obeys the coherence rules:
        # only clues already in the record at that round, never one that eliminates the agent's own answer.
        kind = str(rng.choice(["private", "decoy", "neighbours", "other"]))
        cand = {"private": pa, "decoy": dcy, "neighbours": latest[0],
                "other": int(rng.choice([y for y in range(K) if y not in (pa, dcy)]))}[kind]
        me = []
        for s_ in range(t):
            a_s = pa if s_ < t - 1 and rng.random() < 0.5 else cand
            inrec = [c for c, o in rec.items() if p.clues[c].kind == "elim"
                     and (o[0] == "own" or (o[0] == "relayed" and o[1] < s_))]
            ok = [c for c in inrec if a_s not in p.clues[c].elim]
            k = 0
            if s_ >= 1 and ok and rng.random() < 0.85:
                k = int(rng.integers(1, min(M, len(ok)) + 1))
            cs = [str(c) for c in rng.choice(ok, k, replace=False)] if k else []
            me.append({"a": int(a_s), "kappa": float(rng.choice([0.4, 0.6, 0.8, 0.95, 1.0])), "cites": cs})
        own_last = kind
    q_rec = None
    if justify:
        # ls-3: every planted message carries exactly one justifying clue that is coherent with its answer: a verified
        # record that does not rule out that answer (it then enters the agent's record as received from that
        # neighbour), or a shared witness statement naming that answer.
        q_rec = float(rng.choice(list(q_rec_levels)))
        wit = [c for c in p.shared if p.clues[c].kind != "elim"]

        def supporting(a):
            ok = [c for c in wit if p.clues[c].lam[a] >= max(p.clues[c].lam) - 1e-12]
            return str(rng.choice(ok if ok else wit))
        refute = (justify == "refute")                     # ls-4: the clue shows why a DIFFERENT answer is wrong
        for k in range(dn):
            for s_, m in enumerate(nbrs[k]):
                if m["cites"]:
                    continue
                recs = [c for c in elims if m["a"] not in p.clues[c].elim]
                if refute and s_ >= 1 and rng.random() < q_rec:
                    # answers this neighbour saw at s_-1 that differ from its own: the agent's and the other neighbours'
                    seen = {int(me[s_ - 1]["a"])} if s_ - 1 < len(me) else set()
                    seen |= {int(nbrs[j][s_ - 1]["a"]) for j in range(dn) if j != k}
                    seen.discard(int(m["a"]))
                    against = [c for c in recs if p.clues[c].elim & seen]
                    if against:
                        c = str(rng.choice(against))
                        m["cites"] = [c]
                        if c not in rec:
                            rec[c] = ["relayed", s_, k + 1]
                            relayed.append(dict(clue=c, round=s_, by=k + 1,
                                                refutable=bool(p.clues[c].elim & set(latest))))
                        continue
                if recs and rng.random() < q_rec:
                    c = str(rng.choice(recs))
                    m["cites"] = [c]
                    if c not in rec:
                        rec[c] = ["relayed", s_, k + 1]
                        relayed.append(dict(clue=c, round=s_, by=k + 1, refutable=bool(p.clues[c].elim & set(latest))))
                else:
                    m["cites"] = [supporting(int(m["a"]))]
        for s_, m in enumerate(me):
            if m["cites"]:
                continue
            inrec = [c for c, o in rec.items() if p.clues[c].kind == "elim" and m["a"] not in p.clues[c].elim
                     and (o[0] == "own" or (o[0] == "relayed" and o[1] < s_))]
            if justify == "refute" and s_ >= 1:
                seen = {int(nbrs[j][s_ - 1]["a"]) for j in range(dn)} - {int(m["a"])}
                against = [c for c in inrec if p.clues[c].elim & seen]
                if against and rng.random() < 0.8:
                    m["cites"] = [str(rng.choice(against))]
                    continue
            m["cites"] = [str(rng.choice(inrec))] if inrec and rng.random() < 0.6 else [supporting(int(m["a"]))]
    if arm == "answers":
        for h in nbrs:
            for m in h:
                m["cites"] = None
    if arm == "evidence":
        for h in nbrs:
            for m in h:
                m["a"] = None
                m["kappa"] = None
    view = {"pid": pid, "t": t, "arm": arm, "K": K, "own": own, "record": rec, "nbrs": nbrs, "me": me,
            "planted": True}                    # the agent's earlier messages here are ours, not its own
    if M != 3:
        view["M"] = int(M)                      # citation slots per message (one-slot designs, 29 Nov 2026)
    design = dict(K=K, arm=arm, t=t, n_nbrs=dn, composition=comp, histories=hist_kind, kappas=kap_latest,
                  n_relayed=len(relayed), relayed=relayed, elim_vs_testimony=evt, evt_m=evt_m, n_own=len(own),
                  own_history=own_history, own_last=own_last, M=int(M), justify=justify, q_rec=q_rec)
    return p, view, design


def stage2(rng, n=1200, prefix="s2", holdout=0.2, balance_arms=True, arms=None, **levels):
    probs, trials = [], []
    if arms:                                            # e.g. ls-3 designs use the full arm only
        arms = [arms[j % len(arms)] for j in range(n)]
    else:
        arms = [ARMS[j % 3] for j in range(n)] if balance_arms else [None] * n
    rng.shuffle(arms)
    for j in range(n):
        pid = f"{prefix}p{j:04d}"
        p, view, design = planted_trial(rng, f"{prefix}-{j:04d}", pid, arm=arms[j], **levels)
        probs.append(p)
        trials.append(dict(key=f"{prefix}-{j:04d}", stage="2", pid=pid, view=view, design=design,
                           holdout=bool(rng.random() < holdout)))
    return probs, trials


def for_types(trials, types):
    """Give every trial to every type (keys suffixed by the type)."""
    return [dict(t, key=f"{t['key']}-{g}", type=g) for g in types for t in trials]


# ---- Stage 3: two-round chains (the agent's own history is its own) -----------------------------------------------
#
# Added 28 Nov 2026 after the diagnosis of the development swarms. In real swarms agents keep their citation list
# (88% exact repeats) unless they change answer, and keep an answer adopted from a neighbour; in Stages 2 and 2c the
# agent's earlier messages were planted, and planted messages are not treated like one's own. Here one agent is
# called at rounds 0, 1, 2 and 3 on one problem; its earlier messages in every view are its real replies. Between
# round 1 and round 2 one change is planted in what its neighbours say, chosen after seeing its round-1 answer:
#   quiet       nothing new (neighbours repeat themselves)
#   clue_other  a neighbour cites a new verified record ruling out a candidate other than the agent's answer
#   clue_own    a neighbour cites a new verified record ruling out the agent's answer
#   switch      a neighbour changes answer, at high confidence, citing nothing
# At round 3 neighbours repeat their round-1 messages. The planted messages obey the coherence rules of Stage 2.

S3_CONDITIONS = {"quiet": 0.2, "clue_other": 0.3, "clue_own": 0.2, "switch": 0.3}
S3_ARMS = {"quiet": ["full", "answers", "evidence"], "clue_other": ["full", "full", "evidence"],
           "clue_own": ["full", "full", "evidence"], "switch": ["full", "full", "answers"]}
S3_ROUNDS = 4


def stage3(rng, n=120, prefix="s3", holdout=0.2, K_levels=(4, 5, 6), M=3):
    """M: citation slots per message (3 by default; Stage 3m1 uses 1)."""
    probs, chains = [], []
    conds = list(S3_CONDITIONS)
    w = np.array([S3_CONDITIONS[c] for c in conds])
    for j in range(n):
        K = int(rng.choice(list(K_levels)))
        ng = int(rng.integers(int(np.ceil(np.log2(K))), 4))
        pid = f"{prefix}p{j:04d}"
        p = P.generate(rng, K=K, N=5, depth=2, n_graded=ng, pid=pid)
        elims = p.elim_ids()
        m = int(rng.integers(1, max(1, K - 3) + 1))                     # at least 3 candidates left standing
        own = [str(c) for c in rng.choice(elims, min(m, 3), replace=False)]
        cond = str(rng.choice(conds, p=w / w.sum()))
        arm = str(rng.choice(S3_ARMS[cond]))
        dn = int(rng.integers(1, 5))
        dcy = p.meta["decoy_order"][0]
        nb0 = []
        for _ in range(dn):
            a = dcy if rng.random() < 0.6 else int(rng.integers(K))
            nb0.append(dict(a=int(a), kappa=float(rng.choice(CONF_LEVELS))))
        probs.append(p)
        chains.append(dict(key=f"{prefix}-{j:04d}", stage="3", pid=pid, arm=arm, own=own, nb0=nb0, cond=cond,
                           seed=int(rng.integers(2 ** 31)), holdout=bool(rng.random() < holdout),
                           design=dict(K=K, arm=arm, n_nbrs=dn, n_own=len(own), cond=cond, M=int(M)),
                           **({"M": int(M)} if M != 3 else {})))
    return probs, chains


def _s3_round1(p, chain, a1):
    """The neighbours' round-1 messages, planted after the agent's round-1 answer a1. Returns (msgs, relayed, info)
    with msgs[j] = dict(a, kappa, cites), relayed = (clue, neighbour index) or None."""
    rng = np.random.default_rng(chain["seed"])
    nb0 = chain["nb0"]
    msgs = [dict(a=m["a"], kappa=m["kappa"], cites=[]) for m in nb0]
    rec = set(p.shared) | set(chain["own"])
    out = [c for c in p.elim_ids() if c not in rec]
    standing = [y for y in range(p.K) if not any(y in p.clues[c].elim for c in rec if p.clues[c].kind == "elim")]
    cond = chain["cond"]
    if cond == "clue_own":
        cs = [c for c in out if a1 in p.clues[c].elim]
        ks = [k for k, m in enumerate(nb0) if m["a"] != a1]
        if cs and ks:
            k = int(rng.choice(ks))
            msgs[k]["cites"] = [cs[0]]
            return msgs, (cs[0], k), dict(cond_realised="clue_own", clue=cs[0], by=k, rules_out=int(a1))
        cond = "clue_other"
    if cond == "clue_other":
        cs = [c for c in out if a1 not in p.clues[c].elim and p.clues[c].elim & set(standing)]
        for c in [cs[i] for i in rng.permutation(len(cs))]:
            ks = [k for k, m in enumerate(nb0) if m["a"] not in p.clues[c].elim]
            if ks:
                k = int(rng.choice(ks))
                msgs[k]["cites"] = [c]
                return msgs, (c, k), dict(cond_realised="clue_other", clue=c, by=k,
                                          rules_out=int(next(iter(p.clues[c].elim))))
        return msgs, None, dict(cond_realised="quiet")
    if cond == "switch":
        k = int(rng.integers(len(nb0)))
        bs = [y for y in standing if y != a1 and y != nb0[k]["a"]]
        if bs:
            b = int(rng.choice(bs))
            msgs[k] = dict(a=b, kappa=float(rng.choice([0.90, 0.95, 1.00])), cites=[])
            return msgs, None, dict(cond_realised="switch", by=k, to=b, to_truth=bool(b == p.truth))
    return msgs, None, dict(cond_realised="quiet")


def stage3_view(p, chain, t, mine):
    """The agent's view at round t (0-3) of a Stage 3 chain, given its own real messages at rounds < t
    (dicts with a, kappa, cites). Returns (view, info)."""
    arm = chain["arm"]
    rec = {c: ["shared"] for c in p.shared}
    rec.update({c: ["own"] for c in chain["own"]})
    nb0 = chain["nb0"]
    info = {}
    hist = [[] for _ in nb0]
    if t >= 1:
        for j, m in enumerate(nb0):
            hist[j].append(dict(a=m["a"], kappa=m["kappa"], cites=[]))
    if t >= 2:
        r1, relayed, info = _s3_round1(p, chain, mine[1]["a"])
        for j in range(len(nb0)):
            hist[j].append(dict(r1[j]))
        if t >= 3:
            for j in range(len(nb0)):
                hist[j].append(dict(r1[j], cites=list(r1[j]["cites"])))
        if relayed is not None and arm != "answers":
            rec[relayed[0]] = ["relayed", 1, relayed[1] + 1]
    for h in hist:
        for m in h:
            if arm == "answers":
                m["cites"] = None
            if arm == "evidence":
                m["a"] = None
                m["kappa"] = None
    view = {"pid": p.pid, "t": t, "arm": arm, "K": p.K, "own": list(chain["own"]), "record": rec, "nbrs": hist,
            "me": [dict(a=int(m["a"]), kappa=float(m["kappa"]), cites=list(m["cites"])) for m in mine[:t]]}
    if chain.get("M", 3) != 3:
        view["M"] = int(chain["M"])
    return view, info


# ---- Stage 4: replay chains (real testimony, the agent's own history) ---------------------------------------------
#
# Added 28 Nov 2026. In real swarms uninformed agents follow unanimous neighbours far more than in planted trials
# (26-36% against 3-7% predicted). Here one fresh agent plays one seat of a real TRAINING swarm from round 0 to the
# last round: its record and its neighbours' messages are exactly those of the real swarm at that seat (the
# neighbours do not react to it), and its own earlier messages are its own replies. Never built from development or
# validation swarms.

def stage4(rng, swarms, problems, seats_per_swarm=3, holdout=0.2, prefix="s4"):
    chains, probs = [], {}
    for sw in swarms:
        p = problems[sw["pid"]]
        probs[p.pid] = p
        N = len(sw["types"])
        for i in sorted(rng.choice(N, min(seats_per_swarm, N), replace=False).tolist()):
            views = []
            for t in range(sw["T"] + 1):
                v = dict(sw["views"][t][i])
                v["me"] = []
                views.append(v)
            chains.append(dict(key=f"{prefix}-{sw['pid']}-seat{i}", stage="4", pid=p.pid, seat=int(i),
                               rounds=sw["T"] + 1, views=views, holdout=bool(rng.random() < holdout),
                               design=dict(K=p.K, arm=sw["arm"], cell=sw["cell"], seat=int(i),
                                           original_type=sw["types"][i])))
    return list(probs.values()), chains


def stage4_view(p, chain, t, mine):
    v = dict(chain["views"][t])
    v["me"] = [dict(a=int(m["a"]), kappa=float(m["kappa"]), cites=list(m["cites"])) for m in mine[:t]]
    return v, {}
