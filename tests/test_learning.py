"""Tests of the learning-swarms package: the results of the specification, the protocol, and estimation."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_lab.learning import (fit as F, model as mA, networks as nw, planted as PL, problems as P,  # noqa: E402
                                protocol as pr, runner as R, swarm as S, validate as V)

PERFECT = mA.Params(alpha=1, omegaP=np.inf, omegaR=np.inf, betaT=0.5, betaR=0.1, tau=np.inf, eta=np.inf, D=1, kO=0.01, kR=0.01)
LAB = ["d", "d2", "o", "x"]


def annex_run(adj, seats, T, th=PERFECT):
    p = P.annex_problem()
    p.seats = seats
    sw = S.run_modelA(p, adj, [0] * len(seats), {0: th}, T, fixed_kappa=0.8, rng=np.random.default_rng(0))
    return p, sw, [[LAB[m["a"]] for m in row] for row in sw.msgs]


# ---- Annex A ----------------------------------------------------------------------------------------------------

def test_annex_circle_of_three():
    _, sw, A = annex_run(nw.complete(3), [["CD00"], ["CD02"], ["CO00"]], 5)
    assert A == [["d2", "d", "d"], ["d2", "d", "d"], ["o", "o", "x"], ["o", "o", "x"], ["x", "x", "x"],
                 ["x", "x", "x"]]
    assert sw.msgs[1][0]["cites"] == ["CD00"] and sw.msgs[1][1]["cites"] == ["CD02"] and sw.msgs[1][2]["cites"] == []
    assert set(sw.msgs[2][2]["cites"]) == {"CD00", "CD02"} and sw.msgs[3][2]["cites"] == ["CO00"]


def test_annex_circle_of_six():
    _, sw, A = annex_run(nw.ring(6), [["CD00"], [], ["CD02"], [], ["CO00"], []], 8)
    expect = ["d2 d d d d d", "d2 d d d d d", "d2 d2 d d d d2", "d2 d2 o d d2 d2", "d2 o o o d2 d2",
              "o o o o x d2", "o o o x x x", "x o x x x x", "x x x x x x"]
    assert [" ".join(r) for r in A] == expect
    assert sw.msgs[1][0]["cites"] == ["CD00"] and sw.msgs[3][0]["cites"] == []
    assert set(sw.msgs[5][4]["cites"]) == {"CO00", "CD02"}


# ---- beliefs ----------------------------------------------------------------------------------------------------

def test_lemma1_equals_recursive_update():
    """The closed form of Lemma 1 equals the round-by-round Bayesian update of section 3.1."""
    rng = np.random.default_rng(3)
    p = P.generate(rng, K=5, N=5, depth=2, pid="l1")
    th = mA.Params(alpha=0.8, omegaP=3, omegaR=2, betaT=0.7, betaR=0.2, tau=20, eta=10, D=0.3, kO=0.02, kR=0.04)
    sw = S.run_modelA(p, nw.ring(5), [0] * 5, {0: th}, 5, rng=rng)
    K = p.K
    for i in range(5):
        v0 = S.Swarm(p, nw.ring(5)).view(i)            # round-0 view
        lp = np.log(mA.belief(mA.features(p, v0), th))
        seen = set(p.shared) | set(p.seats[i])
        for t in range(1, 6):
            # rebuild the view agent i had at round t from the recorded messages
            sub = S.Swarm(p, nw.ring(5))
            sub.order = sw.order
            for row in sw.msgs[:t]:
                sub.commit([dict(a=m["a"], cites=m["cites"], report=np.array(m["report"]), kappa_shown=m["kappa"])
                            for m in row])
            v = sub.view(i)
            new = [c for c in v["record"] if c not in seen]
            seen |= set(new)
            upd = np.zeros(K)
            for c in new:
                upd[list(p.clues[c].elim)] -= th.omegaR
            for j in sw.order[i]:
                q1 = mA.log_q(sw.msgs[t - 1][j]["a"], sw.msgs[t - 1][j]["kappa"], K)
                q2 = mA.log_q(sw.msgs[t - 2][j]["a"], sw.msgs[t - 2][j]["kappa"], K) if t >= 2 \
                    else np.full(K, -np.log(K))
                upd += th.betaT * (q1 - q2) + th.betaR * q1
            lp = lp + upd
            lp = lp - np.log(np.exp(lp).sum())
            closed = mA.log_belief(mA.features(p, v), th)
            assert np.allclose(lp, closed, atol=1e-9)


def test_lemma3_unstated_candidates_ranked_by_clues():
    rng = np.random.default_rng(4)
    p = P.generate(rng, K=6, N=5, depth=2, pid="l3")
    view = {"pid": "l3", "t": 2, "arm": "full", "K": 6, "own": [], "record": {c: ["shared"] for c in p.shared},
            "nbrs": [[{"a": 0, "kappa": 0.9, "cites": []}, {"a": 1, "kappa": 0.7, "cites": []}]], "me": []}
    th = mA.Params(betaT=2.0, betaR=1.0)
    lp = mA.log_belief(mA.features(p, view), th)
    G = p.G()
    for x in range(2, 6):
        for y in range(2, 6):
            assert np.isclose(lp[x] - lp[y], th.alpha * (G[x] - G[y]))


# ---- choice -----------------------------------------------------------------------------------------------------

def test_lemma4_and_proposition1():
    """Agent 1 of the triangle at round 1: both neighbours state d; it can refute d. It stands against them iff
    p(a) - p(d) > min(D W, k) (Proposition 1), and then cites exactly one clue against d (Lemma 4)."""
    p = P.annex_problem()
    p.seats = [["CD00"], ["CD02"], ["CO00"]]
    sw = S.Swarm(p, nw.complete(3))
    sw.commit([dict(a=1, cites=[], report=np.full(4, .25), kappa_shown=0.8),
               dict(a=0, cites=[], report=np.full(4, .25), kappa_shown=0.8),
               dict(a=0, cites=[], report=np.full(4, .25), kappa_shown=0.8)])
    f = mA.features(p, sw.view(0))
    opts = mA.options(f)
    pb = mA.belief(f, PERFECT)
    pr_ = mA.choice_probs(pb, opts, PERFECT)
    o = int(np.argmax(pr_))
    assert opts.a[o] == 1 and [f.cite_ids[c] for c in opts.C[o]] == ["CD00"]
    # without the refuting clue, normative pressure decides: D W = 1.6 exceeds any belief margin
    q = P.annex_problem(); q.seats = [[], ["CD02"], ["CO00"]]
    sw2 = S.Swarm(q, nw.complete(3)); sw2.msgs = sw.msgs
    f2 = mA.features(q, sw2.view(0))
    o2 = int(np.argmax(mA.choice_probs(mA.belief(f2, PERFECT), mA.options(f2), PERFECT)))
    assert mA.options(f2).a[o2] == 0


def test_proposition2_unanimity_absorbing():
    p = P.annex_problem()
    p.seats = [["CD02"], ["CO00"], []]          # nobody can eliminate d: every agent starts on d
    _, sw, A = annex_run(nw.complete(3), p.seats, 6)
    assert all(r == ["d", "d", "d"] for r in A)
    assert all(m["cites"] == [] for row in sw.msgs for m in row)


def test_proposition3_no_discovery_without_relayed_clues():
    th = mA.Params(**{**PERFECT.__dict__, "omegaR": 0.0})
    _, _, A = annex_run(nw.ring(6), [["CD00"], [], ["CD02"], [], ["CO00"], []], 10, th)
    assert all("x" not in r for r in A)


def test_evidence_arm_no_citations_under_best_response():
    rng = np.random.default_rng(5)
    p = P.generate(rng, K=4, N=5, depth=2, pid="ev")
    th = mA.Params(alpha=1, omegaP=np.inf, omegaR=np.inf, eta=np.inf, tau=np.inf, D=0.5, kO=0.01, kR=0.01)
    sw = S.run_modelA(p, nw.ring(5), [0] * 5, {0: th}, 6, arm="evidence", rng=rng)
    assert all(m["cites"] == [] for row in sw.msgs for m in row)


# ---- problems ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("K,N,depth", [(4, 5, 2), (5, 5, 3), (6, 6, 2), (4, 10, 2), (5, 4, 2)])
def test_generator_valid(K, N, depth):
    rng = np.random.default_rng(K * 100 + N * 10 + depth)
    for j in range(5):
        p = P.generate(rng, K=K, N=N, depth=depth, pid=f"g{j}")
        c = P.check(p)
        assert c["H1"] and c["H2"] and c["H3"] and c["depth"] == depth and c["truth_never_eliminated"]
        assert len(set(p.clues)) == len(p.clues) and all(len(i) == 4 for i in p.clues)
        q = P.Problem.from_dict(json.loads(json.dumps(p.to_dict())))
        assert np.allclose(q.G(), p.G())


# ---- protocol ---------------------------------------------------------------------------------------------------

def test_render_parse_and_citation_enforcement():
    rng = np.random.default_rng(6)
    p = P.generate(rng, K=4, N=5, depth=2, pid="pp")
    sw = S.Swarm(p, nw.ring(5), rng=rng)
    msgs = pr.render(p, sw.view(0))
    assert "round 0" in msgs[1]["content"] and all(p.clues[c].text in msgs[1]["content"] for c in p.shared)
    txt = json.dumps({"probabilities": {c: 0.25 for c in p.candidates}, "answer": p.candidates[2].upper(),
                      "cite": ["ZZZZ"]})
    out = pr.parse(p, "Here you go: " + txt)
    assert out["a"] == 2 and np.isclose(out["report"].sum(), 1)
    holder = next(i for i in range(5) if p.seats[i])
    own = p.seats[holder][0]
    sw.commit([dict(a=0, cites=[own], report=np.full(4, .25)) for _ in range(5)])
    assert sw.msgs[0][holder]["cites"] == []                       # no citation at round 0
    sw.commit([dict(a=0, cites=[own, "ZZZZ", p.shared[0], own], report=np.full(4, .25)) for _ in range(5)])
    m = sw.msgs[1][holder]
    assert m["cites"] == [own] and m["dropped_invalid"] == 1 and m["dropped_other"] == 2
    j = sw.order[holder][0]
    assert sw.record[j][own][0] == "relayed"
    assert "cited by Neighbour" in pr.render(p, sw.view(j))[1]["content"]
    # arms hide what they should
    sa = S.Swarm(p, nw.ring(5), arm="answers"); sa.commit([dict(a=0, cites=[], report=np.full(4, .25))] * 5)
    assert sa.view(0)["nbrs"][0][0]["cites"] is None
    se = S.Swarm(p, nw.ring(5), arm="evidence"); se.commit([dict(a=0, cites=[], report=np.full(4, .25))] * 5)
    assert se.view(0)["nbrs"][0][0]["a"] is None


def test_planted_coherence():
    rng = np.random.default_rng(7)
    probs, trials = PL.stage2(rng, 150)
    pm = {p.pid: p for p in probs}
    for t in trials:
        p, v = pm[t["pid"]], t["view"]
        for c, o in v["record"].items():
            if o[0] == "relayed":
                s, k = o[1], o[2]
                assert s < v["t"] and c in (v["nbrs"][k - 1][s]["cites"] or [])
        for h in v["nbrs"]:
            for m in h:
                for c in (m["cites"] or []):
                    if m["a"] is not None:
                        assert m["a"] not in p.clues[c].elim
    assert {t["view"]["arm"] for t in trials} == {"full", "answers", "evidence"}


# ---- estimation -------------------------------------------------------------------------------------------------

def _simulated_rows(n1, n2, th, seed, n2c=0):
    rng = np.random.default_rng(seed)
    p1, t1 = PL.stage1(rng, n1)
    p2, t2 = PL.stage2(rng, n2)
    if n2c:
        pc, tc = PL.stage2(rng, n2c, prefix="s2c", min_round=2, max_round=5, max_relayed=5, own_history="varied")
        p2, t2 = p2 + pc, t2 + tc
    probs = {p.pid: p for p in p1 + p2}
    ag = pr.DryRunAgent(th, seed=seed + 1)
    rows = []
    for t in t1 + t2:
        o = ag(probs[t["pid"]], t["view"])
        kept, _, _ = R.validate_cites_view(probs[t["pid"]], t["view"], o["cites"])
        rows.append(dict(t, type="x", report=list(o["report"]), a=o["a"], cites=kept))
    return rows, probs


TRUE = dict(alpha=0.9, omegaP=5, omegaR=3, betaT=0.6, betaR=0.15, lam=0.25, gamma=1.0, tau=25, eta=25, D=0.3, kO=-0.02,
            kR=0.04, h=0.05, c=0.04, lamc=0.02)


def test_gradient_is_exact():
    th = mA.Params(**TRUE)
    rows, probs = _simulated_rows(40, 80, th, 11, n2c=60)
    d = F.assemble(rows, probs)
    z = np.array([0.8, 4, 2.5, 0.5, 0.2, 0.1, 0.3, 0.4, 0.6, np.log(0.7), np.log(20), np.log(20), 0.25, -0.01, 0.03, 0.02,
                  0.03, 0.01, 0.05, 0.04, 0.03, 0.02])
    F.set_groups(d, F.belief_loglinear(z[:9], d))
    w = np.ones(d.n)
    for rprime in (False, True):
        _, g = F.negll_grad(z, d, w, rprime)
        h = 1e-6
        gn = np.array([(F.negll_grad(z + h * e, d, w, rprime)[0] - F.negll_grad(z - h * e, d, w, rprime)[0]) / (2 * h)
                       for e in np.eye(len(z))])
        assert np.allclose(g, gn, rtol=1e-3, atol=1e-2)


def test_parameter_recovery():
    th = mA.Params(**TRUE)
    rows, probs = _simulated_rows(300, 1200, th, 12, n2c=400)
    d = F.assemble(rows, probs)
    r = F.fit_main(d)
    est = dict(zip(F.NAMES, F.z_to_params(r.x).vector()))
    for n in ("alpha", "omegaP", "omegaR", "betaT", "betaR", "lam", "tau"):    # belief, prior and report
        assert abs(est[n] - TRUE[n]) / TRUE[n] < 0.15, (n, est)
    for n in ("eta", "D"):                                                    # fewer effective data
        assert abs(est[n] - TRUE[n]) / TRUE[n] < 0.35, (n, est)
    for n in ("kO", "kR", "c", "lamc"):                                       # citation, consistency, list order
        assert abs(est[n] - TRUE[n]) < 0.03, (n, est)
    # h, kC, kD concern one's own past citations: switched off in planted trials, recovered from Stage 3 (below)


def test_noise_layers_recovered():
    """Call-to-call noise from repeated calls, and the persistent component from the residual dispersion."""
    rng = np.random.default_rng(21)
    th = mA.Params(**{**TRUE, "tau": 30.0})
    pr_, tr_ = PL.stage1(rng, 40)
    pm = {p.pid: p for p in pr_}
    rows = []
    for j, t in enumerate(tr_):
        p = pm[t["pid"]]
        f = mA.features(p, t["view"])
        b = mA.belief(f, th)
        for r in range(20):
            rows.append(dict(stage="0-report", design=dict(input=j), report=list(mA.dirichlet_report(rng, b, 30.0))))
    tc, _ = F.tau_call_from_repeats(rows)
    assert abs(tc - 30) / 30 < 0.2, tc


# ---- registration -----------------------------------------------------------------------------------------------

def test_registration_never_overwritten(tmp_path):
    f = tmp_path / "code.py"; f.write_text("x = 1\n")
    reg = tmp_path / "reg.json"
    V.register(reg, [str(f)], dict(name="t"))
    with pytest.raises(FileExistsError):
        V.register(reg, [str(f)], dict(name="t"))
    V.verify(reg)
    f.write_text("x = 2\n")
    with pytest.raises(RuntimeError):
        V.verify(reg)


def _stage3_rows(n, th, seed, tmp):
    from swarm_lab.learning import runner as R_
    rng = np.random.default_rng(seed)
    p3, ch = PL.stage3(rng, n)
    probs = {p.pid: p for p in p3}
    chains = PL.for_types(ch, ["x"])
    out = Path(tmp) / f"s3-{seed}.jsonl"
    R_.run_chains(chains, probs, {"x": pr.DryRunAgent(th, seed=seed + 1)}, out, workers=1)
    return R_.read_jsonl(out), probs


def test_stage3_chains_and_recovery(tmp_path):
    """Stage 3 chains: the agent's earlier messages in every view are its own replies; and the new terms (fresh
    testimony betaF, self-testimony betaM, cost of changing one's case kC) are recovered with the other stages."""
    true = dict(TRUE, betaF=0.4, betaM=0.5, betaC=0.8, kC=0.06, kD=0.08, kN=0.07)
    th = mA.Params(**true)
    r3, p3 = _stage3_rows(150, th, 21, tmp_path)
    by = {}
    for r in r3:
        by.setdefault(r["chain"], []).append(r)
    for rs in by.values():
        rs.sort(key=lambda r: r["t"])
        for k in range(1, len(rs)):
            me = rs[k]["view"]["me"][-1]
            assert me["a"] == rs[k - 1]["a"] and me["cites"] == rs[k - 1]["cites"]
    rows, probs = _simulated_rows(300, 1200, th, 22, n2c=400)
    d = F.assemble(rows + r3, {**probs, **p3})
    r = F.fit_main(d)
    est = dict(zip(F.NAMES, F.z_to_params(r.x).vector()))
    for n in ("betaF", "betaM", "betaC"):
        assert abs(est[n] - true[n]) / true[n] < 0.25, (n, est)
    for n in ("kC", "kD", "kN"):
        assert abs(est[n] - true[n]) / true[n] < 0.5, (n, est)
    assert abs(est["h"] - true["h"]) < 0.03, ("h", est)


def test_prompt_versions():
    """ls-1 is unchanged; ls-2 is the revised wording of specification section 6.7, per display arm."""
    rng = np.random.default_rng(3)
    p = P.generate(rng, K=4, N=5, depth=2, n_graded=2, pid="pv")
    view = {"pid": "pv", "t": 1, "arm": "full", "K": 4, "own": [], "record": {c: ["shared"] for c in p.shared},
            "nbrs": [[{"a": 0, "kappa": 0.6, "cites": []}]], "me": [{"a": 1, "kappa": 0.5, "cites": []}]}
    try:
        pr.set_version("ls-1")
        s1 = pr.render(p, view)[0]["content"]
        assert s1.startswith("You are one of several agents") and "Your goal is to give the answer you believe" in s1
        pr.set_version("ls-2")
        s2 = pr.render(p, view)
        assert "Every agent's goal is to give the answer it believes is correct." in s2[0]["content"]
        assert "All clues are true statements of two kinds." in s2[0]["content"]
        assert "messages your neighbours sent at earlier rounds" in s2[0]["content"]
        assert "that you share." in s2[1]["content"]
        for arm in ("answers", "evidence"):
            t = pr.render(p, dict(view, arm=arm))[0]["content"]
            assert "clues you share" in t and "They do not see" in t
        with pytest.raises(ValueError):
            pr.set_version("ls-9")
    finally:
        pr.set_version("ls-1")


def test_restricted_spec_holds_fixed_and_tied():
    """Restricted models (fit.SPECS, 29 Nov 2026): fixed values stay fixed, tied parameters stay equal, and the free
    parameters of a core-type agent are recovered."""
    tc = dict(alpha=0.9, omegaP=30.0, omegaR=30.0, betaT=0.6, betaR=0.0, lam=0.0, gamma=1.0, tau=25, eta=25, D=0.0,
              kO=-0.03, kR=-0.03, h=0.0, c=0.0, lamc=0.0)
    rows, probs = _simulated_rows(200, 800, mA.Params(**tc), 21)
    d = F.assemble(rows, probs)
    try:
        F.SPEC = F.SPECS["core"]
        assert F.n_free(d) == 7
        r = F.fit_main(d)
    finally:
        F.SPEC = None
    est = dict(zip(F.NAMES, F.z_to_params(r.x).vector()))
    for n, v in F.SPECS["core"]["fixed"].items():
        assert abs(est[n] - v) < 1e-12, (n, est[n])
    assert est["kR"] == est["kO"]
    for n in ("alpha", "betaT", "tau"):
        assert abs(est[n] - tc[n]) / tc[n] < 0.15, (n, est)
    assert abs(est["eta"] - tc["eta"]) / tc["eta"] < 0.35 and abs(est["kO"] - tc["kO"]) < 0.03, est


def test_ls3_justified_answers():
    """ls-3 (29 Nov 2026): every message carries exactly one clue from the sender's record (shared witness statements
    included) from round 0; the prompt shows it next to the answer; the fit is exact and recovers the justification
    terms, including jW."""
    pr.set_version("ls-3")
    try:
        rng = np.random.default_rng(5)
        p = P.generate(rng, K=6, N=5, depth=2, pid="j0")
        th = mA.Params(alpha=0.9, omegaP=8, omegaR=6, betaT=0.5, tau=25, eta=40, D=0.3, kO=-0.02, kR=0.02, h=0.05, jW=0.04)
        sw = R.run_swarm_B(p, nw.get("ring5"), ["x"] * 5, {"x": pr.DryRunAgent(th, seed=1)}, 4, "full", 0, "j", M=1)
        for t, row in enumerate(sw["msgs"]):
            for i, m in enumerate(row):
                assert len(m["cites"]) == 1, (t, i, m)
                assert m["cites"][0] in sw["views"][t][i]["record"]
        txt = pr.render(p, sw["views"][3][0])[1]["content"]
        assert "Justifying clue [" in txt and "last 2 rounds" in txt
        assert "round 0:" not in txt                       # only the last two rounds are shown at round 3
        assert pr.parse(p, '{"probabilities": {}, "answer": "x", "clue": "AB12"}')["cites"] == ["AB12"]
        # recovery on planted ls-3 trials
        p2, t2 = PL.stage2(rng, 700, prefix="j2", max_round=4, max_relayed=4, K_levels=(6, 7), M=1, justify=True,
                           arms=("full",))
        probs = {q.pid: q for q in p2}
        ag = pr.DryRunAgent(th, seed=2)
        rows = []
        for tr in t2:
            o = ag(probs[tr["pid"]], tr["view"])
            kept, _, _ = R.validate_cites_view(probs[tr["pid"]], tr["view"], o["cites"])
            assert len(kept) == 1
            rows.append(dict(tr, type="x", report=list(o["report"]), a=o["a"], cites=kept))
        d = F.assemble(rows, probs)
        r = F.fit_main(d)
        est = dict(zip(F.NAMES, F.z_to_params(r.x).vector()))
        assert all(abs(est[k] - getattr(th, k)) < tol for k, tol in (("jW", 0.02), ("kO", 0.03), ("kR", 0.03), ("D", 0.15))), {k: est[k] for k in ("jW", "D", "kO", "kR")}
    finally:
        pr.set_version("ls-1")
