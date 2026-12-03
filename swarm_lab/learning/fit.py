"""Estimation of Model A from single-agent trials (specification, section 8.4).

For one type, theta = (alpha, omegaP, omegaR, betaT, betaR, lam, tau, eta, D, kO, kR, h, c, lamc). Each trial contributes
    log Dir(report | tau * p_theta)  +  log Pr_theta(answer, citations | p_theta)
where p_theta is the belief of Lemma 1 (with the position prior lam) computed from the trial's view. The likelihood
is exact; it is maximised under bounds with an analytic gradient. Standard errors come from a bootstrap that
resamples problems. Under the alternative R' the choice uses the realised report.

tau here is the precision of all departures of reports from the belief formula. Its split into call-to-call noise
(tau_call, from Stage 0 repeated calls) and the agent's persistent reading of a problem (sigma) is done after the
fit, by tau_call_from_repeats and sigma_from_residuals (section 3.6).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, digamma, betainc, polygamma

from . import model as mA

KMAX = 7                                    # 7 since 28 Nov 2026 (one-slot designs have up to 7 candidates); padding is masked
BELIEF = ["alpha", "omegaP", "omegaR", "betaT", "betaR", "lam", "betaF", "betaM", "betaC"]
CHOICE = ["D", "kO", "kR", "h", "c", "lamc", "kC", "kD", "kN", "jW"]
NAMES = BELIEF + ["gamma", "tau", "eta"] + CHOICE         # equals model.PARAM_NAMES
assert NAMES == mA.PARAM_NAMES
_BB = dict(alpha=(0, 10), omegaP=(0, 30), omegaR=(0, 30), betaT=(0, 5), betaR=(0, 5), lam=(-3, 3), betaF=(0, 5), betaM=(0, 5), betaC=(0, 10),
           truth=(-5, 5))
_CB = dict(D=(0, 5), kO=(-1, 1), kR=(-1, 1), h=(-1, 1), c=(-1, 1), lamc=(-0.2, 0.2), kC=(-1, 1), kD=(-1, 1), kN=(-1, 1), jW=(-1, 1))
OMEGA_CAP = 30.0
# gamma (report flattening) is weakly identified against the scale of the belief parameters; it is held at 1 unless
# this is set (development option)
FIT_GAMMA = False

# ---- restricted models (added 29 Nov 2026 for the over-specification test) --------------------------------------
# SPEC holds parameters fixed (values in the fit's coordinates) or ties one parameter to another. None = the full
# model. Every downstream use (simulation, checks) sees the full parameter vector with the restrictions applied.
_QUIRK_BELIEF = dict(betaR=0.0, lam=0.0, betaF=0.0, betaM=0.0, betaC=0.0)
_QUIRK_CHOICE = dict(D=0.0, c=0.0, lamc=0.0, kC=0.0, kD=0.0)
SPECS = {
    # 7 free: alpha, betaT, tau, eta, kO (= kR), h, kN; deduction exact (eliminations at the cap)
    "core": dict(fixed=dict(omegaP=30.0, omegaR=30.0, **_QUIRK_BELIEF, **_QUIRK_CHOICE), tie=dict(kR="kO")),
    # 9 free: + the two elimination weights
    "deduction": dict(fixed=dict(**_QUIRK_BELIEF, **_QUIRK_CHOICE), tie=dict(kR="kO")),
    # 13 free: + repeated, fresh-switch, tie-break and self testimony
    "testimony": dict(fixed=dict(lam=0.0, **_QUIRK_CHOICE), tie=dict(kR="kO")),
    # 18 free: + disagreement cost, separate relayed cost, answer consistency, case-change and declined-clue costs
    "choice": dict(fixed=dict(lam=0.0, lamc=0.0), tie={}),
    "full": None,
    # Parsimony study (2 Dec 2026). Each "drop" spec removes one group from "choice" (19 free); "lean" removes all.
    "drop_testimony": dict(fixed=dict(lam=0.0, lamc=0.0, betaT=0.0, betaF=0.0), tie={}),        # 17: no new/switch testimony
    "drop_tiebreak": dict(fixed=dict(lam=0.0, lamc=0.0), tie=dict(betaC="betaR")),             # 18: one weight for repeats and tie-break
    "drop_omega": dict(fixed=dict(lam=0.0, lamc=0.0), tie=dict(omegaP="omegaR")),              # 18: one elimination weight
    "drop_cost": dict(fixed=dict(lam=0.0, lamc=0.0), tie=dict(kR="kO")),                       # 18: one clue cost
    "drop_persist": dict(fixed=dict(lam=0.0, lamc=0.0), tie=dict(h="c")),                      # 18: one persistence value
    "drop_case": dict(fixed=dict(lam=0.0, lamc=0.0, kC=0.0, kD=0.0), tie={}),                  # 17: no case-change / declined costs
    "drop_witness": dict(fixed=dict(lam=0.0, lamc=0.0, jW=0.0), tie={}),                       # 18: no witness-support value
    "lean": dict(fixed=dict(lam=0.0, lamc=0.0, betaT=0.0, betaF=0.0, kC=0.0, kD=0.0, jW=0.0),  # 10 free
                 tie=dict(betaC="betaR", omegaP="omegaR", kR="kO", h="c")),
    # 9 free: lean without neighbour testimony (neighbours act only through the clues they send and through D)
    "lean9": dict(fixed=dict(lam=0.0, lamc=0.0, betaT=0.0, betaF=0.0, betaR=0.0, betaC=0.0, kC=0.0, kD=0.0, jW=0.0),
                  tie=dict(omegaP="omegaR", kR="kO", h="c")),
    # 8 free: lean9 with exact eliminations (omega at the cap, as in "core")
    "lean8": dict(fixed=dict(lam=0.0, lamc=0.0, betaT=0.0, betaF=0.0, betaR=0.0, betaC=0.0, kC=0.0, kD=0.0, jW=0.0,
                             omegaP=30.0, omegaR=30.0), tie=dict(kR="kO", h="c")),
}
SPEC = None

# Data weighting (29 Nov 2026). With BALANCE_REAL, the replays of real swarm messages (Stage 4 rows) carry the same
# total weight in the likelihood as the planted Stage 2 trials. The target is the response to real messages; the
# planted trials identify the parameters. No parameter is added.
BALANCE_REAL = False


def stage_weights(d):
    w = np.ones(d.n)
    if BALANCE_REAL:
        n2, n4 = int((d.stage == "2").sum()), int((d.stage == "4").sum())
        if n2 and n4:
            w[d.stage == "4"] = n2 / n4
    return w


def _spec_map(d):
    """Linear map z = A zr + b from the free coordinates zr to the full vector, under SPEC."""
    names = d.allnames
    bb = d.bounds()
    fixed = dict((SPEC or {}).get("fixed", {}))
    tie = dict((SPEC or {}).get("tie", {}))
    free = [i for i, nm in enumerate(names) if nm not in fixed and nm not in tie and bb[i][0] < bb[i][1]]
    col = {names[i]: k for k, i in enumerate(free)}
    A = np.zeros((len(names), len(free)))
    b = np.zeros(len(names))
    for i, nm in enumerate(names):
        if nm in col:
            A[i, col[nm]] = 1.0
        elif nm in tie:
            A[i, col[tie[nm]]] = 1.0
        elif nm in fixed:
            b[i] = min(max(float(fixed[nm]), bb[i][0]), bb[i][1])
        else:
            b[i] = bb[i][0]                                  # degenerate bounds (gamma held at 1)
    return A, b, free


def n_free(d):
    return len(_spec_map(d)[2])


@dataclass
class Data:
    X: np.ndarray        # (n, KMAX, nb): G, -nP, -nR, ST, SR, pos [, truth]
    QT: np.ndarray       # (n, KMAX) for the linear-pooling alternative
    QR: np.ndarray
    mask: np.ndarray     # (n, KMAX)
    phat: np.ndarray     # (n, KMAX) floored reports (1 where masked)
    grp: np.ndarray      # (n, KMAX) group leader of each component for the report likelihood (see set_groups)
    ans: np.ndarray      # (n,)
    o_tr: np.ndarray     # options: trial index
    o_a: np.ndarray      # options: answer
    Fc: np.ndarray       # options: choice regressors (-U, -nO, -nR, nH, sA, pos), coefficients (D, kO, kR, h, c, lamc)
    starts: np.ndarray   # first option of each trial
    obs: np.ndarray      # observed option (global index) per trial
    pid: np.ndarray      # problem id per trial (bootstrap clusters)
    stage: np.ndarray
    holdout: np.ndarray
    rows: list           # the source rows
    names: list = field(default_factory=lambda: list(BELIEF))   # belief regressors in X
    atfloor: np.ndarray = None

    @property
    def n(self):
        return len(self.ans)

    @property
    def nb(self):
        return self.X.shape[2]

    @property
    def allnames(self):
        return self.names + ["gamma", "tau", "eta"] + CHOICE

    def bounds(self):
        gb = (np.log(0.05), np.log(3.0)) if FIT_GAMMA else (0.0, 0.0)
        return [_BB[n] for n in self.names] + [gb, (np.log(0.5), np.log(5000)),
                                               (np.log(0.1), np.log(20000))] \
            + [(_CB[n] if (n != "jW" or mA.JUSTIFY) else (0.0, 0.0)) for n in CHOICE]   # jW only under ls-3


def valid(row):
    return row.get("report") is not None and row.get("a") is not None


def assemble(rows, problems, degree_norm=False, truth=False) -> Data:
    """truth=True adds the regressor 1{x = x*} to the belief: a diagnostic of whether agents lean towards the true
    answer beyond what their clues justify. It is never used in simulation (the truth is not part of Model A)."""
    rows = [r for r in rows if valid(r)]
    n = len(rows)
    names = list(BELIEF) + (["truth"] if truth else [])
    X = np.zeros((n, KMAX, len(names)))
    QT = np.zeros((n, KMAX)); QR = np.zeros((n, KMAX))
    mask = np.zeros((n, KMAX), bool); phat = np.ones((n, KMAX)); ans = np.zeros(n, int)
    o_tr, o_a, Fc, starts, obs = [], [], [], [], []
    for i, r in enumerate(rows):
        p = problems[r["pid"]]
        f = mA.features(p, r["view"])
        if str(r.get("stage")) in ("0", "1", "2", "2b", "2c"):
            f.own_history = False                               # planted histories are not the agent's own
        K = p.K
        sc = 1.0 / max(f.nvis, 1) if degree_norm else 1.0
        cols = [f.G, -f.nP, -f.nR, sc * f.ST, sc * f.SR, f.pos, sc * f.SF, f.SM, sc * f.NC]
        if truth:
            cols.append((np.arange(K) == p.truth).astype(float))
        X[i, :K] = np.stack(cols, 1)
        QT[i, :K], QR[i, :K] = f.QT, f.QR
        mask[i, :K] = True
        phat[i, :K] = mA.floor_norm(r["report"])
        ans[i] = r["a"]
        opts = mA.options(f)
        idx = {c: j for j, c in enumerate(f.cite_ids)}
        C = tuple(sorted(idx[c] for c in r.get("cites", []) if c in idx))
        start = len(o_tr)
        starts.append(start)
        hit = None
        for j in range(len(opts.a)):
            o_tr.append(i); o_a.append(opts.a[j])
            Fc.append((-opts.U[j], -opts.nO[j], -opts.nR[j], opts.nH[j], opts.sA[j], opts.pos[j], -opts.chg[j], -opts.nD[j], opts.nN[j],
                       opts.jw[j]))
            if opts.a[j] == r["a"] and opts.C[j] == C:
                hit = start + j
        assert hit is not None, f"observed action not in the feasible set: {r['key']}"
        obs.append(hit)
    grp = np.tile(np.arange(KMAX), (n, 1))
    return Data(X, QT, QR, mask, phat, grp, ans, np.array(o_tr), np.array(o_a), np.array(Fc, float),
                np.array(starts), np.array(obs), np.array([r["pid"] for r in rows]),
                np.array([str(r["stage"]) for r in rows]), np.array([bool(r.get("holdout")) for r in rows]), rows,
                names)


def _seg_lse(v, starts):
    m = np.maximum.reduceat(v, starts)
    seg = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(v))))
    e = np.exp(v - m[seg])
    s = np.add.reduceat(e, starts)
    return m + np.log(s), seg


def belief_loglinear(b, d: Data):
    s = d.X @ b
    s = np.where(d.mask, s, -np.inf)
    m = s.max(1, keepdims=True)
    logp = s - (m + np.log(np.exp(s - m).sum(1, keepdims=True)))
    return np.exp(logp)


def report_mean(p, gam, mask):
    """Mean of the report: the belief raised to gamma and renormalised (gamma < 1 flattens it, keeping the order)."""
    with np.errstate(divide="ignore"):
        lq = np.where(mask & (p > 0), gam * np.log(np.where(p > 0, p, 1.0)), -np.inf)
    m = lq.max(1, keepdims=True)
    q = np.exp(lq - m)
    return q / q.sum(1, keepdims=True)


def belief_linear(zb, d: Data):
    """Alternative: p = (1 - wT - wR) softmax(clue and prior terms) + wT * mean latest q + wR * mean historic q.
    zb = (alpha, omegaP, omegaR, lam, logit wT, logit wR)."""
    cx = d.X[..., [0, 1, 2, 5]]
    s = np.where(d.mask, cx @ zb[:4], -np.inf)
    m = s.max(1, keepdims=True)
    pc = np.exp(s - m); pc /= pc.sum(1, keepdims=True)
    w = np.exp(np.append(zb[4:6], 0.0)); w /= w.sum()
    p = w[2] * pc + w[0] * np.where(d.mask, d.QT, 0) + w[1] * np.where(d.mask, d.QR, 0)
    return p / p.sum(1, keepdims=True)


def set_groups(d: Data, p, thr=0.05):
    """Partition each trial's candidates for the report likelihood: candidates the belief puts below `thr` form
    one block, the others are blocks of one. By the aggregation property of the Dirichlet, block sums of the report
    are Dirichlet with summed parameters, so the model of section 3.6 is unchanged. Merging matters because a tiny
    component is often driven to the floor, and a floored entry read literally biases tau upwards; a block all of
    whose entries are at the floor is treated as censored (see _report_terms). The partition depends on the belief,
    not on the reports, and is recomputed from the fitted belief until it is stable."""
    grp = np.tile(np.arange(KMAX), (d.n, 1))
    for i in range(d.n):
        K = int(d.mask[i].sum())
        small = [x for x in range(K) if p[i, x] < thr]
        if 1 <= len(small) < K:
            grp[i, small] = small[0]
    d.grp = grp
    mn = np.where(d.mask, d.phat, np.inf).min(1, keepdims=True)
    d.atfloor = d.mask & (d.phat <= mn * 1.0001) & (mn < 1.1 * mA.FLOOR)
    return d


def _dlogbetainc(a, b, c, h=1e-5):
    """log I_c(a, b) and its partial derivatives in a and b (central differences)."""
    f = lambda aa, bb: np.log(np.maximum(betainc(aa, bb, c), 1e-300))
    v = f(a, b)
    da = (f(a * (1 + h), b) - f(a * (1 - h), b)) / (2 * a * h)
    db = (f(a, b * (1 + h)) - f(a, b * (1 - h))) / (2 * b * h)
    return v, da, db


def _report_terms(pf, tau, d: Data, grad=False):
    """Dirichlet log density of the report over the blocks of d.grp (section 3.6).
    A merged block whose entries are all at the floor is censored: by the neutrality of the Dirichlet the trial
    contributes P(block <= m * floor) times the Dirichlet density of the other blocks renormalised."""
    n = d.n
    rows = np.repeat(np.arange(n), KMAX).reshape(n, KMAX)
    m = d.mask
    P = np.zeros((n, KMAX)); O = np.zeros((n, KMAX)); cnt = np.zeros((n, KMAX)); nfl = np.zeros((n, KMAX))
    np.add.at(P, (rows[m], d.grp[m]), pf[m])
    np.add.at(O, (rows[m], d.grp[m]), d.phat[m])
    np.add.at(cnt, (rows[m], d.grp[m]), 1)
    af = getattr(d, "atfloor", np.zeros_like(m))
    np.add.at(nfl, (rows[m], d.grp[m]), af[m].astype(float))
    lead = m & (d.grp == np.arange(KMAX))
    a = np.where(lead, tau * P, 1.0)
    # censored block: the merged block (size >= 2, or a singleton below the threshold) with every entry floored
    cens_blk = lead & (nfl == cnt) & (cnt >= 1)          # defined by the data and the fixed partition only
    cens = cens_blk.any(1)
    # --- uncensored trials
    lO = np.log(np.where(lead, O, 1.0))
    A = np.where(lead, a, 0).sum(1)
    ll_u = gammaln(A) - np.where(lead, gammaln(a), 0).sum(1) + np.where(lead, (a - 1) * lO, 0).sum(1)
    da_u = np.where(lead, digamma(A)[:, None] - digamma(a) + lO, 0)
    # --- censored trials
    other = lead & ~cens_blk
    Oo = np.where(other, O, 0).sum(1, keepdims=True)
    lOt = np.log(np.where(other, O / np.where(Oo > 0, Oo, 1), 1.0))
    aS = np.where(cens_blk, a, 0).sum(1)
    Ao = np.where(other, a, 0).sum(1)
    cS = np.where(cens_blk, cnt, 0).sum(1) * mA.FLOOR
    ll_c = np.zeros(n); da_c = np.zeros((n, KMAX))
    if cens.any():
        lI, dIa, dIb = _dlogbetainc(aS[cens], Ao[cens], np.minimum(cS[cens], 0.5))
        ll_c[cens] = lI + gammaln(Ao[cens]) - np.where(other[cens], gammaln(a[cens]), 0).sum(1) \
            + np.where(other[cens], (a[cens] - 1) * lOt[cens], 0).sum(1)
        dac = np.where(other[cens], dIb[:, None] + digamma(Ao[cens])[:, None] - digamma(a[cens]) + lOt[cens], 0)
        dac = np.where(cens_blk[cens], dIa[:, None], dac)
        da_c[cens] = dac
    llr = np.where(cens, ll_c, ll_u)
    if not grad:
        return llr
    da = np.where(cens[:, None], da_c, da_u)
    gx = np.where(m, tau * da[rows, d.grp], 0)
    dtau = np.where(lead, P * da, 0).sum(1)
    return llr, gx, dtau


def per_trial_ll(p, z_tail, d: Data, rprime=False, use_report=True):
    """Per-trial log-likelihood given beliefs p (n, KMAX) and
    z_tail = (log gamma, log tau, log eta, D, kO, kR, h, c, lamc)."""
    gam, tau, eta, coef = np.exp(z_tail[0]), np.exp(z_tail[1]), np.exp(z_tail[2]), np.asarray(z_tail[3:])
    q = report_mean(p, gam, d.mask)
    pr = np.where(d.mask, mA.soft_floor(q), 0)
    pf = pr / pr.sum(1, keepdims=True)
    llr = _report_terms(pf, tau, d)
    base = (d.phat if rprime else p)[d.o_tr, d.o_a]
    v = eta * (base + d.Fc @ coef)
    lse, _ = _seg_lse(v, d.starts)
    llc = v[d.obs] - lse
    return (llr if use_report else 0) + llc


def negll_grad(z, d: Data, w, rprime=False, use_report=True):
    """Negative weighted log-likelihood and its analytic gradient (log-linear belief).
    use_report: True = reports and choices; False = choices only (the Stage 0 fallback)."""
    nb = d.nb
    b = z[:nb]
    gam, tau, eta, coef = np.exp(z[nb]), np.exp(z[nb + 1]), np.exp(z[nb + 2]), z[nb + 3:]
    p = belief_loglinear(b, d)                                    # (n, K)
    Xbar = (p[..., None] * d.X).sum(1, keepdims=True)
    dp = p[..., None] * (d.X - Xbar)                              # (n, K, nb)
    dp = np.where(d.mask[..., None], dp, 0)
    g = np.zeros(len(z))
    ll = np.zeros(d.n)
    if use_report:
        # report mean q = p^gamma / sum (the report is a flattened view of the belief when gamma < 1)
        s_ = np.where(d.mask, d.X @ b, 0.0)
        q = report_mean(p, gam, d.mask)
        Xq = (q[..., None] * d.X).sum(1, keepdims=True)
        dq = np.where(d.mask[..., None], gam * q[..., None] * (d.X - Xq), 0)       # d q / d b
        sq = (q * s_).sum(1, keepdims=True)
        dqg = np.where(d.mask, gam * q * (s_ - sq), 0)                             # d q / d log gamma
        pr = np.where(d.mask, mA.soft_floor(q), 0)
        Z = pr.sum(1, keepdims=True)
        pf = pr / Z
        sfg = mA.soft_floor_grad(q)
        dpr = np.where(d.mask[..., None], sfg[..., None] * dq, 0)
        dpf = (dpr - pf[..., None] * dpr.sum(1, keepdims=True)) / Z[..., None]
        dprg = np.where(d.mask, sfg * dqg, 0)
        dpfg = (dprg - pf * dprg.sum(1, keepdims=True)) / Z
        llr, gx, dtau = _report_terms(pf, tau, d, grad=True)
        ll += llr
        g[:nb] += (w[:, None] * (gx[..., None] * dpf).sum(1)).sum(0)
        g[nb] += (w * (gx * dpfg).sum(1)).sum()
        g[nb + 1] += (w * dtau).sum() * tau
    base = (d.phat if rprime else p)[d.o_tr, d.o_a]
    u = base + d.Fc @ coef
    v = eta * u
    lse, seg = _seg_lse(v, d.starts)
    pi = np.exp(v - lse[seg])
    ll += v[d.obs] - lse
    Eu = np.bincount(seg, pi * u, d.n)
    g[nb + 2] += (w * (u[d.obs] - Eu)).sum() * eta
    EF = np.stack([np.bincount(seg, pi * d.Fc[:, j], d.n) for j in range(d.Fc.shape[1])], 1)
    g[nb + 3:] += (w[:, None] * eta * (d.Fc[d.obs] - EF)).sum(0)
    if not rprime:
        Pa = np.zeros((d.n, KMAX))
        np.add.at(Pa, (seg, d.o_a), pi)
        Edp = (Pa[..., None] * dp).sum(1)
        dobs = dp[np.arange(d.n), d.ans]
        g[:nb] += (w[:, None] * eta * (dobs - Edp)).sum(0)
    return -(w * ll).sum(), -g


def _starts(d: Data):
    base = [dict(alpha=1.0, omegaP=5.0, omegaR=3.0, betaT=0.5, betaR=0.1, lam=0.0, truth=0.0, betaF=0.0, betaM=0.0, betaC=0.0,
                 gamma=1.0, tau=20, eta=20, D=0.3, kO=0.02, kR=0.02, h=0.0, c=0.0, lamc=0.0, kC=0.0, kD=0.0, kN=0.0),
            dict(alpha=0.6, omegaP=2.0, omegaR=1.0, betaT=1.0, betaR=0.3, lam=0.2, truth=0.0, betaF=0.5, betaM=0.5, betaC=1.0,
                 gamma=1.0, tau=8, eta=8, D=0.1, kO=0.0, kR=0.0, h=0.05, c=0.05, lamc=0.01, kC=0.05, kD=0.05, kN=0.05),
            dict(alpha=1.5, omegaP=10.0, omegaR=8.0, betaT=0.2, betaR=0.02, lam=0.1, truth=0.0, betaF=0.1, betaM=0.1, betaC=0.3,
                 gamma=1.0, tau=60, eta=60, D=0.6, kO=-0.05, kR=0.05, h=0.02, c=0.02, lamc=0.005, kC=0.02, kD=0.02, kN=0.02)]
    out = []
    for s in base:
        out.append(np.array([s[n] for n in d.names] + [np.log(s["gamma"]), np.log(s["tau"]), np.log(s["eta"])]
                            + [s.get(n, 0.0) for n in CHOICE]))
    return out


def z_from_params(th: mA.Params, d: Data):
    """A parameter vector in the fit's coordinates (logs of gamma, tau, eta; weights inside their bounds), e.g. to
    start a fit from an earlier model's estimates."""
    bb = d.bounds()
    v = [getattr(th, n) if n != "truth" else 0.0 for n in d.names] + [np.log(th.gamma), np.log(th.tau),
                                                                      np.log(th.eta)] + [getattr(th, n) for n in CHOICE]
    return np.array([min(max(float(x), lo), hi) for x, (lo, hi) in zip(v, bb)])


def fit_main(d: Data, w=None, rprime=False, use_report=True, rounds=3, extra_starts=()):
    """Fit with the report partition recomputed from the fitted belief until it no longer changes.
    extra_starts: further starting vectors (e.g. the estimates of the model this one extends)."""
    extra = list(extra_starts)
    set_groups(d, belief_loglinear((extra[0] if extra else _starts(d)[0])[:d.nb], d))
    r = None
    for _ in range(rounds):
        r = fit(d, w, rprime, use_report, starts=(extra + _starts(d)) if r is None else [r.x] + extra + _starts(d))
        old = d.grp.copy()
        set_groups(d, belief_loglinear(r.x[:d.nb], d))
        if (old == d.grp).all():
            break
    return r


def fit(d: Data, w=None, rprime=False, use_report=True, starts=None, maxiter=500):
    w = stage_weights(d) if w is None else w * stage_weights(d)
    best = None
    if SPEC is None:
        for z0 in (starts or _starts(d)):
            r = minimize(negll_grad, z0, args=(d, w, rprime, use_report), jac=True, method="L-BFGS-B",
                         bounds=d.bounds(), options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-7))
            if best is None or r.fun < best.fun:
                best = r
        return best
    A, b, free = _spec_map(d)
    bb = d.bounds()
    fb = [bb[i] for i in free]

    def obj(zr):
        f, g = negll_grad(A @ zr + b, d, w, rprime, use_report)
        return f, A.T @ g
    for z0 in (starts or _starts(d)):
        zr0 = np.array([min(max(float(z0[i]), lo), hi) for i, (lo, hi) in zip(free, fb)])
        r = minimize(obj, zr0, jac=True, method="L-BFGS-B", bounds=fb,
                     options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    best.x = A @ best.x + b
    return best


def z_to_dict(z, names):
    """Parameter values by name (tau and eta back from logs)."""
    v = dict(zip(names + ["gamma", "tau", "eta"] + CHOICE, np.array(z, float)))
    for n in ("gamma", "tau", "eta"):
        v[n] = float(np.exp(v[n]))
    return v


def z_to_params(z, rprime=False, names=BELIEF):
    v = z_to_dict(z, list(names))
    v.pop("truth", None)
    return mA.Params(**v, Rprime=rprime)


def bootstrap(d: Data, z_hat, B=200, seed=0, rprime=False, use_report=True):
    rng = np.random.default_rng(seed)
    pids = np.unique(d.pid)
    pos = {p: np.flatnonzero(d.pid == p) for p in pids}
    out = []
    for b in range(B):
        if b and b % 50 == 0:
            print(f"    bootstrap {b}/{B}", flush=True)
        draw = rng.choice(pids, len(pids), replace=True)
        w = np.zeros(d.n)
        for p in draw:
            w[pos[p]] += 1
        r = fit(d, w=w, rprime=rprime, use_report=use_report, starts=[z_hat])
        out.append(r.x)
    return np.array(out)


# ---- functional-form checks and the test of assumption R ------------------------------------------------------

def heldout_score(d_train_full: Data, rprime=False, form="loglinear", problems=None, use_report=True):
    """Fit on the non-held-out trials, return the mean per-trial log-likelihood on held-out Stage 2 trials."""
    d = d_train_full
    w = (~d.holdout).astype(float)
    test = d.holdout & (d.stage == "2")
    if test.sum() == 0:
        return np.nan, None
    if form == "loglinear":
        r = fit(d, w=w, rprime=rprime, use_report=use_report)
        p = belief_loglinear(r.x[:d.nb], d)
        ll = per_trial_ll(p, r.x[d.nb:], d, rprime, use_report)
        return float(ll[test].mean()), r
    if form == "linear":
        def obj(z):
            p = belief_linear(z[:6], d)
            return -(w * per_trial_ll(p, z[6:], d, rprime, use_report)).sum()
        z0 = np.array([1.0, 5.0, 3.0, 0.0, -1.0, -2.0, 0.0, np.log(20), np.log(20), 0.3, 0.02, 0.02]
                      + [0.0] * (len(CHOICE) - 3))
        bnds = [_BB["alpha"], _BB["omegaP"], _BB["omegaR"], _BB["lam"], (-8, 8), (-8, 8)] + d.bounds()[d.nb:]
        r = minimize(obj, z0, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=300))
        p = belief_linear(r.x[:6], d)
        ll = per_trial_ll(p, r.x[6:], d, rprime, use_report)
        return float(ll[test].mean()), r
    raise ValueError(form)


def prob_top_is_answer(p, z, d: Data, idx, rng, draws=400):
    """Predicted frequency, under R, that the stated answer is the largest entry of the report."""
    nb = d.nb
    gam, tau, eta, coef = np.exp(z[nb]), np.exp(z[nb + 1]), np.exp(z[nb + 2]), np.asarray(z[nb + 3:])
    out = []
    for i in idx:
        K = int(d.mask[i].sum())
        pi = p[i, :K]
        sl = slice(d.starts[i], d.starts[i + 1] if i + 1 < d.n else len(d.o_a))
        u = pi[d.o_a[sl]] + d.Fc[sl] @ coef
        v = eta * u; v = np.exp(v - v.max()); v /= v.sum()
        Pa = np.bincount(d.o_a[sl], v, K)
        qi = pi ** gam; qi = qi / qi.sum()
        rep = rng.dirichlet(tau * mA.dirichlet_mean(qi), draws)
        top = np.bincount(rep.argmax(1), minlength=K) / draws
        out.append(float((Pa * top).sum()))
    return np.array(out)


def test_R(d: Data, z_hat, boot, seed=0):
    """Stage 1 trials: observed frequency of answer == argmax(report) against the prediction under R.
    Returns the observed and predicted frequencies and the 95% bootstrap interval of (observed - predicted)."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(d.stage == "1")
    if len(idx) == 0:
        return None
    obs = (np.where(d.mask[idx], d.phat[idx], -1).argmax(1) == d.ans[idx]).astype(float)
    pred = prob_top_is_answer(belief_loglinear(z_hat[:d.nb], d), z_hat, d, idx, rng)
    diffs = []
    pids = d.pid[idx]
    up = np.unique(pids)
    pos = {p: np.flatnonzero(pids == p) for p in up}
    for zb in boot:
        draw = rng.choice(up, len(up), replace=True)
        sel = np.concatenate([pos[p] for p in draw])
        pb = prob_top_is_answer(belief_loglinear(zb[:d.nb], d), zb, d, idx[sel], rng, draws=200)
        diffs.append(obs[sel].mean() - pb.mean())
    lo, hi = np.quantile(diffs, [0.025, 0.975]) if diffs else (np.nan, np.nan)
    return dict(observed=float(obs.mean()), predicted=float(pred.mean()), diff_ci=[float(lo), float(hi)],
                rejects_R=bool(lo > 0))


def omega_rule(d: Data, problems, th: mA.Params):
    """Elimination weights beyond the reach of reports (section 8.3). For each of omegaP and omegaR: if, in every
    'elimination against testimony' trial whose eliminating clue is of that origin, the agent rejects the
    eliminated candidate, the weight is reported as exceeding beta_T * (largest testimony in those trials) and set
    to infinity for simulation."""
    res = {}
    for which, origin in (("omegaP", "own"), ("omegaR", "relayed")):
        rejected, testimony = [], []
        for i, r in enumerate(d.rows):
            des = r.get("design", {})
            if not des.get("elim_vs_testimony") or r["view"]["arm"] == "evidence":
                continue
            p = problems[r["pid"]]
            y = p.meta["decoy_order"][0]
            orig = [r["view"]["record"][c][0] for c in r["view"]["record"]
                    if p.clues[c].kind == "elim" and y in p.clues[c].elim]
            if origin not in orig:
                continue
            f = mA.features(p, r["view"])
            ell = sum(np.log(mA.clip_kappa(k, p.K) * (p.K - 1) / (1 - mA.clip_kappa(k, p.K)))
                      for b, k in zip(f.b, f.kap) if b == y)
            testimony.append(ell)
            rejected.append(r["a"] != y)
        est = getattr(th, which)
        if rejected and all(rejected):
            bound = th.betaT * max(testimony)
            res[which] = dict(n=len(rejected), all_rejected=True, estimate=est, bound=float(bound),
                              decision="infinite", note=f"{which} exceeds betaT*max testimony = {bound:.2f}")
        else:
            res[which] = dict(n=len(rejected), all_rejected=False, estimate=est, decision="estimate",
                              rejection_rate=float(np.mean(rejected)) if rejected else None)
    return res


def summarise(z_hat, boot, names=BELIEF):
    allnames = list(names) + ["gamma", "tau", "eta"] + CHOICE
    v = z_to_dict(z_hat, list(names))
    if boot is None or len(boot) == 0:
        return {n: dict(est=float(v[n])) for n in allnames}
    bv = [z_to_dict(b, list(names)) for b in boot]
    out = {}
    for n in allnames:
        xs = np.array([b[n] for b in bv])
        out[n] = dict(est=float(v[n]), se=float(xs.std(ddof=1)),
                      ci95=[float(np.quantile(xs, 0.025)), float(np.quantile(xs, 0.975))])
    return out


# ---- the two layers of report noise (section 3.6) -------------------------------------------------------------

def tau_call_from_repeats(rows):
    """Precision of call-to-call noise, from Stage 0 inputs each sent 20 times: the Dirichlet precision of the
    repeated reports around their own mean (maximum likelihood, one tau per type). Components the mean puts
    below 0.05 are merged, as in the main likelihood."""
    from scipy.optimize import minimize_scalar
    groups = {}
    for r in rows:
        if r["stage"] == "0-report" and r.get("report") is not None:
            groups.setdefault(r["design"]["input"], []).append(mA.floor_norm(r["report"]))
    blocks = []
    for reps in groups.values():
        R = np.array(reps)
        m = R.mean(0)
        # merge the candidates below 0.10 into one block, and grow the block until it reaches 0.10, so that no
        # block is close to the floor (a floored entry would make the repeats look more precise than they are)
        order = np.argsort(m)
        block, tot = [], 0.0
        for x in order:
            if m[x] < 0.10 or tot < 0.10:
                block.append(x); tot += m[x]
            else:
                break
        if 2 <= len(block) < len(m):
            keep = [x for x in range(len(m)) if x not in block]
            R = np.c_[R[:, keep], R[:, block].sum(1)]
            m = np.append(m[keep], m[block].sum())
        if len(m) >= 2:
            blocks.append((R, m))

    def nll(lt):
        t = np.exp(lt)
        tot = 0.0
        for R, m in blocks:
            a = t * m
            tot -= (gammaln(t) - gammaln(a).sum() + ((a - 1) * np.log(R)).sum(1)).sum()
        return tot

    res = minimize_scalar(nll, bounds=(np.log(0.5), np.log(5000)), method="bounded")
    return float(np.exp(res.x)), len(blocks)


def _residual_stat(p, phat, mask):
    """Mean within-trial variance of log(report / belief) over candidates where both exceed 0.02."""
    out = []
    for i in range(len(p)):
        m = mask[i] & (phat[i] > 0.02) & (p[i] > 0.02)
        k = int(m.sum())
        if k >= 2:
            r = np.log(phat[i, m]) - np.log(p[i, m])
            out.append(((r - r.mean()) ** 2).sum() / (k - 1))
    return float(np.mean(out)), len(out)


def sigma_from_residuals(d: Data, z_hat, tau_call, seed=0, grid=np.linspace(0, 1.5, 31)):
    """Persistent component of a report's departure from the belief formula (section 3.6), by simulated moments:
    sigma is the value at which reports simulated from the fitted belief, with a persistent reading
    epsilon ~ N(0, sigma^2) per candidate and call-to-call noise at tau_call, reproduce the observed within-trial
    dispersion of log(report / belief). Returns sigma and the matching statistics."""
    rng = np.random.default_rng(seed)
    gam = float(np.exp(z_hat[d.nb]))
    p = mA.dirichlet_mean(report_mean(belief_loglinear(z_hat[:d.nb], d), gam, d.mask))
    target, n = _residual_stat(p, d.phat, d.mask)
    logp = np.log(np.where(d.mask, p, 1.0))
    E = rng.standard_normal(logp.shape)

    def stat(sg):
        lp = np.where(d.mask, logp + sg * E, -np.inf)
        q = np.exp(lp - lp.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
        a = tau_call * mA.dirichlet_mean(np.where(d.mask, q, 0))
        # Dirichlet draws through gamma variates
        x = np.where(d.mask, rng.gamma(np.where(d.mask, a, 1.0)), 0)
        x = x / x.sum(1, keepdims=True)
        rep = np.where(d.mask, np.maximum(x, mA.FLOOR), 0); rep = rep / rep.sum(1, keepdims=True)
        rep = np.where(d.mask, rep, 1.0)
        return _residual_stat(p, rep, d.mask)[0]

    vals = []
    for sg in grid:
        rng = np.random.default_rng(seed)                 # same draws for every sigma
        vals.append(stat(sg))
    vals = np.array(vals)
    j = int(np.argmin(np.abs(vals - target)))
    return float(grid[j]), dict(residual_var=target, simulated_at_sigma=float(vals[j]),
                                simulated_at_zero=float(vals[0]), n=n)
