"""Numerical checks for the mediated-protocol results of the paper (Sections 3-5).

Run:  python verify_med.py
Every check prints PASS/FAIL with the quantities compared.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict

import numpy as np

rng = np.random.default_rng(7)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def lam(rho, M):
    return rho * (M - 1) / (1 - rho)


# ------------------------------------------------------------------ mediator posterior
def posterior_closed(answers, rhos, M):
    """gamma = 0: pi(C) = Lambda_C / Z over stated classes, plus unstated mass (M-K)/Z."""
    classes = defaultdict(list)
    for j, a in enumerate(answers):
        classes[a].append(j)
    Lam = {a: np.prod([lam(rhos[j], M) for j in js]) for a, js in classes.items()}
    K = len(classes)
    Z = sum(Lam.values()) + M - K
    return {a: v / Z for a, v in Lam.items()}, (M - K) / Z


def posterior_brute(answers, rhos, M, gamma=0.0):
    """Exact posterior over the truth x in {0..M-1} under the world of Section 2:
    uniform prior on x; trap y0 uniform on wrong answers; type j knows w.p. rho_j, else says the trap
    w.p. gamma or a uniform wrong answer otherwise (types independent given x, y0)."""
    post = np.zeros(M)
    for x in range(M):
        tot = 0.0
        for y0 in range(M):
            if y0 == x:
                continue
            p = 1.0
            for j, a in enumerate(answers):
                if a == x:
                    p *= rhos[j]
                else:
                    p *= (1 - rhos[j]) * (gamma * (a == y0) + (1 - gamma) / (M - 1))
            tot += p / (M - 1)
        post[x] = tot / M
    return post / post.sum()


def posterior_general(answers, rhos, M, gamma):
    """Formula of Proposition (general gamma): sum over trap positions, stated ones explicitly and the
    unstated ones by multiplicity."""
    stated = sorted(set(answers))
    K = len(stated)

    def f(j, x, y0):
        a = answers[j]
        if a == x:
            return rhos[j]
        return (1 - rhos[j]) * (gamma * (a == y0) + (1 - gamma) / (M - 1))

    def L(x, x_stated):
        tot = 0.0
        for y0 in stated:
            if y0 != x:
                tot += np.prod([f(j, x, y0) for j in range(len(answers))])
        n_unstated = (M - 1 - (K - 1)) if x_stated else (M - 1 - K)
        tot += n_unstated * np.prod([f(j, x, "u") for j in range(len(answers))])
        return tot / (M - 1)

    vals = {a: L(a, True) for a in stated}
    unst = L("v", False)      # any unstated x
    Z = sum(vals.values()) + (M - K) * unst
    return {a: v / Z for a, v in vals.items()}, (M - K) * unst / Z


# check 1: closed form = brute force at gamma = 0
err = 0.0
for _ in range(300):
    M = int(rng.integers(4, 15)); n = int(rng.integers(1, 6))
    ans = list(rng.integers(0, min(M, 4), n)); rh = list(rng.uniform(1 / M + 0.02, 0.95, n))
    cl, un = posterior_closed(ans, rh, M); br = posterior_brute(ans, rh, M, 0.0)
    for a, v in cl.items():
        err = max(err, abs(v - br[a]))
    err = max(err, abs(un - sum(br[x] for x in range(M) if x not in cl)))
check("mediator posterior, gamma=0: closed form equals brute-force Bayes", err < 1e-12, f"max abs err {err:.1e}")

# check 2: general-gamma formula = brute force
err = 0.0
for _ in range(300):
    M = int(rng.integers(4, 12)); n = int(rng.integers(1, 6)); g = float(rng.uniform(0, 1))
    ans = list(rng.integers(0, min(M, 4), n)); rh = list(rng.uniform(1 / M + 0.02, 0.95, n))
    ge, un = posterior_general(ans, rh, M, g); br = posterior_brute(ans, rh, M, g)
    for a, v in ge.items():
        err = max(err, abs(v - br[a]))
    err = max(err, abs(un - sum(br[x] for x in range(M) if x not in ge)))
check("mediator posterior, general gamma: formula equals brute-force Bayes", err < 1e-12, f"max abs err {err:.1e}")

# check 3: calibration against a simulated world (gamma = 0.4): the exact formula is calibrated,
# the gamma = 0 formula over-states agreement on wrong answers
M, g, R = 6, 0.4, [0.55, 0.45, 0.35]
pe, pz, hit = [], [], []
for _ in range(200000):
    y0 = int(rng.integers(1, M))
    ans = []
    for r in R:
        if rng.random() < r:
            ans.append(0)
        elif rng.random() < g:
            ans.append(y0)
        else:
            ans.append(int(rng.integers(1, M)))
    e, _ = posterior_general(ans, R, M, g); z, _ = posterior_closed(ans, R, M)
    pe.append(e[ans[0]]); pz.append(z[ans[0]]); hit.append(ans[0] == 0)
pe, pz, hit = map(np.array, (pe, pz, hit))
def calib(p):
    out = []
    for lo in np.linspace(0, 1, 11)[:-1]:
        m = (p >= lo) & (p < lo + 0.1)
        if m.sum() > 2000:
            out.append(abs(hit[m].mean() - p[m].mean()))
    return max(out)
ce, cz = calib(pe), calib(pz)
check("exact-gamma mediator is calibrated in a simulated world (gamma=0.4)", ce < 0.01, f"max bin gap {ce:.3f}")
check("gamma=0 mediator is miscalibrated there (over-counts shared errors)", cz > 0.03, f"max bin gap {cz:.3f}")

# check 4: agreement monotonicity and the conflict inequality
ok = True; ratios = []
for _ in range(2000):
    M = int(rng.integers(4, 30)); li, lj, lk = (lam(r, M) for r in rng.uniform(1 / M + 0.01, 0.95, 3))
    Zu = li + lj * lk + M - 2; Zs = li + lj + lk + M - 3; Z1 = li + lj + M - 2
    ok &= (li / Zs > li / Zu) and abs((Zu - Zs) - (lj - 1) * (lk - 1)) < 1e-6 * Zu
    r = (Zs - li) / (Z1 - li); ratios.append(r)
    ru = (Zu - li) / (Z1 - li)
    ok &= r > 1 and abs(r - (1 + (lk - 1) / (lj + M - 2))) < 1e-9
    ok &= abs((ru - r) - (lj - 1) * (lk - 1) / (lj + M - 2)) < 1e-9
    le = lj                                                   # equal credibilities
    ok &= 1 < 1 + (le - 1) / (le + M - 2) < 2
    ok &= li * lj / (li * lj + M - 1) > li / (li + M - 1) > li / (li + lj + M - 2)
check("agreement raises p, dissent lowers it, split dissent hurts less than united dissent", ok,
      f"split/one-dissenter odds ratio > 1 in all cases; united exceeds split by (l_j-1)(l_k-1)/(l_j+M-2)")


# ------------------------------------------------------------------ referee panel
def partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in partitions(rest):
        for k in range(len(p)):
            yield p[:k] + [[first] + p[k]] + p[k + 1:]
        yield [[first]] + p


def same(P, j, k):
    return any(j in b and k in b for b in P)


def partition_posterior(n, reports, alphas, betas):
    """reports[r][(j,k)] in {0,1}; uniform prior on partitions of {0..n-1}."""
    Ps = list(partitions(list(range(n))))
    w = []
    for P in Ps:
        lw = 0.0
        for r, rep in enumerate(reports):
            for (j, k), s in rep.items():
                E = same(P, j, k)
                if E:
                    lw += math.log(1 - betas[r]) if s else math.log(betas[r])
                else:
                    lw += math.log(alphas[r]) if s else math.log(1 - alphas[r])
        w.append(lw)
    w = np.exp(np.array(w) - max(w)); w /= w.sum()
    return Ps, w


n = 4
truth = [[0, 1], [2], [3]]
pairs = list(itertools.combinations(range(n), 2))
rep = {pq: int(same(truth, *pq)) for pq in pairs}
Ps, w = partition_posterior(n, [rep] * 3, [1e-4] * 3, [1e-4] * 3)
iP = int(np.argmax(w))
check("unanimous accurate referees: partition posterior concentrates on the reported partition",
      w[iP] > 0.999 and sorted(map(sorted, Ps[iP])) == sorted(map(sorted, truth)), f"max weight {w[iP]:.6f}")

# Dawid-Skene EM on simulated pair judgements recovers referee error rates (3 referees)
A_true, B_true, pi1 = np.array([0.05, 0.12, 0.20]), np.array([0.08, 0.03, 0.15]), 0.35
N = 30000
E = rng.random(N) < pi1
S = np.zeros((N, 3), int)
for r in range(3):
    S[:, r] = np.where(E, rng.random(N) > B_true[r], rng.random(N) < A_true[r])
a, b, p = np.full(3, 0.2), np.full(3, 0.2), 0.5
for _ in range(500):
    l1 = np.log(p) + np.sum(np.where(S == 1, np.log(1 - b), np.log(b)), 1)
    l0 = np.log(1 - p) + np.sum(np.where(S == 1, np.log(a), np.log(1 - a)), 1)
    q = 1 / (1 + np.exp(l0 - l1))
    p = q.mean()
    b = ((1 - S) * q[:, None]).sum(0) / q.sum()
    a = (S * (1 - q)[:, None]).sum(0) / (1 - q).sum()
errA, errB = np.abs(a - A_true).max(), np.abs(b - B_true).max()
check("Dawid-Skene EM recovers referee error rates without ground truth (3 referees, 30000 pairs)",
      errA < 0.02 and errB < 0.02 and abs(p - pi1) < 0.02, f"max err alpha {errA:.3f}, beta {errB:.3f}")


# ------------------------------------------------------------------ best-response dynamics
def br_step(adj, ans, ell, kappa, nu, M):
    """Best response of every agent to the mediated posterior (w = 1 counting, gamma = 0, exact referees)."""
    N = len(ans); new = []
    for i in range(N):
        R = [i] + list(np.nonzero(adj[i])[0])
        score = defaultdict(float)
        for j in R:
            score[ans[j]] += ell[j]
        score[ans[i]] += kappa[i]
        K = len(score)
        s_new = math.log(M - K) + nu if M > K else -np.inf
        best = max(score, key=score.get)
        if s_new > score[best]:
            new.append(("new", i))
        else:
            new.append(best)
    return new


def run(adj, ans, ell, kappa, nu, M, T=60):
    hist = [tuple(ans)]
    for _ in range(T):
        ans = br_step(adj, ans, ell, kappa, nu, M)
        hist.append(tuple(ans))
    return hist


def period(hist):
    tail = hist[-10:]
    if all(h == tail[-1] for h in tail):
        return 1
    if all(tail[k] == tail[k % 2] for k in range(len(tail))):
        return 2
    return 0


def random_graph(N, p):
    while True:
        A = (rng.random((N, N)) < p).astype(int); A = np.triu(A, 1); A = A + A.T
        if A.sum(1).min() > 0:
            return A


# check: two meanings, new option dominated -> period <= 2 always
bad = 0; twocyc = 0; trials = 3000
for _ in range(trials):
    N = int(rng.integers(3, 10)); A = random_graph(N, 0.4)
    ell = rng.uniform(0.2, 3, N); kappa = rng.uniform(0, 2, N) * (rng.random() < 0.7)
    ans = list(rng.integers(0, 2, N))
    h = run(A, ans, ell, kappa, nu=-50, M=10)
    per = period(h); bad += per == 0; twocyc += per == 2
check("two meanings, best responses: every orbit has period 1 or 2 (Theorem)", bad == 0,
      f"{trials} random networks; 2-cycles in {twocyc}")

# check: positive-definiteness condition excludes 2-cycles
viol = 0; tested = 0
for _ in range(3000):
    N = int(rng.integers(3, 10)); A = random_graph(N, 0.4)
    ell = rng.uniform(0.2, 3, N)
    lmin = np.linalg.eigvalsh(A).min()
    kappa = ell * (abs(lmin) - 1) + rng.uniform(1e-3, 1, N)    # kappa_i > ell_i(|lambda_min|-1)
    kappa = np.maximum(kappa, 1e-3)
    W = np.outer(ell, ell) * A + np.diag(ell * (ell + kappa))
    assert np.linalg.eigvalsh(W).min() > 0
    for _ in range(3):
        h = run(A, list(rng.integers(0, 2, N)), ell, kappa, -50, 10); tested += 1
        viol += period(h) != 1
check("self-commitment above ell_i(|lambda_min(A)|-1) gives convergence to a fixed point", viol == 0,
      f"{tested} runs, {viol} non-fixed")

# and a 2-cycle exists without it: even ring, kappa = 0
A = np.zeros((6, 6), int)
for i in range(6):
    A[i, (i + 1) % 6] = A[(i + 1) % 6, i] = 1
h = run(A, [0, 1, 0, 1, 0, 1], np.ones(6), np.zeros(6), -50, 10)
check("without self-commitment a 2-cycle exists (even ring of 6, alternating start)", period(h) == 2)

# knowledge and recognition terms (Corollary): two meanings, truth = 0, omega = 0.
# Agent i's own answer gets kappa_i + kK_i 1{own = truth}; the truth gets kR_i if it is stated in R_i and is not
# the agent's own answer. Exact best responses (not the field form), with kR_i < ell_i + kappa_i.
def br_know(adj, ans, ell, kappa, kK, kR):
    N = len(ans); out = []
    for i in range(N):
        R = [i] + list(np.nonzero(adj[i])[0])
        score = defaultdict(float)
        for j in R:
            score[ans[j]] += ell[j]
        score[ans[i]] += kappa[i] + kK[i] * (ans[i] == 0)
        if 0 in score and ans[i] != 0:
            score[0] += kR[i]
        out.append(max(score, key=score.get))
    return out

bad = 0; viol = 0; tested = 0
for trial in range(4000):
    N = int(rng.integers(3, 10)); A = random_graph(N, 0.4)
    ell = rng.uniform(0.2, 3, N); kappa = rng.uniform(-0.5, 2, N)
    kK = rng.uniform(0, 2, N); kR = np.minimum(rng.uniform(0, 2, N), ell + kappa - 1e-3)
    kR = np.maximum(kR, 0)
    pd = trial % 2 == 1
    if pd:                                      # make kappa_hat = kappa + (kK - kR)/2 exceed ell(|lmin|-1)
        lmin = np.linalg.eigvalsh(A).min()
        need = ell * (abs(lmin) - 1) - (kK - kR) / 2 + rng.uniform(1e-3, 1, N)
        kappa = np.maximum(kappa, need)
        kR = np.maximum(np.minimum(kR, ell + kappa - 1e-3), 0)
    ans = list(rng.integers(0, 2, N)); hist = [tuple(ans)]
    for _ in range(60):
        ans = br_know(A, ans, ell, kappa, kK, kR); hist.append(tuple(ans))
    per = period(hist)
    bad += per == 0
    if pd:
        tested += 1; viol += per != 1
check("knowledge and recognition terms: every orbit has period 1 or 2 (Corollary)", bad == 0,
      f"4000 random networks, {bad} longer cycles")
check("knowledge and recognition terms: kappa + (kK - kR)/2 above ell(|lambda_min|-1) gives fixed points",
      viol == 0, f"{tested} runs, {viol} non-fixed")

# five-ring threshold: lambda_min = 2cos(4pi/5)
A5 = np.zeros((5, 5), int)
for i in range(5):
    A5[i, (i + 1) % 5] = A5[(i + 1) % 5, i] = 1
lm = np.linalg.eigvalsh(A5).min()
check("five-agent ring: |lambda_min| - 1 = 0.618", abs(abs(lm) - 1 - 0.6180339887) < 1e-9, f"{abs(lm) - 1:.4f}")

# check: triangle proposition - constant from round 2, no swap, two-against-one rules as stated
Atri = np.ones((3, 3), int) - np.eye(3, dtype=int)
ok = True; cnt = Counter()
for _ in range(20000):
    ell = rng.uniform(0.1, 4, 3); kappa = rng.uniform(0, 2, 3) * (rng.random() < 0.8)
    two_one = rng.random() < 0.5
    start = [0, 0, 1] if two_one else [0, 1, 2]
    h = run(Atri, start, ell, kappa, -50, 10, T=12)
    ok &= all(h[t] == h[2] for t in range(2, len(h)))
    if two_one:
        r1 = h[1]
        b_yields = ell[0] + ell[1] > ell[2] + kappa[2]
        ok &= (r1[2] == 0) == b_yields
        for i in (0, 1):
            ok &= (r1[i] == 1) == (ell[2] > ell[0] + ell[1] + kappa[i])
        ok &= not (b_yields and (r1[0] == 1 or r1[1] == 1))       # no swap
        cnt["single yields" if b_yields else ("pair splits or yields" if 1 in r1[:2] else "permanent")] += 1
    else:
        top = int(np.argmax(ell))
        ok &= h[1][top] == start[top]                              # most credible never moves
check("triangle: constant from round 2, no swap, two-against-one rules (Proposition)", ok, dict(cnt))

# check: no confidence lock-in - displayed p depends only on the configuration and is bounded
M = 13; rh = [0.4, 0.35, 0.3]
cl, _ = posterior_closed([0, 0, 0], rh, M)
L = np.prod([lam(r, M) for r in rh])
check("consensus probability equals Lambda/(Lambda+M-1), identical for a right or a wrong consensus",
      abs(cl[0] - L / (L + M - 1)) < 1e-12, f"p = {cl[0]:.3f}")

# check: quantal-response escape bound from consensus
beta, kap, nu = 0.4, 0.5, 0.0
ell = [math.log(lam(r, M)) for r in rh]
S_own = sum(ell) + kap; S_new = math.log(M - 1) + nu
p_leave_formula = 1 / (1 + math.exp(beta * (S_own - S_new)))
cnt = 0; T = 200000
for _ in range(T):
    v = np.array([S_own, S_new]) * beta
    pr = np.exp(v - v.max()); pr /= pr.sum()
    cnt += rng.random() < pr[1]
check("quantal response: per-round probability of leaving a consensus matches the closed form",
      abs(cnt / T - p_leave_formula) < 0.003, f"{cnt / T:.4f} vs {p_leave_formula:.4f}")

# check: salience reduces commitment (Lemma) - argmax of S0 + kappa*own + omega*top equals argmax of S0 + keff*own
ok = True
for _ in range(20000):
    K = int(rng.integers(2, 6)); S0 = rng.normal(0, 2, K); own = int(rng.integers(0, K))
    kap = float(rng.normal(0, 1.5)); om = float(rng.uniform(0, 2))
    top = int(np.argmax(S0))
    V = S0.copy(); V[own] += kap; V[top] += om
    keff = math.copysign(max(abs(kap) - om, 0.0), kap)
    St = S0.copy(); St[own] += keff
    ok &= int(np.argmax(V)) == int(np.argmax(St))
check("salience of the top answer acts as effective self-commitment sgn(k)(|k|-omega)+ (Lemma)", ok)

print(f"\n{sum(ok for _, ok in RESULTS)} of {len(RESULTS)} checks passed")
