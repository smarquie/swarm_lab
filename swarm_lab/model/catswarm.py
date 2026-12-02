"""Swarm learning with short textual answers.

Meaning space Omega = {0, ..., M-1}; the truth is x* = 0 (labels are exchangeable, so this is w.l.o.g.).

World, drawn once per task:
  type g KNOWS with probability k_g:      q_g = (1 - eps) delta_{x*} + eps * uniform
  otherwise it is MISTAKEN about y_g:     q_g = c_g  delta_{y_g}  + (1 - c_g) * uniform
  y_g is the shared trap (answer 1) with probability gamma, otherwise uniform on the wrong answers {1, ..., M-1}.
  Agents of the same type share q_g on a task.

Agent i (type g):
  initial belief pi_i^0 = q_g;   score S_i^0 = log q_g
  round t >= 1:   S_i^t = L_i + delta (S_i^{t-1} - L_i) + E_i^t,    L_i = log pi_i^0
     E_i^t(x) = sum over neighbour types h of  ell_h * w_ih * [1 + w_dup (n_h(x) - 1)]  for n_h(x) >= 1,
     n_h(x) = number of type-h neighbours whose round-(t-1) answer is x,
     w_ih = w_same if h == g else w_other, times omega if x equals i's own answer at t-2 (possible echo),
     ell_h = log(rho_hat (M-1) / (1 - rho_hat)): value of one vote (kernel derived from the world at tau = 0,
             receiver not knowing which wrong answer is the trap).
     rho_hat = psi * rho_h + (1 - psi) * (sender's expressed confidence pi_j(a_j)).
  belief  pi_i^t = (1 - alpha) softmax(S_i^t) + alpha * (share of neighbours answering each x at t-1)
  answer  a_i^t = argmax pi_i^t (tau = 0) or a draw from pi_i^t ^ (1/tau), normalised.
"""
import numpy as np


def vote_value(rho, M):
    """log lambda for the kernel K(a|x) = rho 1{a=x} + (1-rho) 1{a!=x}/(M-1): rho is the sender's accuracy.
    Positive iff rho > 1/M (better than guessing)."""
    rho = np.clip(rho, 1e-9, 1 - 1e-9)
    return np.log(rho * (M - 1) / (1 - rho))


class CatSwarm:
    def __init__(self, types, adj=None, M=6, k=0.6, c=0.7, eps=0.1, gamma=0.3, rho=None,
                 w_same=1.0, w_other=1.0, w_dup=1.0, omega=1.0, delta=1.0, tau=0.0, alpha=0.0, psi=1.0, T=10,
                 r=1.0, plant=None):
        """r: weight on a replay, i.e. a sender's answer identical to its own previous-round answer.
        plant: optional (agent, round, answer, vote) - an external message shown to one agent once."""
        self.types = np.asarray(types, int); N = self.N = len(self.types)
        G = self.G = int(max(self.types.max() + 1, *(len(v) for v in (k, c) if not np.isscalar(v)), 1))
        self.adj = (np.ones((N, N)) - np.eye(N)) if adj is None else np.asarray(adj, float)
        self.M = M
        a = lambda v: np.full(G, float(v)) if np.isscalar(v) else np.asarray(v, float)
        self.k, self.c = a(k), a(c)
        self.eps, self.gamma = eps, gamma
        self.rho = self.k.copy() if rho is None else a(rho)        # track-record reliability of a type's answer
        self.w_same, self.w_other, self.w_dup, self.omega = w_same, w_other, w_dup, omega
        self.delta, self.tau, self.alpha, self.psi, self.T = delta, tau, alpha, psi, T
        self.r, self.plant = r, plant

    # ------------------------------------------------------------------ world
    def draw_world(self, rng, B, knows=None, wrong=None):
        """Type beliefs q (B, G, M). knows (B, G) bool and wrong (B, G) int can be imposed."""
        G, M = self.G, self.M
        if knows is None:
            knows = rng.random((B, G)) < self.k
        if wrong is None:
            trap = rng.random((B, G)) < self.gamma
            other = rng.integers(1, M, (B, G))
            wrong = np.where(trap, 1, other)
        q = np.empty((B, G, M))
        for g in range(G):
            qk = np.full((B, M), self.eps / M); qk[:, 0] += 1 - self.eps
            qw = np.full((B, M), (1 - self.c[g]) / M); qw[np.arange(B), wrong[:, g]] += self.c[g]
            q[:, g] = np.where(knows[:, g, None], qk, qw)
        return q, knows, wrong

    # ------------------------------------------------------------------ dynamics
    def _decode(self, rng, pi, prev):
        if self.tau == 0:
            m = pi.max(-1, keepdims=True)
            top = pi >= m - 1e-12
            choice = np.argmax(top, -1)                       # lowest index among ties
            if prev is not None:                              # ties keep the previous answer
                keep = np.take_along_axis(top, prev[..., None], -1)[..., 0]
                choice = np.where(keep, prev, choice)
            return choice
        p = pi ** (1.0 / self.tau); p /= p.sum(-1, keepdims=True)
        u = rng.random(p.shape[:-1] + (1,))
        return (p.cumsum(-1) < u).sum(-1).clip(0, self.M - 1)

    def run(self, rng, B=1, q=None, **world):
        N, M, T = self.N, self.M, self.T
        if q is None:
            q, knows, wrong = self.draw_world(rng, B, **world)
        B = q.shape[0]
        L = np.log(q[:, self.types])                          # B, N, M
        S = L.copy()
        pi = q[:, self.types].copy()
        ans = [self._decode(rng, pi, None)]
        conf = [np.take_along_axis(pi, ans[0][..., None], -1)[..., 0]]
        beliefs = [pi.copy()]
        same = self.types[:, None] == self.types[None, :]
        for t in range(1, T + 1):
            prev = ans[-1]
            onehot = np.eye(M)[prev]                          # B, N, M
            # value of each sender's vote
            rho_hat = self.psi * self.rho[self.types][None, :] + (1 - self.psi) * conf[-1]
            ell = vote_value(rho_hat, M)                      # B, N
            if t >= 2 and self.r != 1.0:                      # replays: sender repeats its previous answer
                ell = ell * np.where(ans[-1] == ans[-2], self.r, 1.0)
            E = np.zeros((B, N, M))
            for i in range(N):
                for h in range(self.G):
                    senders = np.nonzero((self.adj[i] > 0) & (self.types == h))[0]
                    if len(senders) == 0:
                        continue
                    w = self.w_same if h == self.types[i] else self.w_other
                    cnt = onehot[:, senders].sum(1)                               # B, M
                    lsum = (onehot[:, senders] * ell[:, senders, None]).sum(1)    # B, M
                    lbar = np.where(cnt > 0, lsum / np.maximum(cnt, 1), 0.0)
                    mult = np.where(cnt > 0, 1 + self.w_dup * (cnt - 1), 0.0)
                    contrib = w * lbar * mult
                    if t >= 2 and self.omega != 1.0:
                        echo = np.eye(M)[ans[-2][:, i]]                           # B, M
                        contrib = contrib * np.where(echo > 0, self.omega, 1.0)
                    E[:, i] += contrib
            if self.plant is not None and self.plant[1] == t:
                E[:, self.plant[0], self.plant[2]] += self.plant[3]
            S = L + self.delta * (S - L) + E
            P = np.exp(S - S.max(-1, keepdims=True)); P /= P.sum(-1, keepdims=True)
            if self.alpha > 0:
                deg = np.maximum(self.adj.sum(1), 1)
                share = np.einsum("ij,bjm->bim", self.adj, onehot) / deg[None, :, None]
                P = (1 - self.alpha) * P + self.alpha * share
            pi = P
            a = self._decode(rng, pi, prev)
            ans.append(a); beliefs.append(pi.copy())
            conf.append(np.take_along_axis(pi, a[..., None], -1)[..., 0])
        self.q = q
        return np.array(ans).transpose(1, 0, 2), np.array(conf).transpose(1, 0, 2), np.array(beliefs).transpose(1, 0, 2, 3)


def classify(ans):
    """Final state of each task from answers (B, T+1, N): correct/wrong consensus, disagreement, 2-cycle, other."""
    last, prev, prev2 = ans[:, -1], ans[:, -2], ans[:, -3]
    fixed = (last == prev).all(1) & (prev == prev2).all(1)
    cyc = (last == prev2).all(1) & ~(last == prev).all(1)
    cons = (last == last[:, :1]).all(1)
    out = np.full(len(ans), "moving", dtype=object)
    out[fixed & cons & (last[:, 0] == 0)] = "correct consensus"
    out[fixed & cons & (last[:, 0] != 0)] = "wrong consensus"
    out[fixed & ~cons] = "stable disagreement"
    out[cyc] = "2-cycle"
    return out


# ---------------------------------------------------------------------- three agents, two types, complete graph
def margins(eps, c, M):
    """Prior log-margin of an agent's own answer over a different answer it has been told."""
    m_know = np.log((1 - eps + eps / M) / (eps / M))
    m_wrong = np.log((c + (1 - c) / M) / ((1 - c) / M))
    return m_know, m_wrong


def switch_round(margin, pull, r=1.0):
    """First round t >= 1 at which margin - pull * (1 + r (t - 1)) < 0 (inf if never)."""
    if pull <= 0:
        return np.inf
    if pull > margin:
        return 1.0
    if r <= 0:
        return np.inf
    return np.floor((margin - pull) / (r * pull)) + 2


def three_agent_outcome(mA, mB, ellA, ellB, w_same=0.0, w_other=1.0, w_dup=0.0, r=1.0):
    """Two type-A agents (same initial answer aA) and one type-B agent (answer aB != aA), complete graph,
    tau = 0, delta = 1, alpha = 0, psi = 1. Returns (winner, round): winner 'A', 'B' or 'swap'."""
    tA = switch_round(mA, w_other * ellB - w_same * ellA, r)   # A agents yield to B
    tB = switch_round(mB, w_other * ellA * (1 + w_dup), r)     # B yields to the two A agents
    if tA == np.inf and tB == np.inf:
        return "disagree", np.inf
    if tA < tB:
        return "B", tA
    if tB < tA:
        return "A", tB
    return "swap", tA


def three_agent_p_correct(kA, kB, cA, cB, eps, M, gamma, ellA, ellB, **w):
    """Probability that the three-agent swarm ends in correct consensus (tau = 0)."""
    kn, wrA = margins(eps, cA, M); knB, wrB = margins(eps, cB, M)
    p = kA * kB
    win, _ = three_agent_outcome(kn, wrB, ellA, ellB, **w)      # A right, B wrong
    p += kA * (1 - kB) * (win == "A")
    win, _ = three_agent_outcome(wrA, knB, ellA, ellB, **w)     # A wrong, B right
    p += (1 - kA) * kB * (win == "B")
    return p
