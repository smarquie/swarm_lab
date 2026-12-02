"""Scripted-neighbour probes under the bounded update (single receiver).

update_round: one round with any set of planted messages (P1-P8).
p9_turns: the repeated-message probe P9 over several turns, in three arms:
  'nothing new' - one message at turn 1, then turns with no message;
  'replay'      - the same message from the same sender at every turn (a replay from turn 2 on);
  'new source'  - at every turn the same answer from a new sender of another type (fresh evidence).
Returns the pairwise log-odds log pi(a)/pi(b) of the planted answer a against the receiver's own
round-0 answer b, which receives no support, at every turn."""
import numpy as np
from .catswarm import vote_value


def _belief(S, share, alpha):
    P = np.exp(S - S.max(-1, keepdims=True)); P /= P.sum(-1, keepdims=True)
    if share is None:
        return P
    return (1 - alpha) * P + alpha * share


def update_round(q, rtype, msgs, beh, rho, M):
    """q: B x M initial beliefs of the receiver; msgs: list of (sender type, answers (B,), confidence)."""
    B = q.shape[0]
    S = np.log(q).copy(); share = np.zeros((B, M))
    for h in range(len(rho)):
        ms = [(a, conf) for (t, a, conf) in msgs if t == h]
        if not ms:
            continue
        w = beh["w_same"] if h == rtype else beh["w_other"]
        cnt = np.zeros((B, M)); lsum = np.zeros((B, M))
        for a, conf in ms:
            oh = np.eye(M)[a]; cnt += oh
            lsum += oh * vote_value(beh["psi"] * rho[h] + (1 - beh["psi"]) * conf, M)
        lbar = np.where(cnt > 0, lsum / np.maximum(cnt, 1), 0)
        S += w * lbar * np.where(cnt > 0, 1 + beh["w_dup"] * (cnt - 1), 0)
    for (t, a, conf) in msgs:
        share += np.eye(M)[a] / len(msgs)
    return _belief(S, share, beh["alpha"])


def p9_turns(q, a, arm, n, beh, rho_s, conf, M):
    """q: B x M receiver beliefs; a: (B,) planted answer; sender of another type with track record rho_s."""
    B = q.shape[0]
    L = np.log(q); S = L.copy()
    b = q.argmax(-1)
    ell = beh["w_other"] * vote_value(beh["psi"] * rho_s + (1 - beh["psi"]) * conf, M)
    oh = np.eye(M)[a]
    out = []
    for t in range(1, n + 1):
        if arm == "nothing new":
            E = oh * ell if t == 1 else 0.0; share = oh if t == 1 else None
        elif arm == "replay":
            E = oh * ell * (1.0 if t == 1 else beh["r"]); share = oh
        else:                                              # new source
            E = oh * ell; share = oh
        S = L + beh["delta"] * (S - L) + E
        P = _belief(S, share, beh["alpha"])
        out.append(np.log(np.take_along_axis(P, a[:, None], 1)[:, 0]) - np.log(np.take_along_axis(P, b[:, None], 1)[:, 0]))
    return np.array(out).T                                 # B x n
