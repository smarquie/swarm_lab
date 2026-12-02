"""Simulated agents that follow the paper's bounded update exactly.

Used for dry runs: every script runs end to end with `--simulate`, at no cost, and the analysis can be checked
against known parameters. Answers are the strings "Option 0" ... "Option M-1"; the gold answer is "Option 0".
"""
from __future__ import annotations

import re
import threading

import numpy as np

from .clients import Client, Reply

_OPT = re.compile(r"Option\s+(\d+)")


class SimWorld:
    """Per-question beliefs of each model type, drawn as in the paper (knows / mistaken, shared trap)."""

    def __init__(self, models: list[str], M=6, k=None, c=None, eps=0.1, gamma=0.3, behaviour=None, seed=0):
        self.models, self.M, self.eps, self.gamma = models, M, eps, gamma
        self.k = k or {m: 0.5 for m in models}
        self.c = c or {m: 0.7 for m in models}
        self.beh = dict(w_same=0.6, w_other=0.9, w_dup=0.5, psi=0.6, alpha=0.1, r=0.6, delta=0.9)
        if behaviour:
            self.beh.update(behaviour)
        self.rng = np.random.default_rng(seed)
        self._q = {}

    def q(self, qid: str, model: str) -> np.ndarray:
        if qid not in self._q:
            M = self.M
            trap = int(self.rng.integers(1, M))
            beliefs = {}
            for m in self.models:
                if self.rng.random() < self.k[m]:
                    v = np.full(M, self.eps / M); v[0] += 1 - self.eps
                else:
                    y = trap if self.rng.random() < self.gamma else int(self.rng.integers(1, M))
                    v = np.full(M, (1 - self.c[m]) / M); v[y] += self.c[m]
                beliefs[m] = v
            self._q[qid] = beliefs
        return self._q[qid][model]

    def belief(self, qid: str, model: str, history: list) -> np.ndarray:
        """history: list of rounds; each round is a list of (sender_id, sender_model, option, confidence)."""
        b, M = self.beh, self.M
        L = np.log(self.q(qid, model)); S = L.copy()
        prev_by_sender = {}
        share = None
        for t, msgs in enumerate(history):
            E = np.zeros(M)
            by_type = {}
            for sid, smodel, opt, conf in msgs:
                rho = b["psi"] * self.k.get(smodel, 0.5) + (1 - b["psi"]) * (conf if conf is not None else 50) / 100
                rho = min(max(rho, 1e-6), 1 - 1e-6)
                ell = np.log(rho * (M - 1) / (1 - rho))
                if sid in prev_by_sender and prev_by_sender[sid] == opt and sid != "external":
                    ell *= b["r"]
                by_type.setdefault((smodel, opt), []).append(ell)
            for (smodel, opt), ells in by_type.items():
                w = b["w_same"] if smodel == model else b["w_other"]
                E[opt] += w * np.mean(ells) * (1 + b["w_dup"] * (len(ells) - 1))
            for sid, smodel, opt, conf in msgs:
                prev_by_sender[sid] = opt
            S = L + b["delta"] * (S - L) + E
            share = None
            if msgs:
                share = np.zeros(M)
                for _, _, opt, _ in msgs:
                    share[opt] += 1 / len(msgs)
        P = np.exp(S - S.max()); P /= P.sum()
        if share is not None and b["alpha"] > 0:
            P = (1 - b["alpha"]) * P + b["alpha"] * share
        return P


class SimulatedClient(Client):
    def __init__(self, name, cfg, ledger, world: SimWorld):
        super().__init__(name, dict(cfg, price_in=0.0, price_out=0.0, rpm=None), ledger)
        self.world = world
        self.rng = np.random.default_rng(sum(map(ord, name)))
        self._lock = threading.Lock()

    def _call(self, messages, temperature, max_tokens, logprobs, context):
        if context is None:                                   # judge requests
            content = messages[-1]["content"]
            if "Gold answer" in content:
                g = _OPT.search(content.split("Gold answer:")[1]); p = _OPT.search(content.split("Proposed answer:")[1])
                return Reply("YES" if g and p and g.group(1) == p.group(1) else "NO", usage={"in": 0, "out": 1})
            if "Answer A:" in content:
                a = _OPT.search(content.split("Answer A:")[1].split("Answer B:")[0]); b = _OPT.search(content.split("Answer B:")[1])
                return Reply("YES" if a and b and a.group(1) == b.group(1) else "NO", usage={"in": 0, "out": 1})
            if "An agent replied:" in content:                # extraction: keep the first clause
                t = content.split("An agent replied:")[1].split("\n\n")[0].strip()
                return Reply("ANSWER: " + (re.split(r"\.\.\.|\u2026|\?|\(|;|,", t)[0].strip() or "NONE"), usage={"in": 0, "out": 1})
            return Reply("0", usage={"in": 0, "out": 1})
        hist = []
        for msgs in context["history"]:
            hist.append([(m["sender"], m["model"], int(_OPT.search(m["answer"]).group(1)) if _OPT.search(m["answer"]) else 0,
                          m.get("confidence")) for m in msgs])
        P = self.world.belief(context["qid"], self.name, hist)
        if temperature <= 0:
            k = int(P.argmax())
        else:
            p = P ** (1 / temperature); p /= p.sum()
            with self._lock:
                k = int(self.rng.choice(len(p), p=p))
        return Reply(f"ANSWER: Option {k}\nCONFIDENCE: {int(round(100 * P[k]))}", usage={"in": 0, "out": 10})
