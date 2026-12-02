"""Model B: what an LLM agent is shown and how its reply is read (specification, section 6).

render(problem, view)  -> chat messages for one agent at one round (sections 6.3 and 6.5)
parse(problem, text)   -> report, answer, citations (structured JSON reply)
LLMAgent               -> calls a swarm_lab client (temperature fixed in learning.yaml)
DryRunAgent            -> answers through the same text interface, but decides by Model A (for dry runs and
                          parameter-recovery tests at no cost)

The instruction is neutral: the goal is to give the answer the agent believes is correct; nothing is said about
agreeing, disagreeing or citing.
"""
from __future__ import annotations

import json
import re

import numpy as np

from . import model as mA

PROMPT_VERSION = "ls-1"

_SEE = {
    "full": ("your answer, your confidence (the probability you give to your answer, rounded to the nearest 5%), "
             "and the full text of any clues you cite"),
    "answers": ("your answer and your confidence (the probability you give to your answer, rounded to the nearest "
                "5%). They do not see the clues you cite"),
    "evidence": "the full text of any clues you cite. They do not see your answer or your confidence",
}


def system_text(arm, K, M=mA.M_CITE):
    return (
        "You are one of several agents working on the same problem over several rounds. Your goal is to give the "
        "answer you believe is correct.\n\n"
        "How the exercise works:\n"
        f"- There are {K} candidates and exactly one of them is the correct answer.\n"
        "- Every agent holds the same shared clues. Each agent may also hold clues of its own, which no other agent "
        "sees unless that agent cites them. You do not know which clues other agents hold.\n"
        "- Each agent is connected to a few other agents, its neighbours. You are told nothing about them except "
        "their messages.\n"
        "- At every round, every agent reports a probability for each candidate, states an answer, and, from round 1 "
        f"on, may cite up to {M} clues from its record by their identifiers. Only clues in your record can be cited.\n"
        f"- After each round your neighbours see {_SEE[arm]}. You see the same about your neighbours.\n"
        "- Cited clues are shown with their exact text. No other message passes between agents.\n\n"
        "Reply with one JSON object and nothing else.")


def _fmt_cites(ids):
    return ", ".join(ids) if ids else "none"


def render(problem, view) -> list:
    K, t, arm = problem.K, view["t"], view["arm"]
    cands = problem.candidates
    lines = [problem.scenario, "", "Candidates: " + ", ".join(cands) + ".", ""]
    rec = view["record"]
    shared = [c for c, o in rec.items() if o[0] == "shared"]
    own = [c for c, o in rec.items() if o[0] == "own"]
    rel = sorted([(o[1], o[2], c) for c, o in rec.items() if o[0] == "relayed"])
    lines.append("Your record of clues:")
    lines.append("Shared clues (held by every agent):")
    lines += [f"  [{c}] {problem.clues[c].text}" for c in shared]
    lines.append("Your own clues:" if own else "Your own clues: none.")
    lines += [f"  [{c}] {problem.clues[c].text}" for c in own]
    if rel:
        lines.append("Clues you received from neighbours:")
        lines += [f"  [{c}] (cited by Neighbour {k} at round {s}) {problem.clues[c].text}" for s, k, c in rel]
    if t >= 1:
        lines.append("")
        lines.append("Messages from your neighbours at earlier rounds:")
        for k, hist in enumerate(view["nbrs"], start=1):
            lines.append(f"Neighbour {k}:")
            for s, m in enumerate(hist):
                parts = []
                if m.get("a") is not None:
                    parts.append(f"answer {cands[m['a']]}, confidence {int(round(100 * m['kappa']))}%")
                if m.get("cites") is not None:
                    parts.append(f"cited {_fmt_cites(m['cites'])}")
                lines.append(f"  round {s}: " + "; ".join(parts))
        lines.append("")
        lines.append("Your own earlier messages:")
        for s, m in enumerate(view["me"]):
            lines.append(f"  round {s}: answer {cands[m['a']]}, confidence {int(round(100 * m['kappa']))}%, "
                         f"cited {_fmt_cites(m['cites'])}")
    lines.append("")
    ex = {c: round(1 / K, 2) for c in cands}
    if t == 0:
        lines.append(f"This is round 0. No clues are cited at round 0.")
        fmt = {"probabilities": ex, "answer": cands[0]}
    else:
        lines.append(f"This is round {t}.")
        fmt = {"probabilities": ex, "answer": cands[0], "cite": ["ID01"]}
    lines.append("Reply with a JSON object of this form (the numbers and names are placeholders): "
                 + json.dumps(fmt))
    lines.append("\"probabilities\" gives your probability for every candidate (they should sum to 1); \"answer\" "
                 "is one candidate name" + ("; \"cite\" lists 0 to 3 clue identifiers from your record." if t else "."))
    return [{"role": "system", "content": system_text(arm, K)}, {"role": "user", "content": "\n".join(lines)}]


_JSON = re.compile(r"\{.*\}", re.S)


def _match_name(s, cands):
    if s is None:
        return None
    s = str(s).strip().strip(".").lower()
    for i, c in enumerate(cands):
        if s == c.lower():
            return i
    hits = [i for i, c in enumerate(cands) if c.lower() in s]
    return hits[0] if len(hits) == 1 else None


def parse(problem, text):
    """Returns dict(report, a, cites, status). status 'ok' or a list of problems found; report floored."""
    cands, K = problem.candidates, problem.K
    issues = []
    m = _JSON.search(text or "")
    obj = None
    if m:
        s = m.group(0)
        for cand in (s, s[: s.rfind("}") + 1]):
            try:
                obj = json.loads(cand)
                break
            except Exception:
                continue
    if not isinstance(obj, dict):
        return dict(report=None, a=None, cites=[], status=["no_json"])
    pr = obj.get("probabilities", obj.get("probs"))
    p = np.zeros(K)
    if isinstance(pr, dict):
        for kname, v in pr.items():
            i = _match_name(kname, cands)
            try:
                v = float(str(v).strip().rstrip("%"))
            except Exception:
                v = None
            if i is not None and v is not None and v >= 0:
                p[i] = v
    elif isinstance(pr, list) and len(pr) == K:
        try:
            p = np.array([float(v) for v in pr])
        except Exception:
            p = np.zeros(K)
    if p.sum() <= 0:
        issues.append("no_probs")
        p = None
    else:
        if abs(p.sum() - 1) > 0.05 and abs(p.sum() - 100) > 5:
            issues.append("probs_not_normalised")
        p = mA.floor_norm(p / p.sum())
    a = _match_name(obj.get("answer"), cands)
    if a is None:
        issues.append("bad_answer")
        if p is not None:
            a = int(np.argmax(p))
    cites = obj.get("cite", obj.get("cites", [])) or []
    if isinstance(cites, str):
        cites = re.findall(r"[A-Z0-9]{4}", cites.upper())
    cites = [str(c).strip().strip("[]").upper() for c in cites if c is not None]
    return dict(report=p, a=a, cites=cites, status="ok" if not issues else issues)


class LLMAgent:
    """An agent of Model B backed by a swarm_lab client."""

    def __init__(self, client, temperature=0.7, max_tokens=500):
        self.client, self.temperature, self.max_tokens = client, temperature, max_tokens

    def __call__(self, problem, view, tag=""):
        msgs = render(problem, view)
        reply = self.client.generate(msgs, temperature=self.temperature, max_tokens=self.max_tokens, tag=tag)
        out = parse(problem, reply.text)
        if out["status"] != "ok" and (out["report"] is None or out["a"] is None):
            msgs2 = msgs + [{"role": "assistant", "content": reply.text or ""},
                            {"role": "user", "content": "Your reply could not be read. Reply with the JSON object "
                                                        "only, in the form given above."}]
            reply = self.client.generate(msgs2, temperature=self.temperature, max_tokens=self.max_tokens,
                                         tag=tag + ":retry")
            out = parse(problem, reply.text)
            out["retried"] = True
        out["raw"] = reply.text
        return out


class DryRunAgent:
    """Decides by Model A with given parameters, then answers through the text interface (JSON), so that the whole
    pipeline (render, parse, protocol, logging, estimation) is exercised. The reported probabilities are Model A's
    Dirichlet report; the answer and citations are Model A's logit choice."""

    def __init__(self, params: mA.Params, seed=0):
        self.th = params
        self.rng = np.random.default_rng(seed)

    def __call__(self, problem, view, tag=""):
        render(problem, view)                               # exercised, not used
        d = mA.act(self.rng, problem, view, self.th)
        obj = {"probabilities": {c: round(float(v), 4) for c, v in zip(problem.candidates, d.report)},
               "answer": problem.candidates[d.a]}
        if view["t"] >= 1:
            obj["cite"] = d.cites
        out = parse(problem, json.dumps(obj))
        out["raw"] = json.dumps(obj)
        out["belief"] = [float(x) for x in d.belief]
        return out
