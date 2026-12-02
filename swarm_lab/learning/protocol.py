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

PROMPT_VERSION = "ls-1"          # set from learning.yaml (prompt_version) by scripts/learning.py
VERSIONS = ("ls-1", "ls-2", "ls-3", "ls-4")  # ls-2 (adopted 28 Nov 2026): revised wording of section 6.7
# ls-3 (drafted 29 Nov 2026, SM): every answer comes with the one clue that is its main reason, shown in full next to
# the answer; any clue in the record may justify (shared ones too), from round 0; the last two rounds are shown.
# ls-4 (30 Nov 2026, SM): same rules, but the clue is the one that best shows why a neighbour's DIFFERENT answer
# is wrong (fallback when no neighbour differs, as at round 0: the clue most useful to the neighbours).
JUSTIFIED = ("ls-3", "ls-4")      # versions with one clue per answer, from round 0, last two rounds shown


def set_version(v):
    global PROMPT_VERSION
    if v not in VERSIONS:
        raise ValueError(f"unknown prompt version {v!r}; known: {VERSIONS}")
    PROMPT_VERSION = v
    mA.JUSTIFY = v in JUSTIFIED                  # the ls-3 rules: one justifying clue with every answer

_SEE = {
    "full": ("your answer, your confidence (the probability you give to your answer, rounded to the nearest 5%), "
             "and the full text of any clues you cite"),
    "answers": ("your answer and your confidence (the probability you give to your answer, rounded to the nearest "
                "5%). They do not see the clues you cite"),
    "evidence": "the full text of any clues you cite. They do not see your answer or your confidence",
}


_SEE2 = {
    "full": ("your answer, your confidence (the probability you give to your answer, rounded to the nearest 5%), "
             "and the full text of any clues you share"),
    "answers": ("your answer and your confidence (the probability you give to your answer, rounded to the nearest "
                "5%). They do not see the clues you share"),
    "evidence": "the full text of any clues you share. They do not see your answer or your confidence",
}
_SEND2 = {
    "full": "their answer, their confidence, and the clues they decide to share",
    "answers": "their answer and their confidence",
    "evidence": "the clues they decide to share",
}


def system_text_ls2(arm, K, M=mA.M_CITE):
    return (
        "You are one of several agents working on the same problem over several rounds. Every agent's goal is to "
        "give the answer it believes is correct.\n\n"
        "How the exercise works:\n"
        f"- There are {K} candidates and exactly one of them is the correct answer.\n"
        "- All clues are true statements of two kinds. A witness statement reports what a witness said and how often "
        "that witness is right; the witness can be mistaken. A verified record is always correct and rules out one "
        "candidate.\n"
        "- Each agent is connected to a few other agents, its neighbours. You are told nothing about your neighbours "
        f"except the messages they send after each round: {_SEND2[arm]}.\n"
        "- Every agent holds the same shared clues from the start. Each agent may also hold clues of its own, which "
        "no other agent sees unless that agent shares them. A clue shared by a neighbour enters your record, and you "
        "may share it in turn. You do not know which clues other agents hold.\n"
        "- At every round, every agent gives a probability for each candidate and states an answer, and, from round "
        + (f"1 on, may share up to {M} clues from its record by citing their identifiers (or none).\n" if M != 1 else
           "1 on, may share one clue from its record by citing its identifier (or none).\n")
        + f"- After each round your neighbours see {_SEE2[arm]}. You see the same about your neighbours.\n"
        "- At each round, decide on the basis of your own reasoning, the clues in your record, and the messages your "
        "neighbours sent at earlier rounds.\n"
        "- Reply with one JSON object and nothing else.")


LS3_HISTORY = 2                     # rounds of messages shown under ls-3


def system_text_ls3(K):
    return (
        "You are one of several agents working on the same problem over several rounds. Every agent's goal is to "
        "give the answer it believes is correct.\n\n"
        "How the exercise works:\n"
        f"- There are {K} candidates and exactly one of them is the correct answer.\n"
        "- All clues are true statements of two kinds. A witness statement reports what a witness said and how often "
        "that witness is right; the witness can be mistaken. A verified record is always correct and rules out one "
        "candidate.\n"
        "- Each agent is connected to a few other agents, its neighbours. You are told nothing about your neighbours "
        "except the messages they send after each round: their answer, their confidence, and the clue that justifies "
        "their answer.\n"
        "- Every agent holds the same shared clues from the start. Each agent may also hold clues of its own, which "
        "no other agent sees unless that agent gives them. You do not know which clues other agents hold. A clue "
        "given by a neighbour enters your record, and you may use it to justify your own answers.\n"
        "- At every round, every agent gives a probability for each candidate, states an answer, and gives the one "
        "clue from its record that is the main reason for that answer. If a neighbour's clue made it change or "
        "confirm its answer, that is the clue it gives. Every agent knows that each answer comes with the clue its "
        "sender judges best justifies it.\n"
        "- After each round your neighbours see your answer, your confidence (the probability you give to your "
        "answer, rounded to the nearest 5%), and the full text of your justifying clue. You see the same about your "
        "neighbours.\n"
        f"- You are shown your neighbours' messages and your own from the last {LS3_HISTORY} rounds. Every clue you "
        "have received stays in your record.\n"
        "- At each round, decide on the basis of your own reasoning, the clues in your record, and your neighbours' "
        "messages.\n"
        "- Reply with one JSON object and nothing else.")


def system_text_ls4(K):
    s = system_text_ls3(K)
    old1 = ("their answer, their confidence, and the clue that justifies their answer.")
    new1 = ("their answer, their confidence, and one clue.")
    old2 = ("- At every round, every agent gives a probability for each candidate, states an answer, and gives the one "
            "clue from its record that is the main reason for that answer. If a neighbour's clue made it change or "
            "confirm its answer, that is the clue it gives. Every agent knows that each answer comes with the clue its "
            "sender judges best justifies it.\n")
    new2 = ("- At every round, every agent gives a probability for each candidate, states an answer, and gives one clue "
            "from its record: the clue that best shows why a neighbour's different answer is wrong. If no neighbour "
            "gave a different answer (as at round 0), it gives the clue it judges most useful to its neighbours for "
            "finding the correct answer.\n"
            "- Every agent knows that each clue it receives is meant to show why a different answer is wrong, not to "
            "argue for the sender's own answer.\n")
    old4 = "and you may use it to justify your own answers."
    new4 = "and you may give it in turn."
    assert old4 in s
    s = s.replace(old4, new4)
    old3 = "and the full text of your justifying clue."
    new3 = "and the full text of your clue."
    for o, n in ((old1, new1), (old2, new2), (old3, new3)):
        assert o in s, o[:60]
        s = s.replace(o, n)
    return s


def _render_ls3(problem, view):
    K, t = problem.K, view["t"]
    if any(m.get("a") is None for h in view["nbrs"] for m in h[:t]):
        raise ValueError("ls-3 has no display that hides neighbours' answers (evidence-only views cannot be rendered)")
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
    lines.append("Clues you received from neighbours:" if rel else "Clues you received from neighbours: none yet.")
    lines += [f"  [{c}] (from Neighbour {k}, round {s}) {problem.clues[c].text}" for s, k, c in rel]

    def msg(m, s, who):
        head = f"{who}round {s}: answer {cands[m['a']]}, confidence {int(round(100 * m['kappa']))}%."
        cs = m.get("cites") or []
        if not cs:
            return head + " No justifying clue."
        c = cs[0]
        lab = "Justifying clue" if PROMPT_VERSION == "ls-3" else "Clue against a different answer"
        return head + f" {lab} [{c}]: {problem.clues[c].text}"
    first = max(0, t - LS3_HISTORY)
    if t >= 1:
        lines.append("")
        lines.append(f"Messages from your neighbours (last {min(t, LS3_HISTORY)} round{'s' if min(t, LS3_HISTORY) > 1 else ''}):")
        for k, hist in enumerate(view["nbrs"], start=1):
            for s in range(first, t):
                lines.append("  " + msg(hist[s], s, f"Neighbour {k}, "))
        lines.append("")
        lines.append("Your own messages:")
        for s in range(first, t):
            lines.append("  " + msg(view["me"][s], s, "R" if False else "").replace("round", "Round", 1))
    lines.append("")
    lines.append(f"This is round {t}." + (" You have not received any messages yet." if t == 0 else ""))
    ex = {c: round(1 / K, 2) for c in cands}
    fmt = {"probabilities": ex, "answer": cands[0], "clue": "ID01"}
    lines.append("Reply with a JSON object of this form (the numbers, names and identifier are placeholders): "
                 + json.dumps(fmt))
    if PROMPT_VERSION == "ls-3":
        what = "the one clue from your record that is the main reason for your answer."
    else:
        what = ("the one clue from your record that best shows why a neighbour's different answer is wrong (if no "
                "neighbour gave a different answer, the clue most useful to your neighbours).")
    lines.append("\"probabilities\" gives your probability for every candidate (they should sum to 1); \"answer\" "
                 "is one candidate name; \"clue\" is the identifier of " + what)
    sysm = system_text_ls3(K) if PROMPT_VERSION == "ls-3" else system_text_ls4(K)
    return [{"role": "system", "content": sysm}, {"role": "user", "content": "\n".join(lines)}]


def system_text(arm, K, M=mA.M_CITE):
    if PROMPT_VERSION == "ls-3":
        return system_text_ls3(K)
    if PROMPT_VERSION == "ls-4":
        return system_text_ls4(K)
    if PROMPT_VERSION == "ls-2":
        return system_text_ls2(arm, K, M)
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
        + (f"on, may cite up to {M} clues from its record by their identifiers. " if M != 1 else
           "on, may cite one clue from its record by its identifier. ")
        + "Only clues in your record can be cited.\n"
        f"- After each round your neighbours see {_SEE[arm]}. You see the same about your neighbours.\n"
        "- Cited clues are shown with their exact text. No other message passes between agents.\n\n"
        "Reply with one JSON object and nothing else.")


def _fmt_cites(ids):
    return ", ".join(ids) if ids else "none"


def render(problem, view) -> list:
    if PROMPT_VERSION in JUSTIFIED:
        return _render_ls3(problem, view)
    K, t, arm = problem.K, view["t"], view["arm"]
    M = int(view.get("M", mA.M_CITE))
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
        lines.append("This is round 0. No clues are " + ("shared" if PROMPT_VERSION == "ls-2" else "cited")
                     + " at round 0.")
        fmt = {"probabilities": ex, "answer": cands[0]}
    else:
        lines.append(f"This is round {t}.")
        fmt = {"probabilities": ex, "answer": cands[0], "cite": ["ID01"]}
    lines.append("Reply with a JSON object of this form (the numbers and names are placeholders): "
                 + json.dumps(fmt))
    lines.append("\"probabilities\" gives your probability for every candidate (they should sum to 1); \"answer\" "
                 "is one candidate name" + (("; \"cite\" lists the identifiers of the 0 to 3 clues from your record that you "
                                   "share." if PROMPT_VERSION == "ls-2" else
                                   "; \"cite\" lists 0 to 3 clue identifiers from your record.") if t else "."))
    if M != mA.M_CITE:                                  # a cell with another citation limit says so exactly
        lines[-1] = (lines[-1].replace("the identifiers of the 0 to 3 clues from your record that you share",
                                       "the identifier of the one clue from your record that you share, or nothing")
                     .replace("0 to 3 clue identifiers", "at most one clue identifier") if M == 1
                     else lines[-1].replace("0 to 3", f"0 to {M}"))
    return [{"role": "system", "content": system_text(arm, K, M)}, {"role": "user", "content": "\n".join(lines)}]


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
    cites = obj.get("clue", obj.get("cite", obj.get("cites", []))) or []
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
        if (PROMPT_VERSION in JUSTIFIED and out["report"] is not None and out["a"] is not None
                and not any(c in view["record"] for c in out["cites"])):
            # ls-3: an answer must come with one clue from the record; one retry, as for an unreadable reply
            msgs2 = msgs + [{"role": "assistant", "content": reply.text or ""},
                            {"role": "user", "content": "Your reply must give, as \"clue\", the identifier of one "
                                                        "clue from your record, as described above. Reply with the "
                                                        "JSON object only, in the form given above."}]
            reply2 = self.client.generate(msgs2, temperature=self.temperature, max_tokens=self.max_tokens,
                                          tag=tag + ":clue")
            out2 = parse(problem, reply2.text)
            if out2["report"] is not None and out2["a"] is not None and any(c in view["record"] for c in out2["cites"]):
                reply, out = reply2, out2
            out["retried_clue"] = True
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
        if PROMPT_VERSION in JUSTIFIED:
            obj["clue"] = d.cites[0] if d.cites else ""
        elif view["t"] >= 1:
            obj["cite"] = d.cites
        out = parse(problem, json.dumps(obj))
        out["raw"] = json.dumps(obj)
        out["belief"] = [float(x) for x in d.belief]
        return out
