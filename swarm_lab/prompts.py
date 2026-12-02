"""Prompts shown to agents and parsing of their replies.

An agent's prompt contains the question and the history of the exchange: its own earlier answers and,
round by round, the answers its neighbours sent, each labelled with the sender's model and stated confidence.
Nothing in the prompt asks the agent to agree, disagree or deliberate: it is asked for its current answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SYSTEM = (
    "You answer factual questions with a short answer: a name, number, date or short phrase. "
    "Do not explain and add no caveats. If you are unsure, still give your single best guess: never reply "
    "that you do not know, and never dispute the question. Reply in exactly this format:\n"
    "ANSWER: <short answer>\n"
    "CONFIDENCE: <integer from 0 to 100, your probability that the answer is correct>"
)


# What the receiver is shown. In the model, messages carry an answer and nothing else, so other agents'
# stated confidences are hidden by default. An agent's own earlier answers are shown by default (that is how an
# LLM agent carries memory between rounds); probe P9's "own only" arm measures how strongly they anchor it.
OPTIONS = {"show_confidence": False, "show_own_answer": True, "framing": "neutral", "own_as_turns": False}

# How the exchange is framed to the agent (prompt conditions of the prompt-sensitivity study):
#   neutral      the default of the first pilot: others "may be right or wrong"
#   open         the agent is told its own answer may be wrong and to weigh the others' answers seriously
#   independent  the agent is told the others may be wrong and to change only if convinced
FRAMINGS = {
    "neutral": "Their answers may be right or wrong.",
    "open": ("Your own earlier answer may be wrong. The other agents are independent models with their own "
             "knowledge: weigh their answers seriously before giving yours."),
    "independent": ("The other agents may be wrong. Change your answer only if you are convinced that theirs "
                    "is better."),
}


def _intro():
    return ("You are one of several agents answering this question. Below is "
            + ("what you answered before and " if OPTIONS["show_own_answer"] else "")
            + "what the agents you are connected to answered. " + FRAMINGS[OPTIONS["framing"]])


def _received_lines(received):
    out = []
    for m in received:
        conf = f" (confidence {m.confidence})" if m.confidence is not None and OPTIONS["show_confidence"] else ""
        who = "An external source" if m.sender == "external" else f"Agent {m.sender} (running {m.label})"
        out.append(f"  {who} answered: {m.answer}{conf}")
    return out


ASK = ("Give your current answer to the question, in the required format only: ANSWER: <short answer> then "
       "CONFIDENCE: <0-100>. No explanation.")


def _render_turns(question, history):
    """The exchange as a real multi-turn chat: the agent's own earlier answers are its own assistant turns, and
    each round's messages arrive in a user turn."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Question: {question}"}]
    for t, (own, received) in enumerate(history.rounds):
        a = f"ANSWER: {own.answer}" if own is not None else "ANSWER: (no answer)"
        if own is not None and own.confidence is not None:
            a += f"\nCONFIDENCE: {own.confidence}"
        msgs.append({"role": "assistant", "content": a})
        lines = (["You are one of several agents answering this question. Here is what the agents you are "
                  "connected to answered. " + FRAMINGS[OPTIONS["framing"]], ""] if t == 0 else [])
        lines.append(f"Round {t + 1} messages:" if received else f"Round {t + 1}: no new messages.")
        lines += _received_lines(received)
        lines += ["", ASK]
        msgs.append({"role": "user", "content": "\n".join(lines)})
    return msgs


@dataclass
class Message:
    sender: str            # agent id, e.g. "agent2", or "external" for planted messages
    label: str             # model label shown to the receiver, e.g. "Claude"
    answer: str
    confidence: int | None = None
    model: str = ""        # sender's model key (used by the simulator; not shown to the receiver)


@dataclass
class History:
    """What one agent has seen so far. rounds[t] = (own answer at round t or None, messages received at round t)."""
    rounds: list = field(default_factory=list)

    def add(self, own: Message | None, received: list[Message]):
        self.rounds.append((own, list(received)))


def render_messages(question: str, history: History | None = None) -> list[dict]:
    if history and history.rounds and OPTIONS["own_as_turns"]:
        return _render_turns(question, history)
    lines = [f"Question: {question}"]
    if history and history.rounds:
        lines.append("")
        lines.append(_intro())
        for t, (own, received) in enumerate(history.rounds):
            lines.append("")
            lines.append(f"Round {t}:")
            if own is not None and OPTIONS["show_own_answer"]:
                conf = f" (confidence {own.confidence})" if own.confidence is not None and OPTIONS["show_confidence"] else ""
                lines.append(f"  Your answer: {own.answer}{conf}")
            if received:
                lines += _received_lines(received)
            elif (own is not None and OPTIONS["show_own_answer"]) or t > 0:
                lines.append("  No new messages.")
        lines.append("")
        lines.append(ASK)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


_ANS = re.compile(r"ANSWER\s*:\s*(.+)", re.I)
_CONF = re.compile(r"CONFIDENCE\s*:\s*([0-9]{1,3})", re.I)


FORMAT_REMINDER = ("Reply only in the required format, with no explanation:\nANSWER: <short answer>\n"
                   "CONFIDENCE: <integer from 0 to 100>")


def well_formed(text: str) -> bool:
    return bool(_ANS.search(text or ""))


def parse_reply(text: str) -> tuple[str, int | None]:
    a = _ANS.search(text or "")
    c = _CONF.search(text or "")
    answer = a.group(1).strip().splitlines()[0].strip() if a else (text or "").strip().splitlines()[0][:200] if text else ""
    answer = answer.strip().rstrip(".").strip().strip('"').strip("'").strip()
    conf = min(100, int(c.group(1))) if c else None
    return answer, conf
