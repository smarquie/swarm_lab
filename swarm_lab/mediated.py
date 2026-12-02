"""The mediated protocol of the paper (Section 3): statements, referee panel, mediator, agent response.

One round t >= 1, for every agent i:
  1. each referee judges, for every pair of statements in i's neighbourhood (i and its neighbours), whether they
     give the same answer, and writes a short neutral account of why they agree or disagree;
  2. the mediator turns the judgements into the posterior over partitions (referee error rates alpha, beta)
     and the posterior probability that each answer is correct (credibility rho per model, M meanings);
  3. the agent sees its own previous statement, the displayed answers with their probabilities, the probability
     that the truth is none of them, and (arms B, C; E when ambiguous) the accounts. Nothing else.

Arms: B = one referee + its account; C = three referees + three accounts; D = three referees, no accounts;
E = three referees, accounts shown only when the display is ambiguous (top two probabilities within 0.15);
F = arm-F format (justifications written apart from the process), two-sided targeted syntheses shown only when the
agent's own answer is within 0.15 of its strongest rival; G = as F, with the syntheses shown on every display.
(Arm A, the unmediated protocol, is experiments.swarm.)

Measurement is separate from the mechanism: every statement is also mapped to a meaning cluster by the
session's MeaningIndex (the judge), which is used only for grading and analysis, never shown to agents.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .clients import CallRejected
from . import networks

# ------------------------------------------------------------------------------------------- prompts
AGENT_SYSTEM = (
    "You answer questions with a short answer: a name, number, date or short phrase. If you are unsure, still "
    "give your single best guess; never reply that you do not know. Reply in exactly this format:\n"
    "ANSWER: <short answer>\n"
    "CONFIDENCE: <integer from 0 to 100, your probability that the answer is correct>\n"
    "JUSTIFICATION: <one or two sentences on why, about the question itself, not about other agents or referees>")

ROUND0 = "Question: {q}"

ROUNDT = """Question: {q}

You are one of several agents answering this question. Your previous statement was:
  ANSWER: {own_answer}
  CONFIDENCE: {own_conf}
  JUSTIFICATION: {own_just}

Independent referees compared your answer with the answers of the agents you are connected to. Combining all
these answers with each model's measured accuracy gives the following probability that each answer is correct:
{groups}
{accounts}
Give your answer now. You may keep your answer, adopt one of the answers above, or give a different answer."""

REFEREE_SYSTEM = (
    "You are a referee. You compare answers that different agents gave to the same question. You never say which "
    "answer is correct, never rank the answers, never mention an answer that none of the agents gave, and never "
    "add facts of your own.")

REFEREE = """Question: {q}

Statements:
{statements}

Task 1. For every pair of statements, say whether their ANSWER lines give the SAME answer to the question
(the same meaning, even if worded differently) or DIFFERENT answers. Judge the ANSWER lines alone: do not use
the justifications for this task.
Task 2. In two to four sentences, explain why the statements agree or disagree, drawing only on their
justifications. Do not say or suggest which answer is correct.

Reply with JSON only, in this form:
{{"pairs": {{{pair_keys}}}, "account": "<your explanation>"}}"""

# Arm F (targeted accounts). The agent states an answer and a confidence; its justification is written in a
# separate call that sees only the question and the answer, so it cannot refer to the process. An agent that keeps
# its answer keeps its justification. Referees judge sameness from the ANSWER lines; when the agent's display is
# ambiguous they also write, for this agent, a synthesis weighing its own argument and its neighbours' arguments for
# and against its answer (two-sided: the agent's own justification is part of the input).
AGENT_SYSTEM_F = (
    "You answer questions with a short answer: a name, number, date or short phrase. If you are unsure, still "
    "give your single best guess; never reply that you do not know. Reply in exactly this format:\n"
    "ANSWER: <short answer>\n"
    "CONFIDENCE: <integer from 0 to 100, your probability that the answer is correct>")

ROUNDT_F = """Question: {q}

You are one of several agents answering this question. Your previous statement was:
  ANSWER: {own_answer}
  CONFIDENCE: {own_conf}
  JUSTIFICATION: {own_just}

Independent referees compared your answer with the answers of the agents you are connected to. Combining all
these answers with each model's measured accuracy gives the following probability that each answer is correct:
{groups}
{accounts}
Give your answer now. You may keep your answer, adopt one of the answers above, or give a different answer."""

JUSTIFY_SYSTEM = (
    "You give the argument for an answer to a question. Write one or two sentences on why this answer is correct "
    "and why other answers would be wrong, using facts about the question itself. Reply with the argument only.")

JUSTIFY = "Question: {q}\nAnswer: {a}"

REFEREE_JUDGE = """Question: {q}

Answers:
{answers}

For every pair of answers, say whether they give the SAME answer to the question (the same meaning, even if
worded differently) or DIFFERENT answers.

Reply with JSON only, in this form:
{{"pairs": {{{pair_keys}}}}}"""

REFEREE_ACCOUNT = """Question: {q}

The agent you are reporting to answered: {own}
Its argument: {own_just}

The agents connected to it made these statements:
{statements}

In two to four sentences, weigh the arguments for and against the answer "{own}": the agent's own argument and
those of the connected agents, whether they support it or another answer. Using only these justifications, say
which way the balance of arguments tips and why, or that it does not tip. Do not say or suggest which answer is
correct, do not add facts of your own, and do not mention how many agents agree, probabilities or referees.
Reply with the synthesis only."""

# Arm H (split cases). On a close call the agent receives two accounts instead of one synthesis: the case for its
# answer (from its own justification and those of the neighbours who share its answer) and the case against it
# (from the justifications of the neighbours who do not). Neither states a verdict. The case on the side the
# probabilities slightly favour comes first.
REFEREE_CASE = """Question: {q}

Answer under discussion: {own}

Justifications {whose}:
{statements}

In two or three sentences, state the strongest case {side} the answer "{own}", using only these justifications.
Use only what they state: add no fact, name, date, place or source that they do not contain. Do not weigh the
case against the other side, do not say or suggest which answer is correct, and do not mention how many agents
agree, probabilities or referees. Reply with the case only."""

_ANS = re.compile(r"ANSWER:\s*(.+)", re.I)
_CONF = re.compile(r"CONFIDENCE:\s*(\d+)", re.I)
_JUST = re.compile(r"JUSTIFICATION:\s*(.+)", re.I | re.S)


def parse_statement(text: str) -> dict:
    a, c, j = _ANS.search(text or ""), _CONF.search(text or ""), _JUST.search(text or "")
    ans = a.group(1).strip().splitlines()[0].strip().rstrip(".").strip('"').strip() if a else (text or "").strip()[:120]
    just = j.group(1).strip().replace("\n", " ")[:600] if j else ""
    return {"answer": ans, "confidence": min(100, int(c.group(1))) if c else None, "justification": just,
            "raw": text}


def render_round0(question):
    return [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": ROUND0.format(q=question)}]


def render_roundt(question, own, display, accounts):
    """display: list of (answer text, probability, is_own) and the probability of 'none of these'."""
    groups, none = display
    lines = []
    for text, p, is_own in groups:
        lines.append(f'  - "{text}"{" (your answer)" if is_own else ""}: {round(100 * p)}%')
    lines.append(f"  - none of these answers: {round(100 * none)}%")
    acc = ""
    if accounts:
        acc = "\nThe referees' accounts of the agreement and disagreement:\n" + "\n".join(
            f"  Referee {k + 1}: {a}" for k, a in enumerate(accounts)) + "\n"
    user = ROUNDT.format(q=question, own_answer=own["answer"],
                         own_conf=own["confidence"] if own["confidence"] is not None else "not stated",
                         own_just=own["justification"] or "(none)", groups="\n".join(lines), accounts=acc)
    return [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}]


def render_roundt_f(question, own, display, accounts):
    """Arm F: as render_roundt, with the targeted accounts and the answer-and-confidence format."""
    groups, none = display
    lines = [f'  - "{text}"{" (your answer)" if is_own else ""}: {round(100 * p)}%' for text, p, is_own in groups]
    lines.append(f"  - none of these answers: {round(100 * none)}%")
    acc = ""
    if accounts and isinstance(accounts[0], (list, tuple)):         # arm H: two labelled cases, ordered
        lead = {"ahead": "ahead of", "level": "level with", "behind": "behind"}[accounts[0][1]]
        acc = (f"\nThe probabilities are fairly close: your answer is {lead} the strongest alternative. Two referees "
               "summarised the arguments on each side:\n" +
               "\n".join(f"  The case {'FOR' if side == 'for' else 'AGAINST'} your answer: {text}"
                         for side, text in accounts[1:]) + "\n")
    elif accounts:
        acc = ("\nThe referees' syntheses of the arguments for and against your answer (yours and those of the "
               "agents you are connected to):\n" + "\n".join(f"  Referee {k + 1}: {a}" for k, a in enumerate(accounts)) + "\n")
    user = ROUNDT_F.format(q=question, own_answer=own["answer"],
                           own_conf=own["confidence"] if own["confidence"] is not None else "not stated",
                           own_just=own["justification"] or "(none)", groups="\n".join(lines), accounts=acc)
    return [{"role": "system", "content": AGENT_SYSTEM_F}, {"role": "user", "content": user}]


def render_justify(question, answer):
    return [{"role": "system", "content": JUSTIFY_SYSTEM}, {"role": "user", "content": JUSTIFY.format(q=question, a=answer)}]


def render_judge(question, statements):
    n = len(statements)
    ans = "\n".join(f"  {k + 1}. {s['answer']}" for k, s in enumerate(statements))
    keys = ", ".join(f'"{a + 1}-{b + 1}": "SAME or DIFFERENT"' for a in range(n) for b in range(a + 1, n))
    return [{"role": "system", "content": REFEREE_SYSTEM},
            {"role": "user", "content": REFEREE_JUDGE.format(q=question, answers=ans, pair_keys=keys)}]


def render_account(question, own, neighbours):
    st = "\n".join(f"  {k + 1}. ANSWER: {s['answer']}\n     JUSTIFICATION: {s['justification'] or '(none)'}"
                   for k, s in enumerate(neighbours))
    return [{"role": "system", "content": REFEREE_SYSTEM},
            {"role": "user", "content": REFEREE_ACCOUNT.format(q=question, own=own["answer"],
                                                               own_just=own["justification"] or "(none given)",
                                                               statements=st)}]


def render_case(question, side, own, statements):
    st = "\n".join(f"  {k + 1}. ANSWER: {x['answer']}\n     JUSTIFICATION: {x['justification'] or '(none)'}"
                   for k, x in enumerate(statements))
    whose = ("given for this answer" if side == "for" else "given by agents who hold other answers")
    return [{"role": "system", "content": REFEREE_SYSTEM},
            {"role": "user", "content": REFEREE_CASE.format(q=question, own=own["answer"], whose=whose,
                                                            statements=st, side=side)}]


def order_cases(p_own, p_rival, case_for, case_against):
    """The case on the side the probabilities favour comes first (the case for on an exact tie). The first item
    records where the agent's answer stands: ahead, level or behind."""
    standing = "ahead" if p_own > p_rival + 1e-9 else "level" if abs(p_own - p_rival) <= 1e-9 else "behind"
    cases = [("for", case_for), ("against", case_against)]
    return [("standing", standing)] + (cases if standing != "behind" else cases[::-1])


def render_referee(question, statements):
    n = len(statements)
    st = "\n".join(f"  {k + 1}. ANSWER: {s['answer']}\n     JUSTIFICATION: {s['justification'] or '(none)'}"
                   for k, s in enumerate(statements))
    keys = ", ".join(f'"{a + 1}-{b + 1}": "SAME or DIFFERENT"' for a in range(n) for b in range(a + 1, n))
    return [{"role": "system", "content": REFEREE_SYSTEM},
            {"role": "user", "content": REFEREE.format(q=question, statements=st, pair_keys=keys)}]


def _loads_tolerant(blob: str):
    """json.loads, then after repairing the usual slips of models: typographic quotes, single quotes,
    trailing commas, unescaped line breaks inside strings."""
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        pass
    t = (blob.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'"))
    t = re.sub(r",\s*([}\]])", r"\1", t)
    t = re.sub(r'"(?:[^"\\]|\\.)*"', lambda m: m.group(0).replace("\n", " "), t, flags=re.S)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(re.sub(r"'", '"', t))
    except json.JSONDecodeError:
        return None


def parse_referee(text: str, n: int):
    """Returns ({(j, k): 0/1}, account) or raises ValueError. A reply whose JSON does not parse even after
    repair is read field by field: each pair key followed by SAME or DIFFERENT, and the account string."""
    text = text or ""
    m = re.search(r"\{.*\}", text, re.S)
    d = _loads_tolerant(m.group(0)) if m else None
    if isinstance(d, dict) and isinstance(d.get("pairs"), dict):
        raw = {k: str(v) for k, v in d["pairs"].items()}
        account = str(d.get("account", "")).strip()
    else:
        raw = {f"{a}-{b}": v for a, b, v in
               re.findall(r"[\"']?(\d+)\s*-\s*(\d+)[\"']?\s*:\s*[\"']?\s*(SAME|DIFF\w*)", text, re.I)}
        am = re.search(r"[\"']account[\"']\s*:\s*[\"'](.*?)[\"']\s*[,}]?\s*$", m.group(0) if m else text,
                       re.S | re.I)
        account = am.group(1).strip() if am else ""
        if not raw:
            raise ValueError("no judgements in referee reply")
    pairs = {}
    for a in range(n):
        for b in range(a + 1, n):
            v = raw.get(f"{a + 1}-{b + 1}", "").strip().upper()
            if v.startswith("SAME"):
                pairs[(a, b)] = 1
            elif v.startswith("DIFF"):
                pairs[(a, b)] = 0
            else:
                raise ValueError(f"pair {a + 1}-{b + 1} not judged")
    return pairs, account


# ------------------------------------------------------------------------------------------- mediator
def partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in partitions(rest):
        for k in range(len(p)):
            yield p[:k] + [[first] + p[k]] + p[k + 1:]
        yield [[first]] + p


class Mediator:
    """Definitions 2-3 of the paper. rho: credibility per model; M: effective number of meanings; w: tempering
    of same-model statements of one meaning (0 = each model once); alpha, beta: error rates per referee."""

    def __init__(self, rho: dict, M: float, w: float = 0.0, alpha=None, beta=None):
        self.rho, self.M, self.w = rho, float(M), w
        self.alpha, self.beta = alpha or {}, beta or {}
        self._parts = {}

    def lam(self, model):
        r = self.rho[model]
        return r * (self.M - 1) / (1 - r)

    def posterior(self, P, models):
        """P: list of classes (lists of local indices). Returns (prob per class, prob of unstated)."""
        L = []
        for C in P:
            cnt = Counter(models[j] for j in C)
            L.append(math.prod(self.lam(g) ** (1 + self.w * (n - 1)) for g, n in cnt.items()))
        Z = sum(L) + self.M - len(P)
        return [x / Z for x in L], (self.M - len(P)) / Z

    def partition_posterior(self, n, judgements: dict):
        """judgements: {referee: {(j, k): 0/1}}. Uniform prior on partitions of range(n)."""
        if n not in self._parts:
            self._parts[n] = list(partitions(list(range(n))))
        Ps = self._parts[n]
        logw = []
        for P in Ps:
            cls = {j: c for c, C in enumerate(P) for j in C}
            lw = 0.0
            for r, pairs in judgements.items():
                a, b = self.alpha.get(r, 0.05), self.beta.get(r, 0.05)
                for (j, k), z in pairs.items():
                    same = cls[j] == cls[k]
                    lw += (math.log(1 - b) if z else math.log(b)) if same else (math.log(a) if z else math.log(1 - a))
            logw.append(lw)
        w = np.exp(np.array(logw) - max(logw)); w /= w.sum()
        return Ps, w

    def display(self, models, judgements, own=0):
        """models: model of each statement in the neighbourhood (index own = the agent). Returns the displayed
        groups (MAP classes) with their probabilities, the 'none' probability, and diagnostics."""
        n = len(models)
        Ps, w = self.partition_posterior(n, judgements)
        pbar = np.zeros(n); pnone = 0.0
        for P, wt in zip(Ps, w):
            probs, un = self.posterior(P, models)
            for c, C in enumerate(P):
                for j in C:
                    pbar[j] += wt * probs[c]
            pnone += wt * un
        G = Ps[int(np.argmax(w))]
        tau = [float(np.mean([pbar[j] for j in C])) for C in G]
        Z = sum(tau) + pnone
        tau = [t / Z for t in tau]
        return {"groups": G, "tau": tau, "none": pnone / Z, "map_weight": float(w.max()),
                "own_group": next(c for c, C in enumerate(G) if own in C)}


# ------------------------------------------------------------------------------------------- backends
class RealBackend:
    def __init__(self, sess):
        self.sess, self.cfg = sess, sess.cfg

    def statement(self, model, messages, index, tag):
        """At temperature 0 when the model allows it; otherwise the most frequent meaning among mode_samples
        samples at the model's fixed temperature (the statement returned is one with that meaning)."""
        cl = self.sess.clients[model]
        A = self.cfg["answers"]
        mt = self.cfg["mediated"]["statement_max_tokens"]
        if cl.temperature_control:
            r = cl.generate(messages, temperature=0.0, max_tokens=mt, tag=tag)
            s = parse_statement(r.text); s["cluster"] = index.cluster_of(s["answer"])
            return s
        def one(_):
            try:
                return parse_statement(cl.generate(messages, temperature=1.0, max_tokens=mt, tag=tag).text)
            except CallRejected:
                return None
        with ThreadPoolExecutor(max_workers=cl.max_workers) as ex:
            got = [g for g in ex.map(one, range(A.get("mode_samples", 5))) if g is not None]
        if not got:
            raise CallRejected("every sample for the statement was rejected")
        for g in got:
            g["cluster"] = index.cluster_of(g["answer"])
        best = Counter(g["cluster"] for g in got).most_common(1)[0][0]
        s = next(g for g in got if g["cluster"] == best)
        s["mode_of"], s["mode_share"] = len(got), sum(g["cluster"] == best for g in got) / len(got)
        return s

    def belief(self, model, messages, index, n, tag):
        cl = self.sess.clients[model]
        mt = self.cfg["mediated"]["statement_max_tokens"]
        def one(_):
            try:
                return parse_statement(cl.generate(messages, temperature=1.0, max_tokens=mt, tag=tag).text)
            except CallRejected:
                return None
        with ThreadPoolExecutor(max_workers=cl.max_workers) as ex:
            got = [g for g in ex.map(one, range(n)) if g is not None]
        return {"counts": dict(Counter(index.cluster_of(g["answer"]) for g in got)), "n": len(got),
                "samples": [g["answer"] for g in got]}

    def referee(self, referee, question, statements, tag):
        cl = self.sess.clients[referee]
        msgs = render_referee(question, statements)
        last = None
        for attempt in range(2):
            r = cl.generate(msgs, temperature=0.0, max_tokens=self.cfg["mediated"]["referee_max_tokens"], tag=tag)
            try:
                return parse_referee(r.text, len(statements))
            except (ValueError, json.JSONDecodeError) as e:
                last = e
                msgs = msgs + [{"role": "assistant", "content": r.text or ""},
                               {"role": "user", "content": "Reply with the JSON object only, judging every pair."}]
        raise CallRejected(f"referee {referee} gave no usable judgement: {last}")

    # arm F
    def judge(self, referee, question, statements, tag):
        cl = self.sess.clients[referee]
        msgs = render_judge(question, statements)
        last = None
        for attempt in range(2):
            r = cl.generate(msgs, temperature=0.0, max_tokens=self.cfg["mediated"]["referee_max_tokens"], tag=tag)
            try:
                return parse_referee(r.text, len(statements))[0]
            except (ValueError, json.JSONDecodeError) as e:
                last = e
                msgs = msgs + [{"role": "assistant", "content": r.text or ""},
                               {"role": "user", "content": "Reply with the JSON object only, judging every pair."}]
        raise CallRejected(f"referee {referee} gave no usable judgement: {last}")

    def account(self, referee, question, own, neighbours, tag):
        cl = self.sess.clients[referee]
        r = cl.generate(render_account(question, own, neighbours), temperature=0.0,
                        max_tokens=self.cfg["mediated"]["referee_max_tokens"], tag=tag)
        return (r.text or "").strip().replace("\n", " ")[:900]

    def case(self, referee, question, side, own, statements, tag):
        cl = self.sess.clients[referee]
        r = cl.generate(render_case(question, side, own, statements), temperature=0.0,
                        max_tokens=self.cfg["mediated"]["referee_max_tokens"], tag=tag)
        return (r.text or "").strip().replace("\n", " ")[:700]

    def justify(self, model, question, answer, tag):
        cl = self.sess.clients[model]
        r = cl.generate(render_justify(question, answer), temperature=0.0 if cl.temperature_control else 1.0,
                        max_tokens=self.cfg["mediated"]["statement_max_tokens"], tag=tag)
        return (r.text or "").strip().replace("\n", " ")[:600]


class SimBackend:
    """Agents follow Definition 5 with fixed parameters; referees judge with independent errors. Answers are
    'Option k' with the truth 'Option 0'. For dry runs of the pipeline only."""

    def __init__(self, sess, params=None, seed=0):
        self.sess, self.world = sess, sess.world
        self.p = dict(beta=3.0, kappa=1.0, nu=-1.0, zeta=0.3, alpha=0.03, beta_r=0.03)
        self.p.update(params or {})
        self.rng = np.random.default_rng(seed)
        self._qid = None

    def _q(self, qid, model):
        return self.world.q(qid, model)

    def statement(self, model, messages, index, tag):
        qid = index.qid
        user = messages[-1]["content"]
        M = self.world.M
        if "Your previous statement" not in user:                     # round 0: the mode of q
            k = int(np.argmax(self._q(qid, model)))
        else:
            own = re.search(r'ANSWER: Option (\d+)', user).group(1)
            opts = re.findall(r'- "Option (\d+)"( \(your answer\))?: (\d+)%', user)
            none = int(re.search(r"none of these answers: (\d+)%", user).group(1)) / 100
            vals, labels = [], []
            for o, mine, pct in opts:
                v = math.log(max(int(pct), 1) / 100) + (self.p["kappa"] if o == own else 0.0)
                vals.append(v); labels.append(int(o))
            vals.append(math.log(max(none, 0.01)) + self.p["nu"]); labels.append("new")
            z = self.p["beta"] * np.array(vals); pr = np.exp(z - z.max()); pr /= pr.sum()
            ch = labels[int(self.rng.choice(len(labels), p=pr))]
            if ch == "new":
                shown = set(labels[:-1])
                if 0 not in shown and self.rng.random() < self.p["zeta"]:
                    k = 0
                else:
                    pool = [x for x in range(1, M) if x not in shown]
                    k = int(self.rng.choice(pool)) if pool else int(own)
            else:
                k = ch
        text = f"ANSWER: Option {k}\nCONFIDENCE: 70\nJUSTIFICATION: simulated."
        self.sess.ledger.record({"model": model, "tag": tag, "text": text, "cost": 0.0})
        s = parse_statement(text); s["cluster"] = index.cluster_of(s["answer"])
        return s

    def belief(self, model, messages, index, n, tag):
        return None

    def referee(self, referee, question, statements, tag):
        n = len(statements)
        pairs = {}
        for a in range(n):
            for b in range(a + 1, n):
                same = statements[a]["answer"] == statements[b]["answer"]
                flip = self.rng.random() < (self.p["beta_r"] if same else self.p["alpha"])
                pairs[(a, b)] = int(same != flip)
        return pairs, "Simulated account."

    def judge(self, referee, question, statements, tag):
        return self.referee(referee, question, statements, tag)[0]

    def account(self, referee, question, own, neighbours, tag):
        return "Simulated synthesis."

    def case(self, referee, question, side, own, statements, tag):
        return f"Simulated case {side}."

    def justify(self, model, question, answer, tag):
        return "simulated argument."


# ------------------------------------------------------------------------------------------- swarm
ARMS = {"B": dict(n_referees=1, accounts=True), "C": dict(n_referees=3, accounts=True),
        "D": dict(n_referees=3, accounts=False), "E": dict(n_referees=3, accounts="gated", gap=0.15),
        "F": dict(n_referees=3, accounts="gated_own", gap=0.15, targeted=True),
        "G": dict(n_referees=3, accounts=True, targeted=True),
        "H": dict(n_referees=3, accounts="gated_own", gap=0.15, targeted=True, split=True),
        "H2": dict(n_referees=3, accounts="gated_own", gap=0.30, targeted=True, split=True),
        "H3": dict(n_referees=3, accounts="gated_own", gap=0.30, targeted=True, split=True, once=True)}
# Arm H3 (cases once). As H2, but an agent receives the cases at most once per question: at its first close call.
# Later close calls show it the probabilities only, as in arm D. The cases' parameters were measured on a first
# exposure (Stage 2f); repeated cases to an agent that had resisted them persuaded far less than predicted.


def display_gap(tau, none):
    """Gap between the two largest probabilities on the agent's display (groups and 'none'); 1 if only one."""
    v = sorted(list(tau) + [none], reverse=True)
    return v[0] - v[1] if len(v) > 1 else 1.0


def own_gap(tau, own):
    """Distance between the probability of the agent's own answer and that of its strongest rival answer
    (its lead if it is the top answer, its shortfall otherwise); 1 if no other answer is displayed."""
    others = [t for k, t in enumerate(tau) if k != own]
    return abs(tau[own] - max(others)) if others else 1.0


def accounts_shown(arm, tau, none, own=0):
    """Whether the agent sees the referees' accounts. Arm E (gated): only when the two largest displayed
    probabilities differ by less than the gap. Arm F (gated_own): only when the agent's own answer is neither
    clearly ahead of nor clearly behind its strongest rival (own_gap below the gap)."""
    a = ARMS[arm]["accounts"]
    if a == "gated":
        return display_gap(tau, none) < ARMS[arm]["gap"]
    if a == "gated_own":
        return own_gap(tau, own) < ARMS[arm]["gap"]
    return bool(a)


def mediator_from_config(cfg):
    m = cfg["mediated"]
    return Mediator(rho=m["rho"], M=m["M"], w=m.get("w", 0.0), alpha=m.get("alpha"), beta=m.get("beta"))


def run_swarm(sess, questions, agents, adjacency, arm, rounds, workers=4, readout_rounds=(), round0=None):
    """round0: optional {qid: [statement of agent 0, 1, ...]} taken from an earlier run, so that arms can be
    compared from identical starting answers (the meanings are re-indexed in this session)."""
    cfg = sess.cfg
    backend = SimBackend(sess) if getattr(sess, "simulate", False) else RealBackend(sess)
    med = mediator_from_config(cfg)
    referees = cfg["mediated"]["referees"][:ARMS[arm]["n_referees"]]
    targeted = ARMS[arm].get("targeted", False)
    N = len(agents)
    adj = networks.get(adjacency, N)

    def run(q):
        idx = sess.index(q)
        hood = [[i] + [int(j) for j in np.nonzero(adj[i])[0]] for i in range(N)]
        rounds_out = []
        msgs0 = render_round0(q["question"])
        if round0 is not None:
            cur = []
            for st in round0[str(q["id"])]:
                s0 = {k: st[k] for k in ("answer", "confidence", "justification", "raw") if k in st}
                s0["cluster"] = idx.cluster_of(s0["answer"]); s0["from_run"] = True
                cur.append(s0)
        else:
            cur = [backend.statement(agents[i], msgs0, idx, f"med-r0-a{i}") for i in range(N)]
        rec0 = []
        for i in range(N):
            b = backend.belief(agents[i], msgs0, idx, cfg["answers"]["belief_samples"], f"med-r0-b{i}") \
                if 0 in readout_rounds else None
            rec0.append({"agent": i, "model": agents[i], "statement": cur[i], "belief": b})
        rounds_out.append(rec0)
        had_cases = set()                                 # arm H3: agents that have received the cases
        for t in range(1, rounds + 1):
            cache = {}
            rec = []
            new = []
            for i in range(N):
                local = hood[i]
                key = tuple(sorted(local))
                if key not in cache:                       # the same neighbourhood is judged once per round
                    order = list(key)
                    st = [cur[j] for j in order]
                    judg, accounts = {}, []
                    for r in referees:
                        if targeted:
                            pairs = backend.judge(r, q["question"], st, f"med-r{t}-judge-{r}")
                        else:
                            pairs, acc = backend.referee(r, q["question"], st, f"med-r{t}-ref-{r}")
                            accounts.append(acc)
                        judg[r] = pairs
                    cache[key] = (order, judg, accounts)
                order, judg, accounts = cache[key]
                jl = {}                                   # re-index the judgements: the agent first
                inv = {o: k for k, o in enumerate(order)}
                for r, pairs in judg.items():
                    jl[r] = {}
                    for x in range(len(local)):
                        for y in range(x + 1, len(local)):
                            a, b = inv[local[x]], inv[local[y]]
                            jl[r][(x, y)] = pairs[(min(a, b), max(a, b))]
                d = med.display([agents[j] for j in local], jl, own=0)
                groups = []
                for c, C in enumerate(d["groups"]):
                    rep = cur[local[0]]["answer"] if 0 in C else cur[local[C[0]]]["answer"]
                    groups.append((rep, d["tau"][c], 0 in C))
                groups.sort(key=lambda g: (not g[2], -g[1]))
                show = accounts_shown(arm, d["tau"], d["none"], d["own_group"])
                if ARMS[arm].get("once"):
                    show = show and i not in had_cases
                    if show:
                        had_cases.add(i)
                if targeted and ARMS[arm].get("split"):
                    shown_acc = None
                    if show:
                        mine = next(C for C in d["groups"] if 0 in C)
                        agree = [cur[i]] + [cur[local[j]] for j in mine if j != 0]
                        disagree = [cur[local[j]] for j in range(1, len(local)) if j not in mine]
                        r_for, r_against = referees[i % len(referees)], referees[(i + 1) % len(referees)]
                        c_for = backend.case(r_for, q["question"], "for", cur[i], agree, f"med-r{t}-for{i}-{r_for}")
                        c_against = backend.case(r_against, q["question"], "against", cur[i], disagree,
                                                 f"med-r{t}-against{i}-{r_against}")
                        tau_own = d["tau"][d["own_group"]]
                        rival = max(x for k, x in enumerate(d["tau"]) if k != d["own_group"])
                        shown_acc = order_cases(tau_own, rival, c_for, c_against)
                    msgs = render_roundt_f(q["question"], cur[i], (groups, d["none"]), shown_acc)
                elif targeted:
                    shown_acc = [backend.account(r, q["question"], cur[i], [cur[j] for j in local[1:]],
                                                 f"med-r{t}-acc{i}-{r}") for r in referees] if show else None
                    msgs = render_roundt_f(q["question"], cur[i], (groups, d["none"]), shown_acc)
                else:
                    shown_acc = accounts if show else None
                    msgs = render_roundt(q["question"], cur[i], (groups, d["none"]), shown_acc)
                s = backend.statement(agents[i], msgs, idx, f"med-r{t}-a{i}")
                if targeted:                              # the justification never sees the process
                    if s["cluster"] == cur[i]["cluster"]:
                        s["justification"], s["justification_kept"] = cur[i]["justification"], True
                    else:
                        s["justification"] = backend.justify(agents[i], q["question"], s["answer"],
                                                             f"med-r{t}-just{i}")
                        s["justification_kept"] = False
                b = backend.belief(agents[i], msgs, idx, cfg["answers"]["belief_samples"], f"med-r{t}-b{i}") \
                    if t in readout_rounds else None
                shown = {cur[local[j]]["cluster"] for C in d["groups"] for j in C}
                rec.append({"agent": i, "model": agents[i], "statement": s, "belief": b,
                            "display": {"groups": [[local[j] for j in C] for C in d["groups"]], "tau": d["tau"],
                                        "none": d["none"], "map_weight": d["map_weight"],
                                        "own_group": d["own_group"]},
                            "displayed_clusters": sorted(shown), "new": s["cluster"] not in shown,
                            "accounts": shown_acc,
                            "gap": display_gap(d["tau"], d["none"]), "own_gap": own_gap(d["tau"], d["own_group"]),
                            "judgements": {r: {f"{local[x]}-{local[y]}": v for (x, y), v in p.items()}
                                           for r, p in jl.items()}})
                new.append(s)
            cur = new
            rounds_out.append(rec)
        for res in rounds_out:
            for r in res:
                r["statement"]["correct"] = idx.is_correct(r["statement"]["cluster"])
        return {"qid": q["id"], "question": q["question"], "gold": q["answer"], "agents": agents,
                "adjacency": adj.tolist(), "arm": arm, "referees": referees, "rounds": rounds_out,
                "n_clusters": len(idx.reps)}

    from .experiments import _pmap
    rows = _pmap(run, questions, workers)
    sess.write("mediated.jsonl", rows)
    sess.save_indexes()
    return rows


# ------------------------------------------------------------------------------------------- Stage 2
OWN_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)
ALT_SHAPES = {1: (1.0,), 2: (0.6, 0.4), 3: (0.5, 0.3, 0.2)}


def planted_displays(n_alt, own_grid=OWN_GRID, none_grid=None, shaped=False):
    """Planted displays (p_own, [p_alt...], p_none). Stage 2 (shaped=False, none_grid=None): the rest after the
    own answer is split equally between alternatives, with 'none' = 10% of it. Stage 2b (shaped=True): the
    alternatives get decreasing shares ALT_SHAPES and 'none' takes values from none_grid."""
    out = []
    for p in own_grid:
        for none in (none_grid or [None]):
            rest = 1 - p
            nn = round(0.1 * rest, 3) if none is None else none
            if nn >= rest:
                continue
            w = ALT_SHAPES[n_alt] if shaped else (1.0 / n_alt,) * n_alt
            alts = [round((rest - nn) * x, 3) for x in w]
            out.append((p, alts, nn))
    return out


def run_planted(sess, questions, receivers, others, workers=4, n_alts=(1, 2), own_grid=OWN_GRID,
                none_grid=None, account_conds=("none", "one", "three"), shaped=False):
    """Stage 2. For each question and receiver: the receiver's round-0 statement, alternatives taken from other
    models' round-0 statements with different meanings, displays from the grid, and accounts none / one / three
    (written by the real referees on the real statements)."""
    cfg = sess.cfg
    backend = SimBackend(sess) if getattr(sess, "simulate", False) else RealBackend(sess)
    referees = cfg["mediated"]["referees"]

    def run(q):
        idx = sess.index(q)
        msgs0 = render_round0(q["question"])
        st = {m: backend.statement(m, msgs0, idx, f"plant-r0-{m}") for m in sorted(set(receivers) | set(others))}
        out = []
        for rcv in receivers:
            own = st[rcv]
            alts = []
            for m in others:
                if m != rcv and st[m]["cluster"] != own["cluster"] and st[m]["cluster"] not in [a["cluster"] for a in alts]:
                    alts.append(st[m])
            if not alts:
                continue
            for n_alt in sorted({min(k, len(alts)) for k in n_alts}):
                local = [own] + alts[:n_alt]
                accs = [backend.referee(r, q["question"], local, f"plant-ref-{r}")[1] for r in referees] \
                    if any(c != "none" for c in account_conds) else []
                for p, ap, none in planted_displays(n_alt, own_grid, none_grid, shaped):
                    groups = [(own["answer"], p, True)] + [(a["answer"], x, False) for a, x in zip(local[1:], ap)]
                    for acc_cond in account_conds:
                        accounts = None if acc_cond == "none" else accs[:1] if acc_cond == "one" else accs
                        msgs = render_roundt(q["question"], own, (groups, none), accounts)
                        s = backend.statement(rcv, msgs, idx, f"plant-{rcv}-{n_alt}-{p}-{none}-{acc_cond}")
                        shown = [own["cluster"]] + [a["cluster"] for a in local[1:]]
                        choice = ("keep" if s["cluster"] == own["cluster"] else
                                  f"alt{shown.index(s['cluster'])}" if s["cluster"] in shown else "new")
                        out.append({"receiver": rcv, "n_alt": n_alt, "p_own": p, "p_alts": ap, "p_none": none,
                                    "accounts": acc_cond, "own": own, "alternatives": local[1:],
                                    "response": s, "choice": choice})
        for r in out:
            r["response"]["correct"] = idx.is_correct(r["response"]["cluster"])
            r["own_correct"] = idx.is_correct(r["own"]["cluster"])
            for a in r["alternatives"]:
                a["correct"] = idx.is_correct(a["cluster"])
        return {"qid": q["id"], "question": q["question"], "gold": q["answer"],
                "round0": st, "trials": out}

    from .experiments import _pmap
    rows = _pmap(run, questions, workers)
    sess.write("planted.jsonl", rows)
    sess.save_indexes()
    return rows


# ------------------------------------------------------------------------------------------- Stage 2c
# Ambiguous planted displays (p_own, [p_alt...], p_none): own answer and strongest rival within 0.15 of each other.
AMBIGUOUS_DISPLAYS = {1: [(0.42, [0.53], 0.05), (0.475, [0.475], 0.05), (0.53, [0.42], 0.05),
                          (0.36, [0.49], 0.15), (0.49, [0.36], 0.15)],
                      2: [(0.40, [0.30, 0.20], 0.10), (0.30, [0.40, 0.20], 0.10), (0.35, [0.35, 0.20], 0.10),
                          (0.32, [0.40, 0.08], 0.20)]}


# Stage 2d: clear displays, the own answer clearly ahead of (gap >= 0.15) or clearly behind its strongest rival.
CLEAR_DISPLAYS = {1: [(0.80, [0.15], 0.05), (0.70, [0.25], 0.05), (0.60, [0.30], 0.10),
                      (0.30, [0.60], 0.10), (0.25, [0.70], 0.05), (0.15, [0.80], 0.05)],
                  2: [(0.60, [0.20, 0.10], 0.10), (0.50, [0.25, 0.15], 0.10),
                      (0.20, [0.50, 0.20], 0.10), (0.15, [0.60, 0.15], 0.10)]}


# Stage 2f (arm H2): every display on which H2 shows the cases, |own - strongest rival| < 0.30, in two bands.
H2_DISPLAYS = {1: AMBIGUOUS_DISPLAYS[1] + [(0.55, [0.35], 0.10), (0.35, [0.55], 0.10), (0.58, [0.32], 0.10),
                                          (0.32, [0.58], 0.10), (0.50, [0.30], 0.20), (0.30, [0.50], 0.20)],
               2: AMBIGUOUS_DISPLAYS[2] + [(0.45, [0.25, 0.20], 0.10), (0.25, [0.45, 0.20], 0.10),
                                          (0.48, [0.22, 0.15], 0.15), (0.22, [0.48, 0.15], 0.15)]}


# Stage 2g (new agent models): no content, the arm-F statement format, the range of displays of Stages 2 and 2b.
FULL_DISPLAYS = {1: [(0.10, [0.85], 0.05), (0.30, [0.65], 0.05), (0.50, [0.45], 0.05), (0.70, [0.25], 0.05),
                     (0.90, [0.05], 0.05), (0.30, [0.45], 0.25), (0.45, [0.30], 0.25)],
                 2: [(0.30, [0.315, 0.315], 0.07), (0.50, [0.25, 0.20], 0.05), (0.20, [0.50, 0.25], 0.05),
                     (0.30, [0.30, 0.20], 0.20)]}


def run_planted_targeted(sess, questions, receivers, others, workers=4, account_conds=("none", "targeted"),
                         displays=None):
    """Stage 2c, for arm F. As Stage 2, with the arm-F agent format (answer and confidence), ambiguous planted
    displays only, and either no account or the three referees' targeted syntheses of the alternatives'
    arguments for and against the receiver's answer (written by the real referees on the real statements)."""
    cfg = sess.cfg
    backend = SimBackend(sess) if getattr(sess, "simulate", False) else RealBackend(sess)
    referees = cfg["mediated"]["referees"]
    displays = displays or AMBIGUOUS_DISPLAYS

    def run(q):
        idx = sess.index(q)
        msgs0 = render_round0(q["question"])
        st = {m: backend.statement(m, msgs0, idx, f"plant-r0-{m}") for m in sorted(set(receivers) | set(others))}
        out = []
        for rcv in receivers:
            own = st[rcv]
            alts = []
            for m in others:
                if m != rcv and st[m]["cluster"] != own["cluster"] and st[m]["cluster"] not in [a["cluster"] for a in alts]:
                    alts.append(st[m])
            if not alts:
                continue
            for n_alt in sorted({min(k, len(alts)) for k in displays}):
                local = [own] + alts[:n_alt]
                accs = [backend.account(r, q["question"], own, local[1:], f"plant-acc-{rcv}-{n_alt}-{r}")
                        for r in referees] if "targeted" in account_conds else []
                if "split" in account_conds:                # arm H: one case each side, two different referees
                    k = receivers.index(rcv)
                    r_for, r_against = referees[k % len(referees)], referees[(k + 1) % len(referees)]
                    c_for = backend.case(r_for, q["question"], "for", own, [own], f"plant-for-{rcv}-{n_alt}-{r_for}")
                    c_against = backend.case(r_against, q["question"], "against", own, local[1:],
                                             f"plant-against-{rcv}-{n_alt}-{r_against}")
                for p, ap, none in displays[n_alt]:
                    groups = [(own["answer"], p, True)] + [(a["answer"], x, False) for a, x in zip(local[1:], ap)]
                    for acc_cond in account_conds:
                        accounts = (accs if acc_cond == "targeted" else
                                    order_cases(p, max(ap), c_for, c_against) if acc_cond == "split" else None)
                        msgs = render_roundt_f(q["question"], own, (groups, none), accounts)
                        s = backend.statement(rcv, msgs, idx, f"plant-{rcv}-{n_alt}-{p}-{none}-{acc_cond}")
                        shown = [own["cluster"]] + [a["cluster"] for a in local[1:]]
                        choice = ("keep" if s["cluster"] == own["cluster"] else
                                  f"alt{shown.index(s['cluster'])}" if s["cluster"] in shown else "new")
                        out.append({"receiver": rcv, "n_alt": n_alt, "p_own": p, "p_alts": ap, "p_none": none,
                                    "accounts": acc_cond, "account_texts": accounts, "own": own,
                                    "alternatives": local[1:], "response": s, "choice": choice})
        for r in out:
            r["response"]["correct"] = idx.is_correct(r["response"]["cluster"])
            r["own_correct"] = idx.is_correct(r["own"]["cluster"])
            for a in r["alternatives"]:
                a["correct"] = idx.is_correct(a["cluster"])
        return {"qid": q["id"], "question": q["question"], "gold": q["answer"], "round0": st, "trials": out}

    from .experiments import _pmap
    rows = _pmap(run, questions, workers)
    sess.write("planted.jsonl", rows)
    sess.save_indexes()
    return rows
