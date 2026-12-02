"""Grouping answers by meaning, and grading meanings against the gold answer.

The judge model is a measuring instrument, not part of the swarm: no agent sees it. It maps reply strings to
meanings, in three steps, rules first:
1. Extraction. A reply that rambles ("Bernini... actually Soldani Benzi, best guess") is reduced by the judge
   to the single answer it commits to; clean short replies are kept as they are.
2. Rules. Normalised texts that match exactly are the same meaning. Answers containing numbers are compared
   by value (106.5 million = 106,500,000; 29 October 1976 = October 29 1976), never by the judge.
3. Judge. Otherwise the judge compares the answer with each existing meaning that shares at least one content
   word with it (after removing stop words and plural endings), one pair at a time, in both orders: two answers
   are merged only if it says YES both times. Answers with no word in common are never merged, and never graded
   correct unless they match the gold answer exactly: the first pilot showed that a judge asked about such
   pairs ("Keith" and "Glennon", "The Flash" and "Superboy-Prime") too often says YES.
Each meaning is graded once against the gold answer by the same rules, then the judge.
"""
from __future__ import annotations

import re
import threading
import unicodedata

from .prompts import Message  # noqa: F401  (re-exported for convenience)

_ARTICLES = re.compile(r"\b(the|a|an)\b")


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    s = s.lower().replace(",", "")
    s = re.sub(r"[^\w\s.-]", " ", s)
    s = _ARTICLES.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip().strip(".")
    return s


EXTRACT_PROMPT = (
    "Question: {q}\nAn agent replied: {text}\n\n"
    "What single final answer to the question does this reply commit to? If it corrects itself, give the "
    "corrected answer; if it hedges, give its best guess. Copy that answer in the agent's own words, as a short "
    "name, number, date or phrase. If it commits to no answer at all, the answer is NONE. Do not explain. "
    "Reply in exactly this format and nothing else:\nANSWER: <the answer, or NONE>"
)


def parse_extraction(txt: str) -> str:
    """The answer from the judge's extraction reply ('ANSWER: ...'); NONE, an explanation, or anything without
    the ANSWER line counts as no answer."""
    m = re.search(r"ANSWER:\s*(.+)", txt or "", re.I)
    if not m:
        return NO_ANSWER
    a = m.group(1).strip().strip("*").strip().strip('"').strip()
    if not a or a.upper().startswith("NONE"):
        return NO_ANSWER
    return a
_MESSY = re.compile(r"\.\.\.|\u2026|\?|\(|;|\bactually\b|\bwait\b|\bbest guess\b|\bnot sure\b|\bi think\b|"
                    r"\bperhaps\b|\bprobably\b|\bi don.?t\b|\bunclear\b|\bcorrection\b", re.I)


_STOP = set("a an the of and or in on at to for by from with de la le du der die das von van is was it its "
             "his her he she they no one not mr mrs dr st".split())


def content_words(s: str) -> set:
    """Content words of an answer: normalised, split on spaces and hyphens, stop words dropped, plural and
    possessive endings removed. Used only to decide which pairs the judge may be asked about."""
    out = set()
    for w in re.split(r"[\s\-/]+", normalize(s)):
        w = w.strip("'\".,;:()")
        if w.endswith("'s"):
            w = w[:-2]
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        if w and w not in _STOP:
            out.add(w)
    return out


def may_match(a: str, b: str) -> bool:
    return bool(content_words(a) & content_words(b))


def messy(s: str) -> bool:
    """Does a reply need the judge to extract the answer it commits to?"""
    words = (s or "").split()
    return len(words) > 6 or bool(_MESSY.search(s or "")) or (len(words) > 3 and re.search(r"\bno\b", s, re.I))


EQUIV_PROMPT = (
    "Question: {q}\nAnswer A: {a}\nAnswer B: {b}\n\n"
    "Do A and B give the same answer to the question? They are the same only if they name the same person, "
    "place, thing, word, number or date, possibly worded differently (a fuller name, a spelling variant, a "
    "different word order). Different or merely related answers are not the same; two refusals or "
    "non-answers are the same; a refusal and an answer are not. Reply YES or NO only."
)
GRADE_PROMPT = (
    "Question: {q}\nGold answer: {gold}\nProposed answer: {cand}\n\n"
    "Does the proposed answer state the same answer as the gold answer, allowing only differences of wording "
    "(e.g. a spelling variant or a fuller name)? A different or merely related answer is not correct. "
    "Reply YES or NO only."
)

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec")
NO_ANSWER = "(no answer)"


_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12, "bn": 1e9}
_NUM = re.compile(r"(\d+(?:\.\d+)?)(?:\s*(thousand|million|billion|trillion|bn)\b)?")


def numeric_key(s: str):
    """The numbers (by value, scale words applied) and month names of an answer, or None if it has no digit.
    Two answers with digits are the same meaning only if these keys are equal: numbers and dates are compared
    by value, never by the judge. Order is ignored, so day-month-year and month-day-year agree."""
    n = normalize(s)
    vals = []
    for num, scale in _NUM.findall(n):
        v = float(num) * _SCALE.get(scale, 1.0)
        vals.append(float(f"{v:.10g}"))
    if not vals:
        return None
    months = tuple(sorted({w[:3] for w in n.split() if w in MONTHS}))
    return tuple(sorted(vals)), months


class MeaningIndex:
    """Meaning clusters for one question."""

    def __init__(self, qid: str, question: str, gold: str, judge=None, judge_temperature=0.0):
        self.qid, self.question, self.gold = qid, question, gold
        self.judge, self.jt = judge, judge_temperature
        self.reps: list[str] = []                 # representative text per cluster
        self.members: list[set[str]] = []         # normalised members per cluster
        self.correct: dict[int, bool] = {}
        self.extracted: dict[str, str] = {}       # rambling reply -> the answer it commits to
        self.merges: list[tuple[str, str]] = []   # pairs the judge merged (for auditing)
        self._lock = threading.Lock()
        self._xlock = threading.Lock()

    def canonical(self, answer: str) -> str:
        """The answer a reply commits to (judge extraction for rambling replies, cached)."""
        if self.judge is None or not messy(answer):
            return answer
        with self._xlock:
            if answer in self.extracted:
                return self.extracted[answer]
        msg = [{"role": "user", "content": EXTRACT_PROMPT.format(q=self.question, text=answer)}]
        txt = self.judge.generate(msg, temperature=self.jt, max_tokens=60, tag=f"judge-extract:{self.qid}").text
        out = parse_extraction(txt)
        with self._xlock:
            self.extracted[answer] = out
        return out

    def cluster_of(self, answer: str) -> int:
        answer = self.canonical(answer)
        n = normalize(answer)
        if not n:
            answer, n = NO_ANSWER, NO_ANSWER
        with self._lock:
            for k, mem in enumerate(self.members):
                if n in mem:
                    return k
            k = -1
            nk = numeric_key(answer) if n != NO_ANSWER else None
            if nk is not None:                        # numbers and dates: exact comparison only
                for j, rep in enumerate(self.reps):
                    if numeric_key(rep) == nk:
                        k = j; break
            elif n != NO_ANSWER and self.judge is not None:
                cand = [j for j, rep in enumerate(self.reps)
                        if rep != NO_ANSWER and numeric_key(rep) is None and may_match(rep, answer)]
                words = set(n.split())                    # most similar clusters first
                cand.sort(key=lambda j: -len(words & set(normalize(self.reps[j]).split())))
                k = self._judge_match(answer, cand)
            if k >= 0:
                self.members[k].add(n)
                return k
            self.reps.append(answer); self.members.append({n})
            return len(self.reps) - 1

    def _judge_match(self, answer: str, cand: list[int]) -> int:
        """Pairwise YES/NO comparisons with each candidate cluster, asked in both orders; the first cluster with
        two YES wins. (A single prompt listing all clusters was tried and failed: with one listed option the
        judge picked it almost always. A single order also over-merged.)"""
        def yes(a, b):
            msg = [{"role": "user", "content": EQUIV_PROMPT.format(q=self.question, a=a, b=b)}]
            txt = self.judge.generate(msg, temperature=self.jt, max_tokens=3, tag=f"judge-equiv:{self.qid}").text
            return (txt or "").strip().upper().startswith("Y")
        for j in cand:
            if yes(self.reps[j], answer) and yes(answer, self.reps[j]):
                self.merges.append((self.reps[j], answer))
                return j
        return -1

    def is_correct(self, k: int) -> bool:
        with self._lock:
            if k in self.correct:
                return self.correct[k]
        rep = self.reps[k]
        gk, rk = numeric_key(self.gold), numeric_key(rep)
        if rep == NO_ANSWER:
            ok = False
        elif normalize(rep) == normalize(self.gold) or normalize(self.gold) in self.members[k]:
            ok = True
        elif gk is not None or rk is not None:         # numbers and dates: exact comparison only
            ok = gk == rk
        elif self.judge is None or not may_match(rep, self.gold):
            ok = False
        else:
            msg = [{"role": "user", "content": GRADE_PROMPT.format(q=self.question, gold=self.gold, cand=rep)}]
            txt = self.judge.generate(msg, temperature=self.jt, max_tokens=3, tag=f"judge-grade:{self.qid}").text
            ok = (txt or "").strip().upper().startswith("Y")
        with self._lock:
            self.correct[k] = ok
        return ok

    def to_dict(self) -> dict:
        return {"qid": self.qid, "question": self.question, "gold": self.gold, "reps": self.reps,
                "members": [sorted(m) for m in self.members],
                "correct": {str(k): v for k, v in self.correct.items()},
                "extracted": self.extracted, "judge_merges": self.merges}
