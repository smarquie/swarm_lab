import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_lab.beliefs import belief_vector, pairwise_logodds
from swarm_lab.clients import BudgetExceeded, Ledger
from swarm_lab.meaning import MeaningIndex, normalize
from swarm_lab.model.probes import p9_turns
from swarm_lab.prompts import History, Message, parse_reply, render_messages
from swarm_lab.simulated import SimWorld


def test_normalize():
    assert normalize("The Eiffel Tower.") == "eiffel tower"
    assert normalize("1,000") == "1000"
    assert normalize("São Paulo") == "sao paulo"


def test_parse_reply():
    assert parse_reply("ANSWER: Canberra\nCONFIDENCE: 95") == ("Canberra", 95)
    assert parse_reply("answer: \"Paris\".\nconfidence: 140") == ("Paris", 100)
    assert parse_reply("Canberra") == ("Canberra", None)


def test_render_history():
    h = History()
    h.add(Message("you", "", "Sydney", 60), [Message("2", "Claude", "Canberra", 90)])
    h.add(Message("you", "", "Sydney", 55), [])
    txt = render_messages("Capital of Australia?", h)[1]["content"]
    assert "Agent 2 (running Claude) answered: Canberra" in txt and "confidence" not in txt and "No new messages." in txt


def test_meaning_index_exact():
    idx = MeaningIndex("q", "Capital?", "Canberra")
    a, b, c = idx.cluster_of("Canberra"), idx.cluster_of("canberra."), idx.cluster_of("Sydney")
    assert a == b != c and idx.is_correct(a) and not idx.is_correct(c)


def test_belief_smoothing():
    v = belief_vector({0: 18, 1: 2}, 3)
    assert abs(v.sum() - 1) < 1e-12 and v[2] > 0
    assert pairwise_logodds({0: 20}, 1, 0, 2) < 0


def test_budget_guard(tmp_path):
    led = Ledger(tmp_path, max_usd=0.01)
    led.record({"cost": 0.009})
    with pytest.raises(BudgetExceeded):
        led.reserve(0.002)


def test_simulator_matches_paper_probe():
    """The simulated agent's P9 log-odds equal the paper's probe formula (no copying)."""
    beh = dict(w_same=0.0, w_other=1.0, w_dup=0.0, psi=1.0, alpha=0.0, r=0.6, delta=0.9)
    w = SimWorld(["recv", "send"], M=6, k={"recv": 0.5, "send": 0.6}, behaviour=beh, seed=3)
    q = w.q("x", "recv"); a = int(np.argsort(-q)[1]); b = int(q.argmax())
    hist = [[("s", "send", a, 80)]] * 4                      # replay arm
    P = w.belief("x", "recv", hist)
    ref = p9_turns(q[None], np.array([a]), "replay", 4, beh, 0.6, 0.8, 6)[0, -1]
    assert abs(np.log(P[a] / P[b]) - ref) < 1e-9


def test_numbers_and_dates_never_merge():
    idx = MeaningIndex("q", "When?", "March 1807")
    a, b, c = idx.cluster_of("March 1807"), idx.cluster_of("April 1807"), idx.cluster_of("march, 1807")
    assert a == c != b and idx.is_correct(a) and not idx.is_correct(b)
    idx2 = MeaningIndex("q2", "Rank?", "147th")
    k152, k153 = idx2.cluster_of("152"), idx2.cluster_of("153")
    assert k152 != k153 and idx2.is_correct(idx2.cluster_of("147")) and not idx2.is_correct(k152)


def test_empty_answer_is_its_own_meaning():
    idx = MeaningIndex("q", "Who?", "Soldani")
    e1, e2, x = idx.cluster_of(""), idx.cluster_of("  "), idx.cluster_of("Bernini")
    assert e1 == e2 != x and not idx.is_correct(e1)


def test_rejected_samples_are_dropped():
    from swarm_lab.beliefs import read_belief
    from swarm_lab.clients import CallRejected, Reply

    class Flaky:
        temperature_control, max_workers = True, 2
        def __init__(self): self.i = 0
        def generate(self, *a, **k):
            self.i += 1
            if self.i % 4 == 0:
                raise CallRejected("filtered")
            return Reply("ANSWER: Canberra\nCONFIDENCE: 90", None, 0.0, {})

    idx = MeaningIndex("q", "Capital?", "Canberra")
    b = read_belief(Flaky(), [], 20, 1.0, 40, idx)
    assert b["n"] + b["rejected"] == 20 and b["rejected"] == 5 and sum(b["counts"].values()) == b["n"]


def test_unformatted_reply_is_retried_once():
    from swarm_lab.beliefs import answer
    from swarm_lab.clients import Reply

    class Chatty:
        temperature_control, max_workers = True, 1
        def __init__(self): self.seen = []
        def generate(self, messages, **k):
            self.seen.append(messages)
            return Reply("Well, it is complicated..." if len(self.seen) == 1 else "ANSWER: Canberra\nCONFIDENCE: 80")

    c = Chatty()
    a = answer(c, [{"role": "user", "content": "Capital?"}], 0.0, 40, MeaningIndex("q", "Capital?", "Canberra"))
    assert a["text"] == "Canberra" and len(c.seen) == 2 and c.seen[1][-1]["role"] == "user"
