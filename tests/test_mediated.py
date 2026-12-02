import math

from swarm_lab.mediated import Mediator, parse_referee, parse_statement, partitions


def test_partitions_bell_numbers():
    assert [len(list(partitions(list(range(n))))) for n in range(1, 7)] == [1, 2, 5, 15, 52, 203]


def test_posterior_closed_form():
    med = Mediator({"a": 0.4, "b": 0.3, "c": 0.35}, M=13)
    lam = {g: r * 12 / (1 - r) for g, r in med.rho.items()}
    probs, none = med.posterior([[0, 1], [2]], ["a", "b", "c"])
    Z = lam["a"] * lam["b"] + lam["c"] + 13 - 2
    assert math.isclose(probs[0], lam["a"] * lam["b"] / Z) and math.isclose(none, 11 / Z)


def test_same_model_counted_once_with_w0():
    med = Mediator({"a": 0.4}, M=10, w=0.0)
    p1, _ = med.posterior([[0]], ["a"])
    p2, _ = med.posterior([[0, 1]], ["a", "a"])
    assert math.isclose(p1[0], p2[0])


def test_unanimous_referees_give_reported_partition():
    med = Mediator({"a": 0.4, "b": 0.3, "c": 0.35}, M=13, alpha={"r": 1e-4}, beta={"r": 1e-4})
    d = med.display(["a", "b", "c"], {"r": {(0, 1): 1, (0, 2): 0, (1, 2): 0}})
    assert sorted(map(sorted, d["groups"])) == [[0, 1], [2]] and d["map_weight"] > 0.999
    assert math.isclose(sum(d["tau"]) + d["none"], 1.0)


def test_parsers():
    s = parse_statement("ANSWER: 1950.\nCONFIDENCE: 80\nJUSTIFICATION: It says so.\nMore.")
    assert s["answer"] == "1950" and s["confidence"] == 80 and s["justification"].startswith("It says so")
    pairs, acc = parse_referee('Sure: {"pairs": {"1-2": "SAME", "1-3": "DIFFERENT", "2-3": "different"}, '
                               '"account": "x"}', 3)
    assert pairs == {(0, 1): 1, (0, 2): 0, (1, 2): 0} and acc == "x"
