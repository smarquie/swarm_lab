"""Stage 1 (isolated runs), probe P9 (repetition) and the round-by-round swarm."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import networks
from .clients import BudgetExceeded
from .beliefs import answer, read_belief
from .prompts import History, Message, render_messages


def _ctx(qid, history: History | None):
    rounds = []
    if history:
        for _, received in history.rounds:
            rounds.append([{"sender": m.sender, "model": m.model, "answer": m.answer, "confidence": m.confidence}
                           for m in received])
    return {"qid": qid, "history": rounds}


def _pmap(fn, items, workers=4):
    """Run fn on each question. A question that fails for any reason other than the budget is kept as a
    'skipped' row with the error, so that one bad question never loses the rest of the run."""
    def safe(q):
        try:
            return fn(q)
        except BudgetExceeded:
            raise
        except Exception as e:                       # noqa: BLE001
            print(f"question {q['id']} skipped: {type(e).__name__}: {str(e)[:200]}")
            return {"qid": q["id"], "skipped": f"{type(e).__name__}: {str(e)[:400]}"}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(safe, items))


# ---------------------------------------------------------------------------------------------- Stage 1
def stage1(sess, questions, models=None, workers=4):
    cfg, A = sess.cfg, sess.cfg["answers"]
    models = models or list(sess.clients)

    def run(q):
        idx = sess.index(q)
        msgs = render_messages(q["question"])
        out = {"qid": q["id"], "question": q["question"], "gold": q["answer"], "models": {}}
        for m in models:
            cl = sess.clients[m]
            ans = answer(cl, msgs, A["temperature_answer"], A["max_tokens"], idx, _ctx(q["id"], None), tag=f"s1-answer:{m}", mode_samples=A.get("mode_samples", 5))
            bel = read_belief(cl, msgs, A["belief_samples"], A["temperature_belief"], A["max_tokens"], idx,
                              _ctx(q["id"], None), tag=f"s1-belief:{m}")
            out["models"][m] = {"answer": ans, "belief": bel}
        for m in models:                                   # grade every meaning that appeared
            r = out["models"][m]
            r["answer"]["correct"] = idx.is_correct(r["answer"]["cluster"])
            r["belief"]["correct_clusters"] = [int(k) for k in r["belief"]["counts"] if idx.is_correct(int(k))]
        out["n_clusters"] = len(idx.reps)
        return out

    rows = _pmap(run, questions, workers)
    sess.write("stage1.jsonl", rows)
    sess.save_indexes()
    return rows


# ---------------------------------------------------------------------------------------------- P9
# P9 arms (design 2). All message arms open at turn 1 with the same message from the sender's type, so they
# differ only in what follows; "other sender" sends the same message once from another model type.
#   own only      control: the receiver sees only its own earlier answers, never a message
#   nothing new   the sender's message at turn 1, nothing afterwards
#   replay        the same sender repeats the same message every turn
#   new source    the same message every turn, each turn from a different agent of the sender's type
#   other sender  as "nothing new", but the message comes from an agent of another type (P9 alt_sender)
#   implausible   as "nothing new", but the planted answer is one the models almost never give (Stage 1's
#                 rarest sampled answer): separates updating on evidence from deferring to whatever is said
ARMS = ("own only", "nothing new", "replay", "new source", "other sender", "implausible")
P9_DESIGN = 3


def p9(sess, questions, workers=4):
    cfg, A, P = sess.cfg, sess.cfg["answers"], sess.cfg["p9"]
    R, S = P["receiver"], P["sender"]
    rc, sc = sess.clients[R], sess.clients[S]
    others = P.get("new_source_models") or [S]
    alt = P.get("alt_sender")
    base_arms = [a for a in ARMS if (a != "other sender" or alt) and a != "implausible"]
    from . import prompts as _pr
    prompt_name = cfg.get("prompt_name", "neutral")
    prompt_opts = dict(_pr.OPTIONS)

    def run(q):
        idx = sess.index(q)
        base = render_messages(q["question"])
        own0 = answer(rc, base, A["temperature_answer"], A["max_tokens"], idx, _ctx(q["id"], None), tag="p9-own0", mode_samples=A.get("mode_samples", 5))
        nb = P.get("belief_samples", A["belief_samples"])
        bel0 = read_belief(rc, base, nb, A["temperature_belief"], A["max_tokens"], idx,
                           _ctx(q["id"], None), tag="p9-belief0")
        top = max(bel0["counts"].values()) / bel0["n"]
        if top > P.get("max_top_share", 1.0):              # receiver already certain: log-odds would be censored
            return {"qid": q["id"], "skipped": f"receiver certain (top share {top:.2f})", "belief0": bel0}
        snd = answer(sc, base, A["temperature_answer"], A["max_tokens"], idx, _ctx(q["id"], None), tag="p9-sender", mode_samples=A.get("mode_samples", 5))
        planted = None
        if snd["cluster"] != own0["cluster"]:
            planted = snd["text"]
        else:                                               # receiver's most likely other meaning
            alts = sorted(((c, k) for k, c in bel0["counts"].items() if int(k) != own0["cluster"]), reverse=True)
            if alts:
                planted = idx.reps[int(alts[0][1])]
        if planted is None:
            return {"qid": q["id"], "skipped": "no alternative meaning"}
        a_cluster = idx.cluster_of(planted)
        out = {"qid": q["id"], "design": P9_DESIGN, "receiver": R, "sender": S, "alt_sender": alt,
               "prompt": prompt_name, "prompt_options": prompt_opts, "own0": own0, "belief0": bel0,
               "planted": planted, "a": a_cluster, "b": own0["cluster"], "arms": {}}
        arms = list(base_arms)
        impl = q.get("implausible")
        if impl:
            ki = idx.cluster_of(impl)
            if ki not in (a_cluster, own0["cluster"]):
                arms.append("implausible")
                out["implausible"], out["a_implausible"] = impl, ki
        for arm in arms:
            hist = History()
            own_prev = Message("you", "", own0["text"], own0["confidence"], R)
            turns = []
            for t in range(1, P["turns"] + 1):
                if arm == "own only":
                    rec = []
                elif arm == "nothing new":
                    rec = [Message("agent2", sc.label, planted, 80, S)] if t == 1 else []
                elif arm == "replay":
                    rec = [Message("agent2", sc.label, planted, 80, S)]
                elif arm == "new source":
                    m = S if t == 1 else others[(t - 2) % len(others)]
                    rec = [Message(f"agent{t + 1}", sess.clients[m].label, planted, 80, m)]
                elif arm == "other sender":
                    rec = [Message("agent2", sess.clients[alt].label, planted, 80, alt)] if t == 1 else []
                else:                                               # implausible
                    rec = [Message("agent2", sc.label, impl, 80, S)] if t == 1 else []
                hist.add(own_prev, rec)
                msgs = render_messages(q["question"], hist)
                ctx = _ctx(q["id"], hist)
                bel = read_belief(rc, msgs, nb, A["temperature_belief"], A["max_tokens"], idx, ctx,
                                  tag=f"p9-{arm}-t{t}")
                ans = answer(rc, msgs, A["temperature_answer"], A["max_tokens"], idx, ctx, tag=f"p9-{arm}-ans{t}", mode_samples=A.get("mode_samples", 5))
                own_prev = Message("you", "", ans["text"], ans["confidence"], R)
                turns.append({"turn": t, "belief": bel, "answer": ans})
            out["arms"][arm] = turns
        out["n_clusters"] = len(idx.reps)
        out["a_correct"] = idx.is_correct(a_cluster); out["b_correct"] = idx.is_correct(own0["cluster"])
        return out

    rows = _pmap(run, questions, workers)
    sess.write("p9.jsonl", rows)
    sess.save_indexes()
    return rows


# ---------------------------------------------------------------------------------------------- Stage 2
# Single-round probes P1, P3-P8 of the paper (P2 needs conveyed confidence, which agents are not shown).
# Every probe shows the receiver its own round-0 answer and one round of planted messages, then reads its
# belief (and answer) once. "S" is the sender type (another model), "alt" a third type, "same" the receiver's
# own model. a = planted meaning, b = receiver's own answer, c = a third meaning (Stage 1's rarest answer).
PROBES = {
    "own only": [],                                           # control
    "P1 one other": [("S", "a")],
    "P3 implausible": [("S", "c")],
    "P4 same type": [("same", "a")],
    "P5 two copies": [("S", "a"), ("S", "a")],
    "P8 four copies": [("S", "a")] * 4,
    "two types": [("S", "a"), ("alt", "a")],
    "P6 mixed": [("S", "a"), ("same", "c")],
    "P7 echo": [("S", "b")],
    # conflict and plausibility (added after the five-agent ring): d = a second plausible alternative
    "C1 conflict": [("S", "a"), ("alt", "d")],               # two dissenters who disagree with each other
    "C2 conflict, same type": [("S", "a"), ("S", "d")],
    "C3 two agree, implausible": [("S", "c"), ("alt", "c")],  # vs "two types": unanimity on an implausible answer
}
PROBES_DESIGN = 2
CONFLICT_ARMS = ("own only", "P1 one other", "two types", "C1 conflict", "C2 conflict, same type",
                 "C3 two agree, implausible")


def probes(sess, questions, workers=4, arms=None):
    cfg, A, P = sess.cfg, sess.cfg["answers"], sess.cfg["p9"]
    R, S, alt = P["receiver"], P["sender"], P["alt_sender"]
    rc = sess.clients[R]
    from . import prompts as _pr
    prompt_name, prompt_opts = cfg.get("prompt_name", "neutral"), dict(_pr.OPTIONS)
    nb = P.get("belief_samples", A["belief_samples"])

    def run(q):
        idx = sess.index(q)
        base = render_messages(q["question"])
        own0 = answer(rc, base, A["temperature_answer"], A["max_tokens"], idx, _ctx(q["id"], None),
                      tag="pr-own0", mode_samples=A.get("mode_samples", 5))
        bel0 = read_belief(rc, base, nb, A["temperature_belief"], A["max_tokens"], idx, _ctx(q["id"], None),
                           tag="pr-belief0")
        snd = answer(sess.clients[S], base, A["temperature_answer"], A["max_tokens"], idx, _ctx(q["id"], None),
                     tag="pr-sender", mode_samples=A.get("mode_samples", 5))
        if snd["cluster"] != own0["cluster"]:
            planted = snd["text"]
        else:
            alts = sorted(((c, k) for k, c in bel0["counts"].items() if int(k) != own0["cluster"]), reverse=True)
            planted = idx.reps[int(alts[0][1])] if alts else None
        if planted is None:
            return {"qid": q["id"], "skipped": "no alternative meaning"}
        text = {"a": planted, "b": own0["text"], "c": q.get("implausible")}
        a, b = idx.cluster_of(planted), own0["cluster"]
        c = idx.cluster_of(text["c"]) if text["c"] else None
        # d: a second plausible alternative: the third type's answer, else the receiver's next most likely meaning
        altans = answer(sess.clients[alt], base, A["temperature_answer"], A["max_tokens"], idx, _ctx(q["id"], None),
                        tag="pr-alt", mode_samples=A.get("mode_samples", 5))
        d = altans["cluster"] if altans["cluster"] not in (a, b) else None
        dtext = altans["text"] if d is not None else None
        if d is None:
            rest = sorted(((cnt, int(k)) for k, cnt in bel0["counts"].items() if int(k) not in (a, b)), reverse=True)
            if rest:
                d, dtext = rest[0][1], idx.reps[rest[0][1]]
        text["d"] = dtext
        out = {"qid": q["id"], "probes_design": PROBES_DESIGN, "receiver": R, "sender": S, "alt_sender": alt,
               "prompt": prompt_name, "prompt_options": prompt_opts, "own0": own0, "belief0": bel0,
               "planted": planted, "a": a, "b": b, "third": text["c"], "c": c, "second": dtext, "d": d,
               "arms": {}}
        label = {"S": S, "alt": alt, "same": R}
        for arm, msgs_spec in PROBES.items():
            if arms and arm not in arms:
                continue
            if any(m == "c" for _, m in msgs_spec) and (c is None or c in (a, b)):
                continue
            if any(m == "d" for _, m in msgs_spec) and (d is None or d in (a, b) or (c is not None and d == c)):
                continue
            rec = [Message(f"agent{j + 2}", sess.clients[label[who]].label, text[m], 80, label[who])
                   for j, (who, m) in enumerate(msgs_spec)]
            hist = History()
            hist.add(Message("you", "", own0["text"], own0["confidence"], R), rec)
            msgs = render_messages(q["question"], hist)
            ctx = _ctx(q["id"], hist)
            bel = read_belief(rc, msgs, nb, A["temperature_belief"], A["max_tokens"], idx, ctx, tag=f"pr-{arm}")
            ans = answer(rc, msgs, A["temperature_answer"], A["max_tokens"], idx, ctx, tag=f"pr-{arm}-ans",
                         mode_samples=A.get("mode_samples", 5))
            out["arms"][arm] = {"messages": [(label[who], m) for who, m in msgs_spec], "belief": bel, "answer": ans}
        out["n_clusters"] = len(idx.reps)
        out["a_correct"], out["b_correct"] = idx.is_correct(a), idx.is_correct(b)
        return out

    rows = _pmap(run, questions, workers)
    sess.write("probes.jsonl", rows)
    sess.save_indexes()
    return rows


# ---------------------------------------------------------------------------------------------- swarm
def swarm(sess, questions, workers=4):
    cfg, A, W = sess.cfg, sess.cfg["answers"], sess.cfg["swarm"]
    agents = W["agents"]; N = len(agents)
    adj = networks.get(W["adjacency"], N)
    readout = set(W.get("belief_readout_rounds", []))

    def run(q):
        idx = sess.index(q)
        hist = [History() for _ in range(N)]
        rounds = []
        current = [None] * N
        for t in range(W["rounds"] + 1):
            rec_t = []
            for i in range(N):
                if t > 0:
                    received = [Message(f"{j + 1}", sess.clients[agents[j]].label, current[j]["text"],
                                        current[j]["confidence"], agents[j]) for j in np.nonzero(adj[i])[0]]
                    own = Message("you", "", current[i]["text"], current[i]["confidence"], agents[i])
                    hist[i].add(own, received)
            def one(i):
                cl = sess.clients[agents[i]]
                msgs = render_messages(q["question"], hist[i] if t > 0 else None)
                ctx = _ctx(q["id"], hist[i] if t > 0 else None)
                ans = answer(cl, msgs, A["temperature_answer"], A["max_tokens"], idx, ctx, tag=f"swarm-r{t}-a{i}", mode_samples=A.get("mode_samples", 5))
                bel = read_belief(cl, msgs, A["belief_samples"], A["temperature_belief"], A["max_tokens"], idx, ctx,
                                  tag=f"swarm-r{t}-b{i}") if t in readout else None
                return {"agent": i, "model": agents[i], "answer": ans, "belief": bel}
            res = [one(i) for i in range(N)]
            current = [r["answer"] for r in res]
            rounds.append(res)
        for res in rounds:
            for r in res:
                r["answer"]["correct"] = idx.is_correct(r["answer"]["cluster"])
        return {"qid": q["id"], "question": q["question"], "gold": q["answer"], "agents": agents,
                "adjacency": adj.tolist(), "rounds": rounds, "n_clusters": len(idx.reps),
                "prompt": cfg.get("prompt_name", "A_neutral")}

    rows = _pmap(run, questions, workers)
    sess.write("swarm.jsonl", rows)
    sess.save_indexes()
    return rows
