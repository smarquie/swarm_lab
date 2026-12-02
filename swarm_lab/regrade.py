"""Re-group and re-grade the answers of finished runs from their saved samples, with the current meaning rules.

Nothing is asked of the agents again: every answer and every belief sample is stored in the run files. Only
the judge is called (to extract the answer a rambling reply commits to, and to compare names and phrases).
One meaning index per question is shared by all the runs regraded together, so meaning ids are comparable
across runs. Each results file <name>.jsonl gets a sibling <name>.regraded.jsonl, which the analysis uses in
preference to the original.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KINDS = ("stage1", "p9", "swarm")


def _kind(run_dir: Path) -> str:
    for k in KINDS:
        if (run_dir / f"{k}.jsonl").exists():
            return k
    raise ValueError(f"no stage1/p9/swarm results in {run_dir}")


def _question_of(row, kind, meta):
    if kind == "p9":                                   # P9 rows do not store the question text: take it from
        return meta[row["qid"]]                        # the run's original meaning file
    return {"id": row["qid"], "question": row["question"], "answer": row["gold"]}


def _belief(idx, b):
    if not b:
        return b
    clusters = [idx.cluster_of(t) for t in b["samples"]]
    out = dict(b, counts={str(k): v for k, v in Counter(clusters).items()})
    out["correct_clusters"] = [k for k in set(clusters) if idx.is_correct(k)]
    return out


def _answer(idx, a):
    k = idx.cluster_of(a["text"])
    return dict(a, cluster=k, correct=idx.is_correct(k), meaning=idx.reps[k])


def regrade(sess, run_dirs, workers=12):
    runs = []
    for d in map(Path, run_dirs):
        kind = _kind(d)
        rows = [json.loads(l) for l in open(d / f"{kind}.jsonl") if l.strip()]
        meta = {}
        if (d / "meanings.json").exists():
            for qid, m in json.load(open(d / "meanings.json")).items():
                meta[qid] = {"id": qid, "question": m.get("question"), "answer": m.get("gold")}
        runs.append((d, kind, rows, meta))

    # P9 rows lack question text in older runs: borrow it from any regraded run that has the question
    texts = {r["qid"]: {"id": r["qid"], "question": r["question"], "answer": r["gold"]}
             for _, kind, rows, _ in runs if kind != "p9" for r in rows if "question" in r}
    for d, kind, rows, meta in runs:
        if kind == "p9":
            for qid, q in list(meta.items()):
                if not q.get("question") and qid in texts:
                    meta[qid] = texts[qid]
            missing = {r["qid"] for r in rows if r["qid"] not in meta or not meta[r["qid"]].get("question")}
            missing -= set(texts)
            if missing:
                raise SystemExit(f"{d.name}: question text unknown for {sorted(missing)}; regrade it together "
                                 "with the Stage 1 run its questions came from")
            for qid in {r["qid"] for r in rows}:
                meta.setdefault(qid, texts.get(qid))
                if not meta[qid].get("question"):
                    meta[qid] = texts[qid]

    def do(item):
        kind, row, meta = item
        if row.get("skipped") and kind != "p9":
            return row
        idx = sess.index(_question_of(row, kind, meta))
        r = dict(row)
        if kind == "stage1":
            r["models"] = {m: {"answer": _answer(idx, x["answer"]), "belief": _belief(idx, x["belief"])}
                           for m, x in row["models"].items()}
        elif kind == "p9":
            r["belief0"] = _belief(idx, row["belief0"])
            if row.get("skipped"):
                return r
            r["own0"] = _answer(idx, row["own0"])
            r["b"] = r["own0"]["cluster"]
            r["a"] = idx.cluster_of(row["planted"])
            r["arms"] = {arm: [dict(t, belief=_belief(idx, t["belief"]), answer=_answer(idx, t["answer"]))
                               for t in ts] for arm, ts in row["arms"].items()}
        else:
            r["rounds"] = [[dict(a, answer=_answer(idx, a["answer"]), belief=_belief(idx, a.get("belief")))
                            for a in rnd] for rnd in row["rounds"]]
        r["regraded"] = True
        return r

    # questions in parallel, but each question's rows in one thread (keeps meaning ids deterministic per run)
    by_q = {}
    for ri, (d, kind, rows, meta) in enumerate(runs):
        for i, row in enumerate(rows):
            by_q.setdefault(row["qid"], []).append((ri, i))

    results = {ri: [None] * len(runs[ri][2]) for ri in range(len(runs))}

    def do_question(cells):
        for ri, i in cells:
            d, kind, rows, meta = runs[ri]
            results[ri][i] = do((kind, rows[i], meta))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(do_question, by_q.values()))

    for ri, (d, kind, rows, meta) in enumerate(runs):
        out = results[ri]
        for r in out:
            if r.get("regraded"):
                r["n_clusters"] = len(sess.indexes[r["qid"]].reps)
        with open(d / f"{kind}.regraded.jsonl", "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        print(f"{d.name}: wrote {kind}.regraded.jsonl ({len(out)} rows)")

    sess.save_indexes()
    with open(sess.dir / "audit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "question", "kind", "from", "to"])
        for qid, idx in sorted(sess.indexes.items()):
            for a, b in idx.extracted.items():
                w.writerow([qid, idx.question, "extracted", a, b])
            for a, b in idx.merges:
                w.writerow([qid, idx.question, "judge merged", a, b])
    print(f"audit of every extraction and judge merge: {sess.dir / 'audit.csv'}")
