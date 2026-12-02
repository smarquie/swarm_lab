"""Hand-audit sheets (paper, Stage R and threats to validity).

    python scripts/make_audit.py --planted runs/<stage 2f> --swarms runs/<H2 run> [...] [--n 100] [--seed 1]

Writes runs/audit/cases_audit.csv: a random sample of the referees' cases with the justifications they were
written from, and empty columns N1 (the case names an answer that is not among the statements' answers: Y/N), N2
(it adds a fact absent from the justifications: Y/N) and note. Half are drawn from the planted run, half from the
swarm runs. Writes runs/audit/grading_audit.csv: a random sample of meanings graded by the measuring instrument in
the swarm runs, half graded correct and half wrong, in random order and without the instrument's verdict, with an
empty column 'your verdict' (Y = same answer as gold); the verdicts are in grading_audit_key.csv.
Refuses to overwrite either file. No calls are made.
"""
import argparse, csv, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--planted", required=True)
ap.add_argument("--swarms", nargs="+", required=True)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
rng = random.Random(a.seed)
out = ROOT / "runs" / "audit"; out.mkdir(parents=True, exist_ok=True)
for f in ("cases_audit.csv", "grading_audit.csv"):
    if (out / f).exists():
        raise SystemExit(f"{out / f} exists: not overwritten")
fmt = lambda S: " || ".join(f"[{s['answer']}] {s.get('justification') or '(none)'}" for s in S)

cases = []
seen = set()
for l in open(Path(a.planted) / "planted.jsonl"):
    r = json.loads(l)
    for t in r.get("trials", []):
        if t["accounts"] != "split":
            continue
        key = (r["qid"], t["receiver"], t["n_alt"])
        if key in seen:
            continue
        seen.add(key)
        for side, text in t["account_texts"][1:]:
            src = [t["own"]] if side == "for" else t["alternatives"]
            cases.append(dict(source="planted", qid=r["qid"], question=r["question"], answer=t["own"]["answer"],
                              side=side, case=text, justifications=fmt(src)))
planted = cases
swarm = []
for d in a.swarms:
    for l in open(Path(d) / "mediated.jsonl"):
        r = json.loads(l)
        if r.get("skipped"):
            continue
        for t in range(1, len(r["rounds"])):
            prev = [x["statement"] for x in r["rounds"][t - 1]]
            for i, x in enumerate(r["rounds"][t]):
                acc = x.get("accounts")
                if not acc or not isinstance(acc[0], list):
                    continue
                mine = set(x["display"]["groups"][x["display"]["own_group"]])
                hood = sorted({j for G in x["display"]["groups"] for j in G})
                agree = [prev[j] for j in hood if j in mine]
                disagree = [prev[j] for j in hood if j not in mine]
                for side, text in acc[1:]:
                    swarm.append(dict(source=Path(d).name, qid=r["qid"], question=r["question"],
                                      answer=prev[i]["answer"], side=side, case=text,
                                      justifications=fmt(agree if side == "for" else disagree)))
sample = rng.sample(planted, min(a.n // 2, len(planted))) + rng.sample(swarm, min(a.n - a.n // 2, len(swarm)))
rng.shuffle(sample)
with open(out / "cases_audit.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["row", "source", "qid", "question", "answer", "side", "justifications", "case",
                                      "N1", "N2", "note"])
    w.writeheader()
    for k, c in enumerate(sample, 1):
        w.writerow(dict(c, row=k, N1="", N2="", note=""))

graded = {True: [], False: []}
for d in a.swarms:
    meta = json.load(open(Path(d) / "meanings.json"))
    for qid, m in meta.items():
        for k, ok in m.get("correct", {}).items():
            if m["reps"][int(k)] != "NONE":
                graded[bool(ok)].append(dict(source=Path(d).name, qid=qid, question=m["question"], gold=m["gold"],
                                             answer=m["reps"][int(k)], instrument="Y" if ok else "N"))
rows = []
for v in (True, False):
    uniq = list({(g["qid"], g["answer"]): g for g in graded[v]}.values())
    rows += rng.sample(uniq, min(a.n // 2, len(uniq)))
rng.shuffle(rows)
with open(out / "grading_audit.csv", "w", newline="") as f, open(out / "grading_audit_key.csv", "w", newline="") as fk:
    w = csv.DictWriter(f, fieldnames=["row", "source", "qid", "question", "gold", "answer", "your verdict", "note"])
    wk = csv.DictWriter(fk, fieldnames=["row", "instrument"])
    w.writeheader(); wk.writeheader()
    for k, g in enumerate(rows, 1):
        w.writerow({**{x: g[x] for x in ("source", "qid", "question", "gold", "answer")}, "row": k,
                    "your verdict": "", "note": ""})
        wk.writerow({"row": k, "instrument": g["instrument"]})
print(f"wrote {len(sample)} cases ({len(planted)} planted and {len(swarm)} swarm cases available) and "
      f"{len(rows)} graded meanings to {out}")
