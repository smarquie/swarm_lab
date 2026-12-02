"""Stage R: referee error rates (paper, Assumption on referees and Proposition on identification).

    python scripts/referee_rates.py runs/<mediated run> [...]

Every pair of answers judged in the given runs is an item. For each referee it reports alpha_r = Pr(SAME | the
measuring instrument puts the answers in different meanings) and beta_r = Pr(DIFFERENT | same meaning), then the
same rates estimated by EM from the three referees' judgements alone, without the instrument, and how often the
referees' majority disagrees with the instrument. No calls are made.
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("runs", nargs="+")
a = ap.parse_args()
items = {}
for d in a.runs:
    for l in open(f"{d}/mediated.jsonl"):
        r = json.loads(l)
        if r.get("skipped"):
            continue
        for t in range(1, len(r["rounds"])):
            prev = r["rounds"][t - 1]
            for x in r["rounds"][t]:
                for ref, pairs in (x.get("judgements") or {}).items():
                    for k, z in pairs.items():
                        i, j = sorted(map(int, k.split("-")))
                        it = items.setdefault((d, r["qid"], t, i, j),
                                              {"e": int(prev[i]["statement"]["cluster"] == prev[j]["statement"]["cluster"])})
                        it[ref] = int(z)
refs = sorted({k for it in items.values() for k in it if k != "e"})
full = [it for it in items.values() if all(r in it for r in refs)]
print(f"{len(items)} judged pairs in {len(a.runs)} runs; {len(full)} judged by all of {refs}; "
      f"share in one meaning {np.mean([it['e'] for it in items.values()]):.3f}")
print("against the measuring instrument:")
for r in refs:
    d = [it for it in items.values() if r in it]
    al = np.mean([it[r] for it in d if it["e"] == 0]); be = 1 - np.mean([it[r] for it in d if it["e"] == 1])
    print(f"  {r:13s} n {len(d):6d}  alpha {al:.4f}  beta {be:.4f}")
if len(refs) >= 3 and full:
    Z = np.array([[it[r] for r in refs] for it in full]); E = np.array([it["e"] for it in full])
    pi, al, be = 0.5, np.full(len(refs), 0.1), np.full(len(refs), 0.1)
    for _ in range(1000):
        l1 = pi * np.prod(np.where(Z == 1, 1 - be, be), 1); l0 = (1 - pi) * np.prod(np.where(Z == 1, al, 1 - al), 1)
        w = l1 / (l1 + l0); pi = w.mean()
        be = ((1 - Z) * w[:, None]).sum(0) / w.sum(); al = (Z * (1 - w)[:, None]).sum(0) / (1 - w).sum()
    print(f"EM from the referees alone: share in one meaning {pi:.3f}")
    for r, x, y in zip(refs, al, be):
        print(f"  {r:13s} alpha {x:.4f}  beta {y:.4f}")
    print(f"majority of the referees against the instrument: disagree on {np.mean((Z.sum(1) * 2 > len(refs)) != E):.4f} of pairs")
