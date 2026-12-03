import sys, json, collections, numpy as np
sys.path[:0] = ['.']
from swarm_lab.learning import problems as P
probs = P.load_problems('data/topocheck/pilot/problems.json')
jobs = {j['key']: j for j in json.load(open('data/topocheck/pilot/jobs.json'))}
T = 20
for l in open('runs/topocheck/20261203-073943-swarms-pilot-ls-4/swarms.jsonl'):
    r = json.loads(l); j = jobs[r['key']]; p = probs[r['pid']]
    A = np.array([[m['a'] for m in row] for row in r['msgs']])
    last = A[T]; v, c = np.unique(last, return_counts=True); k = int(np.argmax(c)); w = int(v[k])
    if not (c[k] > 8 and w != p.truth): continue
    ref = [cid for cid, cl in p.clues.items() if cl.kind == 'elim' and cl.lam[w] == 0]
    print(f"\n{r['key']} wrong answer {w} held by {c[k]}/16, truth {p.truth}; refuting clues {ref}; K={p.K}")
    for cid in ref:
        holders = [i for i, s in enumerate(p.seats) if cid in s]
        for h in holders:
            cites = [r['msgs'][t][h]['cites'] for t in range(T + 1)]
            ans = A[:, h].tolist()
            own = p.seats[h]
            print(f"  holder {h} ({j['types'][h]}) owns {own}; answers {ans}")
            print(f"     cites {[x[0] if x else '-' for x in cites]}")
