import sys, json, collections, numpy as np
sys.path[:0] = ['.']
exec(open('scripts/analysis/ahead_of_information.py').read().split("if len(sys.argv) > 1")[0])
from swarm_lab.learning import problems as P
res = collections.defaultdict(lambda: [0, 0])
for name, sets in SETS.items():
    for run, data in sets:
        probs = P.load_problems(data + '/problems.json')
        for line in open(run + '/swarms.jsonl'):
            r = json.loads(line); p = probs[r['pid']]; T = len(r['msgs']) - 1; N = len(r['types'])
            said = [[r['msgs'][t][i]['a'] for i in range(N)] for t in range(T + 1)]
            for t in range(1, T + 1):
                for i in range(N):
                    rec = r['views'][t][i]['record']; al = PG.alive(p, rec); S = [x for x in range(p.K) if al[x]]
                    if len(S) != 2 or p.truth not in S: continue
                    nbx = any(said[s][j] == p.truth for s in range(t) for j in r['order'][i])
                    other = [x for x in S if x != p.truth][0]
                    lp = p.log_post([c for c in p.shared])     # what the shared witnesses say
                    wit = 'witnesses favour the other' if lp[other] > lp[p.truth] else 'witnesses favour x*'
                    k = (r['types'][i], 'neighbour had said x*' if nbx else 'no neighbour had said x*', wit)
                    res[k][0] += 1; res[k][1] += said[t][i] == p.truth
for k in sorted(res):
    n, x = res[k]
    if n > 200: print(f'{k[0]:9s} {k[1]:26s} {k[2]:28s} n {n:6d}  states x* {x / n:.2f}')
