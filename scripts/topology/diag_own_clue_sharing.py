import sys, json, collections, numpy as np
sys.path[:0] = ['.']
from swarm_lab.learning import problems as P
probs = P.load_problems('data/topocheck/pilot/problems.json')
jobs = {j['key']: j for j in json.load(open('data/topocheck/pilot/jobs.json'))}
T = 20
ever = collections.defaultdict(list); share_own = collections.defaultdict(list); first = collections.defaultdict(list)
for l in open('runs/topocheck/20261203-073943-swarms-pilot-ls-4/swarms.jsonl'):
    r = json.loads(l); j = jobs[r['key']]; p = probs[r['pid']]
    for h, seat in enumerate(p.seats):
        g = j['types'][h]
        el = [c for c in seat if p.clues[c].kind == 'elim']
        cites = [(r['msgs'][t][h]['cites'] or [None])[0] for t in range(T + 1)]
        share_own[(j['cell'], g)].append(np.mean([c in seat for c in cites]))
        for c in el:
            ts = [t for t, x in enumerate(cites) if x == c]
            ever[(j['cell'], g)].append(bool(ts)); first[(j['cell'], g)].append(ts[0] if ts else 99)
for k in sorted(ever):
    f = np.array(first[k])
    print(k, 'own elim clues ever cited %.2f (n=%d)' % (np.mean(ever[k]), len(ever[k])),
          '| cited by round 3 %.2f' % np.mean(f <= 3), '| share of messages citing an own clue %.2f' % np.mean(share_own[k]))
