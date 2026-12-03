import sys, json, collections, numpy as np
sys.path[:0] = ['.']
from swarm_lab.learning import problems as P
from swarm_lab.topology.propagation import alive, is_informed
probs = P.load_problems('data/topocheck/pilot/problems.json')
jobs = {j['key']: j for j in json.load(open('data/topocheck/pilot/jobs.json'))}
T = 20
agg = collections.defaultdict(collections.Counter)
for l in open('runs/topocheck/20261203-073943-swarms-pilot-ls-4/swarms.jsonl'):
    r = json.loads(l); j = jobs[r['key']]; p = probs[r['pid']]
    A = np.array([[m['a'] for m in row] for row in r['msgs']])
    last = A[T]; v, c = np.unique(last, return_counts=True); k = int(np.argmax(c))
    stuck = c[k] > 8 and v[k] != p.truth
    # all clues ever cited by anyone
    cited = {cc for row in r['msgs'] for m in row for cc in (m['cites'] or [])}
    swarm_info = is_informed(p, list(cited) + [cc for s in p.seats for cc in s][:0])
    allclues_informed = is_informed(p, list(p.clues))
    tag = (j['cell'], 'stuck' if stuck else 'ok')
    agg[tag]['swarms'] += 1
    agg[tag]['union_of_citations_informs'] += swarm_info
    for i in range(16):
        rec = list(r['views'][T][i]['record'])
        a = int(last[i]); al = alive(p, rec)
        g = j['types'][i]
        key = 'right' if a == p.truth else ('wrong, own record rules it out' if not al[a] else
              ('wrong, record still allows it' ))
        agg[tag][key] += 1
        agg[(j['cell'], 'type', g)][key] += 1
        agg[tag]['informed agents'] += is_informed(p, rec)
for k in sorted(agg, key=str):
    print(k, dict(agg[k]))
