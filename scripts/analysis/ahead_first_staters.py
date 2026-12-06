import sys, json, collections, numpy as np
sys.path[:0] = ['.']
exec(open('scripts/analysis/ahead_of_information.py').read().split("if len(sys.argv) > 1")[0])
from swarm_lab.learning import problems as P
for name, sets in SETS.items():
    c = collections.Counter(); nbcase = collections.Counter(); lead = []; keep = collections.Counter(); bytype=collections.Counter(); typeseat=collections.Counter()
    for run, data in sets:
        probs = P.load_problems(data + '/problems.json')
        for line in open(run + '/swarms.jsonl'):
            r = json.loads(line); p = probs[r['pid']]; T = len(r['msgs']) - 1; N = len(r['types'])
            said = [[r['msgs'][t][i]['a'] for i in range(N)] for t in range(T + 1)]
            if any(a == p.truth for a in said[0]): continue
            for t in range(1, T + 1):
                st = [i for i in range(N) if said[t][i] == p.truth]
                if not st: continue
                for i in st:
                    rec = r['views'][t][i]['record']
                    if PG.is_informed(p, rec):
                        c['informed'] += 1; continue
                    al = PG.alive(p, rec); S = [x for x in range(p.K) if al[x]]
                    c[f'uninformed, {len(S)} standing'] += 1
                    bytype[r['types'][i]] += 1
                    others = [x for x in S if x != p.truth]
                    nbprev = [said[t - 1][j] for j in r['order'][i]]
                    if any(a in others for a in nbprev): nbcase['a neighbour states the other standing candidate'] += 1
                    elif all(a not in S for a in nbprev): nbcase['every neighbour states a candidate this agent has eliminated'] += 1
                    else: nbcase['other'] += 1
                    # did it keep x* next round, and when did it become informed
                    if t < T: keep['kept x* next round' if said[t + 1][i] == p.truth else 'dropped x* next round'] += 1
                    ti = next((s for s in range(t, T + 1) if PG.is_informed(p, r['views'][s][i]['record'])), None)
                    if ti is not None: lead.append(ti - t)
                break
    print('==', name, dict(c)); print('  neighbours at the previous round:', dict(nbcase)); print('  ', dict(keep), ' rounds until informed: mean %.1f' % np.mean(lead) if lead else '', ' by type', dict(bytype))
