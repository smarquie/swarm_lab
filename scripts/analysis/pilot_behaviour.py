"""Pilot swarms (one citation slot): accuracy and clue flow by round, and what agents put in the slot."""
import sys, json, collections, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D
run = sys.argv[1]
st = json.loads((Path(run) / 'meta.json').read_text())['set']
probs = P.load_problems(Path('real/data/learning') / st / 'problems.json'); D._PROBS.update(probs)
jobs = {j['pid']: j for j in json.loads((Path('real/data/learning') / st / 'jobs.json').read_text())}
S = collections.defaultdict(lambda: collections.defaultdict(list))
for sw in read_jsonl(Path(run) / 'swarms.jsonl'):
    sw = dict(sw); sw['adj'] = jobs[sw['pid']]['adj']; p = probs[sw['pid']]; c = sw['cell']
    A = np.array([[m['a'] for m in row] for row in sw['msgs']]); T = len(A) - 1; adj = np.array(sw['adj'])
    fl = D.flow(p, sw)
    for t in range(T + 1):
        S[c][('acc', t)].append(fl[t][2]); S[c][('inf', t)].append(fl[t][0])
    S[c]['final all correct'].append(float(all(A[T] == p.truth)))
    S[c]['ever informed (all agents) by end'].append(fl[T][0])
    S[c]['r0 agreement'].append(np.mean([A[0, i] == A[0, j] for i in range(len(A[0])) for j in range(len(A[0])) if adj[i][j]]))
    for e in D.events(p, sw):
        v = sw['views'][e['t']][e['i']]
        miss = {x for m in e['nb_lacks'].values() for x in m if p.clues[x].kind == 'elim'}
        cited = e['cites'][0] if e['cites'] else None
        S[c]['slot used'].append(cited is not None)
        if cited is not None:
            src = v['record'][cited][0]
            S[c]['slot: own clue'].append(src == 'own')
            S[c]['slot: news to some neighbour'].append(cited in miss)
            S[c]['slot: same clue as last round'].append(cited in e['prev_cites'])
        if miss:
            S[c]['holding a lacking clue: passes one on'].append(cited in miss)
            S[c]['holding a lacking clue: restates a known clue instead'].append(cited is not None and cited not in miss)
            S[c]['holding a lacking clue: cites nothing'].append(cited is None)
            S[c][('holds', min(e['t'], 10))].append(1)
        S[c][('rounds', min(e['t'], 10))].append(1)
for c in sorted(S):
    print('==', c)
    print('   accuracy r0..12', [round(float(np.mean(S[c][('acc', t)])), 2) for t in range(13)])
    print('   informed r0..12', [round(float(np.mean(S[c][('inf', t)])), 2) for t in range(13)])
    print('   share of agent-rounds holding a lacking clue, r1..10+', [round(len(S[c][('holds', t)]) / max(len(S[c][('rounds', t)]), 1), 2) for t in range(1, 11)])
    for k in ['final all correct', 'ever informed (all agents) by end', 'r0 agreement', 'slot used', 'slot: own clue', 'slot: news to some neighbour', 'slot: same clue as last round', 'holding a lacking clue: passes one on', 'holding a lacking clue: restates a known clue instead', 'holding a lacking clue: cites nothing']:
        v = S[c][k]; print(f'   {k:<52} {np.mean(v):.2f} (n={len(v)})')
