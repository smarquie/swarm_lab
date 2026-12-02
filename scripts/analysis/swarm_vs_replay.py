"""Same LLM, same real messages: does an agent behave differently inside a live swarm than when the seat is replayed
to a fresh single agent (Stage 4m1 / 4m1b)? Compares, for the replayed seats only and for the same LLM as the
original seat: following a neighbour who just moved to the truth while not informed, and passing on a clue a
neighbour lacks."""
import sys, json, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D
R = Path('real/runs/learning')
pairs = [('20261128-184429-swarms-training-m1-ls-2', '20261128-184839-stage4m1-ls-2', 'training-m1'),
         ('20261129-174922-swarms-training-m1b-ls-2', '20261129-180219-stage4m1b-ls-2', 'training-m1b')]
S = collections.defaultdict(lambda: collections.defaultdict(list))
for swr, rpr, st in pairs:
    probs = P.load_problems(Path('real/data/learning') / st / 'problems.json')
    jobs = {j['pid']: j for j in json.loads((Path('real/data/learning') / st / 'jobs.json').read_text())}
    swarms = {s['pid']: s for s in read_jsonl(R / swr / 'swarms.jsonl')}
    reps = collections.defaultdict(dict)
    for r in read_jsonl(R / rpr / 'trials.jsonl'):
        if r['a'] is None or r['type'] != r['design']['original_type']:
            continue
        reps[(r['pid'], r['design']['seat'])][r['t']] = r
    for (pid, seat), byt in reps.items():
        sw = dict(swarms[pid]); sw['adj'] = jobs[pid]['adj']; p = probs[pid]
        A = np.array([[m['a'] for m in row] for row in sw['msgs']])
        adj = np.asarray(sw['adj']); nb = list(np.flatnonzero(adj[seat]))
        for t in range(2, len(sw['msgs'])):
            if t not in byt or (t - 1) not in byt:
                continue
            rr = byt[t]
            for who in ('swarm', 'replay'):
                if who == 'swarm':
                    rec = sw['views'][t][seat]['record']; prev = int(A[t - 1, seat]); a = int(A[t, seat])
                    cites = list(sw['msgs'][t][seat]['cites'] or [])
                else:
                    rec = rr['view']['record']; prev = int(byt[t - 1]['a']); a = int(rr['a']); cites = list(rr['cites'] or [])
                inf = D.informed(p, rec)
                sw_to_truth = any(A[t - 1, j] == p.truth and A[t - 2, j] != p.truth for j in nb)
                if not inf and prev != p.truth and sw_to_truth:
                    S[who]['not informed, a neighbour just moved to the truth: follows'].append(a == p.truth)
                if not inf and prev != p.truth and any(A[t - 1, j] == p.truth for j in nb):
                    S[who]['not informed, some neighbour on the truth: moves to the truth'].append(a == p.truth)
                lacks = set()
                for j in nb:
                    lacks |= {c for c in set(rec) - set(sw['views'][t][j]['record']) if p.clues[c].kind == 'elim'}
                if lacks:
                    S[who]['holds a clue a neighbour lacks: passes one on'].append(any(c in lacks for c in cites))
                    S[who]['holds a clue a neighbour lacks: cites nothing'].append(len(cites) == 0)
for k in S['swarm']:
    s, r = S['swarm'][k], S['replay'][k]
    print(f'{k:<66} swarm {np.mean(s):.2f} (n={len(s)})   replay {np.mean(r):.2f} (n={len(r)})')
