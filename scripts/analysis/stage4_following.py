"""Stage 4 replays: following of unanimous neighbours by uninformed agents, compared with the original swarm seat
and with Model A on the same views."""
import sys, json, numpy as np, collections
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import load_params, read_jsonl
import learning_diagnose as D
S4 = sys.argv[1] if len(sys.argv) > 1 else 'real/runs/learning/20261128-100833-stage4'
params = load_params(sys.argv[2] if len(sys.argv) > 2 else 'real/runs/learning/v3-stage3-fit/params.json')
probs = P.load_problems('real/data/learning/stage4/problems.json')
chains = {c['key']: c for c in json.loads(Path('real/data/learning/stage4/trials.json').read_text())}
orig = {s['pid']: s for s in read_jsonl('real/runs/learning/train/swarms.jsonl')}
jobs = {j['pid']: j for j in json.loads(Path('real/data/learning/training/jobs.json').read_text())}
rows = [json.loads(l) for l in open(Path(S4) / 'trials.jsonl')]
by = collections.defaultdict(dict)
for r in rows:
    by[(r['chain'], r['type'])][r['t']] = r
out = collections.defaultdict(list); acc = collections.defaultdict(list)
for (ck, g), rs in by.items():
    ch = chains[ck.rsplit('-', 1)[0]] if ck not in chains else chains[ck]
    sw = orig[ch['pid']]; p = probs[ch['pid']]; i = ch['seat']; adj = jobs[ch['pid']]['adj']
    nb = [j for j in range(len(sw['types'])) if adj[i][j]]
    A = [[m['a'] for m in row] for row in sw['msgs']]
    for t in sorted(rs):
        r = rs[t]; v = r['view']
        acc[('replay', t)].append(r['a'] == p.truth); acc[('original seat', t)].append(A[t][i] == p.truth)
        if t == 0: continue
        prev = rs[t - 1]['a']
        if D.informed(p, v['record']) or prev == p.truth: continue
        last = [A[t - 1][j] for j in nb]
        n_t = sum(x == p.truth for x in last)
        if n_t == 0: continue
        run_ = 0
        for s_ in range(t - 1, -1, -1):
            if all(A[s_][j] == p.truth for j in nb) if n_t == len(nb) else any(A[s_][j] == p.truth for j in nb): run_ += 1
            else: break
        rec = v['record']
        standing = [y for y in range(p.K) if not any(p.clues[c].kind == 'elim' and y in p.clues[c].elim for c in rec)]
        own_out = prev not in standing
        key = (f"own answer {'ruled out' if own_out else 'standing  '}", f"{'all' if n_t == len(nb) else 'some'} neighbours on truth", f"for {min(run_, 3)}{'+' if run_ >= 3 else ''} round(s)")
        pa, _, _, _ = D.model_step(p, v, params[g])
        out[key].append((r['a'] == p.truth, pa[p.truth], g))
print('Stage 4 replays. Uninformed agent, not on the truth; neighbours (replayed real messages) state the truth. Adopts it:')
for k in sorted(out):
    v = out[k]
    if len(v) < 5: continue
    print(f"  {' | '.join(k):<66} n={len(v):<4} replay {np.mean([x[0] for x in v]):.2f}  model {np.mean([x[1] for x in v]):.2f}")
print('accuracy by round (replay agent vs the original agent at that seat):')
for lab in ('replay', 'original seat'):
    print(f"  {lab:<14}", [round(float(np.mean(acc[(lab, t)])), 2) for t in range(9)])
per = collections.defaultdict(list)
for k, v in out.items():
    if k[1].startswith('all'):
        for x in v: per[x[2]].append(x)
print('by LLM, all neighbours on truth:', {g: (len(v), round(np.mean([x[0] for x in v]), 2), round(np.mean([x[1] for x in v]), 2)) for g, v in per.items()})
