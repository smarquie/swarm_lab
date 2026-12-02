"""Real swarms under two prompts (same problems, seats and LLM types): accuracy, agreement, clue flow, relaying,
following. Usage: python scripts/analysis/compare_prompts.py DEV_A TRAIN_A DEV_B TRAIN_B [labelA labelB]"""
import sys, json, collections, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D

def load(run):
    st = json.loads((Path(run) / 'meta.json').read_text()).get('set')
    probs = P.load_problems(Path('real/data/learning') / st / 'problems.json'); D._PROBS.update(probs)
    jobs = {j['pid']: j for j in json.loads((Path('real/data/learning') / st / 'jobs.json').read_text())}
    out = []
    for sw in read_jsonl(Path(run) / 'swarms.jsonl'):
        sw = dict(sw); sw['adj'] = jobs[sw['pid']]['adj']; out.append((probs[sw['pid']], sw))
    return out

def stats(sws):
    S = collections.defaultdict(lambda: collections.defaultdict(list))
    for p, sw in sws:
        c = sw['cell']; A = np.array([[m['a'] for m in row] for row in sw['msgs']]); T = len(A) - 1
        adj = np.array(sw['adj'])
        fl = D.flow(p, sw)
        for t in range(T + 1):
            S[c][('acc', t)].append(fl[t][2]); S[c][('inf', t)].append(fl[t][0])
        agree = [A[0, i] == A[0, j] for i in range(len(A[0])) for j in range(len(A[0])) if adj[i][j]]
        S[c]['r0 agreement'].append(np.mean(agree))
        S[c]['final consensus'].append(float(len(set(A[T])) == 1))
        S[c]['final all correct'].append(float(all(A[T] == p.truth)))
        if sw['arm'] == 'answers':
            continue
        for e in D.events(p, sw):
            v = sw['views'][e['t']][e['i']]
            if e['t'] >= 2 and e['prev_cites']:
                S[c]['repeats exact list'].append(sorted(e['cites']) == sorted(e['prev_cites']))
            S[c]['clues cited per message'].append(len(e['cites']))
            miss = {x for m in e['nb_lacks'].values() for x in m if p.clues[x].kind == 'elim'}
            for x in miss:
                src = v['record'][x]
                age = 'own' if src[0] == 'own' else ('new' if e['t'] - (src[1] + 1) == 0 else 'older')
                S[c][f'passes on lacking clue ({age})'].append(x in e['cites'])
            # following: uninformed, not on truth, all neighbours on truth
            if not e['informed'] and e['prev'] != p.truth and e['nb_prev'] and all(b == p.truth for b in e['nb_prev']):
                S[c]['uninformed follows unanimous truth'].append(e['a'] == p.truth)
    return S

def main():
    da, ta, db, tb = sys.argv[1:5]
    la, lb = (sys.argv[5:7] if len(sys.argv) > 6 else ('ls-1', 'ls-2'))
    SA = stats(load(da) + load(ta)); SB = stats(load(db) + load(tb))
    cells = sorted(SA)
    keys = ['r0 agreement', 'final consensus', 'final all correct', 'repeats exact list', 'clues cited per message',
            'passes on lacking clue (own)', 'passes on lacking clue (new)', 'passes on lacking clue (older)',
            'uninformed follows unanimous truth']
    for c in cells:
        print(f'== {c}')
        print(f"   accuracy r0..8   {la}: {[round(float(np.mean(SA[c][('acc', t)])), 2) for t in range(9)]}")
        print(f"                    {lb}: {[round(float(np.mean(SB[c][('acc', t)])), 2) for t in range(9)]}")
        if 'answers' not in c:
            print(f"   informed r0..8   {la}: {[round(float(np.mean(SA[c][('inf', t)])), 2) for t in range(9)]}")
            print(f"                    {lb}: {[round(float(np.mean(SB[c][('inf', t)])), 2) for t in range(9)]}")
        for k in keys:
            a, b = SA[c].get(k), SB[c].get(k)
            if a and b:
                print(f'   {k:<36} {la} {np.mean(a):.2f} (n={len(a)})   {lb} {np.mean(b):.2f} (n={len(b)})')
    print('== ALL full/evidence cells pooled')
    for k in keys[3:]:
        a = sum((SA[c].get(k, []) for c in cells), []); b = sum((SB[c].get(k, []) for c in cells), [])
        if a and b:
            print(f'   {k:<36} {la} {np.mean(a):.2f} (n={len(a)})   {lb} {np.mean(b):.2f} (n={len(b)})')

if __name__ == '__main__':
    main()
