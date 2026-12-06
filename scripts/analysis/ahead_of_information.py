import sys, json, collections, numpy as np
sys.path[:0] = ['.']
from swarm_lab.learning import problems as P
from swarm_lab.topology import propagation as PG
SETS = {
 'small': [('runs/learning_gpt/20261201-073326-swarms-validation3-ls-4','data/learning_gpt/validation3'),
           ('runs/learning_gpt_r0/20261201-161410-swarms-validation3-ls-4','data/learning_gpt_r0/validation3'),
           ('runs/learning_gpt_lean/20261202-142904-swarms-validation3-ls-4','data/learning_gpt_lean/validation3'),
           ('runs/learning_gpt_rho/20261204-065545-swarms-validation3-ls-4','data/learning_gpt_rho/validation3'),
           ('runs/learning_gpt_sat/20261204-134904-swarms-validation3-ls-4','data/learning_gpt_sat/validation3')],
 'big': [('runs/topocheck/20261203-073943-swarms-pilot-ls-4','data/topocheck/pilot'),
         ('runs/learning_gpt_rho/20261204-081843-swarms-pilot-ls-4','data/learning_gpt_rho/pilot'),
         ('runs/learning_gpt_sat/20261204-144606-swarms-pilot-ls-4','data/learning_gpt_sat/pilot')]}
if len(sys.argv) > 1: SETS = {'copies': [(sys.argv[1], sys.argv[2])]}
for name, sets in SETS.items():
    cat = collections.Counter(); first = collections.Counter(); bytype = collections.defaultdict(collections.Counter)
    unc = collections.defaultdict(lambda: [0, 0, 0.0])   # |S| -> [n uninformed agent-rounds, n stating x*, sum 1/|S|]
    nsw = 0; nswdisc = 0
    for run, data in sets:
        try: probs = P.load_problems(data + '/problems.json')
        except Exception as e: print('skip', data, e); continue
        for line in open(run + '/swarms.jsonl'):
            r = json.loads(line); p = probs.get(r['pid'])
            if p is None: continue
            nsw += 1
            E = set(p.elim_ids()); T = len(r['msgs']) - 1; N = len(r['types'])
            elim = {c: p.clues[c].rules_out if hasattr(p.clues[c], 'rules_out') else None for c in E}
            said = [[r['msgs'][t][i]['a'] for i in range(N)] for t in range(T + 1)]
            firsts = None
            for t in range(1, T + 1):
                for i in range(N):
                    rec = set(r['views'][t][i]['record']) if 'record' in r['views'][t][i] else None
                    inf = PG.is_informed(p, r['views'][t][i]['record'])
                    nb = r['order'][i] if isinstance(r['order'][i], list) else []
                    nb_said = any(said[s][j] == p.truth for s in range(t) for j in nb)
                    ok = said[t][i] == p.truth
                    if not inf:
                        S = [x for x in range(p.K) if PG.alive(p, r['views'][t][i]['record'])[x]]
                        if S:
                            u = unc[len(S)]; u[0] += 1; u[1] += ok; u[2] += 1 / len(S)
                    if ok:
                        k = 'informed' if inf else ('uninformed, a neighbour had said x*' if nb_said else 'uninformed, no neighbour had said x*')
                        cat[k] += 1; bytype[r['types'][i]][k] += 1
                stating = [i for i in range(N) if said[t][i] == p.truth]
                if stating and firsts is None and not any(a == p.truth for a in said[0]):
                    firsts = t
                    for i in stating:
                        inf = PG.is_informed(p, r['views'][t][i]['record'])
                        first['informed' if inf else 'uninformed'] += 1
            nswdisc += firsts is not None
    tot = sum(cat.values())
    print(f'== {name}: {nsw} swarms, {nswdisc} with x* first stated after round 0')
    for k, v in cat.most_common(): print(f'   correct statements {k:40s} {v:6d} {v / tot:.3f}')
    print('   first agents to state x*:', dict(first))
    for g, c in bytype.items():
        s = sum(c.values()); print(f'   {g:9s} correct statements made uninformed: {(s - c["informed"]) / s:.3f}  of which with no neighbour having said x*: {c["uninformed, no neighbour had said x*"] / s:.3f}')
    if unc:
        for k in sorted(unc):
            n, x, ch = unc[k]; print(f'   uninformed with {k} candidates standing: {n:6d} agent-rounds, state x* {x / n:.3f} (chance {ch / n:.3f})')
