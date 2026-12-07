"""Analysis of the joint-reasoning swarms (stage C): where records go, and why swarms are right or wrong.

    python scripts/joint/swarm_analysis.py --run RUN_DIR [--pilot PILOT_RUN_DIR]

1. gain: share right at the end minus at round 0, per swarm; sign test and paired comparisons between cells (the
   same 20 problems in every cell)
2. survivors: candidates that the records the swarm ever circulated (or held anywhere) cannot rule out; is the final
   answer one of them; is x* the only one
3. deduction versus answer: agents stating x* while their own record still leaves rivals standing
4. stranded records: needed records never sent by anyone, by kind; when needed records first leave their holder
5. by LLM: final share right; share of their own needed records they ever send; repeats
6. same problem, different cells; pilot versus full run on identical jobs (run-to-run variation)
Writes RUN_DIR/analysis.json."""
import sys, json, argparse, collections
import numpy as np
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.joint import problems as J

P = {}


def load_design(run):
    meta = json.loads((Path(run) / 'meta.json').read_text())
    D = ROOT / 'data/joint' / Path(meta.get('design', 'data/joint/swarms')).name
    P.update(J.load_problems(D / 'problems.json'))


def sign_test(d):
    d = [x for x in d if x != 0]
    n, k = len(d), sum(1 for x in d if x > 0)
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def perm_paired(a, b, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    obs = abs(d.mean())
    s = rng.choice([-1, 1], (n, len(d)))
    return float((np.abs((s * d).mean(1)) >= obs - 1e-12).mean())


def analyse(r):
    p = P[r['pid']]
    x, K, N = p.truth, p.K, len(r['types'])
    need = set(c for S in p.meta['combos'] for c in S)
    msgs = r['msgs']
    sent_by = collections.defaultdict(set)
    first_sent = {}
    for t, row in enumerate(msgs):
        for i, m in enumerate(row):
            for c in m['send']:
                sent_by[c].add(i)
                first_sent.setdefault(c, t)
    circulated = set(sent_by)
    held = set(c for s in p.seats for c in s)
    surv_circ = sorted(set(range(K)) - J.eliminated(p, list(circulated)))
    final = [m['a'] for m in msgs[-1]]
    maj = collections.Counter(final).most_common(1)[0][0]
    stranded = [c for c in need if c not in circulated]
    seat_node = r['node_of_seat']
    own = {}
    for s, ids in enumerate(p.seats):
        for c in ids:
            own[c] = seat_node[s]
    # agent-level: stated x* at the end while own record leaves rivals standing
    beyond = sum(1 for m in msgs[-1] if m['a'] == x and len(m['could']) < K - 1)
    right = sum(1 for m in msgs[-1] if m['a'] == x)
    # by LLM
    by = collections.defaultdict(lambda: dict(right=0, n=0, own_needed=0, own_needed_sent=0, sends=0, repeats=0))
    for i, g in enumerate(r['types']):
        b = by[g]
        b['n'] += 1
        b['right'] += final[i] == x
        mine = [c for c, nd in own.items() if nd == i and c in need]
        sent_i = [c for row in msgs for c in row[i]['send']]
        b['own_needed'] += len(mine)
        b['own_needed_sent'] += sum(1 for c in mine if c in sent_i)
        b['sends'] += len(sent_i)
        b['repeats'] += len(sent_i) - len(set(sent_i))
    # redundant sends: a record sent to neighbours who all already held it
    return dict(key=r['key'], cell=r['cell'], pid=r['pid'], acc0=r['outcomes']['accuracy'][0],
                accT=r['outcomes']['accuracy'][-1], curve=r['outcomes']['accuracy'],
                maj_right=maj == x, maj=maj, survivors=surv_circ, x_only_survivor=surv_circ == [x],
                maj_is_survivor=maj in surv_circ, stranded=[(c, p.clues[c].kind) for c in stranded],
                first_sent=[first_sent.get(c) for c in need], beyond=beyond, right=right,
                could_final=float(np.mean([len(m['could']) / (K - 1) for m in msgs[-1]])), by=dict(by))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--pilot')
    a = ap.parse_args()
    load_design(a.run)
    rows = [json.loads(l) for l in open(Path(a.run) / 'swarms.jsonl')]
    A = [analyse(r) for r in rows]
    cells = list(dict.fromkeys(x['cell'] for x in A))
    out = {}

    print('1. Gain from deliberation (share right at the end minus round 0; same 20 problems per cell)')
    for c in cells:
        xs = [x for x in A if x['cell'] == c]
        d = [x['accT'] - x['acc0'] for x in xs]
        out.setdefault(c, {})['gain'] = dict(mean=float(np.mean(d)), p_sign=sign_test(d),
                                             majority_right=float(np.mean([x['maj_right'] for x in xs])))
        print(f"   {c:11s} alone {np.mean([x['acc0'] for x in xs]):.2f} -> end {np.mean([x['accT'] for x in xs]):.2f}  "
              f"gain {np.mean(d):+.2f}  (sign test p = {sign_test(d):.2g}; swarms with a right majority "
              f"{sum(x['maj_right'] for x in xs)}/{len(xs)})")
    byp = {c: {x['pid']: x['accT'] for x in A if x['cell'] == c} for c in cells}
    pids = sorted(byp[cells[0]])
    print('   paired by problem (end share), permutation p:')
    pairs = [('complete', 'ring-near'), ('circ4-far', 'ring-far'), ('ring-near', 'ring-far'), ('ring-far', 'oneway-far'),
             ('complete', 'circ4-far'), ('complete', 'isolated'), ('circ4-far', 'isolated'), ('ring-far', 'isolated'),
             ('complete', 'ring-far')]
    out['pairs'] = {}
    for u, v in pairs:
        if u in byp and v in byp and set(byp[u]) == set(byp[v]):
            pa = perm_paired([byp[u][q] for q in pids], [byp[v][q] for q in pids])
            out['pairs'][f'{u}|{v}'] = pa
            print(f'     {u} vs {v}: {np.mean([byp[u][q] for q in pids]):.2f} vs {np.mean([byp[v][q] for q in pids]):.2f}, p = {pa:.3g}')

    print('\n2. Survivors: candidates the records the swarm circulated cannot rule out')
    for c in cells:
        xs = [x for x in A if x['cell'] == c]
        only = sum(x['x_only_survivor'] for x in xs)
        wrong = [x for x in xs if not x['maj_right']]
        ws = sum(x['maj_is_survivor'] for x in wrong)
        rights_not_only = sum(1 for x in xs if x['maj_right'] and not x['x_only_survivor'])
        out[c]['survivors'] = dict(x_only=only, wrong=len(wrong), wrong_on_survivor=ws, right_without_proof=rights_not_only,
                                   mean_survivors=float(np.mean([len(x['survivors']) for x in xs])))
        print(f"   {c:11s} circulated records leave only x*: {only}/{len(xs)}; mean candidates left "
              f"{np.mean([len(x['survivors']) for x in xs]):.1f}; wrong majorities {len(wrong)}, of which on a "
              f"candidate never ruled out {ws}; right majorities without the swarm ruling out every rival {rights_not_only}")

    print('\n3. Agents right at the end whose own record does not rule out every rival')
    for c in cells:
        xs = [x for x in A if x['cell'] == c]
        R_ = sum(x['right'] for x in xs); B = sum(x['beyond'] for x in xs)
        out[c]['beyond'] = dict(right=R_, without_full_record=B,
                                could_final=float(np.mean([x['could_final'] for x in xs])))
        print(f"   {c:11s} right {R_}, of which without a record that rules out every rival {B} "
              f"({B / max(R_, 1):.0%}); mean share of rivals an agent's record rules out at the end "
              f"{np.mean([x['could_final'] for x in xs]):.2f}")

    print('\n4. Stranded records (needed, never sent by anyone)')
    kinds_all = collections.Counter(k for x in A for _, k in x['stranded'])
    for c in cells:
        xs = [x for x in A if x['cell'] == c]
        st = collections.Counter(k for x in xs for _, k in x['stranded'])
        fs = [t for x in xs for t in x['first_sent'] if t is not None]
        out[c]['stranded'] = dict(per_swarm=float(np.mean([len(x['stranded']) for x in xs])), kinds=dict(st),
                                  swarms_with=sum(1 for x in xs if x['stranded']))
        print(f"   {c:11s} swarms with a stranded record {sum(1 for x in xs if x['stranded'])}/{len(xs)}; "
              f"kinds {dict(st)}; needed records first sent at round 0: {np.mean([t == 0 for t in fs]):.0%}")
    # which kind of needed record is stranded, relative to how many there are
    tot = collections.Counter()
    for x in A:
        p = P[x['pid']]
        for S in p.meta['combos']:
            pass
    need_kinds = collections.Counter()
    for x in A:
        p = P[x['pid']]
        for c in set(c for S in p.meta['combos'] for c in S):
            need_kinds[p.clues[c].kind] += 1
    print('   stranding rate by kind (all swarms): ' + ', '.join(
        f'{k} {kinds_all[k]}/{need_kinds[k]} ({kinds_all[k] / need_kinds[k]:.1%})' for k in need_kinds))
    out['stranding_by_kind'] = {k: [kinds_all[k], need_kinds[k]] for k in need_kinds}
    # does a stranded record decide the outcome?
    with_s = [x for x in A if x['stranded'] and x['cell'] != 'oneway-far']
    no_s = [x for x in A if not x['stranded'] and x['cell'] != 'oneway-far']
    print(f"   two-way networks: right majority with a stranded record {np.mean([x['maj_right'] for x in with_s]):.2f} "
          f"(n={len(with_s)}), without {np.mean([x['maj_right'] for x in no_s]):.2f} (n={len(no_s)})")

    print('\n5. By LLM (all cells)')
    tot = collections.defaultdict(lambda: collections.Counter())
    for x in A:
        for g, b in x['by'].items():
            tot[g].update(b)
    out['by_llm'] = {}
    for g, b in sorted(tot.items()):
        out['by_llm'][g] = dict(b)
        print(f"   {g:9s} right at the end {b['right'] / b['n']:.2f}; own needed records ever sent "
              f"{b['own_needed_sent'] / max(b['own_needed'], 1):.2f}; repeat sends {b['repeats'] / max(b['sends'], 1):.0%}")

    print('\n6. Same problem across cells (end share right; rows = problems)')
    for q in pids:
        print(f'   {q}: ' + ' '.join(f'{byp[c][q]:.2f}' if q in byp[c] else '  -  ' for c in cells))
    if a.pilot:
        pil = {json.loads(l)['key']: json.loads(l) for l in open(Path(a.pilot) / 'swarms.jsonl')}
        full = {r['key']: r for r in rows}
        print('\n   pilot vs full run on identical jobs (end share right):')
        for k in pil:
            if k in full:
                print(f"     {k}: pilot {pil[k]['outcomes']['accuracy'][-1]:.2f}, full {full[k]['outcomes']['accuracy'][-1]:.2f}")
    (Path(a.run) / 'analysis.json').write_text(json.dumps(dict(summary=out, swarms=A), indent=1, default=str))


if __name__ == '__main__':
    main()
