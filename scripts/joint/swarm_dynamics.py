"""Swarm versus individual on the joint-reasoning swarms: speed, interactions, and how agents come to the answer.

    python scripts/joint/swarm_dynamics.py --run RUN_DIR [--calib CALIBRATION_RUN_DIR]

Definitions (per swarm; x* the true answer, K candidates, rounds 0..T):
  settle round of an agent   first round from which it states x* at every later round (None if wrong at the end)
  first-right agent          the agent(s) with the earliest settle round in the swarm
  majority / unanimity round first round with more than half / all agents stating x*
  delivery                   one record sent by one agent and received by one listener; novel if the listener did
                             not hold it
  proof                      the agent's record (own + received) rules out every rival (exact deduction)
  coverage                   the share of rivals ruled out by at least one agent's record (the proof spread across
                             agents)
  testimony                  at round s-1, some agent heard by the agent stated x*
  match                      the agent's record shows x* satisfying a rule about the person responsible
For every agent that settles on x* at round s > 0 (a switch), its state at s is recorded: how much its record rules
out, whether it holds a proof, how many agents it hears stated x* the round before, how many records it has
received and from how many original holders, and what its private reasoning mentions.
Writes RUN_DIR/dynamics.json."""
import sys, json, argparse, collections, re
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.joint import problems as J

P, JOBS = {}, {}


def load_design(run):
    """Problems and jobs of the design a run used (meta.json names it; the main run's meta does not)."""
    meta = json.loads((Path(run) / 'meta.json').read_text())
    D = ROOT / 'data/joint' / Path(meta.get('design', 'data/joint/swarms')).name
    P.update(J.load_problems(D / 'problems.json'))
    JOBS.update({j['key']: j for j in json.loads((D / 'jobs.json').read_text())})

RE_NBR = re.compile(r'neighbou?r|consensus|majority|most agents|others (say|state|believe|answer)|agree', re.I)
RE_FIT = re.compile(r'consistent with|matches|fits|satisf(y|ies)|only (one|candidate) (left|remaining|not)|'
                    r'(cannot|can\'t|not) (be )?ruled out|remaining candidate|survivor|process of elimination|'
                    r'not (been )?eliminated', re.I)


def rebuild(r):
    """Each agent's record at the start of every round, with the origin of each record."""
    p, job = P[r['pid']], JOBS[r['key']]
    adj = np.array(job['adj'])
    N, T = adj.shape[0], len(r['msgs'])
    seat_of_node = {n: s for s, n in enumerate(job['node_of_seat'])}
    holder = {}
    for s, ids in enumerate(p.seats):
        for c in ids:
            holder[c] = job['node_of_seat'][s]
    rec = [dict((c, ('own', 0)) for c in p.seats[seat_of_node[i]]) for i in range(N)]
    recs = []                      # recs[t][i]: dict id -> (origin, round received); state at the START of round t
    deliveries = []                # per round: (total, novel)
    for t in range(T):
        recs.append([dict(x) for x in rec])
        tot = nov = 0
        row = r['msgs'][t]
        for i in range(N):
            for j in np.flatnonzero(adj[i]):
                if j == i:
                    continue
                sent = row[j]['send']
                if 'send_to' in row[j]:                         # targeted protocol: only what j sent to i
                    st = row[j]['send_to']
                    c1 = st.get(str(i), st.get(i))
                    sent = [c1] if c1 else []
                for c in sent:
                    tot += 1
                    if c not in rec[i]:
                        nov += 1
                        rec[i][c] = ('recv', t)
        deliveries.append((tot, nov))
    return adj, holder, recs, deliveries


def settle_round(seq, x):
    if seq[-1] != x:
        return None
    s = len(seq) - 1
    while s > 0 and seq[s - 1] == x:
        s -= 1
    return s


def analyse(r):
    p = P[r['pid']]
    x, K = p.truth, p.K
    adj, holder, recs, deliv = rebuild(r)
    N, T = adj.shape[0], len(r['msgs'])
    A = np.array([[m['a'] for m in row] for row in r['msgs']])
    could = [[set(m['could']) for m in row] for row in r['msgs']]
    out = dict(key=r['key'], cell=r['cell'], pid=r['pid'], types=r['types'])
    n_right = (A == x).sum(1)
    out['curve'] = (n_right / N).tolist()
    out['majority_round'] = next((t for t in range(T) if n_right[t] > N / 2), None)
    out['unanimity_round'] = next((t for t in range(T) if n_right[t] == N), None)
    out['first_any'] = next((t for t in range(1, T) if n_right[t] > 0), None)
    out['proof_round'] = next((t for t in range(T) if any(len(c) == K - 1 for c in could[t])), None)
    out['coverage'] = [len(set().union(*could[t])) / (K - 1) for t in range(T)]
    out['max_could'] = [max(len(c) for c in could[t]) / (K - 1) for t in range(T)]
    out['mean_could'] = [float(np.mean([len(c) for c in could[t]])) / (K - 1) for t in range(T)]
    out['deliveries'] = deliv
    out['flips'] = int(sum((A[t] != A[t - 1]).sum() for t in range(1, T)))
    out['final_right'] = int(n_right[-1])
    fin = collections.Counter(A[-1]).most_common(1)[0][0]
    out['majority_answer'] = int(fin)
    out['majority_right'] = bool(fin == x and n_right[-1] > N / 2)
    out['wrong_kind'] = None
    if fin != x:
        union = set().union(*[set(recs[-1][i]) for i in range(N)]) | set(c for row in r['msgs'] for m in row for c in m['send'])
        out['wrong_kind'] = ('decoy' if fin == p.meta['decoy'] else 'other') + \
                            (', never ruled out by any agent' if all(fin not in c for c in could[-1]) else ', ruled out by some agent')
    # interactions before the majority is right
    mr = out['majority_round']
    if mr is not None:
        out['before_majority'] = dict(rounds=mr, agent_turns=N * mr, deliveries=int(sum(d[0] for d in deliv[:mr])),
                                      novel=int(sum(d[1] for d in deliv[:mr])),
                                      coverage=out['coverage'][mr], max_could=out['max_could'][mr])
    # switches
    sw = []
    for i in range(N):
        s = settle_round(list(A[:, i]), x)
        if s is None:
            continue
        rec_s = recs[s][i]
        heard = [int(j) for j in np.flatnonzero(adj[i]) if j != i]
        nb_x = sum(1 for j in heard if s > 0 and A[s - 1, j] == x)
        nb_conf = max([r['msgs'][s - 1][j]['kappa'] for j in heard if s > 0 and A[s - 1, j] == x] or [0.0])
        ids = list(rec_s) + list(p.shared)
        recv = [c for c, o in rec_s.items() if o[0] == 'recv']
        origins = set(holder[c] for c in recv) - {i}
        raw = r['msgs'][s][i].get('raw') or ''
        body = raw[: raw.rfind('{"probabilities"')] if '{"probabilities"' in raw else raw
        sw.append(dict(agent=i, type=r['types'][i], s=s, could=len(could[s][i]) / (K - 1),
                       proof=len(could[s][i]) == K - 1, survivors=K - len(could[s][i]),
                       nb_heard=len(heard), nb_x=nb_x, nb_conf=nb_conf, testimony=nb_x > 0,
                       match=x in J.matched(p, ids), received=len(recv), origins=len(origins),
                       mentions_nbrs=bool(RE_NBR.search(body)), mentions_fit=bool(RE_FIT.search(body)),
                       kappa=r['msgs'][s][i]['kappa'],
                       claims=len(r['msgs'][s][i].get('ruled_out') or {})))
    out['switches'] = sw
    out['first_right'] = min([w['s'] for w in sw], default=None)
    return out


def pct(x):
    return f'{100 * x:.0f}%'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--calib')
    a = ap.parse_args()
    load_design(a.run)
    rows = [json.loads(l) for l in open(Path(a.run) / 'swarms.jsonl')]
    S = [analyse(r) for r in rows]
    cells = list(dict.fromkeys(s['cell'] for s in S))
    res = dict(cells={})

    print('A. SPEED (rounds; mean over swarms that get there, with how many get there)')
    print(f"{'cell':11s} {'1st right':>10s} {'majority':>10s} {'unanimity':>10s} {'any proof':>10s} {'flips/agent':>11s}")
    for c in cells:
        xs = [s for s in S if s['cell'] == c]
        def m(k):
            v = [s[k] for s in xs if s[k] is not None]
            return f"{np.mean(v):4.1f} ({len(v):2d})" if v else '   - ( 0)'
        print(f"{c:11s} {m('first_right'):>10s} {m('majority_round'):>10s} {m('unanimity_round'):>10s} "
              f"{m('proof_round'):>10s} {np.mean([s['flips'] for s in xs]) / 8:11.1f}")
        res['cells'][c] = dict(first_right=[s['first_right'] for s in xs], majority=[s['majority_round'] for s in xs],
                               unanimity=[s['unanimity_round'] for s in xs], proof=[s['proof_round'] for s in xs])

    print('\nB. INTERACTIONS BEFORE THE MAJORITY IS RIGHT (swarms whose majority becomes right)')
    print(f"{'cell':11s} {'n':>3s} {'rounds':>7s} {'turns':>6s} {'deliveries':>11s} {'novel':>6s} {'coverage':>9s} {'best agent':>10s}")
    for c in cells:
        xs = [s['before_majority'] for s in S if s['cell'] == c and s.get('before_majority')]
        if not xs:
            print(f'{c:11s}   0'); continue
        f = lambda k: np.mean([x[k] for x in xs])
        print(f"{c:11s} {len(xs):3d} {f('rounds'):7.1f} {f('agent_turns'):6.0f} {f('deliveries'):11.0f} {f('novel'):6.0f} "
              f"{f('coverage'):9.2f} {f('max_could'):10.2f}")
        res['cells'][c]['before_majority'] = {k: float(f(k)) for k in xs[0]}
    print('   coverage = share of rivals ruled out by at least one agent at that round; best agent = the most any single agent rules out')

    print('\nC. WHAT THE SWARM KNOWS VERSUS WHAT IT SAYS, by round (all cells pooled per cell)')
    for c in cells:
        xs = [s for s in S if s['cell'] == c]
        T = len(xs[0]['curve'])
        cur = np.mean([s['curve'] for s in xs], 0)
        cov = np.mean([s['coverage'] for s in xs], 0)
        best = np.mean([s['max_could'] for s in xs], 0)
        mean = np.mean([s['mean_could'] for s in xs], 0)
        print(f'   {c}')
        print('     right share        ' + ' '.join(f'{v:.2f}' for v in cur))
        print('     typical agent rules out ' + ' '.join(f'{v:.2f}' for v in mean))
        print('     best agent rules out    ' + ' '.join(f'{v:.2f}' for v in best))
        print('     swarm coverage          ' + ' '.join(f'{v:.2f}' for v in cov))
        res['cells'][c]['by_round'] = dict(right=cur.tolist(), mean_could=mean.tolist(), best=best.tolist(), coverage=cov.tolist())

    print('\nD. HOW AGENTS COME TO THE ANSWER: state of each agent at the round it settles on x* (switches, round > 0)')
    allsw = [dict(w, cell=s['cell']) for s in S for w in s['switches'] if w['s'] > 0]
    def table(group, label):
        print(f"{label:11s} {'n':>4s} {'proof':>6s} {'rules out':>9s} {'survivors':>9s} {'testimony':>9s} {'nbrs on x*':>10s} "
              f"{'match':>6s} {'recv':>5s} {'origins':>7s} {'says nbrs':>9s} {'says fit':>8s}")
        for g, ws in group:
            if not ws:
                continue
            f = lambda k: np.mean([w[k] for w in ws])
            print(f"{g:11s} {len(ws):4d} {pct(f('proof')):>6s} {f('could'):9.2f} {f('survivors'):9.1f} {pct(f('testimony')):>9s} "
                  f"{f('nb_x'):5.1f}/{np.mean([w['nb_heard'] for w in ws]):3.1f} {pct(f('match')):>6s} {f('received'):5.1f} "
                  f"{f('origins'):7.1f} {pct(f('mentions_nbrs')):>9s} {pct(f('mentions_fit')):>8s}")
    table([(c, [w for w in allsw if w['cell'] == c]) for c in cells], 'cell')
    print()
    table([(g, [w for w in allsw if w['type'] == g]) for g in sorted(set(w['type'] for w in allsw))], 'LLM')
    print('   proof = own record rules out every rival; survivors = candidates its record leaves; testimony = some agent '
          'it hears stated x* the round before;\n   match = record shows x* satisfying a rule; recv = records received so far; '
          'origins = different agents those records started with;\n   says nbrs / says fit = private reasoning mentions '
          "neighbours' answers / x* fitting or not being ruled out")

    print('\nE. THE FIRST AGENT TO GET IT RIGHT (per swarm; rounds > 0) versus those who follow')
    first, later = [], []
    for s in S:
        ws = [w for w in s['switches'] if w['s'] > 0]
        if not ws:
            continue
        f0 = min(w['s'] for w in ws)
        first += [w for w in ws if w['s'] == f0]
        later += [w for w in ws if w['s'] > f0]
    table([('first', first), ('followers', later)], 'who')
    print('   first-right agents by LLM: ' + str(dict(collections.Counter(w['type'] for w in first))))

    print('\nF. SWITCHES BY HOW MUCH THE AGENT\'S RECORD RULES OUT (share of switchers holding no proof, testimony present)')
    bins = [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.999), (0.999, 1.01)]
    for lo, hi in bins:
        ws = [w for w in allsw if lo <= w['could'] < hi]
        if ws:
            print(f"   rules out {lo:.2f}-{min(hi, 1):.2f}: {len(ws):4d} switches; testimony {pct(np.mean([w['testimony'] for w in ws]))}; "
                  f"mean agents on x* heard {np.mean([w['nb_x'] for w in ws]):.1f}; match {pct(np.mean([w['match'] for w in ws]))}")

    print('\nG. AGENTS AT THE END: right share by how much their own record rules out (the swarm supplies the rest)')
    ends = []
    for s, r in zip(S, rows):
        p = P[r['pid']]
        for i, m in enumerate(r['msgs'][-1]):
            ends.append((len(m['could']) / (p.K - 1), m['a'] == p.truth, s['cell'], r['types'][i]))
    for lo, hi in bins:
        e = [x for x in ends if lo <= x[0] < hi]
        if e:
            print(f'   rules out {lo:.2f}-{min(hi, 1):.2f}: {len(e):4d} agents, right {np.mean([x[1] for x in e]):.2f}')

    print('\nH. WRONG MAJORITIES')
    for c in cells:
        ws = [s for s in S if s['cell'] == c and not s['majority_right']]
        print(f"   {c:11s} {len(ws):2d}: " + ', '.join(sorted(collections.Counter(s['wrong_kind'] or 'no majority' for s in ws).elements())))

    print('\nI. SWARM VERSUS INDIVIDUALS')
    print('   alone (round 0 in the swarm, no messages): ' + ', '.join(
        f"{c} {np.mean([s['curve'][0] for s in S if s['cell'] == c]):.2f}" for c in cells))
    by = collections.defaultdict(list)
    for r in rows:
        p = P[r['pid']]
        for i, g in enumerate(r['types']):
            if r['cell'] != 'oneway-far':
                by[g].append(r['msgs'][-1][i]['a'] == p.truth)
    print('   in two-way swarms, right at the end by LLM: ' + ', '.join(f'{g} {np.mean(v):.2f}' for g, v in sorted(by.items())))
    if a.calib:
        cal = [json.loads(l) for l in open(Path(a.calib) / 'replies.jsonl')]
        cal = {x['key']: x for x in cal}.values()
        for kind, lab in (('all', 'one agent given EVERY record'), ('seat', "one agent given one seat's records")):
            v = collections.defaultdict(list)
            for x in cal:
                if x['level'] == 'H3-K10' and x['kind'] == kind and x['answer'] is not None:
                    v[x['type']].append(x['correct'])
            print(f'   {lab} (calibration, same level, other problems): ' +
                  ', '.join(f'{g} {np.mean(u):.2f}' for g, u in sorted(v.items())))

    (Path(a.run) / 'dynamics.json').write_text(json.dumps(dict(summary=res, swarms=S), default=lambda o: o.item() if hasattr(o, 'item') else str(o)))


if __name__ == '__main__':
    main()
