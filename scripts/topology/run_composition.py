"""Composition and schedule experiments (topology paper, section 7). No API calls.

    python scripts/topology/run_composition.py OUT [--runs 5] [--T 30] [--workers 2] [--only EXP]

Uses OUT/problems.json from the main study (the same 60 problems). Four experiments:
  dose      complete graph and circulant d = 8; q Qwen agents, the rest GLM or DeepSeek (q = 16 ... 0)
  pairs     complete graph and circulant d = 8; 8 + 8 agents of two types, all six pairs
  hub       star and core-periphery; hub (or core) of one type, the rest of another
  schedule  degree-4 lattice up to round s, then the complete graph (or d = 8) from round s on;
            mixed, Qwen-only and GPT-only swarms
Writes OUT/conditions_comp.json and OUT/runs_comp.jsonl (one line per run, same measures as run_topology.py)."""
import sys, os, json, argparse, multiprocessing as mp
import numpy as np, networkx as nx
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.path.insert(0, 'scripts/topology')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr, model as mA
from swarm_lab.learning.swarm import Swarm
from swarm_lab.learning.networks import neighbours
from swarm_lab.topology.families import circulant, hub_ring, core_periphery
from swarm_lab.topology import propagation as PG
import learning_diagnose as D
from run_topology import measures, TYPES, PARAMS

N = 16


def adj_of(G):
    return nx.to_numpy_array(G, nodelist=range(N), dtype=int)


def simulate_phases(p, phases, types, params, T, rng):
    """Like learning_diagnose.simulate, but the network may change: phases = [(start_round, adj), ...].
    From its start round an agent sees each current neighbour's whole history (as on joining a thread)."""
    sw = Swarm(p, phases[0][1], 'full', rng=rng, M=1)
    starts = {s: a for s, a in phases[1:]}
    by_type = {g: rng.normal(0.0, params[g].sigma, p.K) if params[g].sigma else None for g in sorted(set(types))}
    views = []
    for t in range(T + 1):
        if t in starts:
            sw.adj = np.asarray(starts[t])
            sw.order = [list(rng.permutation(neighbours(sw.adj, i))) for i in range(N)]
        vs = [sw.view(i) for i in range(N)]
        ds = []
        for i in range(N):
            d = mA.act(rng, p, vs[i], params[types[i]], offset=by_type[types[i]])
            ds.append(dict(a=d.a, cites=d.cites, report=d.report))
        sw.commit(ds)
        views.append(vs)
    return dict(msgs=sw.msgs, views=views)


def type_list(spec, j, rng, G=None):
    """spec: 'mixed' | a type | ('dose', q, other) | ('pair', a, b) | ('hub', hub_type, rest_type, n_hubs)."""
    if spec == 'mixed':
        return [TYPES[(s + j) % 4] for s in range(N)]
    if isinstance(spec, str):
        return [spec] * N
    kind = spec[0]
    if kind == 'dose':
        _, q, other = spec
        seats = rng.permutation(N)
        out = [other] * N
        for s in seats[:q]:
            out[s] = 'qwen'
        return out
    if kind == 'pair':
        _, a, b = spec
        seats = rng.permutation(N)
        out = [b] * N
        for s in seats[:8]:
            out[s] = a
        return out
    if kind == 'hub':
        _, h, rest, k = spec
        deg = np.array([G.degree(i) for i in range(N)])
        hubs = np.argsort(-deg, kind='stable')[:k]
        out = [rest] * N
        for s in hubs:
            out[s] = h
        return out
    raise ValueError(spec)


def job(args):
    cond, problems, runs, T = args
    pr.set_version('ls-4')
    params = D.load_params(Path(PARAMS))
    phases = [(s, np.array(a)) for s, a in cond['phases']]
    G0 = nx.from_numpy_array(phases[0][1])
    Gf = nx.from_numpy_array(phases[-1][1])
    spec = cond['spec'] if isinstance(cond['spec'], str) else tuple(cond['spec'])
    rng = np.random.default_rng(abs(hash(cond['id'])) % 2 ** 32)
    out = []
    for j, p in enumerate(problems):
        lb, _ = PG.lower_bound(G0, p)
        _, ir = PG.ideal_relay(G0, p, T=40, rng=np.random.default_rng(j))
        _, ir_f = PG.ideal_relay(Gf, p, T=40, rng=np.random.default_rng(j))
        for r in range(runs):
            types = type_list(spec, j, np.random.default_rng([j, r]), G0)
            s = simulate_phases(p, phases, types, params, T, rng)
            m = measures(p, s['msgs'], s['views'], T)
            A = np.array([[x['a'] for x in row] for row in s['msgs']])
            by = {g: float(np.mean([A[T, i] == p.truth for i in range(N) if types[i] == g]))
                  for g in sorted(set(types))}
            out.append(dict(cond=cond['id'], exp=cond['exp'], problem=p.pid, run=r, LB=lb, IR=ir, IR_final=ir_f,
                            correct_by_type=by, **m))
    return out


def conditions():
    K = adj_of(circulant(N, 15)).tolist()
    C8 = adj_of(circulant(N, 8)).tolist()
    C4 = adj_of(circulant(N, 4)).tolist()
    star = adj_of(hub_ring(N, 1)).tolist()
    cp = adj_of(core_periphery(N, 5, 2)).tolist()
    conds = []
    for net, A in (('complete', K), ('d=8', C8)):
        for other in ('glm', 'deepseek'):
            for q in (16, 14, 12, 8, 4, 2, 1, 0):
                if q == 16 and other == 'deepseek':
                    continue                                   # same as q = 16 with GLM
                conds.append(dict(id=f'dose|{net}|qwen{q}+{other}{16 - q}', exp='dose', net=net, q=q, other=other,
                                  spec=['dose', q, other], phases=[[0, A]]))
        for a, b in [(x, y) for i, x in enumerate(TYPES) for y in TYPES[i + 1:]]:
            conds.append(dict(id=f'pair|{net}|{a}+{b}', exp='pairs', net=net, a=a, b=b, spec=['pair', a, b],
                              phases=[[0, A]]))
    for net, A, k in (('star', star, 1), ('core-periphery', cp, 5)):
        for h in TYPES:
            for rest in ('qwen', 'glm'):
                if h == rest:
                    continue
                conds.append(dict(id=f'hub|{net}|{h}-hub/{rest}-rest', exp='hub', net=net, hub=h, rest=rest,
                                  spec=['hub', h, rest, k], phases=[[0, A]]))
    for final, Af in (('complete', K), ('d=8', C8)):
        for s in (0, 2, 4, 6, 8, 12, 31):
            phases = [[0, Af]] if s == 0 else ([[0, C4]] if s == 31 else [[0, C4], [s, Af]])
            for who in ('mixed', 'qwen', 'gpt'):
                conds.append(dict(id=f'schedule|d4->{final}@{s}|{who}', exp='schedule', final=final, switch=s,
                                  who=who, spec=who, phases=phases))
    return conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--runs', type=int, default=5); ap.add_argument('--T', type=int, default=30)
    ap.add_argument('--workers', type=int, default=2); ap.add_argument('--only', default=None)
    a = ap.parse_args()
    out = Path(a.out)
    probs = list(P.load_problems(out / 'problems.json').values())
    conds = [c for c in conditions() if not a.only or c['exp'] == a.only]
    allc = conditions()
    (out / 'conditions_comp.json').write_text(json.dumps([{k: v for k, v in c.items() if k != 'phases'} for c in allc]))
    fn = out / 'runs_comp.jsonl'
    done = {json.loads(l)['cond'] for l in open(fn)} if fn.exists() else set()
    tasks = [(c, probs, a.runs, a.T) for c in conds if c['id'] not in done]
    print(f'{len(conds)} conditions, {len(tasks)} to run, {len(probs)} problems x {a.runs} runs', flush=True)
    with mp.Pool(a.workers) as pool, open(fn, 'a') as f:
        for i, res in enumerate(pool.imap_unordered(job, tasks)):
            for r in res:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(f'  {i + 1}/{len(tasks)} {res[0]["cond"]}', flush=True)


if __name__ == '__main__':
    main()
