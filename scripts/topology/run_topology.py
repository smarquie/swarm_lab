"""Run the topology study (topology paper, section 4). No API calls.

    python scripts/topology/run_topology.py OUT [--problems 60] [--runs 10] [--T 20] [--workers 2] [--only FAMILY]
        [--homogeneous]
Writes OUT/problems.json (the common problems), OUT/networks.json (graphs and invariants) and OUT/runs.jsonl
(one line per run: condition, problem, model measures; ideal relay and bound per problem)."""
import sys, os, json, argparse, multiprocessing as mp
import numpy as np, networkx as nx
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr
from swarm_lab.topology.families import families
from swarm_lab.topology.invariants import invariants
from swarm_lab.topology import propagation as PG
import learning_diagnose as D

PARAMS = os.environ.get('TOPO_PARAMS', 'runs/learning_gpt/lean-r0-fit/params.json')
TYPES = ['deepseek', 'qwen', 'glm', 'gpt']


def measures(p, msgs, views, T):
    A = np.array([[m['a'] for m in row] for row in msgs]); n = A.shape[1]
    inf = np.array([[PG.is_informed(p, views[t][i]['record']) for i in range(n)] for t in range(T + 1)])
    first = lambda v: int(np.argmax(v)) if v.any() else T + 1
    tau50 = first(inf.mean(1) >= 0.5); tau = first(inf.all(1))
    in0 = bool((A[0] == p.truth).any())
    disc = first((A[1:] == p.truth).any(1)) + 1 if not in0 and (A[1:] == p.truth).any() else None
    allc = (A == p.truth).all(1)
    t_cons = None
    if allc[T]:
        t_cons = T
        while t_cons > 0 and allc[t_cons - 1]:
            t_cons -= 1
    same = np.array([len(set(A[t])) == 1 for t in range(T + 1)])
    wrong_cons = bool(any(same[t] and A[t, 0] != p.truth for t in range(1, T + 1)))
    v, c = np.unique(A[T], return_counts=True); k = int(np.argmax(c))
    return dict(tau50=tau50, tau=tau, in0=in0, disc=disc, correct=(A == p.truth).mean(1).round(4).tolist(),
                informed=inf.mean(1).round(4).tolist(), cc=bool(allc[T]), t_cons=t_cons, wrong_cons=wrong_cons,
                stuck=bool(c[k] > n / 2 and v[k] != p.truth))


def job(args):
    cond, G_edges, problems, runs, T, homog = args
    pr.set_version('ls-4')
    params = D.load_params(Path(PARAMS))
    G = nx.Graph(); G.add_nodes_from(range(16)); G.add_edges_from(G_edges)
    adj = nx.to_numpy_array(G, nodelist=range(16), dtype=int).tolist()
    rng = np.random.default_rng(abs(hash(cond['id'])) % 2 ** 32)
    out = []
    for j, p in enumerate(problems):
        if cond['placement'] != 'random':
            p = PG.place_holders(p, G, cond['placement'], np.random.default_rng(j))
        lb, _ = PG.lower_bound(G, p)
        _, ir = PG.ideal_relay(G, p, T=40, rng=np.random.default_rng(j))
        types = [homog] * 16 if homog else [TYPES[(s + j) % 4] for s in range(16)]
        for r in range(runs):
            s = D.simulate(p, adj, types, params, T, 'full', rng, M=1)
            out.append(dict(cond=cond['id'], problem=p.pid, run=r, LB=lb, IR=ir, **measures(p, s['msgs'], s['views'], T)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--problems', type=int, default=60); ap.add_argument('--runs', type=int, default=10)
    ap.add_argument('--T', type=int, default=20); ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--only', default=None); ap.add_argument('--homogeneous', action='store_true')
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pf = out / 'problems.json'
    if pf.exists():
        probs = list(P.load_problems(pf).values())
    else:
        rng = np.random.default_rng(a.seed)
        probs = [P.generate(rng, K=int(rng.choice([6, 7])), N=16, depth=int(rng.choice([2, 3])), pid=f'topo-{j:03d}')
                 for j in range(a.problems)]
        P.save_problems(pf, probs)
    nets, conds, seen = [], [], set()
    for fam, lab, pos, G in families():
        key = tuple(sorted(G.edges()))
        inv = invariants(G)
        nets.append(dict(family=fam, label=lab, pos=pos, edge_list=[[int(u), int(v)] for u, v in G.edges()], **inv))
        if a.only and fam != a.only:
            continue
        degs = [d for _, d in G.degree()]
        placements = ['random'] + (['central', 'peripheral'] if (min(degs) != max(degs) and not a.homogeneous) else [])
        for pl in placements:
            for h in (TYPES if a.homogeneous else [None]):
                cid = f"{lab}|{pl}" + (f"|{h}" if h else "")
                if (key, pl, h) in seen:          # shared members (star, cycle, circulant 4) run once
                    continue
                seen.add((key, pl, h))
                conds.append(dict(id=cid, family=fam, label=lab, pos=pos, placement=pl, homog=h, edges=[[int(u), int(v)] for u, v in G.edges()]))
    (out / "networks.json").write_text(json.dumps(nets, default=float))
    (out / ('conditions_homog.json' if a.homogeneous else 'conditions.json')).write_text(json.dumps(conds))
    tasks = [(c, c['edges'], probs, a.runs, a.T, c['homog']) for c in conds]
    fn = out / ('runs_homog.jsonl' if a.homogeneous else 'runs.jsonl')
    done = set()
    if fn.exists():
        done = {json.loads(l)['cond'] for l in open(fn)}
    tasks = [t for t in tasks if t[0]['id'] not in done]
    print(f'{len(conds)} conditions, {len(tasks)} to run, {len(probs)} problems x {a.runs} runs')
    with mp.Pool(a.workers) as pool, open(fn, 'a') as f:
        for i, res in enumerate(pool.imap_unordered(job, tasks)):
            for r in res:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(f'  {i + 1}/{len(tasks)} {res[0]["cond"]}', flush=True)


if __name__ == '__main__':
    main()
