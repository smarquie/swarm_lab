"""Summaries of the topology study (topology paper, section 5). No API calls.
    python scripts/topology/analyse_topology.py RUNDIR   -> RUNDIR/summary.json, prints a table per family"""
import sys, json, collections
import numpy as np
from pathlib import Path

d = Path(sys.argv[1]); T = 30
conds = {c['id']: c for c in json.loads((d / 'conditions.json').read_text())}
nets = {n['label']: n for n in json.loads((d / 'networks.json').read_text())}
by = collections.defaultdict(list)
for l in open(d / 'runs.jsonl'):
    r = json.loads(l); by[r['cond']].append(r)
rng = np.random.default_rng(0)


def boot(rows, f, B=500):
    probs = sorted({r['problem'] for r in rows}); g = collections.defaultdict(list)
    for r in rows:
        g[r['problem']].append(r)
    per = np.array([f(g[p]) for p in probs])
    m = float(per.mean()); bs = [per[rng.integers(len(per), size=len(per))].mean() for _ in range(B)]
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


S = {}
for cid, rows in by.items():
    c = conds[cid]; n = nets[c['label']]
    one = lambda key: (lambda rs: np.mean([r[key] for r in rs]))
    cc_t = [r['t_cons'] for r in rows if r['t_cons'] is not None]
    S[cid] = dict(family=c['family'], label=c['label'], pos=c['pos'], placement=c['placement'],
                  runs=len(rows), LB=float(np.mean([r['LB'] for r in rows])), IR=float(np.mean([r['IR'] for r in rows])),
                  tau=boot(rows, one('tau')), tau50=boot(rows, one('tau50')), cc=boot(rows, lambda rs: np.mean([x['cc'] for x in rs])),
                  t_cons=float(np.mean(cc_t)) if cc_t else None, wrong_cons=float(np.mean([r['wrong_cons'] for r in rows])),
                  stuck=float(np.mean([r['stuck'] for r in rows])), in0=float(np.mean([r['in0'] for r in rows])),
                  disc=float(np.mean([(r['disc'] is not None) for r in rows])),
                  informed_never=float(np.mean([r['tau'] > T for r in rows])),
                  correct_curve=np.mean([r['correct'] for r in rows], 0).round(3).tolist(),
                  informed_curve=np.mean([r['informed'] for r in rows], 0).round(3).tolist(),
                  inv={k: n[k] for k in ('edges', 'mean_degree', 'max_degree', 'centralization', 'diameter', 'mean_distance',
                                         'clustering', 'algebraic_connectivity', 'vertex_connectivity')})
(d / 'summary.json').write_text(json.dumps(S, indent=1))
fam = collections.defaultdict(list)
for cid, s in S.items():
    fam[s['family']].append((s['pos'], cid, s))
for f, items in fam.items():
    print(f'\n== {f}')
    print(f"{'condition':<44}{'LB':>5}{'IR':>5}{'tau':>14}{'all corr T':>18}{'t_cons':>8}{'wrong':>7}{'stuck':>7}")
    for pos, cid, s in sorted(items, key=lambda x: (x[2]['placement'] != 'random', x[0], x[1])):
        print(f"{cid[:43]:<44}{s['LB']:>5.1f}{s['IR']:>5.1f}{s['tau'][0]:>6.1f} [{s['tau'][1]:.1f},{s['tau'][2]:.1f}]"
              f"{s['cc'][0]:>8.2f} [{s['cc'][1]:.2f},{s['cc'][2]:.2f}]{(s['t_cons'] or 0):>8.1f}{s['wrong_cons']:>7.2f}{s['stuck']:>7.2f}")
