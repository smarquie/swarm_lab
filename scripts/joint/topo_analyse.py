"""Analysis of the stage-1 topology sweep (Paper 4 design). Reads the job files only; writes nothing in the run folder.

    python scripts/joint/topo_analyse.py --run runs/joint/20261210-070103-topo-stage1 [--json OUT]

Prints, per network x distribution x protocol: share right at rounds 4, 8 and 15, right and wrong majorities, the
share of swarms in which some agent assembles a full proof, its round, the ideal assembly round, the best agent's
share of rivals it can rule out at round 8, new records per agent, and how switches to x* are made. Then structure
(density, distance, clustering, degree spread, algebraic connectivity) against outcomes across the 16-agent networks.
"""
import sys, json, argparse
import numpy as np
import networkx as nx
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/joint/topo-stage1'


def structure(A):
    A = np.asarray(A)
    N = A.shape[0]
    directed = bool((A != A.T).any())
    G = nx.from_numpy_array(((A + A.T) > 0).astype(int))
    deg = A.sum(1)
    out = dict(links=int(((A + A.T) > 0).sum() // 2), mean_degree=float(deg.mean()), directed=directed,
               density=float(((A + A.T) > 0).sum() / (N * (N - 1))),
               clustering=float(nx.average_clustering(G)),
               degree_cv=float(deg.std() / deg.mean()) if deg.mean() else 0.0,
               max_degree_share=float(deg.max() / deg.sum()) if deg.sum() else 0.0)
    if nx.is_connected(G):
        out.update(diameter=int(nx.diameter(G)), mean_distance=float(nx.average_shortest_path_length(G)),
                   algebraic_connectivity=float(nx.algebraic_connectivity(G)))
    return out


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return float('nan')
    rx = np.argsort(np.argsort(x[ok])); ry = np.argsort(np.argsort(y[ok]))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--json')
    ap.add_argument('--data', default=str(DATA), help='design folder (data/joint/topo-stage1 or topo-stage2)')
    a = ap.parse_args()
    jobs = {j['key']: j for j in json.loads((Path(a.data) / 'jobs.json').read_text())}
    groups = defaultdict(list)
    for f in sorted((Path(a.run) / 'jobs').glob('*.json')):
        r = json.loads(f.read_text())
        j = jobs[r['key']]
        groups[(j['N'], j['family'], j['position'], j['network'], j['distribution'], j['protocol'])].append((j, r))
    rows = []
    for k in sorted(groups, key=lambda k: (k[0] != 16, k[1], k[2], k[4], k[5])):
        jr = groups[k]
        sims = [s for _, r in jr for s in r['sims']]
        T = len(sims[0]['acc']) - 1
        fp = [s['first_proof'] for s in sims if s['first_proof'] is not None]
        ideal = [j['ideal'] for j, _ in jr if j['ideal'] is not None]
        ev = sum(s['switch_evidence'] for s in sims); te = sum(s['switch_testimony'] for s in sims)
        rows.append(dict(
            N=k[0], family=k[1], position=k[2], network=k[3], distribution=k[4], protocol=k[5], n_jobs=len(jr),
            n_sims=len(sims),
            acc4=float(np.mean([s['acc'][4] for s in sims])), acc8=float(np.mean([s['acc'][8] for s in sims])),
            acc15=float(np.mean([s['acc'][min(15, T)] for s in sims])),
            acc_end=float(np.mean([s['acc'][T] for s in sims])), T=T,
            best_end=float(np.mean([s['best'][T] for s in sims])),
            acc15_sd_jobs=float(np.std([np.mean([s['acc'][T] for s in r['sims']]) for _, r in jr])),
            right_maj=float(np.mean([s['right_majority'] for s in sims])),
            wrong_maj=float(np.mean([s['wrong_majority'] for s in sims])),
            proof_share=float(np.mean([s['first_proof'] is not None for s in sims])),
            first_proof=float(np.mean(fp)) if fp else float('nan'),
            ideal=float(np.mean(ideal)) if ideal else float('nan'),
            best8=float(np.mean([s['best'][8] for s in sims])), best15=float(np.mean([s['best'][T] for s in sims])),
            full15=float(np.mean([s['full'][T] for s in sims])),
            new_total=float(np.mean([np.nansum(s['new']) for s in sims])),
            dup_mean=float(np.nanmean([np.nanmean(s['dup']) for s in sims])),
            evidence_first=ev / (ev + te) if ev + te else float('nan'), switches=ev + te,
            seconds=float(np.sum([r['seconds'] for _, r in jr])),
            **structure(jr[0][0]['adj'])))
    hdr = (f"{'N':>2} {'network':36s} {'dist':6s} {'prot':4s} {'r@4':>5} {'r@8':>5} {'r@15':>5} {'maj':>5} {'wmaj':>5} "
           f"{'proof':>5} {'@rnd':>5} {'ideal':>5} {'best8':>5} {'fullT':>6} {'evid':>5} {'r@T':>5} {'bestT':>5}")
    print(hdr)
    for r in rows:
        print(f"{r['N']:>2} {r['network'][:36]:36s} {r['distribution'][:6]:6s} {r['protocol'][:4]:4s} "
              f"{r['acc4']:5.2f} {r['acc8']:5.2f} {r['acc15']:5.2f} {r['right_maj']:5.2f} {r['wrong_maj']:5.2f} "
              f"{r['proof_share']:5.2f} {r['first_proof']:5.1f} {r['ideal']:5.1f} {r['best8']:5.2f} {r['full15']:6.2f} "
              f"{r['evidence_first']:5.2f} {r['acc_end']:5.2f} {r['best_end']:5.2f}")
    print('\nSpearman correlations across the 16-agent two-way networks (one value per network, distribution and '
          'protocol pooled within each cell):')
    keys = ('density', 'mean_degree', 'mean_distance', 'diameter', 'algebraic_connectivity', 'clustering', 'degree_cv',
            'max_degree_share', 'ideal')
    for prot in ('broadcast', 'targeted'):
        for dist in ('random', 'far', 'second copy'):
            sub = [r for r in rows if r['N'] == 16 and not r['directed'] and r['protocol'] == prot
                   and r['distribution'] == dist]
            line = ' '.join(f"{k}={spearman([r.get(k, np.nan) for r in sub], [r['acc15'] for r in sub]):+.2f}"
                            for k in keys)
            print(f"  {prot:9s} {dist:11s} n={len(sub):2d} acc15 vs {line}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=0))


if __name__ == '__main__':
    main()
