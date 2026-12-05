"""How does neighbours' influence grow with their number? A model-light estimate from single-agent trials
(topology paper, 7.9). No API calls.

For each type, a conditional logit over the K candidates of each planted trial:
    u(a) = theta * log p_ev(a) + phi * [a = own last answer] + gamma_n * c_a
with p_ev the evidence-only belief of the lean model (testimony weights set to 0), c_a the number of neighbours whose
latest answer is a, and one gamma per neighbourhood size n. The total pull of a unanimous neighbourhood is n * gamma_n:
constant across n if influence is averaged, proportional to n if it adds up.

    python scripts/topology/influence_shape.py RUN [RUN ...] [--out FILE]"""
import sys, json, argparse, copy, collections
import numpy as np
from pathlib import Path
from scipy.optimize import minimize
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from swarm_lab.learning import problems as P, protocol as pr, model as mA, runner as R

LEAN = 'runs/learning_gpt/lean-r0-fit/params.json'


def design_problems(run):
    meta = json.loads((Path(run) / 'meta.json').read_text())
    d = Path(meta['design']).name
    for base in ('data/learning', 'data/learning_gpt'):
        f = Path(base) / d / 'problems.json'
        if f.exists():
            return P.load_problems(f)
    raise FileNotFoundError(d)


def rows_of(runs, params):
    out = collections.defaultdict(list)
    for run in runs:
        probs = design_problems(run)
        for l in open(Path(run) / 'trials.jsonl'):
            r = json.loads(l)
            if r.get('a') is None or r['type'] not in params:
                continue
            v = r['view']; p = probs[r['pid']]
            last = [h[-1] for h in v['nbrs'] if h]
            n = len(last)
            if n == 0:
                continue
            th = copy.deepcopy(params[r['type']])
            for k in ('betaR', 'betaC', 'betaM', 'betaT', 'betaF'):
                if hasattr(th, k):
                    setattr(th, k, 0.0)
            f = mA.features(p, v)
            pe = np.clip(np.asarray(mA.belief(f, th, False), float), 1e-6, 1)
            K = p.K
            c = np.zeros(K)
            for m in last:
                c[m['a']] += 1
            own = np.zeros(K)
            if v.get('me'):
                own[v['me'][-1]['a']] = 1
            out[r['type']].append((np.log(pe), own, c, n, int(r['a'])))
    return out


def fit(rows, bins):
    idx = {b: i for i, b in enumerate(bins)}

    def nll(x):
        th, ph = x[0], x[1]; g = x[2:]
        s = 0.0
        for lp, own, c, n, a in rows:
            u = th * lp + ph * own + g[idx[n]] * c
            u = u - u.max()
            s -= u[a] - np.log(np.exp(u).sum())
        return s
    x0 = np.r_[1.0, 0.5, np.full(len(bins), 0.3)]
    res = minimize(nll, x0, method='L-BFGS-B')
    H = None
    try:
        from scipy.optimize import approx_fprime
        eps = 1e-4; k = len(x0); H = np.zeros((k, k))
        g0 = approx_fprime(res.x, nll, eps)
        for i in range(k):
            xi = res.x.copy(); xi[i] += eps
            H[i] = (approx_fprime(xi, nll, eps) - g0) / eps
        se = np.sqrt(np.clip(np.diag(np.linalg.inv((H + H.T) / 2)), 0, None))
    except Exception:
        se = np.full(len(x0), np.nan)
    return res, se


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('runs', nargs='+'); ap.add_argument('--out', default='/tmp/variants/influence_shape.json')
    a = ap.parse_args()
    pr.set_version('ls-4')
    params = R.load_params(LEAN)
    data = rows_of(a.runs, params)
    out = {}
    for g, rows in sorted(data.items()):
        bins = sorted({r[3] for r in rows})
        res, se = fit(rows, bins)
        gam = res.x[2:]; sg = se[2:]
        out[g] = dict(n_trials=len(rows), theta=float(res.x[0]), phi=float(res.x[1]),
                      per_neighbour={int(b): [float(gam[i]), float(sg[i])] for i, b in enumerate(bins)},
                      total_pull={int(b): [float(b * gam[i]), float(b * sg[i])] for i, b in enumerate(bins)})
        print(f"{g:8s} n={len(rows):5d}  evidence {res.x[0]:.2f}  own last answer {res.x[1]:.2f}")
        print('   total pull of a unanimous neighbourhood, n * gamma_n:',
              '  '.join(f'{b}: {b * gam[i]:.2f}±{b * sg[i]:.2f}' for i, b in enumerate(bins)))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
