"""Fit how agents value the records they send (design doc, section 6.10) on the one-step decisions of real swarms,
broadcast and targeted together; every belief parameter fixed. No API calls.

    python scripts/joint/fit_sending.py --runs RUN [RUN ...] --belief X.json --form FORM [--max-bc 500] [--out DIR]

Forms (the sending values estimated; all others 0):
    struct  nu, nuG, nuC                (structure of the record: part of a combination, general, completes one)
    table   uA, uS                      (usefulness against each disagreeing neighbour's answer, sender's knowledge)
    both    nu, nuG, nuC, uA, uS
    oracle  uO                          (DIAGNOSTIC: usefulness from the whole puzzle, hence the truth)
The utility is linear in these values given the answer and the base (the report, or the belief), so each decision's
features are computed once. Likelihood of a decision's action: broadcast, the logit over (answer, set of records);
targeted, P(answer) x prod over neighbours P(record or none | answer). Held out: 20% of problems."""
import sys, json, argparse, dataclasses, time, zlib
import numpy as np
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/joint'))
from swarm_lab.learning import model as mA, protocol as pr
from swarm_lab.joint import modelx as X
import model_fit_swarm as M, model_fit as MF

NAMES = ['nu', 'nuG', 'nuC', 'uA', 'uS', 'uO']
FORMS = {'struct': ['nu', 'nuG', 'nuC'], 'table': ['uA', 'uS'], 'both': ['nu', 'nuG', 'nuC', 'uA', 'uS'],
         'oracle': ['uO']}


def th_for(TH, belief, g, gate=False):
    th = dataclasses.replace(TH[g]); th.K = TH[g].K
    th.kNg = 1.0 if gate else 0.0                 # news gate (candidate jx-6); 0 = every earlier version
    for k, v in belief.get(g, {}).items():
        setattr(th, k, v)
    if 'betaR' in belief.get(g, {}):
        th.betaC = th.betaR
    for k in NAMES:
        setattr(th, k, 0.0)
    return th


def unit(th, k):
    t2 = dataclasses.replace(th); t2.K = th.K
    for n in NAMES:
        setattr(t2, n, 0.0)
    setattr(t2, k, 1.0)
    return t2


def prepare_light(runs, TH, frac, test_runs=()):
    """As model_fit_swarm.prepare, but keeps a deterministic sample of decisions (frac per protocol) and does not
    build broadcast option sets (built later, per decision)."""
    out = []
    for run in list(runs) + list(test_runs):
        for p, r, t, i, view, m, tgt, sw in M.replay(run):
            key = f"{r['key']}:{t}:{i}"
            if (zlib.crc32(key.encode()) % 1000) >= 1000 * frac[tgt]:
                continue
            g = r['types'][i]
            f = X.xfeatures(p, view, TH[g])
            EL = {}
            for S_, o, Lc, _ in f.combos:
                for x in o:
                    EL.setdefault(Lc, np.zeros(p.K))[x] += 1
            d = dict(type=g, pid=r['pid'], test=run in test_runs, f=f, view=view, EL=EL, report=np.asarray(m['report'], float),
                     a=int(m['a']), tgt=tgt, K=p.K, truth=p.truth, t=t, send=list(m['send']))
            if tgt:
                idx = {c: k for k, c in enumerate(f.cite_ids)}
                obs = []
                for j in sw.order[i]:
                    c = m['send_to'].get(str(j), m['send_to'].get(j))
                    obs.append(0 if not c else idx.get(c, -1) + 1)
                if any(o < 0 for o in obs):
                    continue
                d['obs_send'] = obs
            out.append(d)
    return out


def features(d, th, cols):
    """Linear pieces of the action log-likelihood: utilities with every sending value at 0, and per sending value
    the change of utility per unit."""
    f = d['f']
    nP = np.zeros(d['K'])
    for Lc, v in d['EL'].items():
        nP += th.psi ** (Lc - 1) * v
    f2 = dataclasses.replace(f, nP=nP, nR=np.zeros(d['K']))
    for k in ('combos', 'F', 'known', 'joint', 'general', 'problem', 'ca', 'news_gate', 'held_by_all'):
        if hasattr(f, k):
            setattr(f2, k, getattr(f, k))
    X.apply_news_gate(f2, th)
    p = X.xbelief(f2, th)
    base = mA.floor_norm(d['report']) if th.Rprime else p
    if d['tgt']:
        return dict(kind='t', f=f2, base=base, view=d['view'], obs=d['obs_send'], a=d['a'], t=d['t'], p0=p)
    opts = X.xoptions(f2)
    idx = {c: k for k, c in enumerate(f2.cite_ids)}
    C = tuple(sorted(idx[c] for c in d['send'] if c in idx))
    hit = np.flatnonzero((opts.a == d['a']) & np.array([tuple(sorted(x)) == C for x in opts.C]))
    if len(hit) == 0:
        return None
    u0 = X.xutilities(base, opts, th)
    F = np.stack([X.xutilities(base, opts, unit(th, NAMES[k])) - u0 for k in cols], 1)
    return dict(kind='b', u0=u0.astype(np.float32), F=F.astype(np.float32), obs=int(hit[0]), eta=th.eta)


def ll_b(z, idx, x):
    v = x['eta'] * (x['u0'].astype(np.float64) + x['F'] @ z)
    return v[x['obs']] - logsumexp(v)


def ll_t(z, names, x, th):
    t2 = dataclasses.replace(th); t2.K = th.K
    for k, v in zip(names, z):
        setattr(t2, k, float(v))
    pa, per = X.targeted_probs(x['f'], x['view'], t2, x['base'])
    if th.q0 and x['t'] == 0:
        pa = mA.round0_mix(pa, np.flatnonzero(x['p0'] >= x['p0'].max() - 1e-12), th.q0)
    return np.log(max(pa[x['a']], 1e-300)) + sum(np.log(max(P_[x['a'], o], 1e-300)) for P_, o in zip(per, x['obs']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--belief', required=True)
    ap.add_argument('--params', default=str(ROOT / 'runs/learning_gpt_sat/sat-fit/params.json'))
    ap.add_argument('--form', choices=list(FORMS), required=True)
    ap.add_argument('--max-bc', type=int, default=300, help='broadcast decisions per LLM (memory)')
    ap.add_argument('--max-tg', type=int, default=600)
    ap.add_argument('--frac-bc', type=float, default=0.35); ap.add_argument('--frac-tg', type=float, default=0.7)
    ap.add_argument('--types'); ap.add_argument('--out', default=str(ROOT / 'runs/joint/fit-sending'))
    ap.add_argument('--gate', action='store_true', help='news gate kNg = 1 (candidate jx-6)')
    ap.add_argument('--test-runs', nargs='*', default=[],
                    help='runs whose decisions are ALL held out (fresh puzzles), scored separately')
    a = ap.parse_args()
    pr.set_version('ls-4')
    TH = MF.load_params(a.params)
    belief = json.loads(Path(a.belief).read_text())
    names = FORMS[a.form]; idx = [NAMES.index(k) for k in names]
    data = prepare_light(a.runs, TH, {False: a.frac_bc, True: a.frac_tg}, tuple(a.test_runs))
    hold = lambda d: (zlib.crc32(d['pid'].encode()) % 100) < 20
    out_dir = Path(a.out) / a.form; out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for g in (a.types.split(',') if a.types else sorted({d['type'] for d in data})):
        th = th_for(TH, belief, g, a.gate)
        rng = np.random.default_rng(zlib.crc32(g.encode()))
        ds = [d for d in data if d['type'] == g]
        test = [d for d in ds if d['test']]; ds = [d for d in ds if not d['test']]
        bc = [d for d in ds if not d['tgt']]; tg = [d for d in ds if d['tgt']]
        bc = [bc[k] for k in sorted(rng.choice(len(bc), min(a.max_bc, len(bc)), replace=False))] if bc else []
        tg = [tg[k] for k in sorted(rng.choice(len(tg), min(a.max_tg, len(tg)), replace=False))] if tg else []
        t0 = time.time()
        X_ = [(x, hold(d)) for d in bc + tg if (x := features(d, th, idx)) is not None]
        tr = [x for x, h in X_ if not h]; ho = [x for x, h in X_ if h]
        XT = [(x, d['tgt']) for d in test if (x := features(d, th, idx)) is not None]

        def nll(z, xs):
            s = 0.0
            for x in xs:
                s += ll_b(z, idx, x) if x['kind'] == 'b' else ll_t(z, names, x, th)
            return -s
        z0 = np.array([0.0] * len(names))
        r = minimize(lambda z: nll(z, tr), z0, method='Nelder-Mead',
                     options=dict(maxiter=300 * len(names), xatol=1e-4, fatol=1e-2))
        res[g] = dict(zip(names, map(float, r.x)), nll_fit=float(r.fun), n_fit=len(tr), n_hold=len(ho),
                      heldout_ll=float(-nll(r.x, ho)), heldout_ll_zero=float(-nll(z0, ho)),
                      n_broadcast=len(bc), n_targeted=len(tg), seconds=time.time() - t0,
                      gate=bool(a.gate), n_test=len(XT),
                      test_ll=float(-nll(r.x, [x for x, _ in XT])) if XT else None,
                      test_ll_bc=float(-nll(r.x, [x for x, t_ in XT if not t_])) if XT else None,
                      test_ll_tg=float(-nll(r.x, [x for x, t_ in XT if t_])) if XT else None)
        print(f"{g} [{a.form}]: " + '  '.join(f'{k} {v:+.4f}' for k, v in zip(names, r.x)) +
              f"   held-out log-lik {res[g]['heldout_ll']:.1f} (all values 0: {res[g]['heldout_ll_zero']:.1f}); "
              f"{len(tr)} fit / {len(ho)} held out; test {res[g]['test_ll']} ({len(XT)}); {res[g]['seconds']:.0f}s", flush=True)
    (out_dir / 'fit.json').write_text(json.dumps(res, indent=1))
    extra = {}
    for g in res:
        e = dict(belief.get(g, {}))
        e.update({k: 0.0 for k in NAMES})
        e.update({k: res[g][k] for k in names})
        e['kNg'] = 1.0 if a.gate else 0.0
        extra[g] = e
    (out_dir / 'extra.json').write_text(json.dumps(extra, indent=1))
    print(f'wrote {out_dir}')


if __name__ == '__main__':
    main()
