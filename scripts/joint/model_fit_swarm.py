"""Fit the extended model's new parameters on the one-step decisions of real swarms (design doc, section 6.8):
every agent's answer, report and records sent, given exactly the history it saw. Swarm outcomes are never fitted;
the validated parameters stay fixed. No API calls.

    python scripts/joint/model_fit_swarm.py --runs RUN_DIR [RUN_DIR ...] [--start X.json] [--out DIR]
                                            [--free psi,phi,nu,nuG,nuC] [--holdout 0.2]

Each swarm is replayed in its engine (broadcast or targeted) with the real messages, which rebuilds each agent's
view at every round. Likelihood of a decision: the registered report likelihood plus the action: broadcast, the
logit over (answer, set of records); targeted, P(answer) times P(record or none | answer) for each neighbour.
Swarms are split into fitting and held-out sets by problem (20% of problems held out). Writes OUT/extra.json and
OUT/fit_report.json."""
import sys, json, argparse, dataclasses, time, zlib
import numpy as np
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/joint'))
from swarm_lab.learning import model as mA, protocol as pr
from swarm_lab.joint import problems as J, swarm as S, modelx as X
import model_fit as MF

PARAMS = ('psi', 'phi', 'nu', 'nuG', 'nuC')


def replay(run):
    """Yield (problem, swarm row, round, agent, view, real message) for every decision of every swarm of a run."""
    meta = json.loads((Path(run) / 'meta.json').read_text())
    design = ROOT / 'data/joint' / Path(meta.get('design', 'data/joint/swarms')).name
    probs = J.load_problems(design / 'problems.json')
    jobs = {j['key']: j for j in json.loads((design / 'jobs.json').read_text())}
    for line in open(Path(run) / 'swarms.jsonl'):
        r = json.loads(line)
        if r['cell'].startswith('isolated'):
            continue
        job, p = jobs[r['key']], probs[r['pid']]
        tgt = job.get('protocol') == 'targeted'
        Eng = S.JSwarmT if tgt else S.JSwarm
        sw = Eng(p, np.array(job['adj']), node_of_seat=job['node_of_seat'], rng=np.random.default_rng(job['seed']))
        for t, row in enumerate(r['msgs']):
            views = [sw.model_view(i) for i in range(sw.N)]
            for i, m in enumerate(row):
                if not m.get('filled'):
                    yield p, r, t, i, views[i], m, tgt, sw
            ds = []
            for m in row:
                d = dict(report=m['report'], a=m['a'], send=m['send'])
                if tgt:
                    d['send_to'] = {int(k): v for k, v in m['send_to'].items()}
                ds.append(d)
            sw.commit(ds)


def prepare(runs, TH):
    data = []
    for run in runs:
        for p, r, t, i, view, m, tgt, sw in replay(run):
            g = r['types'][i]
            th = TH[g]
            f = X.xfeatures(p, view, th)
            EL = {}
            for S_, o, Lc, _ in f.combos:
                for x in o:
                    EL.setdefault(Lc, np.zeros(p.K))[x] += 1
            d = dict(type=g, pid=r['pid'], f=f, view=view, EL=EL, report=np.asarray(m['report'], float), a=int(m['a']),
                     tgt=tgt, K=p.K, truth=p.truth, t=t)
            if tgt:
                order = sw.order[i]
                idx = {c: k for k, c in enumerate(f.cite_ids)}
                obs = []
                for n, j in enumerate(order):
                    c = m['send_to'].get(str(j), m['send_to'].get(j))
                    obs.append(0 if not c else idx.get(c, -1) + 1)
                if any(o < 0 for o in obs):
                    continue
                d['obs_send'] = obs
            else:
                opts = X.xoptions(f)
                idx = {c: k for k, c in enumerate(f.cite_ids)}
                C = tuple(sorted(idx[c] for c in m['send'] if c in idx))
                hit = np.flatnonzero((opts.a == m['a']) & np.array([tuple(sorted(x)) == C for x in opts.C]))
                if len(hit) == 0:
                    continue
                d['opts'], d['obs'] = opts, int(hit[0])
            data.append(d)
    return data


def decision_ll(d, th, e):
    f = d['f']
    nP = np.zeros(d['K'])
    for Lc, v in d['EL'].items():
        nP += e['psi'] ** (Lc - 1) * v
    f2 = dataclasses.replace(f, nP=nP, nR=np.zeros(d['K']))
    for k in ('combos', 'F', 'known', 'joint', 'general'):
        setattr(f2, k, getattr(f, k))
    th2 = dataclasses.replace(th)
    th2.K = th.K
    for k, v in e.items():                       # the new parameters, and any validated one set free (diagnostics)
        setattr(th2, k, v)
    if 'betaR' in e:
        th2.betaC = e['betaR']                    # testimony weights are tied in the validated model
    p = X.xbelief(f2, th2)
    l_rep = MF.report_ll(p, d['report'], th)
    base = mA.floor_norm(d['report']) if th.Rprime else p
    if d['tgt']:
        pa, per = X.targeted_probs(f2, d['view'], th2, base)
        if th.q0 and d['t'] == 0:
            p0 = X.xbelief(f2, th2)
            pa = mA.round0_mix(pa, np.flatnonzero(p0 >= p0.max() - 1e-12), th.q0)
        l_act = np.log(max(pa[d['a']], 1e-300)) + sum(np.log(max(P_[d['a'], o], 1e-300)) for P_, o in zip(per, d['obs_send']))
    else:
        pr_ = X.xchoice_probs(base, d['opts'], th2)
        l_act = np.log(max(pr_[d['obs']], 1e-300))
    return l_rep + float(l_act)


def fit(data, th, free, start):
    def unpack(z):
        e = dict(start)
        for k, v in zip(free, z):
            e[k] = float(expit(v)) if k == 'psi' else (abs(float(v)) if k == 'alpha' else float(v))
        return e
    z0 = np.array([logit(min(max(start[k], 1e-3), 1 - 1e-3)) if k == 'psi' else (start[k] if k in start else getattr(th, k))
                   for k in free], float)
    nll = lambda z: -sum(decision_ll(d, th, unpack(z)) for d in data)
    r = minimize(nll, z0, method='Nelder-Mead', options=dict(maxiter=400 * len(free), xatol=1e-3, fatol=1e-2))
    return unpack(r.x), float(r.fun)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--params', default=str(ROOT / 'runs/learning_gpt_sat/sat-fit/params.json'))
    ap.add_argument('--start', default=str(ROOT / 'runs/joint/model-fit/extra_v2.json'))
    ap.add_argument('--free', default='psi,phi,nu,nuG,nuC')
    ap.add_argument('--out', default=str(ROOT / 'runs/joint/model-fit-swarm'))
    ap.add_argument('--types'); ap.add_argument('--holdout', type=float, default=0.2)
    a = ap.parse_args()
    pr.set_version('ls-4')
    TH = MF.load_params(a.params)
    start = json.loads(Path(a.start).read_text())
    free = a.free.split(',')
    t0 = time.time()
    data = prepare(a.runs, TH)
    print(f'{len(data)} decisions from {len(a.runs)} run(s), {time.time() - t0:.0f}s', flush=True)
    hold = lambda d: (zlib.crc32(d['pid'].encode()) % 100) < 100 * a.holdout
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    extra, rep = {}, {}
    for g in (a.types.split(',') if a.types else sorted({d['type'] for d in data})):
        s0 = {k: float(start.get(g, {}).get(k, 0.0)) for k in PARAMS}
        s0['psi'] = s0['psi'] or 1.0
        for k in free:
            if k not in s0:
                s0[k] = float(getattr(TH[g], k))
        tr = [d for d in data if d['type'] == g and not hold(d)]
        ho = [d for d in data if d['type'] == g and hold(d)]
        e, nll = fit(tr, TH[g], free, s0)
        extra[g] = e
        ll0 = sum(decision_ll(d, TH[g], s0) for d in ho)
        ll1 = sum(decision_ll(d, TH[g], e) for d in ho)
        rep[g] = dict(e, nll=nll, n_fit=len(tr), n_hold=len(ho), heldout_ll_start=ll0, heldout_ll_fitted=ll1)
        print(f"{g}: " + '  '.join(f'{k} {e[k]:+.4f}' for k in list(PARAMS) + [k for k in free if k not in PARAMS]) + f"   ({len(tr)} decisions; held-out "
              f"log-lik {ll1:.1f} vs start {ll0:.1f})", flush=True)
    (out_dir / 'extra.json').write_text(json.dumps(extra, indent=1))
    (out_dir / 'fit_report.json').write_text(json.dumps(rep, indent=1))
    print(f'wrote {out_dir}/extra.json')


if __name__ == '__main__':
    main()
