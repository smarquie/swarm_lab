"""Estimate psi, phi, nu per LLM from the planted single-agent trials, every other parameter fixed at the validated
model's values (design doc, section 6.4). No API calls.

    python scripts/joint/model_fit.py --run RUN_DIR [--params P.json] [--out runs/joint/model-fit]

Likelihood of a trial = the report (Dirichlet around the belief, precision tau, as in the validated model) and the
action (the answer and the exact set of records sent, logit with precision eta over every feasible pair). psi is in
[0, 1] (logistic scale), phi and nu are free. Fitted on the trials not held out; the held-out 20% are scored.
Writes OUT/extra.json ({llm: {psi, phi, nu}}) and OUT/fit_report.json."""
import sys, json, argparse, dataclasses, time
import numpy as np
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import gammaln, expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.learning import model as mA, protocol as pr
from swarm_lab.joint import problems as J, swarm as S, modelx as X

sys.path.insert(0, str(ROOT / 'scripts/joint'))
import model_trials as MT


def load_params(path):
    params = json.loads(Path(path).read_text())
    TH = {}
    for g, v in params.items():
        th = mA.Params.from_dict(v['params'])
        th.K = float(v['K'])
        TH[g] = th
    return TH


def prepare(rows, probs, trials, th):
    """Per trial: features, options, the index of the observed action, and the elimination counts by L."""
    out = []
    for r in rows:
        p, t = probs[r['pid']], trials[r['trial']]
        sw = MT.restore(p, t['state'])
        view = sw.model_view(0)
        f = X.xfeatures(p, view, th)
        f.own_history = False                     # planted earlier messages are not the agent's own
        opts = X.xoptions(f)
        idx = {c: k for k, c in enumerate(f.cite_ids)}
        C = []
        for c in r['send']:
            c = str(c).strip().strip('[]').upper()
            if c in idx and idx[c] not in C and len(C) < X.M_SEND:
                C.append(idx[c])
        C = tuple(sorted(C))
        hit = np.flatnonzero((opts.a == r['a']) & np.array([tuple(sorted(x)) == C for x in opts.C]))
        if len(hit) == 0:
            continue
        EL = {}
        for S_, o, Lc, _ in f.combos:
            for x in o:
                EL.setdefault(Lc, np.zeros(p.K))[x] += 1
        out.append(dict(f=f, opts=opts, obs=int(hit[0]), EL=EL, report=np.asarray(r['report'], float),
                        holdout=bool(r['holdout']), K=p.K, truth=p.truth, a=r['a']))
    return out


def dirichlet_logpdf(x, alpha):
    return gammaln(alpha.sum()) - gammaln(alpha).sum() + ((alpha - 1) * np.log(x)).sum()


def report_ll(p, report, th, thr=0.05):
    """The registered report likelihood (swarm_lab/learning/fit.py: set_groups and _report_terms), for one trial:
    candidates the belief puts below thr form one block (Dirichlet aggregation); a block whose entries all sit at the
    report floor is censored (P(block <= size * floor)) instead of read literally."""
    from scipy.special import betainc
    K = len(p)
    with np.errstate(divide='ignore'):
        lq = np.where(p > 0, th.gamma * np.log(np.where(p > 0, p, 1.0)), -np.inf)
    q = np.exp(lq - lq.max()); q = q / q.sum()
    pf = mA.soft_floor(q); pf = pf / pf.sum()
    phat = mA.floor_norm(report)
    small = [x for x in range(K) if p[x] < thr]
    grp = np.arange(K)
    if 1 <= len(small) < K:
        grp[small] = small[0]
    lead = sorted(set(grp.tolist()))
    P = np.array([pf[grp == g].sum() for g in lead]); O = np.array([phat[grp == g].sum() for g in lead])
    cnt = np.array([(grp == g).sum() for g in lead])
    mn = phat.min()
    atf = (phat <= mn * 1.0001) & (mn < 1.1 * mA.FLOOR)
    nfl = np.array([atf[grp == g].sum() for g in lead])
    a = th.tau * P
    cens = (nfl == cnt) & (cnt >= 1)
    if not cens.any() or cens.all():
        return float(gammaln(a.sum()) - gammaln(a).sum() + ((a - 1) * np.log(O)).sum())
    oth = ~cens
    Oo = O[oth].sum()
    aS, Ao = a[cens].sum(), a[oth].sum()
    cS = min(cnt[cens].sum() * mA.FLOOR, 0.5)
    lI = np.log(max(betainc(aS, Ao, cS), 1e-300))
    return float(lI + gammaln(Ao) - gammaln(a[oth]).sum() + ((a[oth] - 1) * np.log(O[oth] / Oo)).sum())


def trial_ll(d, th, psi, phi, nu, parts=False, nuG=0.0, nuC=0.0):
    f = d['f']
    nP = np.zeros(d['K'])
    for Lc, e in d['EL'].items():
        nP += psi ** (Lc - 1) * e
    f2 = dataclasses.replace(f, nP=nP, nR=np.zeros(d['K']))
    for k in ('combos', 'F', 'known', 'joint'):
        setattr(f2, k, getattr(f, k))
    th2 = dataclasses.replace(th)
    th2.K, th2.psi, th2.phi, th2.nu, th2.nuG, th2.nuC = th.K, psi, phi, nu, nuG, nuC
    p = X.xbelief(f2, th2)
    rep = mA.floor_norm(d['report'])
    l_rep = report_ll(p, d['report'], th)
    base = rep if th.Rprime else p
    pr_ = X.xchoice_probs(base, d['opts'], th2)
    l_act = float(np.log(max(pr_[d['obs']], 1e-300)))
    pa = np.bincount(d['opts'].a, pr_, d['K'])
    if parts:
        return l_rep, l_act, float(pa[d['a']]), float(pa[d['truth']])
    return l_rep + l_act


FORMS = {'nu': ('nu',), 'nuG': ('nuG',), 'both': ('nu', 'nuG'), 'cpl': ('nu', 'nuG', 'nuC'), 'cplonly': ('nuC',)}


def unpack(z, form):
    out = dict(psi=float(expit(z[0])), phi=float(z[1]), nu=0.0, nuG=0.0, nuC=0.0)
    for k, v in zip(FORMS[form], z[2:]):
        out[k] = float(v)
    return out


def ll(d, th, e, parts=False):
    return trial_ll(d, th, e['psi'], e['phi'], e['nu'], parts=parts, nuG=e['nuG'], nuC=e.get('nuC', 0.0))


def fit_one(data, th, form='nu'):
    k = len(FORMS[form])

    def nll(z):
        return -sum(ll(d, th, unpack(z, form)) for d in data)
    best = None
    for z0 in ([0.0, 0.0] + [0.0] * k, [2.0, 0.5] + [0.05] * k, [-2.0, 0.0] + [0.0] * k):
        r = minimize(nll, np.array(z0), method='Nelder-Mead', options=dict(maxiter=600, xatol=1e-3, fatol=1e-2))
        if best is None or r.fun < best.fun:
            best = r
    return dict(unpack(best.x, form), nll=float(best.fun), n=len(data), form=form)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--params', default=str(ROOT / 'runs/learning_gpt_sat/sat-fit/params.json'))
    ap.add_argument('--out', default=str(ROOT / 'runs/joint/model-fit'))
    ap.add_argument('--types'); ap.add_argument('--limit', type=int)
    ap.add_argument('--form', choices=list(FORMS), default='nu', help='which sending value(s) are estimated')
    ap.add_argument('--levels', help='restrict to trials of these levels (diagnostic)')
    a = ap.parse_args()
    pr.set_version('ls-4')
    TH = load_params(a.params)
    probs = J.load_problems(MT.DATA / 'problems.json')
    trials = {t['key']: t for t in json.loads((MT.DATA / 'trials.json').read_text())}
    rows = list({r['key']: r for r in (json.loads(l) for l in open(Path(a.run) / 'replies.jsonl'))}.values())
    rows = [r for r in rows if r['a'] is not None and r['report'] is not None]
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    extra, rep = {}, {}
    for g in (a.types.split(',') if a.types else sorted({r['type'] for r in rows})):
        t0 = time.time()
        rs = [r for r in rows if r['type'] == g and (not a.levels or r['level'] in a.levels.split(','))][: a.limit]
        data = prepare(rs, probs, trials, TH[g])
        train = [d for d in data if not d['holdout']]
        hold = [d for d in data if d['holdout']]
        fit = fit_one(train, TH[g], a.form)
        extra[g] = dict(psi=fit['psi'], phi=fit['phi'], nu=fit['nu'], nuG=fit['nuG'], nuC=fit['nuC'])
        neutral = sum(trial_ll(d, TH[g], 1.0, 0.0, 0.0) for d in hold)
        fitted = sum(ll(d, TH[g], fit) for d in hold)
        # held-out: predicted probability of the observed answer and of x*, against the observed share right
        parts = [ll(d, TH[g], fit, parts=True) for d in hold]
        rep[g] = dict(fit, n_rows=len(rs), n_used=len(data), heldout_ll_fitted=fitted, heldout_ll_neutral=neutral,
                      heldout_pred_right=float(np.mean([x[3] for x in parts])),
                      heldout_obs_right=float(np.mean([d['a'] == d['truth'] for d in hold])),
                      seconds=time.time() - t0)
        print(f"{g} [{a.form}]: psi {fit['psi']:.3f}  phi {fit['phi']:+.3f}  nu {fit['nu']:+.4f}  nuG {fit['nuG']:+.4f}  nuC {fit['nuC']:+.4f}  ({len(train)} trials, "
              f"{len(rs) - len(data)} unusable); held-out log-lik {fitted:.1f} vs neutral {neutral:.1f}; "
              f"held-out share right: model {rep[g]['heldout_pred_right']:.2f}, real {rep[g]['heldout_obs_right']:.2f}",
              flush=True)
    (out_dir / 'extra.json').write_text(json.dumps(extra, indent=1))
    (out_dir / 'fit_report.json').write_text(json.dumps(rep, indent=1))
    print(f'wrote {out_dir}/extra.json')


if __name__ == '__main__':
    main()
