"""Score the long-prompt single-agent trials with models fitted on short prompts (paper 7.5). Cloud paths (real/...); no API calls."""
import sys, json, importlib.util, numpy as np
sys.path[:0] = ['.', 'scripts', 'scripts/topology']
from swarm_lab.learning import runner as R, fit as F, protocol as pr
import variant_fit as VF
pr.set_version('ls-4')
spec = importlib.util.spec_from_file_location('L', 'scripts/learning.py'); L = importlib.util.module_from_spec(spec)
sys.argv = ['x']; spec.loader.exec_module(L)
c = R.load_ls_config('/tmp/variants/plain.yaml')
F.SPEC = F.SPECS['lean']
rows, probs = L.load_trial_rows('real/runs/topocheck/20261203-120909-stage2crlong-ls-4', c, 'x')
srows, sprobs = [], {}
for f in ('real/runs/learning/20261130-082135-stage2cr-ls-4', 'real/runs/learning_gpt/20261130-182836-stage2cr-ls-4'):
    r_, p_ = L.load_trial_rows(f, c, '2c'); srows += r_; sprobs.update(p_)
models = {'current': ('real/runs/learning_gpt/lean-plain-fit', 'plain'), 'averaged testimony': ('/tmp/variants/degree', 'plain'),
          'disagreement as share': ('/tmp/variants/share', 'share')}
def score(rows_, probs_, pfile, rep, var):
    VF.mA.options = VF._orig; VF.apply(var)
    params = R.load_params(pfile); out = {}
    for g in ('deepseek', 'glm', 'qwen', 'gpt'):
        th = params[g]
        rr = [r for r in rows_ if r['type'] == g and F.valid(r)]
        d = F.assemble(rr, probs_, degree_norm=bool(th.degree_norm))
        z = F.z_from_params(th, d)
        p = F.belief_loglinear(z[:d.nb], d); F.set_groups(d, p)
        ur = rep[g].get('use_report', True); rp = rep[g].get('use_Rprime', False)
        ll = F.per_trial_ll(p, z[d.nb:], d, rprime=rp, use_report=ur)
        out[g] = float(np.mean(ll))
    return out
for name, (base, var) in models.items():
    pf = base + '/params.json' if not base.endswith('degree') and not base.endswith('share') else base + '.json'
    rf = base + '/fit_report.json' if pf.endswith('/params.json') else base + '_report.json'
    rep = json.load(open(rf))
    lo = score(rows, probs, pf, rep, var); sh = score(srows, sprobs, pf, rep, var)
    print(f"{name:24s} long trials (not fitted): " + ' '.join(f"{g} {lo[g]:.3f}" for g in lo) + f" | mean {np.mean(list(lo.values())):.3f}")
    print(f"{'':24s} short 2cr trials (fitted): " + ' '.join(f"{g} {sh[g]:.3f}" for g in sh))
VF.mA.options = VF._orig
