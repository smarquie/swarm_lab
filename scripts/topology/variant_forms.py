"""(Successor of variant_fit.py, which stays unchanged because it is hashed in the gptline-rho registration; adds the saturating form.)
Exploratory model variants after the real-swarm check (topology paper, section 7.5). Runs a command of
scripts/learning.py with one change to the model applied in memory; the registered code is not edited.

    python scripts/topology/variant_fit.py VARIANT [learning.py arguments ...]

VARIANT: plain      no change
         share      the disagreement count U becomes a share: divided by the number of neighbours whose answers are seen
         scale:R    neighbour scaling, for FITTING: testimony terms (ST, SR, SF, NC) and the disagreement count U are
                    divided by n^R, n the number of neighbours whose answers are seen (R = 0 sums, R = 1 averages),
                    with one R for every type (the fit is run once per R).
         scale      the same form for SIMULATION and VALIDATION: each type uses its own exponent, read from
                    Params.rho, inside log_belief and utilities (so every path through the model applies it).
         sat:K      saturating neighbour scaling, for FITTING: the same terms are multiplied by 1 / (1 + (n-1)/K), so the
                    total pull of n neighbours grows like n / (1 + (n-1)/K): proportional for n << K, levelling off
                    at about K (K = 1 averages; large K adds up).
         sat        the same for SIMULATION and VALIDATION, K per type read from Params.K.
Testimony normalised by the number of neighbours (the 'degree' form) needs no code change: use a config with
form_margin -1000 (learning_gpt_degree.yaml)."""
import sys, runpy, dataclasses
import numpy as np
sys.path.insert(0, '.')
from swarm_lab.learning import model as mA

_orig = mA.options
_orig_features = mA.features
_orig_act = mA.act
_orig_log_belief = mA.log_belief
_orig_utilities = mA.utilities
RHO = {'value': 0.0, 'form': 'power'}


def factor(n, form, val):
    n = float(max(n, 1))
    return 1.0 / (1.0 + (n - 1.0) / val) if form == 'sat' else n ** -val


def options_share(f, M=None):
    o = _orig(f, M)
    n = max(len(f.b), 1)
    o.U = o.U / n
    return o


def features_scaled(problem, view, *args, **kw):
    f = _orig_features(problem, view, *args, **kw)
    sc = factor(f.nvis, RHO['form'], RHO['value'])
    for k in ('ST', 'SR', 'SF', 'NC'):
        v = getattr(f, k, None)
        if v is not None:
            setattr(f, k, np.asarray(v, float) * sc)
    return f


def options_scaled(f, M=None):
    o = _orig(f, M)
    o.U = o.U * factor(f.nvis, RHO['form'], RHO['value'])
    return o


def act_scaled(rng, problem, view, th, *args, **kw):
    RHO['value'] = float(getattr(th, 'rho', RHO['value']))
    return _orig_act(rng, problem, view, th, *args, **kw)


def _th_factor(th, n):
    if getattr(th, 'K', None):
        return factor(n, 'sat', float(th.K))
    rho = float(getattr(th, 'rho', 0.0))
    return factor(n, 'power', rho) if rho else 1.0


def log_belief_th(f, th, degree_norm=False, offset=None):
    sc = _th_factor(th, f.nvis)
    if sc != 1.0:
        f = dataclasses.replace(f, **{k: np.asarray(getattr(f, k), float) * sc
                                       for k in ('ST', 'SR', 'SF', 'NC') if getattr(f, k, None) is not None})
    return _orig_log_belief(f, th, degree_norm, offset)


def options_th(f, M=None):
    o = _orig(f, M)
    o.nvis = int(f.nvis)
    return o


def utilities_th(p_for_choice, opts, th):
    sc = _th_factor(th, getattr(opts, 'nvis', 1))
    if sc != 1.0:
        opts = dataclasses.replace(opts, U=opts.U * sc)
    return _orig_utilities(p_for_choice, opts, th)


def reset():
    mA.options, mA.features, mA.act = _orig, _orig_features, _orig_act
    mA.log_belief, mA.utilities = _orig_log_belief, _orig_utilities
    RHO['value'] = 0.0; RHO['form'] = 'power'


def apply(variant):
    reset()
    if variant == 'share':
        mA.options = options_share
    elif variant.startswith('scale:') or variant.startswith('sat:'):
        RHO['form'] = 'sat' if variant.startswith('sat:') else 'power'
        RHO['value'] = float(variant.split(':')[1])
        mA.features, mA.options = features_scaled, options_scaled
    elif variant in ('scale', 'sat'):
        mA.log_belief, mA.options, mA.utilities = log_belief_th, options_th, utilities_th
    elif variant != 'plain':
        raise SystemExit(f'unknown variant {variant}')


if __name__ == '__main__':
    apply(sys.argv[1])
    sys.argv = ['scripts/learning.py'] + sys.argv[2:]
    runpy.run_path('scripts/learning.py', run_name='__main__')
