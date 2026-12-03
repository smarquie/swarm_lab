"""Exploratory model variants after the real-swarm check (topology paper, section 7.5). Runs a command of
scripts/learning.py with one change to the model applied in memory; the registered code is not edited.

    python scripts/topology/variant_fit.py VARIANT [learning.py arguments ...]

VARIANT: plain      no change
         share      the disagreement count U becomes a share: divided by the number of neighbours whose answers are seen
         scale:R    neighbour scaling: testimony terms (ST, SR, SF, NC) and the disagreement count U are divided by
                    n^R, n the number of neighbours whose answers are seen (R = 0 sums, R = 1 averages). In
                    simulation each type uses its own R, read from Params.rho (set by eval_variants.py).
Testimony normalised by the number of neighbours (the 'degree' form) needs no code change: use a config with
form_margin -1000 (learning_gpt_degree.yaml)."""
import sys, runpy
import numpy as np
sys.path.insert(0, '.')
from swarm_lab.learning import model as mA

_orig = mA.options
_orig_features = mA.features
_orig_act = mA.act
RHO = {'value': 0.0}


def options_share(f, M=None):
    o = _orig(f, M)
    n = max(len(f.b), 1)
    o.U = o.U / n
    return o


def features_scaled(problem, view, *args, **kw):
    f = _orig_features(problem, view, *args, **kw)
    sc = float(max(f.nvis, 1)) ** -RHO['value']
    for k in ('ST', 'SR', 'SF', 'NC'):
        v = getattr(f, k, None)
        if v is not None:
            setattr(f, k, np.asarray(v, float) * sc)
    return f


def options_scaled(f, M=None):
    o = _orig(f, M)
    o.U = o.U / float(max(f.nvis, 1)) ** RHO['value']
    return o


def act_scaled(rng, problem, view, th, *args, **kw):
    RHO['value'] = float(getattr(th, 'rho', RHO['value']))
    return _orig_act(rng, problem, view, th, *args, **kw)


def reset():
    mA.options, mA.features, mA.act = _orig, _orig_features, _orig_act
    RHO['value'] = 0.0


def apply(variant):
    reset()
    if variant == 'share':
        mA.options = options_share
    elif variant.startswith('scale'):
        RHO['value'] = float(variant.split(':')[1]) if ':' in variant else 0.0
        mA.features, mA.options, mA.act = features_scaled, options_scaled, act_scaled
    elif variant != 'plain':
        raise SystemExit(f'unknown variant {variant}')


if __name__ == '__main__':
    apply(sys.argv[1])
    sys.argv = ['scripts/learning.py'] + sys.argv[2:]
    runpy.run_path('scripts/learning.py', run_name='__main__')
