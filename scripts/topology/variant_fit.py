"""Exploratory model variants after the real-swarm check (topology paper, section 7.5). Runs a command of
scripts/learning.py with one change to the model applied in memory; the registered code is not edited.

    python scripts/topology/variant_fit.py VARIANT [learning.py arguments ...]

VARIANT: plain   no change
         share   the disagreement count U becomes a share: divided by the number of neighbours whose answers are seen
Testimony normalised by the number of neighbours (the 'degree' form) needs no code change: use a config with
form_margin -1000 (learning_gpt_degree.yaml)."""
import sys, runpy
sys.path.insert(0, '.')
from swarm_lab.learning import model as mA

_orig = mA.options


def options_share(f, M=None):
    o = _orig(f, M)
    n = max(len(f.b), 1)
    o.U = o.U / n
    return o


def apply(variant):
    if variant == 'share':
        mA.options = options_share
    elif variant != 'plain':
        raise SystemExit(f'unknown variant {variant}')


if __name__ == '__main__':
    apply(sys.argv[1])
    sys.argv = ['scripts/learning.py'] + sys.argv[2:]
    runpy.run_path('scripts/learning.py', run_name='__main__')
