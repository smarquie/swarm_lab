"""Long-prompt single-agent trials (topology paper, section 7.5). No API calls.

The fitted parameters come from planted single-agent trials with 1 to 4 neighbours. In 16-agent swarms an agent
sees 15 neighbours and a prompt three times as long, and GPT repeated its own previous clue far more than its fitted
persistence predicts. This builds Stage 2cr trials (the agent's own earlier answers and citations vary, one citation
slot, planted clues that refute a different answer) identical in design to the existing Stage 2cr, except that every
trial has 8, 12 or 15 neighbours (100 trials each).

    python scripts/topology/build_long_trials.py [--config learning_gpt.yaml] [--name stage2crlong --levels 8,12,15]

Writes data/learning_gpt/NAME/{problems.json, trials.json} (refuses to overwrite). The mid-range set used to fill the
gap between the short and the long trials: --name stage2crmid --levels 5,6,7. Run the trials with
scripts/topology/run_long_trials.py."""
import sys, json, argparse
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.learning import planted as PL, problems as P, runner as R

DN_LEVELS = (8, 12, 15)
N_PER = 100
SEED = 127


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', default=str(ROOT / 'learning_gpt.yaml'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--name', default='stage2crlong'); ap.add_argument('--levels', default='8,12,15')
    a = ap.parse_args()
    c = R.load_ls_config(a.config)
    levels = tuple(int(x) for x in a.levels.split(','))
    out = Path(a.out) if a.out else ROOT / c['data_dir'] / a.name
    if (out / 'trials.json').exists():
        sys.exit(f'{out} exists: designs are never regenerated')
    b = dict(c['stage2cr'])
    b.pop('trials'); ho = b.pop('holdout'); arms = b.pop('arms', None)
    b = {k: (tuple(v) if isinstance(v, list) else v) for k, v in b.items()}
    probs, trials = [], []
    for k, dn in enumerate(levels):
        p_, t_ = PL.stage2(np.random.default_rng([SEED, dn]), N_PER, prefix=f's2cl{dn}', holdout=ho, arms=arms,
                           dn=dn, **b)
        probs += p_; trials += t_
    out.mkdir(parents=True, exist_ok=True)
    P.save_problems(out / 'problems.json', probs)
    (out / 'trials.json').write_text(json.dumps(trials))
    print(f'wrote {out}: {len(trials)} trials, neighbours {levels}')


if __name__ == '__main__':
    main()
