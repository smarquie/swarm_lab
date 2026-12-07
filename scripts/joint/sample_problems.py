"""Write example joint-reasoning problems, two per difficulty level, as Markdown for reading.

    python scripts/joint/sample_problems.py OUT.md
"""
import sys
import numpy as np
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
from swarm_lab.joint import problems as J

rng = np.random.default_rng(7)
out = ['# Joint-reasoning problems: examples by difficulty level', '',
       'Each level is (chain length, number of distractor facts). Every problem shown meets J1 to J7 (checked).', '']
for level in J.LEVELS:
    for k in range(2):
        p = J.generate_level(rng, level, K=6, N=8, pid=f'{level}-ex{k + 1}')
        n_ver = len({c for s in p.seats for c in s})
        out += [f'## {level}, example {k + 1}', '',
                f'{n_ver} verified records over 8 agents; answer: **{p.candidates[p.truth]}**; '
                f'witnesses favour {p.candidates[p.meta["decoy"]]}.', '', '```', J.render_all(p), '```', '',
                'Decisive combinations (each rules out one rival):', '']
        for S in p.meta['combos']:
            y = next(iter(J.eliminated(p, S)))
            out.append(f'- {p.candidates[y]}: ' + ' + '.join(f'[{c}] (agent {min(i for i, s in enumerate(p.seats) if c in s) + 1})' for c in S))
        out += ['', 'What each agent holds:', '']
        out += [f'- agent {i + 1}: ' + '; '.join(p.clues[c].text for c in s) for i, s in enumerate(p.seats)] + ['']
Path(sys.argv[1]).write_text('\n'.join(out))
print('wrote', sys.argv[1])
