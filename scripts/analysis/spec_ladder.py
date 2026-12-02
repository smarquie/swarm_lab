"""Over-specification test (29 Nov 2026): nested restricted models fitted on the same single-agent data as v3n.
In sample: log-likelihood, AIC, BIC per type. Out of sample: held-out trial log-likelihood (Stage 2 held-out trials,
refitted without them), and swarm checks (devcheck files) on the M=3 development/training swarms and the M=1 pilot."""
import json, sys
from pathlib import Path
import numpy as np
R = Path('real/runs/learning')
MODELS = [('core', 7), ('deduction', 9), ('testimony', 13), ('choice', 18), ('full', 20)]
fitdir = lambda m: R / ('v3n-ls2-fit' if m == 'full' else f'spec-{m}-ls2-fit')
dcfile = lambda m, s: R / (f'devcheck-v3n-ls2{s}.json' if m == 'full' else f'devcheck-spec-{m}-ls2{s}.json')
TYPES = ['deepseek', 'glm', 'kimi', 'qwen']
print('In sample and held-out trials (per type: loglik, AIC, BIC; held-out mean log-likelihood per trial)')
tot = {}
for m, k in MODELS:
    f = fitdir(m) / 'fit_report.json'
    if not f.exists():
        print(f'  {m:<10} (not fitted yet)'); continue
    rep = json.loads(f.read_text())
    L = AIC = BIC = 0; ho = []
    for g in TYPES:
        r = rep[g]; n = r['n_trials']; ll = r['loglik']
        L += ll; AIC += 2 * k - 2 * ll; BIC += k * np.log(n) - 2 * ll
        h = r['heldout']['loglinear_Rprime' if r['use_Rprime'] else 'loglinear_R']
        ho.append(h)
    tot[m] = (L, AIC, BIC, np.mean(ho))
    print(f'  {m:<10} k={k:>2}  loglik {L:>10.1f}  AIC {AIC:>10.1f}  BIC {BIC:>10.1f}  held-out/trial '
          + ' '.join(f'{g[:4]} {h:.3f}' for g, h in zip(TYPES, ho)) + f'  mean {np.mean(ho):.3f}')
print()
for s, lab in (('', 'three-slot development and training swarms (used to choose the terms)'),
               ('-pilot', 'one-slot pilot (never used to choose terms or fit)')):
    print(f'Swarms: {lab}. Log score of next moves / curve error (lower is better) / Rule 3')
    cells = None
    rows = {}
    for m, k in MODELS:
        f = dcfile(m, s)
        if not f.exists():
            continue
        d = json.loads(f.read_text())['cells']
        cells = cells or list(d)
        rows[m] = d
    if not rows:
        print('  (no checks yet)\n'); continue
    print('  ' + f"{'cell':<22}" + ''.join(f'{m:>22}' for m in rows) + f"{'best rival':>16}")
    for c in cells:
        line = f'  {c:<22}'
        for m in rows:
            X = rows[m][c]
            line += f"{X['rule1']['log_scores']['model']:>8.3f} {X['rule2']['curve_error']['model']:.3f} {'y' if X['rule3']['passed'] else 'n':>2}  "
        X = rows[list(rows)[0]][c]
        line += f"{X['rule2']['curve_error'][X['rule2']['best_rival']]:>10.3f} {X['rule2']['best_rival']}"
        print(line)
    print('  ' + f"{'mean':<22}" + ''.join(
        f"{np.mean([rows[m][c]['rule1']['log_scores']['model'] for c in cells]):>8.3f} {np.mean([rows[m][c]['rule2']['curve_error']['model'] for c in cells]):.3f}     " for m in rows))
    print()
