"""New standard (29 Nov 2026: 6-7 candidates, one clue per message, prompt ls-2): nested models fitted only on
new-setup single-agent data (plus Stage 0). Out of sample: held-out trials; development swarms = the pilot (clean:
never fitted on, never replayed) and the one-slot training swarms (their seats were replayed to single agents)."""
import json
from pathlib import Path
import numpy as np
R = Path('real/runs/learning')
MODELS = [('core', 7), ('testimony', 13), ('choice', 18), ('full', 20)]
TYPES = ['deepseek', 'glm', 'kimi', 'qwen']
print('Single-agent trials: total log-likelihood, AIC, BIC; held-out log-likelihood per trial')
for m, k in MODELS:
    f = R / f'new-{m}-fit' / 'fit_report.json'
    if not f.exists():
        print(f'  {m:<10} (not fitted yet)'); continue
    rep = json.loads(f.read_text())
    L = AIC = BIC = 0; ho = []
    for g in TYPES:
        r = rep[g]; n = r['n_trials']; ll = r['loglik']
        L += ll; AIC += 2 * k - 2 * ll; BIC += k * np.log(n) - 2 * ll
        ho.append(r['heldout']['loglinear_Rprime' if r['use_Rprime'] else 'loglinear_R'])
    print(f'  {m:<10} k={k:>2}  loglik {L:>9.1f}  AIC {AIC:>9.1f}  BIC {BIC:>9.1f}  held-out '
          + ' '.join(f'{g[:4]} {h:.3f}' for g, h in zip(TYPES, ho)) + f'  mean {np.mean(ho):.3f}')
for s, lab in (('pilot', 'pilot (clean test)'), ('train', 'one-slot training swarms (seats replayed in Stage 4)')):
    rows = {m: json.loads((R / f'devcheck-new-{m}-{s}.json').read_text())['cells']
            for m, _ in MODELS if (R / f'devcheck-new-{m}-{s}.json').exists()}
    if not rows:
        continue
    cells = list(next(iter(rows.values())))
    print(f'\nSwarms, {lab}: log score / curve error / Rule 3 (discovery rates in 95% interval)')
    print('  ' + f"{'cell':<24}" + ''.join(f'{m:>20}' for m in rows) + '     best rival: log / curve')
    for c in cells:
        X0 = rows[next(iter(rows))][c]
        lsr = {k: v for k, v in X0['rule1']['log_scores'].items() if k != 'model'}
        br = max(lsr, key=lsr.get)
        print(f'  {c:<24}' + ''.join(f"{rows[m][c]['rule1']['log_scores']['model']:>8.3f} {rows[m][c]['rule2']['curve_error']['model']:.3f} {'y' if rows[m][c]['rule3']['passed'] else 'n'}  "
                                    for m in rows)
              + f"   {lsr[br]:.3f} ({br}) / {X0['rule2']['curve_error'][X0['rule2']['best_rival']]:.3f} ({X0['rule2']['best_rival']})")
    print('  ' + f"{'mean':<24}" + ''.join(
        f"{np.mean([rows[m][c]['rule1']['log_scores']['model'] for c in cells]):>8.3f} {np.mean([rows[m][c]['rule2']['curve_error']['model'] for c in cells]):.3f}    "
        for m in rows))
