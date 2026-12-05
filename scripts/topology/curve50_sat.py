import sys, json
sys.path[:0] = ['.', 'scripts', 'scripts/topology']
from pathlib import Path
import numpy as np
import eval_variants as E, variant_forms as VF, learning_diagnose as D
RUN, DATA = 'real/runs/learning_gpt_sat/20261204-134904-swarms-validation3-ls-4', 'real/data/learning_gpt_sat/validation3'
q0 = {g: v['params']['q0'] for g, v in json.loads(E.Q0.read_text()).items()}
out = {}
for spec in sys.argv[2:]:
    name, rest = spec.split('='); path, var = rest.split(':')
    VF.apply(var)
    params = D.load_params(Path(path)); raw = json.loads(Path(path).read_text())
    for g in params:
        params[g].q0 = q0[g]; params[g].rho = float(raw[g].get('rho', 0.0) or 0.0)
        params[g].K = float(raw[g]['K']) if raw[g].get('K') else None
    out[name] = E.validation3(params, 50, np.random.default_rng(2026), run=RUN, data=DATA)
    print(name, round(out[name]['_mean_curve_mse'], 4), flush=True)
    VF.reset()
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float))
