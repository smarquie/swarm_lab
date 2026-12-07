"""Reduction check (design doc, section 6): on hidden-profile data, the extended model (swarm_lab/joint/modelx.py)
must give the same beliefs and the same choice probabilities as the registered final model (gptline-sat), for every
LLM, with the fitted parameters. No API calls.

    python scripts/joint/reduction_check.py CONFIG.yaml RUN_DIR [RUN_DIR ...] [--params P.json] [--max 400]

CONFIG gives the data_dir where the runs' designs live (learning.yaml for the DeepSeek/GLM/Qwen runs,
learning_gpt.yaml for GPT). Reference = registered code with the saturating form applied (variant_forms.apply('sat'),
as in every validation of the final model). Extended = modelx, which calls variant_forms' functions directly.
Prints the largest differences; passes if every belief and every choice probability agrees to 1e-10."""
import sys, json, argparse, importlib.util
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.learning import model as mA, protocol as pr, runner as R
from swarm_lab.joint import modelx as X


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config'); ap.add_argument('runs', nargs='+')
    ap.add_argument('--params', default='runs/learning_gpt_sat/sat-fit/params.json')
    ap.add_argument('--max', type=int, default=400, help='rows per run and LLM')
    a = ap.parse_args()
    L = load_module('learning_cli', ROOT / 'scripts/learning.py')
    VF = load_module('vf_ref', ROOT / 'scripts/topology/variant_forms.py')
    c = R.load_ls_config(a.config)
    pr.set_version('ls-4')
    params = json.loads((ROOT / a.params).read_text())
    TH = {}
    for g, v in params.items():
        th = mA.Params.from_dict(v['params'])
        th.K = float(v['K'])
        TH[g] = th
    worst_b = worst_c = 0.0
    n = 0
    for run in a.runs:
        rows, probs = L.load_trial_rows(run, c, 'x')
        rows = [r for r in rows if r.get('view') and r.get('type') in TH]
        by = {}
        for r in rows:
            by.setdefault(r['type'], []).append(r)
        for g, rs in by.items():
            th = TH[g]
            for r in rs[: a.max]:
                p = probs[r['pid']]
                view = r['view']
                planted = str(r.get('stage')) in ('0', '1', '2', '2b', '2c')       # as in fit.assemble
                # reference: registered model under the saturating form
                VF.apply('sat')
                f0 = mA.features(p, view)
                if planted:
                    f0.own_history = False
                p0 = mA.belief(f0, th, th.degree_norm)
                o0 = mA.options(f0)
                c0 = mA.choice_probs(p0, o0, th)
                VF.reset()
                # extended model, generic path
                f1 = X.xfeatures(p, view, th)
                if planted:
                    f1.own_history = False
                p1 = X.xbelief(f1, th)
                o1 = X.xoptions(f1)
                c1 = X.xchoice_probs(p1, o1, th)
                worst_b = max(worst_b, float(np.max(np.abs(p0 - p1))))
                k0 = {(int(o0.a[j]), tuple(sorted(o0.C[j]))): c0[j] for j in range(len(c0))}
                k1 = {(int(o1.a[j]), tuple(sorted(o1.C[j]))): c1[j] for j in range(len(c1))}
                assert set(k0) == set(k1), f"feasible sets differ: {r['key']}"
                worst_c = max(worst_c, max(abs(k0[k] - k1[k]) for k in k0))
                n += 1
            print(f'{Path(run).name} {g}: {min(len(rs), a.max)} rows checked', flush=True)
    ok = worst_b < 1e-10 and worst_c < 1e-10
    print(f'\n{n} decisions; largest belief difference {worst_b:.2e}; largest choice-probability difference {worst_c:.2e}')
    print('REDUCTION CHECK PASSED' if ok else 'REDUCTION CHECK FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
