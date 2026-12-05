"""Run the topology study with the saturating-influence model gptline-sat. No API calls.

    TOPO_PARAMS=runs/learning_gpt_sat/sat-fit/params.json python scripts/topology/run_topology_sat.py OUT [run_topology.py options]

Applies the sat variant of variant_forms.py (testimony and disagreement times 1/(1+(n-1)/K), K read from the
parameter file) and the round-0 rule q0 of the lean-r0 fit, then runs run_topology.py unchanged. Copy
runs/topology/main/problems.json into OUT first so that both studies use the same problems."""
import sys, os, json
from pathlib import Path
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.path.insert(0, 'scripts/topology')
import variant_forms as VF
import learning_diagnose as D

Q0 = os.environ.get('TOPO_Q0', 'runs/learning_gpt/lean-r0-fit/params.json')
_load = D.load_params


def load_params_sat(path):
    params = _load(path)
    raw = json.loads(Path(path).read_text())
    q0 = {g: v['params']['q0'] for g, v in json.loads(Path(Q0).read_text()).items()}
    for g in params:
        params[g].q0 = q0[g]
        params[g].rho = float(raw[g].get('rho', 0.0) or 0.0)
        params[g].K = float(raw[g]['K']) if raw[g].get('K') else None
    return params


if __name__ == '__main__':
    VF.apply('sat')
    D.load_params = load_params_sat
    import run_topology as RT
    sys.argv = ['run_topology.py'] + sys.argv[1:]
    RT.main()
