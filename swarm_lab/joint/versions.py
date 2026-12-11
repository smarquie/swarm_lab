"""Named versions of the agent model, so that every stage of its development can be reproduced exactly.

A version = the code features it switches on + the parameter files it reads. The code is one module
(swarm_lab/joint/modelx.py); each feature added after the validated model is controlled by a parameter whose
neutral value switches it off, so every earlier version runs from the current code:

    psi = 1, phi = 0                      no synthesis discount, fitting a rule ignored
    nu = nuG = nuC = 0                    no structural sending values
    uA = uS = 0 (uO = 0)                  no usefulness table (oracle off)
    ca = 0                                no common audience (ca absent or 1: on)

The registered hidden-profile model is version gptline-sat; on the hidden-profile task every jx version reduces to
it exactly (scripts/joint/reduction_check.py). Development record: the doc "Extended Agent Model for
Joint-Reasoning Swarms: Specification and Development Record", sections 7-8.

    from swarm_lab.joint.versions import load
    TH = load('jx-5')            # {llm: Params}, ready for modelx.xact / xact_targeted
"""
import json
from pathlib import Path

from swarm_lab.learning import model as mA

ROOT = Path(__file__).resolve().parents[2]
VALIDATED = 'runs/learning_gpt_sat/sat-fit/params.json'
NEUTRAL = dict(psi=1.0, phi=0.0, nu=0.0, nuG=0.0, nuC=0.0, uA=0.0, uS=0.0, uO=0.0, ca=0.0, kNg=0.0)

VERSIONS = {
    'gptline-sat': dict(extra=None, set={}, date='2026-12-04',
                        what='validated hidden-profile model (Paper 1); no joint-task features'),
    'jx-0': dict(extra=None, set={}, date='2026-12-07',
                 what='extension, new parameters neutral (reduction check: identical to gptline-sat)'),
    'jx-1': dict(extra='runs/joint/model-fit/extra.json', set={}, date='2026-12-07',
                 what='psi, phi, nu fitted on planted trials, with the report-likelihood error (superseded)'),
    'jx-2': dict(extra='runs/joint/model-fit/extra_v2.json', set={}, date='2026-12-07',
                 what='planted-trial fit with the registered report likelihood (psi, phi, nu, nuG, nuC)'),
    'jx-3': dict(extra='runs/joint/model-fit/extra_swarm_ab_q0.json', set={}, date='2026-12-07',
                 what='+ alpha, beta, betaM refitted and q0 recalibrated on the targeted swarm decisions'),
    'jx-4': dict(extra='runs/joint/fit-sending/both/extra.json', set={}, date='2026-12-08',
                 what='+ usefulness table (uA, uS) with structural values, fitted on broadcast + targeted decisions'),
    'jx-4o': dict(extra='runs/joint/fit-sending/oracle/extra.json', set={}, date='2026-12-08',
                  what='DIAGNOSTIC: oracle usefulness (uses the truth); not a model of the agents'),
    'jx-5a': dict(extra='runs/joint/fit-sending-ca-struct/extra.json', set={'ca': 1.0}, date='2026-12-08',
                  what='ABLATION: common audience without the usefulness table'),
    'jx-5': dict(extra='runs/joint/fit-sending-ca/extra.json', set={'ca': 1.0}, date='2026-12-08',
                 what='+ common audience (registered test 1, 9 Dec 2026: C2-C5 pass, C1 0.104 in bc-complete)'),
    'jx-5g': dict(extra='runs/joint/fit-sending-jx6/extra.json', set={'ca': 1.0, 'kNg': 1.0}, date='2026-12-09',
                  what='CANDIDATE, NOT ADOPTED: + news gate (a just-arrived record has news value only for neighbours '
                       'not assumed to hold it), sending values refitted. Better on individual decisions (held out and '
                       'test-1 decisions, all four LLMs) but simulated bc-complete swarms move further from real ones '
                       '(end share 0.62 vs real 0.74; jx-5 0.74)'),
}


def load(name, params=VALIDATED):
    v = VERSIONS[name]
    base = json.loads((ROOT / params).read_text())
    extra = json.loads((ROOT / v['extra']).read_text()) if v['extra'] else {}
    TH = {}
    for g, d in base.items():
        th = mA.Params.from_dict(d['params'])
        th.K = float(d['K'])
        for k, x in NEUTRAL.items():
            setattr(th, k, x)
        for k, x in extra.get(g, {}).items():
            setattr(th, k, float(x))
        if 'betaR' in extra.get(g, {}):
            th.betaC = th.betaR
        for k, x in v['set'].items():
            setattr(th, k, float(x))
        TH[g] = th
    return TH
