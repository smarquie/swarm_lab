"""Round-0 check (1 Dec 2026): are the fitted model's lone answers as evidence-bound as the real ones? No API calls.
On Stage 1 single-agent trials (an agent alone with its own clues, no neighbours), compare
  real   share of replies naming the agent's own Bayesian top
  model  the model's probability of that answer, (a) without and (b) with the per-type persistent prior offset
         that the swarm simulator draws (normal with s.d. sigma per candidate, as in the swarms)
    python scripts/analysis/round0_check.py gpt     (or kimi)            [BASE=real/ in the cloud copy]"""
import sys, os, json, collections
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
from swarm_lab.learning import problems as P, protocol as pr, model as mA
from swarm_lab.learning.runner import read_jsonl
import learning_diagnose as D

pr.set_version('ls-4')
line = sys.argv[1]; B = os.environ.get('BASE', '')
if line == 'gpt':
    params = D.load_params(Path(B + 'runs/learning_gpt/gptline-choice-plain-fit/params.json'))
    runs = [Path(B + 'runs/learning/20261130-080135-stage1n-ls-4'), Path(B + 'runs/learning_gpt/20261130-182627-stage1n-ls-4')]
else:
    params = D.load_params(Path(B + 'runs/learning/ls4-choice-fit/params.json'))
    runs = [Path(B + 'runs/learning/20261130-080135-stage1n-ls-4')]
probs = P.load_problems(Path(B + 'data/learning/stage1n/problems.json'))
rng = np.random.default_rng(7)
res = collections.defaultdict(lambda: collections.defaultdict(list))
for run in runs:
    for r in read_jsonl(run / 'trials.jsonl'):
        g = r['type']
        if g not in params or r.get('a') is None:
            continue
        p = probs[r['pid']]; v = r['view']; th = params[g]
        top = int(np.argmax(D.posterior(p, v['record'])))
        res[g]['real'].append(float(r['a'] == top))
        pa = D.model_step(p, v, th)[0]
        res[g]['model, no offset'].append(float(pa[top]))
        hits = 0
        for _ in range(20):
            off = rng.normal(0.0, th.sigma, p.K) if th.sigma else None
            hits += mA.act(rng, p, v, th, offset=off).a == top
        res[g]['model, with offset'].append(hits / 20)
print(f'== {line} line-up: Stage 1 (alone, own clues), share naming own Bayesian top')
print(f"{'LLM':<10}{'n':>6}{'real':>8}{'model':>8}{'model+offset':>14}{'sigma':>8}")
out = {}
for g in sorted(res):
    d = res[g]; out[g] = {k: float(np.mean(x)) for k, x in d.items()}
    print(f"{g:<10}{len(d['real']):>6}{np.mean(d['real']):>8.2f}{np.mean(d['model, no offset']):>8.2f}"
          f"{np.mean(d['model, with offset']):>14.2f}{params[g].sigma or 0:>8.2f}")
Path(B + f'runs/learning_gpt/round0-check-{line}.json').write_text(json.dumps(out, indent=1))
