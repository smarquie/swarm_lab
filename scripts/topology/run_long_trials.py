"""Run the long-prompt single-agent trials (data/learning_gpt/stage2crlong) for every type. PAID unless --simulate.

    python scripts/topology/run_long_trials.py [--name stage2crlong] [--types deepseek,qwen,glm,gpt] [--limit N] [--simulate] [--resume RUN]

300 trials x 4 types = 1,200 calls, about 2 USD at config.yaml prices (hard stop 6 USD). Writes
runs/topocheck/<stamp>-stage2crlong-ls-4/{meta.json, trials.jsonl}; meta.json names the design folder, so the fit
finds it with --extra RUN when its config's data_dir is data/learning_gpt."""
import sys, json, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from swarm_lab.learning import planted as PL, problems as P, protocol as pr, runner as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(ROOT / 'learning_gpt.yaml'))
    ap.add_argument('--types'); ap.add_argument('--limit', type=int); ap.add_argument('--simulate', action='store_true')
    ap.add_argument('--resume'); ap.add_argument('--name', default='stage2crlong')
    a = ap.parse_args()
    c = R.load_ls_config(a.config)
    pr.set_version(c.get('prompt_version', 'ls-1'))
    if pr.PROMPT_VERSION != 'ls-4':
        sys.exit('expected prompt ls-4')
    f = ROOT / c['data_dir'] / a.name
    probs = P.load_problems(f / 'problems.json')
    trials = json.loads((f / 'trials.json').read_text())
    types = a.types.split(',') if a.types else c['agents']
    if a.limit:
        trials = trials[: a.limit]
    trials = PL.for_types(trials, types)
    c = dict(c, run_dir='runs/topocheck', budget_usd=6.0)
    rdir = Path(a.resume) if a.resume else R.run_dir(c, f'{a.name}-ls-4', a.simulate)
    agents, ledger = R.make_agents(c, a.simulate, rdir, seed=c['seeds']['sims'])
    (rdir / 'meta.json').write_text(json.dumps(dict(stage='2cr', types=types, simulate=a.simulate,
                                                    prompt_version=pr.PROMPT_VERSION, temperature=c['temperature'],
                                                    design=str(f))))
    R.run_trials(trials, probs, agents, rdir / 'trials.jsonl', workers=c['workers'])
    print(f'done: {rdir}' + (f'  (spent {ledger.spent:.2f} USD)' if ledger else ''))


if __name__ == '__main__':
    main()
