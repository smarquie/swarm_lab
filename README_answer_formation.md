# swarm_lab

Real-LLM experiments for *Swarm Answer Formation*: agents running Claude, DeepSeek and Qwen answer short
factual questions, see their neighbours' answers on a fixed network, and answer again. The harness measures
beliefs over meanings, runs the probes and swarms of the paper's Section 7, and logs every call.

## Setup (macOS, PyCharm)

1. **Open** this folder in PyCharm (File > Open > `PycharmProjects/swarm_lab`).
2. **Create the virtual environment**: Settings > Project: swarm_lab > Python Interpreter > Add Interpreter >
   Add Local Interpreter > Virtualenv, *New*, location `swarm_lab/.venv`, base Python 3.11 or later. OK.
   Or in a terminal: `cd ~/PycharmProjects/swarm_lab && python3 -m venv .venv && source .venv/bin/activate`.
3. **Install packages**: in PyCharm's terminal (with `.venv` active): `pip install -r requirements.txt`.
4. **Keys**: copy `.env.example` to `.env` and fill in `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`,
   `DASHSCOPE_API_KEY`. `.env` is git-ignored. Never paste keys into code or chat.
5. **Check models and prices** in `config.yaml`: the Claude model id, the Qwen region (`base_url`) and model,
   and each `price_in` / `price_out` (USD per million tokens) against the providers' pricing pages.
6. **Tests** (no API calls): `pytest -q`.

## Order of work

| Step | Command | What it does | Cost |
|---|---|---|---|
| 0 | `python scripts/estimate_cost.py` | runs everything with simulated agents and prices the calls | free |
| 1 | `python scripts/smoke_test.py` | one call per model: connectivity, reply format, log-probabilities, cost per call | < $0.01 |
| 2 | `python scripts/fetch_simpleqa.py` | writes `data/questions.csv` (or supply your own: id, question, answer) | free |
| 3 | `python scripts/run_stage1.py --n 10` then without `--n` | isolated runs: knowledge, confidence when wrong, shared errors | ~$0.6 for 40 questions |
| 4 | `python scripts/run_p9.py --n 5` then without `--n` | repetition probe: nothing new / replay / new source | ~$0.6 for 15 questions |
| 5 | `python scripts/run_swarm.py --n 5` then without `--n` | A, A, B swarm (Qwen, Qwen, Claude by default) | ~$2.4 for 30 questions |
| - | `python scripts/analyze.py runs/<folder>` | re-runs the analysis of a run folder | free |

Every script accepts `--simulate` (free dry run with agents that obey the paper's model), `--n` (number of
questions) and `--budget` (hard spending limit for that run). The budget guard in `config.yaml`
(`budget.max_usd`) stops any run before it overspends.

## Outputs

Each run writes `runs/<timestamp>-<name>/` with
- `calls.jsonl`: every call (model, prompt, reply, tokens, cost, latency),
- `stage1.jsonl`, `p9.jsonl` or `swarm.jsonl`: structured results,
- `meanings.json`: answers grouped by meaning and graded,
- `report.json` (and `p9.png`): the analysis.

## Layout

- `swarm_lab/clients.py`: Anthropic and OpenAI-compatible clients (DeepSeek, Qwen), budget ledger, retries.
- `swarm_lab/prompts.py`: what agents see; parsing of `ANSWER:` / `CONFIDENCE:` replies.
- `swarm_lab/meaning.py`: grouping answers by meaning and grading them (exact match, then a judge model).
- `swarm_lab/beliefs.py`: answers and belief readout by sampling.
- `swarm_lab/experiments.py`: Stage 1, probe P9, swarm runner.
- `swarm_lab/analysis.py`: estimates, P9 fit (vote, replay weight r, memory delta), swarm summaries.
- `swarm_lab/simulated.py`: simulated agents implementing the bounded update (for dry runs and tests).
- `swarm_lab/model/`: the paper's model code (`catswarm.py`, `probes.py`), used for predictions.
