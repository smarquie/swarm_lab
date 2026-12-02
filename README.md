# swarm_lab

Research code, data designs, results and papers for a game-theoretic model of swarms of LLM agents.

**Model A** is a theoretical model of one LLM agent: Bayesian beliefs over the candidates of a hidden-profile
puzzle, and a choice of answer and of one clue to send, by a logit rule over a utility with a small number of
terms. Its parameters are estimated **only on single agents**. **Model B** is a real swarm of LLM agents
(DeepSeek, Qwen, GLM, and Kimi or GPT) exchanging answers and clues on a network. The question is how well
Model A, fitted on single agents, predicts real swarms, so that it can be used to study swarm design
(for example the effect of network density) without running every design with real LLMs.

## Where things are

| What | Where |
|---|---|
| The specification paper (current) | `paper/learning_swarms_spec.pdf` (`.md`, `.tex`); earlier versions `paper/learning_swarms_spec_v*` |
| Full research log: every run, decision, result and open question | `HANDOFF.md` |
| How to run the learning-swarms code, step by step | `README_learning.md` |
| Model A, Model B, estimation, validation | `swarm_lab/learning/` (`model.py`, `fit.py`, `swarm.py`, `protocol.py`, `planted.py`, `validate.py`, `runner.py`, `problems.py`, `networks.py`) |
| Command line for every step | `scripts/learning.py`; analyses in `scripts/analysis/` |
| Configurations | `learning.yaml` (Kimi line-up), `learning_gpt.yaml`, `learning_gpt_degree.yaml`, `learning_gpt_r0.yaml` (GPT line-up); model endpoints and prices in `config.yaml` |
| Problem and trial designs (no API output) | `data/learning`, `data/learning_gpt`, `data/learning_gpt_r0` |
| Results: fitted parameters, fit reports, registrations, validations, criteria, analyses | `runs/learning`, `runs/learning_gpt`, `runs/learning_gpt_r0` (JSON) |
| Tests | `tests/` (`pytest -q`, no API calls) |
| Earlier project in the same repository (Swarm Answer Formation) | `README_answer_formation.md` |

## Current state (2 December 2026)

The retained model (`runs/learning_gpt/gptline-choice-r0-fit/params.json`) has 19 fitted parameters
per LLM plus a measured round-0 rule. On a fresh validation set of 240 swarms it beats every rival on next moves in
every cell, ranks the eight test networks almost exactly as the real swarms do (rank correlation 0.92), matches the
round-by-round accuracy curves, and predicts discovery. It overstates the gain from full connection about twofold.
Details in section 9 of the paper and at the end of `HANDOFF.md`.

## What is not in the repository

- **API keys.** Copy `.env.example` to `.env` and fill it in; `.env` is ignored.
- **Raw transcripts** (`runs/**/*.jsonl`: every prompt, reply, trial and swarm, about 2.9 GB). They stay on the
  author's machine; every result file here records the run folder it came from.
- **The SimpleQA question set** used by the earlier project (`scripts/fetch_simpleqa.py` downloads it).

## Setup

Python 3.11 or later: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`,
then `pytest -q`. Paid steps call the LLM providers; see `README_learning.md` before running any of them.
