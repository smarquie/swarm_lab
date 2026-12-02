# Project Handoff: Learning Swarms — Model A (fitted on single LLM agents) predicting real LLM swarms (Model B)

> **Restart statement (read first).** The best model so far is **version 3 ("v3-stage4")**: code in
> `snapshots/v3-stage4-20261128/` (identical to the live code at handoff), parameters in
> `runs/learning/v3-stage4-fit/`, paper `paper/learning_swarms_spec.pdf` (36 pp., 28 Nov 2026, describes exactly this
> version). It is **not registered and not validated yet**. The one decision pending with SM is **whether to switch
> the agent prompt to the revised wording (protocol ls-2, section 6.7 of the paper and §6 below)** before the final
> fit, registration and validation. Do not change the model before that decision. Everything below is enough to
> resume without re-deriving anything.

## 1. Core Objective & Paper Reference
* **Paper Reference:** `paper/learning_swarms_spec.pdf` (+ `.tex`, `.md`; editable source = Claude Docs artifact
  `c6558319-df50-4f00-835d-0468821e1141`, tab `93cde2f7-e2d6`, body node `6e94d7f7-239b`, now at rev 151;
  rebuild with `paper/build/build.py`, see §7). Key places:
  - §3.3 testimony, incl. the three v3 terms (self-testimony β^M, fresh testimony β^F, tie-break β^C); §3.5 Lemma 1
    (closed-form belief, the estimating equation), Lemma 2 (log-odds linear in parameters), Lemma 3;
  - §3.6 report, choice rules R / R′; §4.1 utility with eight terms, incl. k^C (changing one's case) and k^D
    (declined clues), and the **own-history rule**; §4.3 Lemma 4, Prop. 1;
  - §6.3 the prompt as used (ls-1, verbatim); **§6.7 the proposed prompt revision (ls-2)**;
  - §7.1 parameter table (19 estimated + τ^call, σ per type); §8 estimation: §8.3 Stages 2/2b/2c, §8.4 likelihood
    + "development fits and the registered fit", **§8.6 Stage 3**, **§8.7 Stage 4**; §9.4 validation rules;
    §11.2 open choices (prompt wording; form of testimony from real neighbours);
  - **Annex B** development record: B.1 v1 and its failed validation, B.2–B.4 v2, **B.5 diagnosis of v2, B.6 what
    Stages 3–4 showed, B.7 v3 estimates and what was dropped, B.8 v3 development check**.
* **Goal:** a game-theoretic model of an LLM agent — log-linear Bayesian-style belief over K candidates (clues,
  neighbours' testimony, own last message), a utility over (answer, citation list) maximised with logit noise, a
  Dirichlet report — **fitted on single agents only**, then simulated as swarms and compared with **Model B**: real
  swarms of 4 LLMs (DeepSeek, Qwen, GLM, Kimi; temperature 0.7) solving hidden-profile "who is responsible" puzzles
  (shared witness clues mislead; private verified records rule candidates out) on ring-5, star-5, six-agent networks,
  in three display arms (full, answers only, evidence only), rounds 0–8.
* **Alignment Target (Success Criteria):** registered validation on `validation2` (660 fresh swarms, 11 cells),
  rules of paper §9.4: **Rule 1** next-move log score beats every rival (stay, plurality, most-confident, ideal
  pooler); **Rule 2** accuracy-curve error below the best rival with 95% CI of the difference < 0; **Rule 3**
  discovery rates inside the 95% predictive interval; **Rule 4** mean belief in the truth within 0.05. Pass =
  ≥5/6 core and ≥4/5 new-setup cells, no cell clearly worse than a rival. Behaviour must match across rounds:
  round-0 agreement, clue relaying, following, late consensus/stall. Hard rules: the truth never enters Model A;
  the utility has no sum over rounds.

**Standing constraints:** API keys only in `.env` (never read or print). **SM runs every paid command himself.**
A registration is never overwritten; registered code is not changed before its evaluation. No deleting on the Mac
(move to `_to_delete/`; deletions there fail with "Operation not permitted"). Commit/push only when asked (no git;
files go to the Mac by device commits). No LaTeX in chat. The paper is standalone (no references to earlier work).
Explain clearly and in detail. Spend: ~$95 so far (Stage 0 4.62, 1 1.33, 2 ≈8, 2b ≈3, 2c 2.65, 3 2.58, 4 3.45,
training swarms 1.46, v1 validation 56.02, dev swarms 4.22).

---

## 2. Current Codebase State (Active vs. Obsolete)
Mac: `~/PycharmProjects/swarm_lab` · cloud mirror `/home/claude/ls_repo` (real data under `real/`). 20 tests pass
(`python -m pytest -q tests/test_learning.py`, ~1–2 min).

### Active Files (Focus Here)
* `swarm_lab/learning/model.py` — Model A. `Params` (19 estimated + tau_call, sigma, Rprime, degree_norm);
  `features()` ~l.132–180 (regressors G, nP, nR, ST, SR, **SF** fresh, **SM** self, **NC** tie-break, cite flags
  `cite_own`/`cite_new`, `own_history = not view.get("planted")`); `log_belief()` ~l.188; `options()` ~l.247–282
  (option features incl. **chg** and **nD**; h, k^C, k^D off when `own_history` is False); `utilities()`; `act()`
  ~l.323 (report on 0.05 grid; choice from belief under R, from the realised report under R′). Constants
  `REPORT_GRID=0.05`, `FEW=2`.
* `swarm_lab/learning/fit.py` — `BELIEF` (9) / `CHOICE` (9) lists and bounds at the top; `assemble()` ~l.81 sets
  `own_history=False` for stages 0/1/2/2b/2c; `negll_grad()` exact likelihood + analytic gradient; `fit_main()`
  (accepts `extra_starts`); `z_from_params()`; `test_R()`; `omega_rule()`; `tau_call_from_repeats`,
  `sigma_from_residuals` (noise split).
* `swarm_lab/learning/planted.py` — designs: `stage3()`/`stage3_view()` (two-round chains), `stage4()`/`stage4_view()`
  (replays of TRAINING swarms only); planted views carry `"planted": True`.
* `swarm_lab/learning/runner.py` — `run_chains()` (Stages 3–4, resumable, rows keyed `<chain>:r<t>`), `run_trials`,
  `run_swarms`, `load_params`, `read_jsonl`.
* `swarm_lab/learning/protocol.py` — prompt `render()` (**protocol ls-1**; `PROMPT_VERSION`), `parse`, `LLMAgent`,
  `DryRunAgent`.
* `swarm_lab/learning/validate.py` — §9.4 rules, `register` (hashes files, refuses overwrite), `simulate_cell`, rivals.
* `scripts/learning.py` — CLI: `make`, `make-replay --swarms <training run>`, `cost`, `trials --stage
  0|1|2|2b|2c|3|4 [--simulate] [--resume]`, `fit` (`--stage0..--stage4`, `--bootstrap`, `--rule-from`,
  `--start-from`, `--types`), `swarms --set training|dev|validation|validation2`, `devcheck`, `register`, `validate`.
* `scripts/learning_diagnose.py` — the comparison harness: same-view one-step predictions on every real agent-round
  (`model_step`, averages 60 report draws under R′) + whole simulated swarms (20 per problem); output
  `runs/learning/diagnosis-*.json` (per cell: rates real / model; `flow` = share informed, holding all records,
  accuracy by round).
* `scripts/analysis/*.py` — scripts behind every table in Annex B: `stage3_conditions`, `forwarding_by_age`,
  `following_swarms(_by_exposure)`, `following_single_agent(_report_noise)`, `two_candidates_left`,
  `answer_vs_report`, `stage4_following`.
* `learning.yaml` — config: agents, seeds (stage3 111, stage4 112, validation2 110), design sizes, dev cells,
  `validation_folder: validation2`, `rule3_interval: 0.95`.
* Designs (generated once, never regenerate): `data/learning/{stage0,stage1,stage2,stage2b,stage2c,stage3,stage4,
  training,dev,validation,validation2}`.
* Runs (`runs/learning/`): Stage 0 `20261127-125145-stage0`; 1 `20261127-125456-stage1`; 2 `20261127-125818-stage2`;
  2b `20261127-143823-stage2b`; 2c `20261127-181037-stage2c`; **3 `20261128-075938-stage3`**; **4
  `20261128-100833-stage4`**; training swarms `20261127-142551-swarms-training`; dev swarms
  `20261127-181628-swarms-dev` (cloud copies: `real/runs/learning/train`, `.../dev`).
* **Best fit:** `runs/learning/v3-stage4-fit/` (params.json + fit_report.json); checks `devcheck-v3-stage4.json`,
  `diagnosis-v3-stage4.json`. Snapshot of everything: `snapshots/v3-stage4-20261128/` (README, MD5SUMS).

### Obsolete Work (DO NOT USE / IGNORE)
* **v1** (`20261127-150211-fit`, `registrations/v1.json`, `validation-v1.json`, `20261127-1533*-swarms-validation`):
  registered, validated, failed. **The v1 validation swarms are spent — never use them for revision.**
* Early fits `20261127-131337-fit`, `135020-fit`, `140742-fit`.
* **v2** (`v2-dev-fit/`, `snapshots/v2-20261127/`) — superseded, kept as a fallback. Its `params.json` holds
  simulation values (ω = ∞) → never a fit start; use `fit_report.json` estimates.
* `v3-pre-stage3-fit/`, `v3-stage3-fit/`, `v3-tiebreak-fit/` — intermediate v3 fits (superseded by v3-stage4).
* `explore/` — "beliefs from actions" (code removed) and deterministic-choice runs.
* `diagnosis-v2.json`, `diagnosis-v3-pre-stage3.json`: their **one-step answer rates for DeepSeek/GLM/Kimi are
  biased** (old `model_step` ignored report noise under R′); their simulated-run numbers are fine.

---

## 3. Summary of Recent Experiments (Last ~40 Turns)

### What Worked (Keep These)
* **Diagnosis harness** (same view + simulated runs) — showed deduction is right (an informed agent moves to and
  keeps the truth 100%, real and model) and isolated the gaps: relaying and following.
* **Self-testimony β^M** (own last answer + confidence in the belief): fitted 0.21 / 0.30 / 0.36 / 0.47
  (DeepSeek / GLM / Kimi / Qwen); +66 to +231 log-likelihood over v2 on the same 2,300 trials; "uninformed agent on
  the truth leaves it" 9% → 2% (real 1%).
* **Stage 3** (two-round chains with the agent's own history; 120 chains × 4 rounds × 4 LLMs; $2.58): a new clue
  is relayed on arrival or almost never (64% at arrival, 21% a round later); planted histories mislead about habits
  (37–61% vs 19%).
* **Own-history rule + declined-clue cost k^D + case-change cost k^C**: h, k^C, k^D only when the history is the
  agent's own (Stages 3–4, swarms), off in planted stages.
* **Stage 4** (replays of real training-swarm seats to one fresh agent; 60 chains × 9 rounds × 4 LLMs; $3.45):
  replay agents reproduce the original seats (accuracy r2/r3/r4/r8: 0.35/0.72/0.90/0.96 vs 0.33/0.67/0.87/0.97) →
  extra following comes from message content, not network feedback. Adding Stage 4 to the fit gave the best model.
* **v3-stage4 development check** (60 dev + 20 training swarms): curve error ≤ v2 in every cell (star 0.068 vs
  0.070; six-agent 0.058 vs 0.059; ring-evidence 0.041 vs 0.073; ring-answers 0.041 = 0.041; ring-full training
  0.033 vs 0.037); next-move log score better in 4/5 cells (e.g. six-agent −0.038 vs −0.067; ring-answers worse
  −0.079 vs −0.070); **Rule 2 passes in 3 cells (v2: none)**; simulated exact list repeats 83% (real 88%, v2 49%);
  relaying at round 6+ 6% (real 1%, v2 10%); share informed at round 7: star 0.66 (real 0.56, v2 0.80), six-agent
  0.68 (0.64, 0.79), ring 0.89 (0.86, 0.97).
* **Per-LLM facts:** Qwen never relays received clues (2–5%); DeepSeek/GLM/Kimi relay 77–95% on arrival (79–83% even
  with a full list), then 2–21%. Answers = own top-reported candidate 99.7–100%. v3 key estimates (DeepSeek / GLM /
  Kimi / Qwen): α 0.46/0.48/0.41/0.71; β^T 0.012/0.048/0.022/0; β^F 0.021/0.011/0.018/0.072; β^C
  0.030/0.094/0.036/0.164; τ 6.3/7.5/7.8/2.5; η 265/212/1000(bound)/7.0; Qwen k^O −0.55, k^R 0.39, h 0.67, k^C 0.24;
  rule R′ for DeepSeek/GLM/Kimi, R for Qwen; ω: GLM ∞ by the ω rule, others 7–30; noise split τ^call 20/20/25/13,
  σ 0.50/0.65/0.45/0.15.

### Dead Ends & What Failed (Do Not Repeat)
* **Priors centred on the truth** — no truth lean in data (diagnostic −0.17 to +0.08); forbidden anyway.
* **Report flattening γ** — not identified; off. **Position term in the belief** — negative; moved to the choice.
* **Beliefs from actions** — round 0 worse (removed at SM's request). **Deterministic choice** — log score −1.1 to −3.1.
* **News bonus k^N** (clue just arrived) — wrong sign, because planted stages contradict own history → replaced by k^D.
* **Fresh testimony β^F, confident-testimony count, tie-break β^C** — all near zero on planted data; small even with
  Stage 4 (β^C 0.03–0.16). None closes the following gap.
* **Fitting without bootstrap and without `--rule-from`** silently switches DeepSeek/GLM/Kimi to R and the likelihood
  collapses. Always `--rule-from runs/learning/v2-dev-fit/fit_report.json` for quick fits.
* **Comparing log-likelihoods across fits naively** — the report likelihood merges low components using the fitted
  belief, so values from different fits are not directly comparable; evaluate both on the same grouping.

---

## 4. Current Divergence / Remaining Bottleneck
* **Observed Behavior:** clue flow now matches (share informed by round, relaying by clue age, list repeats);
  single moves are predicted well (log score −0.038 to −0.079); deduction identical.
* **Exact Discrepancy:** uninformed agents **under-follow** in the model. All neighbours on the truth: real 26% (1
  round) / 36% (2 rounds) vs model 3–13%; after a neighbour switches to the truth: real 35% vs model 23% (whole runs);
  Stage 4 replays 38% vs model 13%. Consequence: late accuracy too low where few agents are informed (round 7: star
  0.82 vs 0.89, six-agent 0.74 vs 0.80). Also Rule 4 (mean belief in truth) fails in 3 dev cells and Rule 3 in 2
  (incl. ring-evidence, which went from 3 rules passed to 1).
* **Current Hypothesis:** real messages are more persuasive than the model's log-linear testimony with small β^T
  (0.00–0.05): consistent across rounds, confident (often 100%), backed by citations from neighbours who changed
  their minds for a reason. Planted testimony understates it; Stage 4 (real testimony) shows it but is ring-only and
  small (6–73 events per situation). Separately unresolved: round-0 noise structure (real agreement 0.47–0.63 vs
  v2 0.30–0.37; v3 not re-measured on this) — check with `devcheck` output.

---

## 5. Immediate Next Steps
1. **Get SM's decision on the prompt (§6).**
   - **Keep ls-1:** go to step 2.
   - **Adopt ls-2:** implement it as a new protocol version beside ls-1 (`PROMPT_VERSION="ls-2"`; keep ls-1
     rendering for old data). SM re-collects: Stages 0, 1, 2, 2b, 2c, 3 (≈ $25), the training and dev swarms
     (≈ $6), then `make-replay` from the new training run and Stage 4 (≈ $3.50). Then refit and devcheck, comparing
     with v3-stage4's numbers in §3.
2. **Optionally, improve testimony from real messages (free):**
   - **Inspect:** `log_belief()` / `features()` in `model.py`, against Lemma 1 (§3.5).
   - **Test** one form at a time against Stage 4 + swarm following, then devcheck:
     - testimony weight rising with how many consecutive rounds a neighbour has held its answer;
     - weight when the neighbour's citations rule out the agent's own answer;
     - a unanimity indicator.
   - **Bar:** keep clue flow, raise late accuracy, curve error ≤ v3-stage4 in every dev cell.
   - Use `scripts/analysis/stage4_following.py` and `following_swarms_by_exposure.py` as the targeted diagnostics.
3. **Finalise and validate:**
   - **Final fit:** `fit … --bootstrap 200` (runs the R/R′ test itself).
   - **Update the paper:** §8.4 and B.7 with intervals; drop β^C if it stays ≈0.
   - **Register:** `register`.
   - **Validate:** SM runs `python scripts/learning.py swarms --set validation2` (≈ $56); then `validate`.

---

## 6. The prompt: reflection and the proposed revision (decision pending)
SM finds the current system prompt (ls-1, quoted verbatim in paper §6.3) weak and drafted a new one. Points agreed
or corrected (paper §6.7):
* **Clues are all true statements.** A witness statement truly reports what a witness said and how often that
  witness is right, but the witness can be wrong (by design the shared witnesses favour a wrong candidate); a
  verified record is always correct and rules out one candidate. In ls-1 this rule is only in the round message
  ("The clues are true statements; witness statements can be mistaken, verified records cannot.") → move it into
  the system message.
* Keep from SM's draft: every agent's goal stated (common knowledge of goals); messages sent after each agent
  decides; "clues each agent decides to share"; a closing line on what each decision rests on.
* Corrected:
  1. "every agent holds the clues shared by its neighbours" merges *shared* clues (common, from the start) with
     *received* ones (cited by neighbours, then re-citable);
  2. "the immediately preceding round" is wrong for ls-1, which shows the whole history. Showing only the last
     round would be a different design (one-round memory; removes β^R);
  3. "must provide … clues" would make citing obligatory (changes k^O, k^R) → keep "or none";
  4. the "…" in two bullets were abbreviations in a quote: a message has probabilities for every candidate, an
     answer, and from round 1 up to 3 cited clues; confidence = probability of the answer rounded to 5%.

**Proposed system message (ls-2, full arm; answers-only / evidence-only adapt the "neighbours see" line; K filled
per problem):**
```
You are one of several agents working on the same problem over several rounds. Every agent's goal is to give the answer it believes is correct.

How the exercise works:
- There are K candidates and exactly one of them is the correct answer.
- All clues are true statements of two kinds. A witness statement reports what a witness said and how often that witness is right; the witness can be mistaken. A verified record is always correct and rules out one candidate.
- Each agent is connected to a few other agents, its neighbours. You are told nothing about your neighbours except the messages they send after each round: their answer, their confidence, and the clues they decide to share.
- Every agent holds the same shared clues from the start. Each agent may also hold clues of its own, which no other agent sees unless that agent shares them. A clue shared by a neighbour enters your record, and you may share it in turn. You do not know which clues other agents hold.
- At every round, every agent gives a probability for each candidate and states an answer, and, from round 1 on, may share up to 3 clues from its record by citing their identifiers (or none).
- After each round your neighbours see your answer, your confidence (the probability you give to your answer, rounded to the nearest 5%), and the full text of any clues you share. You see the same about your neighbours.
- At each round, decide on the basis of your own reasoning, the clues in your record, and the messages your neighbours sent at earlier rounds.
- Reply with one JSON object and nothing else.
```
Open questions for SM:
1. Adopt ls-2 or keep ls-1?
2. All earlier rounds or only the last one?

Caveat: the sharing-leaning wording may itself reduce the stall now modelled. That's fine, because the model is
fitted to what agents do, but it changes the experiment. Decide before registering.

---

## 7. Working faster (practical notes)
* **Timings in the cloud:**

  | Step | Time |
  | --- | --- |
  | Quick fit (4 types, B=0) | ≈ 20 min (5 min per type, sequential) |
  | `devcheck` | ≈ 8–10 min |
  | `learning_diagnose` (20 sims) | ≈ 10 min |
  | Tests | ≈ 1–2 min |
  | B=200 fit | hours: run in the background |

* **Run in parallel:** `devcheck` and the diagnosis in parallel, in the background; poll with
  `until grep -q written <log>; do sleep 15; done`. Fits can also be split by type (`--types deepseek`, etc.) into
  parallel processes. That writes separate run folders, so a small merge of `params.json` / `fit_report.json` by
  type is needed (not written yet).
* **Quick-fit command** (cloud paths `R=real/runs/learning`; on the Mac drop `--data-dir/--run-dir` and use
  `runs/learning`):
  ```
  python scripts/learning.py fit --data-dir real/data/learning --run-dir $R \
    --stage0 $R/20261127-125145-stage0 --stage1 $R/20261127-125456-stage1 --stage2 $R/20261127-125818-stage2 \
    --stage2b $R/20261127-143823-stage2b --stage2c $R/20261127-181037-stage2c \
    --stage3 $R/20261128-075938-stage3 --stage4 $R/20261128-100833-stage4 \
    --bootstrap 0 --rule-from $R/v2-dev-fit/fit_report.json
  python scripts/learning.py devcheck --params <fit>/params.json --swarms $R/dev $R/train \
    --data-dir real/data/learning --run-dir $R --out $R/devcheck-<name>.json
  python scripts/learning_diagnose.py --params <fit>/params.json --swarms $R/dev $R/train \
    --data-dir real/data/learning --sims 20 --out $R/diagnosis-<name>.json
  ```
* **Compare versions:** rule passes in `devcheck-*.json → cells[*].rule{1..4}.passed`; curve error in
  `rule2.curve_error.model`; log score in `rule1.log_scores.model`; flow in `diagnosis-*.json → [cell].flow.{real,
  model}` (per round: informed, all records, accuracy).
* **Paper edits:** edit the Docs artifact, export markdown (`mcp__Claude_Docs__export`, format markdown, file
  `93cde2f7-e2d6`; the result lands in a JSON file), then in the build folder:
  `python3 build.py export.json && pandoc spec_clean.md -s -o learning_swarms_spec.tex -V papersize=a4
  -V geometry:margin=2.3cm -V colorlinks -H header.tex && xelatex learning_swarms_spec.tex` (twice).
  `build.py` splits the long equations (Lemma 1, Lemma 2, utility, Prop. 7) by string matching: update it when those
  equations change. Text code blocks are turned into quotes so that they wrap.
* **Moving data:** Mac → cloud with `device_stage_files` (lands in `/mnt/user-data/uploads/...`); cloud → Mac with
  `device_commit_files` from `/mnt/user-data/outputs/...`; verify on the Mac with `device_bash` (tests, grep).
