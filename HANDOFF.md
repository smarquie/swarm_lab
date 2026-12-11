# Project Handoff: Learning Swarms — Model A (fitted on single LLM agents) predicting real LLM swarms (Model B)

> **Restart statement (read first).** The best model so far is **version 3 ("v3-stage4")**: code in
> `snapshots/v3-stage4-20261128/`, parameters in `runs/learning/v3-stage4-fit/`, paper
> `paper/learning_swarms_spec.pdf` (36 pp., describes exactly this version). It is **not registered and not
> validated**, and all its data were collected under prompt **ls-1**. **Decision taken 28 Nov 2026: SM adopted
> the revised prompt ls-2** (paper §6.7; agents still see every earlier round). ls-2 is implemented beside ls-1
> (`learning.yaml: prompt_version: ls-2`); **all data are now being re-collected under ls-2** (§5 step 1 lists the
> runs and their status). The model itself is unchanged until the ls-2 data are in: then refit v3 on them and
> compare with v3-stage4's ls-1 numbers in §3.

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
1. **Re-collect every stage under ls-2 (decided 28 Nov 2026; SM runs these, each prints its run folder):**

   | # | Command (PyCharm, project root) | Approx. cost | Status |
   | --- | --- | --- | --- |
   | 1 | `python scripts/learning.py trials --stage 0`, then `python scripts/learning.py stage0 --run runs/learning/<stage0-ls-2 folder>` | $5 | done |
   | 2 | `python scripts/learning.py trials --stage 1` | $1.50 | done |
   | 3 | `python scripts/learning.py trials --stage 2` | $8 | done |
   | 4 | `python scripts/learning.py trials --stage 2b` | $3 | done |
   | 5 | `python scripts/learning.py trials --stage 2c` | $3 | done |
   | 6 | `python scripts/learning.py trials --stage 3` | $3 | done |
   | 7 | `python scripts/learning.py swarms --set training` | $1.50 | done |
   | 8 | `python scripts/learning.py swarms --set dev` | $4.50 | done |
   | 9 | `python scripts/learning.py make-replay --swarms runs/learning/<swarms-training-ls-2 folder>` (free), then `python scripts/learning.py trials --stage 4` | $3.50 | done |

   About $34 in all. Run folders are tagged `-ls-2`; Stage 4's design goes to `data/learning/stage4-ls2`. Any
   interrupted run resumes with `--resume <folder>`. Afterwards (free, in the cloud): quick fit with
   `--rule-from runs/learning/v2-dev-fit/fit_report.json`, with a caution: that rule came from ls-1, so prefer
   `--bootstrap 50` or more for the first ls-2 fit, so that the R/R′ test runs. Then `devcheck` and
   `learning_diagnose` on the ls-2 dev and training swarms, and compare with v3-stage4.
   **Status 28 Nov 2026, 15:40: all ls-2 runs done** ($32.83 in all; every reply readable). Runs:
   - Stage 0 `20261128-140416-stage0-ls-2` (checks as under ls-1);
   - Stage 1 `20261128-141619-stage1-ls-2`;
   - Stage 2 `20261128-141937-stage2-ls-2`;
   - Stage 2b `20261128-143436-stage2b-ls-2`;
   - Stage 2c `20261128-143914-stage2c-ls-2`;
   - Stage 3 `20261128-144345-stage3-ls-2`;
   - training swarms `20261128-144923-swarms-training-ls-2`;
   - dev swarms `20261128-145258-swarms-dev-ls-2`;
   - Stage 4 `20261128-150357-stage4-ls-2` (design `data/learning/stage4-ls2`).

   First results:
   - **Behaviour under ls-2** (`runs/learning/compare-prompts-ls1-ls2.txt`, script
     `scripts/analysis/compare_prompts.py`): swarms do much better; the stall weakens, round 0 is unchanged.
   - **Quick fit** `runs/learning/v3-ls2-fit/` (B=0, rule from v2).
   - **Checks** `devcheck-v3-ls2.json` and `diagnosis-v3-ls2.json`: single moves predicted better than under ls-1
     (log score −0.025 to −0.062), but the simulated swarms are too slow at rounds 2 to 4 and relay too much late.
     Curve error worse in 3 cells; Rule 2 now fails everywhere, because the ideal pooler is a strong rival when
     real swarms come near the ideal.

   **Update 28 Nov 2026, 17:30: v3 + news term (`runs/learning/v3n-ls2-fit/`) is the best ls-2 model.**
   - **Why it under-relayed:** v3 under-relayed new clues because agents pass on a just-arrived clue 81% of the
     time with their own history (Stages 3–4) but 50% in planted stages, and the model had one value for both.
   - **Fix:**
     - news bonus k^N for citing a clue that arrived last round, own history only;
     - η ceiling raised from 1,000 to 20,000 (DeepSeek and Kimi sat on it).
   - **k^N in decision units:** GLM 2.8, Kimi 2.8, Qwen 2.4, DeepSeek 0.2.
   - **Dev check** (`devcheck-v3n-ls2.json`): curve error star 0.044, six-agent 0.059, ring-evidence 0.058,
     ring-full 0.041. All are below the ideal pooler (0.098 / 0.074 / 0.068 / 0.052), but Rule 2's 95% CI still
     crosses 0 with 15 problems per cell. Next-move log score −0.025 to −0.063. Rule 3 passes in 4 cells.
   - **Remaining:**
     - round-1 own-clue relaying 0.90 vs 1.00 (Qwen);
     - round 3 still a bit slow (star informed 0.52 vs 0.63);
     - late relaying 0.23 vs 0.00 (few events).
   - **Practical:** fits now run in parallel per type: `fit … --types deepseek,glm` and `--types kimi,qwen`, with
     `OMP_NUM_THREADS=1`, then `python scripts/merge_fits.py <out> <fit1> <fit2>`. One sequential fit was killed
     mid-run.
   - **Pilot design ready** (`learning.yaml: pilot`; `data/learning/pilot`, 45 swarms): 6–7 candidates, records
     held by 2–3 seats, 1 citation slot (view key "M", shown in the prompt), 12 rounds. It is a swarms-only transfer
     test, never fitted on. SM runs `python scripts/learning.py swarms --set pilot` (≈ $6–7); then `devcheck` with
     `v3n-ls2-fit` on the pilot run.

   **Paper updated 28 Nov 2026, 17:45** (38 pp.; Docs rev 174): utility now has 9 terms (k^N added, own history
   only); 20 estimated parameters per type; Prop. 7 with 10 brackets; citation limit M per cell (§2.3, §6, §7.2);
   §6.7 status (ls-2 adopted, re-collected); §9.6 pilot cells; §11.2 new open choice (difficulty of validation
   cells); Annex B.9 (what ls-2 changed, "how far" by change), B.10 (news term, η ceiling 1,000 → 20,000,
   estimates, dev check), B.11 (pilot, results pending). `paper/build/build.py` splits the k^N lines.

   **Pilot result 28 Nov 2026, 18:00** (`runs/learning/20261128-171344-swarms-pilot-ls-2`, $6.42; checks
   `devcheck-v3n-ls2-pilot.json`, `diagnosis-v3n-ls2-pilot.json`, `pilot-behaviour.txt`; paper Annex B.11).
   - **Real swarms with one slot do much worse:** all-correct 0.20–0.40; informed at round 12 0.29–0.60. The slot is
     left empty 45% of the time, even when holding news; the same clue is re-cited 44% of the time (vs 76–88% of
     lists with 3 slots).
   - **The model (v3n, M=3 fit, not refitted):**
     - predicts single moves far better than every rival (−0.11 to −0.20 vs ≤ −0.80) and the collapse in direction;
     - but clue flow is far too slow (informed at round 8: ring 0.16 vs 0.56, six-agent 0.13 vs 0.33, star 0.09
       vs 0.24);
     - curve error is above the pooler in all 3 cells; only Rule 1 passes.
   - **Cause:** the per-clue habit (h, k^C) makes the model restate its case with one slot (re-cites 74%); real
     agents rotate, pass on news (own lacking clue 0.33 vs model 0.21), or send nothing.
   - **Next:**
     1. Revise the citation utility so that the value of restating saturates (a value for having some
        justification on display, not per clue), with an empty slot preferred to a non-news clue.
     2. Estimate on single agents: Stage 3 and Stage 4 chains with M=1 (≈ $7).
     3. Re-check on the pilot, which stays out of fitting.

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

## 6. The prompt: reflection and the revision (ls-2, adopted 28 Nov 2026)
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
**Decision (28 Nov 2026):** adopt ls-2, and agents see all earlier rounds. Implemented:
- `protocol.py`: `system_text_ls2`, `set_version`, and the round-message lines "No clues are shared at round 0" and
  "cite lists the identifiers of the 0 to 3 clues from your record that you share";
- `learning.yaml`: `prompt_version`;
- `scripts/learning.py`: run folders tagged with the version, `fit`/`devcheck` refuse to mix versions, Stage 4
  design folder per version;
- test `test_prompt_versions`.

ls-1 still renders unchanged for the old data (set `prompt_version: ls-1` to work with them).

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

## Status 18:20 (28 Nov 2026): one-slot data, no new model structure

- SM's guidance: Model A is a directional approximation of the real swarms, not a replica. No term is added to
  chase the pilot; parsimony first.
- Finding (`scripts/analysis/slot_use.py`): with M=1, agents leave the slot empty 41% of the time when something is
  citable, whether they hold news (42%) or not (41%). With M=3, they cite nothing only 9-10% of the time. So this is
  a general reluctance to spend a scarce slot, not a news effect. The model never saw single-agent M=1 rows.
- Plan: collect single-agent M=1 data, refit the EXISTING 20+2 parameters on M=3 and M=1 rows together, then
  judge the pilot directionally (informed share by round 8, all-correct rank order across cells) and check the
  ls-2 dev and training swarms do not degrade. Add at most one term only if the joint refit misses the direction.
- New designs (data only): `stage3m1` (120 Stage 3 chains, M=1, K 5-7, seed 114) and `training-m1` (15 ring
  swarms, M=1, K 6-7, depth 2-3, T=10, seed 115), replayed as `stage4m1-ls2` (seed 116) by
  `make-replay --swarms <training-m1 run>`. CLI: `trials --stage 3m1|4m1`, `swarms --set training-m1`,
  `fit --stage3m1 ... --stage4m1 ...`. Pilot star/six-agent cells remain pure transfer tests.
- Cost about $10 (3m1 3.9, training-m1 1.9, 4m1 about 4.5). Tests: 21 pass.

## Status 20:30 (28 Nov 2026): joint refit with one-slot data (v3m1) — NOT adopted; v3n-ls2 stays the best model

- Runs: Stage 3m1 `20261128-183830-stage3m1-ls-2` (1,920 calls), one-slot training swarms
  `20261128-184429-swarms-training-m1-ls-2` (15), Stage 4m1 `20261128-184839-stage4m1-ls-2` (1,980). No unreadable replies.
  Single agents reproduce the empty-slot reluctance (Stage 4m1: Qwen 0.92, DeepSeek 0.58, GLM 0.11, Kimi 0.10).
- Fix: `fit.KMAX` 6 -> 7 (padding is masked; earlier fits unaffected; 21 tests pass).
- Fit `v3m1-ls2-fit` (same 20+2 parameters, M=3 and M=1 rows together). Main change: the re-cite habit falls
  (eta*h: GLM 2.48 -> 0.40, Kimi 2.44 -> 0.89, Qwen 0.72 -> 0.13).
- Pilot (transfer test) improves: curve error ring 0.207 -> 0.170, star 0.113 -> 0.090 (pooler 0.087), six-agent
  0.158 -> 0.138 (= pooler); Rule 3 passes in 2 of 3 cells (was 0). Still too slow: informed at round 8, ring
  0.24 vs 0.56 real.
- M=3 swarms get WORSE: six-agent 0.059 -> 0.098, training 0.041 -> 0.064, star 0.044 -> 0.054. Fails the
  "must not get worse" check, so v3m1 is kept only as a documented experiment.
- Cause: real agents keep their citation list when slots are plentiful and rotate it when scarce. Share of cited
  clues also cited last round: 0.81 with M=3, 0.40 with M=1. A single habit h cannot do both.
- Directional verdict on the pilot with v3n: right direction (one slot -> much slower spread, far fewer all-correct
  swarms; the model also ranks the ring first) but about half the real speed.
- Candidate next step, offered not done: the habit applies only to slots not needed for news (no new parameter).
  Adopt only if the M=3 swarms do not get worse.

## Status 15:45 (29 Nov 2026): over-specification test (nested models) — see scripts/analysis/spec_ladder.py

- `fit --spec core|deduction|testimony|choice|full` (fit.SPECS) holds parameters fixed or tied. Same data, rule
  and start as v3n. Fits: `runs/learning/spec-<spec>-ls2-fit`; checks: `devcheck-spec-<spec>-ls2[-pilot].json`.
  22 tests pass (new: test_restricted_spec_holds_fixed_and_tied).
- Free parameters per LLM: core 7, deduction 9, testimony 13, choice 18, full 20.
- Result: every out-of-sample measure improves or holds as terms are added. That includes the one-slot pilot,
  which was never used to choose terms.
  - Held-out trial log-lik per trial: -0.774 / -0.774 / -0.718 / -0.545 / -0.507.
  - Three-slot swarms, mean log score and curve error: -0.080/0.072, -0.080/0.072, -0.047/0.068, -0.037/0.052,
    -0.036/0.049.
  - Pilot: -0.241/0.175, -0.241/0.175, -0.145/0.167, -0.141/0.160, -0.142/0.159.
  - Redundant: the 2 deduction weights (they sit at the cap: deduction is exact). The 2 list-position terms help
    trials only, not swarms. About 16 parameters carry the swarm predictions; most of the gain comes from the
    testimony refinements (log score) and the choice refinements (curve error).
  - Even the 7-parameter core beats every rival on next-move log score by a wide margin (rivals -0.30 to -1.8).
- Not yet tested: generality to NEW structures. Decisive test = untouched validation2 (660 swarms, about $81):
  complete4 (dense), ring10 (large), depth3, star5, plus the core cells.
- Decision rule, stated BEFORE the validation data: on the 5 new-structure cells, adopt the smallest model whose
  mean curve error is within 0.01 and whose mean log score is within 0.02 of the best model. If the ranking
  inverts on the new cells (smaller models better), that is evidence of over-specification to the dev swarms.
- Register all four (core, testimony, choice, full) on the Mac BEFORE running the validation swarms.

## Status 17:10 (29 Nov 2026): NEW STANDARD = 6-7 candidates, one clue per message, prompt ls-2

- SM's decision: both models (real and theoretical) work in this setup. Goal: best possible fit, not perfection,
  so that Model A is a solid directional skeleton for larger/denser topology studies.
- The old three-clue results (v3n, the spec ladder, validation2) are development history. DO NOT run validation2.
- New designs (learning.yaml, seeds 117-122): stage1n (300), stage2n (1200, Stage 2 + 2b levels, one slot),
  stage2cn (400, own history varied), training-m1b (15 star5 + 15 mixed6 one-slot swarms), stage4m1b (their
  replays, built by make-replay), validation3 (240 swarms, 8 cells: ring5, star5, mixed6, density gradient
  ring8 -> circ8_4 -> complete8, ring10, ring5 with clues held by 3).
- Code: planted Stage 1/2 take M (one-slot planted citations, view M); networks.circulant ('circ8_4');
  `trials --stage 1n|2n|2cn|4m1b`; `swarms --set training-m1b|validation3`; `fit --extra RUN ...` (each run loads
  the design named in its meta.json); registrations record the skeleton criteria from learning.yaml.
- Fit basis (new setup only, plus Stage 0 for report noise): stage1n, stage2n, stage2cn, stage3m1, stage4m1,
  stage4m1b. Development swarms for model choice: the pilot and training-m1 / training-m1b swarms.
- Pre-stated skeleton criteria: see learning.yaml validation.criteria (copied into every registration).
- Cost (actual per-call rates): phase 1 about $26, validation3 about $48. Total $73.6: DeepSeek 3.8, Qwen 6.8,
  GLM 17.7, Kimi 45.4.
- Order: phase 1 data -> fit ladder in the cloud -> register on the Mac -> validation3 swarms -> validate.

## Status 20:00 (29 Nov 2026): first fits in the new standard — direction right, speed half; cause found

- Phase 1 runs: stage1n `20261129-170851`, stage2n `-171321` (GLM 96/1200 failed: out of credit, spread evenly,
  dropped), stage2cn `-174418`, training-m1b swarms `-174922`, stage4m1b `-180219`. All ls-2.
  (Three files were hard-linked on the Mac and refused by the transfer tool; SM copied them to _transfer/mac.
  That folder is now in _to_delete/.)
- Nested fits on new-setup data only: `new-{core,testimony,choice,full}-fit`. Checks:
  `devcheck-new-<m>-{pilot,train}.json`. Again every out-of-sample measure improves with richer models.
  Pilot mean log score / curve error: core -0.227/0.145, testimony -0.147/0.144, choice -0.136/0.137,
  full -0.131/0.132. By the pre-stated rule, choice (18) and full (20) are equivalent.
- The model beats every generative rival on every development cell (stay, plurality, confident). It loses on curve
  error only to the pooler, which is GIVEN the real swarm's clue record each round. Criterion (4) as written
  compares with the pooler: unfair for one-slot swarms, where the clue flow is the whole difficulty. Flag to SM
  before registering.
- Direction: ranks cells by round-8 informed share correctly (Spearman 0.94 over 6 cells) but about 2x too slow
  everywhere (pilot ring informed at round 8: real 0.56, model 0.23).
- The cause is not "single agents vs live swarms": `swarm_vs_replay.py` shows the same LLM, same messages, follows
  equally (0.29 vs 0.29) and shares similarly (0.43 vs 0.37) in replays and in swarms.
- The cause is not the data mix: `--balance-real` (Stage 4 rows weighted to equal Stage 2) changes nothing (fits
  `newbal-*`).
- The cause is structural (`follow_anatomy.py`): LLM updating on testimony is all-or-nothing. Uninformed agents
  that follow a neighbour to the truth report 0.76 on it (0.11 on their old answer). Those that don't follow barely
  move (0.13). Model A's graded belief puts 0.34 on the truth for both groups.
- Proposed (awaiting SM): one new mechanism, "deferral". With probability d (per LLM, possibly rising with the
  neighbour's confidence) the agent adopts a neighbour's position; otherwise it updates as now. Fit on the same
  data, check the development swarms, then register and validate. Validation3 still untouched.

## Status 21:45 (29 Nov 2026): PROMPT ls-3 adopted (SM): every answer comes with its justifying clue

- SM's design: each agent gives its answer together with the one clue that is the main reason for it. If a
  neighbour's clue made it change or confirm its answer, it gives that clue. Every agent knows this. Each round an
  agent sees the problem, its record (shared, own, received clues), and its neighbours' answers with their
  justifying clues IN FULL next to them. Only the last 2 rounds of messages are shown (SM: context length); every
  received clue stays in the record. At round 0 the clue is the agent's own or a shared one.
- Code (prompt_version: ls-3; ls-1 and ls-2 still render and fit unchanged):
  - protocol: system_text_ls3 / _render_ls3; reply key "clue"; one retry if the reply gives no clue from the
    record.
  - swarm / runner: exactly one clue, any clue in the record (shared witness statements included), from round 0.
  - model: JUSTIFY / HISTORY=2. Options are (answer, one clue). New choice term jW (a witness statement that names
    the answer: +1, does not: -1). Testimony features use the last 2 rounds. PARAM_NAMES now 22 (jW fixed at 0
    outside ls-3).
  - planted: Stage 2 `justify` mode, where every planted message carries a coherent clue (q_rec levels 0.2/0.5/0.8).
    Designs stage2j (1200) and stage2cj (400), full arm only, seeds 123/124.
  - tests: 23 pass (new: test_ls3_justified_answers, which recovers jW, kO, kR, D).
- Reused designs under ls-3: stage0, stage1n, training-m1 (ring), training-m1b (star, six-agent), pilot (clean
  development set), validation3 (untouched). Stage 3 not used. Same problems as ls-2 give a paired comparison.
- Cost (ls-2 per-call rates x1.1): phase 1 $48.7 (DeepSeek 2.6, Qwen 4.5, GLM 11.4, Kimi 30.3). Validation3
  later $52.5. Total about $101.

## Status 07:30 (30 Nov 2026): ls-3 data in. The protocol works, but swarms collapse; decision needed

- Runs (all ls-3): stage0 `20261129-215004`, stage1n `-220134`, stage2j `-220642`, stage2cj `-222133`,
  training-m1 swarms `-222611`, training-m1b `-222948`, pilot `-223802`, stage4m1 `-225355`, stage4m1b `-230011`.
- Quality: every reply carried a clue. Incoherent justifications (a record ruling out the agent's own answer) are
  under 0.5% in swarms; in planted Stage 2j, Qwen 6%, DeepSeek 2%. DeepSeek justifies with shared witness
  statements 73-84% of the time; GLM and Kimi mostly with records.
- Stage 0: 120 report-check trials per LLM failed in our code. Evidence-only planted views cannot render under
  ls-3 (no call was made). The other 34 inputs suffice; protocol now raises a clear error. stage0_report.json
  written; same results as ls-2.
- `compare_ls2_ls3.py` (identical problems and seats): swarms collapse under ls-3. Pilot ring all-correct
  0.40 -> 0.00, informed at round 8 0.56 -> 0.09; star correct at end 0.52 -> 0.12; six-agent 0.48 -> 0.23.
  Training swarms the same.
- Mechanism: relaying works, but each agent keeps giving the same "main reason" (same clue as last round
  0.39 -> 0.76; distinct records an agent cites over a game 3.4 -> 1.6). Agents holding private records cite one
  only 28% of the time and prefer shared witness statements. In effect the justification is not information. This
  is the classic hidden-profile "common-knowledge effect" (groups discuss what everyone already knows).
- ls-3 fits were started and then stopped pending SM's decision (no results).

## Status 07:35 (30 Nov 2026): ls-4 adopted for a pilot-only test (SM)

- SM: the clue should not argue for one's own answer (every agent already assumes every agent wants the truth). It
  should show why a neighbour's DIFFERENT answer is wrong.
- ls-4 = ls-3 rules (one clue per message from round 0; any record clue; last 2 rounds), with the clue lines
  replaced: "gives one clue from its record: the clue that best shows why a neighbour's different answer is wrong.
  If no neighbour gave a different answer (as at round 0), it gives the clue it judges most useful to its
  neighbours for finding the correct answer." and "Every agent knows that each clue it receives is meant to show
  why a different answer is wrong, not to argue for the sender's own answer." Neighbour lines are labelled
  "Clue against a different answer".
- Model: unchanged from ls-3 (the disagreement term D, reduced by a record that rules out a neighbour's answer,
  is the natural core of this choice).
- Test: pilot only (45 swarms, about $7). Re-collect the rest only if information flows again. Compare with
  `compare_ls2_ls3.py` (add the ls-4 run).
- SM wants the common-knowledge finding (ls-3) reported as its own paragraph in the paper. A full paper update
  (new setup, over-fitting test, ls-2/3/4) is to follow after this pilot.

## Status 07:50 (30 Nov 2026): ls-4 pilot WORKS, best results so far; ls-4 adopted, re-collection prepared

- Pilot ls-4 `20261130-072723-swarms-pilot-ls-4`. `compare_prompts_pilot.py`, same 45 problems and seats,
  ls-2 / ls-3 / ls-4:
  - swarms all correct at end: 0.29 / 0.00 / 0.58 (ring 0.40/0.00/0.60, star 0.20/0.00/0.80, six-agent
    0.27/0.00/0.33)
  - agents correct at end: 0.58 / 0.17 / 0.84
  - same clue as last round: 0.39 / 0.76 / 0.33
  - distinct records an agent gives per game: 3.4 / 1.6 / 3.95
  - agents informed at round 8: 0.38 / 0.04 / 0.27 (correctness now runs AHEAD of full information: swarms
    converge by refuting the answers in play, without every agent holding every record)
- New planted designs for ls-4: stage2r (1200) and stage2cr (400), `justify: refute`, seeds 125/126. A planted
  neighbour's clue is, with prob q_rec, a record ruling out a different answer it saw at the previous round (the
  agent's or another neighbour's); otherwise the ls-3 planting. 31% of planted clues refute a seen answer.
- Phase 1 under ls-4 (about $42): stage 0, 1n, 2r, 2cr; training-m1, training-m1b; replays 4m1, 4m1b. The pilot
  is done. Then fit, check on the pilot, register, validate (validation3, about $52).

## Status 12:30 (30 Nov 2026): ls-4 phase 1 in. Kimi ran out of credit mid-run; repair prepared

- Runs (ls-4): stage0 `20261130-075048`, stage1n `-080135`, stage2r `-080617`, stage2cr `-082135`, training-m1
  `-090014`, training-m1b `-104948`, stage4m1 `-114421`, stage4m1b `-115044`. Pilot `-072723` (clean).
- Kimi's account was suspended for insufficient balance from about 08:55 to about 11:00.
  - Trial rows simply failed: stage2cr Kimi rows 1379-1599 (221).
  - Swarms continued with PLACEHOLDER messages for failed Kimi calls (parse "filled": flat report, arbitrary
    answer, no clue). Corrupted: training-m1 15/15 swarms, training-m1b 8/30. Replays built on them: stage4m1
    180/180 chains, stage4m1b 96/360.
  - Clean: pilot, stage0, stage1n, stage2r, stage2cr except the Kimi tail.
- Quality otherwise good: incoherent clues rare (Qwen 6% and DeepSeek 2% in planted Stage 2r; under 1% in
  swarms). DeepSeek gives records least (45-65%); GLM most (80-96%).
- Repair: `scripts/drop_failed.py` (backup to _to_delete, then remove failed rows or swarms; resume redoes them).
  make-replay now sorts swarms by key, so the seats replayed no longer depend on file order. Replays are re-run in
  full.
- TODO for robustness (SM's concern about prompt sensitivity): run 2 meaning-preserving paraphrases of ls-4 on
  the pilot (about $7 each) to separate WHAT agents are asked (ls-3 vs ls-4: a different task) from HOW it is worded.
  Literature (Sep-Nov 2026) in chat: withheld-dissent hidden-profile paper (arXiv 2609.38324) and
  single-agent-to-collective prediction (2611.12256).

## Status 13:45 (30 Nov 2026): ls-4 data repaired, fitted, ready to register and validate

- Repair done (SM): stage2cr complete; training-m1 and training-m1b clean (one genuine DeepSeek reply with
  all-zero probabilities, handled as everywhere else); replays re-run: stage4m1 `20261130-121826`, stage4m1b
  `20261130-122430`. Invalid replays in _to_delete/.
- Training swarms, same problems, ls-2 / ls-3 / ls-4, swarms all correct: ring 0.33 / 0.00 / 0.73; star 0.27 /
  0.07 / 0.60; six-agent 0.33 / 0.00 / 0.40. Agents correct at end: ring 0.76 / 0.16 / 0.91.
- Fits on ls-4 data only (stage0, 1n, 2r, 2cr, 4m1, 4m1b): `ls4-{core,choice,full}-fit` (8 / 19 / 21 free).
  Checks `devcheck-ls4-<m>-{pilot,train}.json`.
  - Mean log score / curve error. Pilot: core -0.205/0.216, choice -0.122/0.114, full -0.118/0.113.
    Training: core -0.204/0.186, choice -0.141/0.111, full -0.128/0.111.
  - The full model beats every rival that must predict everything in all 6 cells (log score -0.10 to -0.14
    vs best rival -0.85 to -1.07). It matches or beats even the pooler (given the real clue flow) on curve error
    in 4 of 6.
  - Direction (diagnosis-ls4-full-*): final correct share close (e.g. pilot six-agent 0.73 real vs 0.75 model;
    ring 0.81 vs 0.88). Still somewhat slow mid-game (round-8 correct about 0.55 model vs 0.72 real).
    Spearman over 6 cells: correct at round 8 0.66, at end 0.77, informed at round 8 0.77.
- By the pre-stated rule, choice (19) is equivalent to full (21). Register core, choice, full; criteria unchanged
  (learning.yaml validation.criteria). Then validation3 under ls-4 (about $52; Kimi about $32).

## Status 14:10 (30 Nov 2026): paper updated (46 pages); validation3 under ls-4 running (SM)

- Docs artifact c6558319 rev 188. PDF/tex/md rebuilt in paper/ (previous version kept as
  learning_swarms_spec_v3_20261128.*).
- New section 12, "How the clue instruction shapes the swarm": Share / Justify / Refute on identical problems
  and seats (90 swarms). Design, outcomes, mechanism (repetition 0.39/0.76/0.33; distinct records 3.4/1.6/4.0;
  private records given 0.62/0.28/0.43), correct without full information (Refute 0.84 correct vs 0.52
  informed), implications. Links to Stasser and Titus (1985), Mansuri et al. (2026), Baumann and Starnini
  (2026).
- Main text: 6.2 (one-clue standard), 4.1 (justified-clue protocol, j^W term), 6.8 (ls-4 prompt in full),
  7/7.1/8 (parameter counts, j^W row), 9.7 (validation3 cells, pre-stated criteria, registered models;
  results pending), organisation paragraph, references.
- Annex B.12-B.16: over-specification test; one-clue standard and the speed diagnosis (all-or-nothing updating);
  justified-clue protocol and model; ls-4 fit; provider outage and repair.
- Pending: validation3 results into 9.7 and B; the paraphrase robustness check of Refute (two rewordings on the
  pilot).

## Status 17:40 (30 Nov 2026): VALIDATION (validation3, ls-4) — 3 of 5 pre-stated criteria pass

- Run `20261130-133646-swarms-validation3-ls-4`: 240 swarms. drop_failed removed 9 (only 4 were truly broken: GLM
  rate limits, all in ring10; 5 had a genuine all-zero-probability reply). drop_failed is now fixed to remove only
  swarms with API-error placeholders. Validation ran on 231. Pending: restore the 5, re-run the 4 (about $1),
  re-validate.
- Criteria via `scripts/analysis/validation_criteria.py` (criteria-ls4-<m>.json). Full and choice give the same
  pass/fail:
  1. Log score beats every rival in every cell: 8/8 PASS (model -0.08 to -0.12, best rival -0.73 to -1.02).
  2. Rank correlation over 8 cells: all-correct 0.74, informed at round 8 0.76: PASS.
  3. Density signs: 5/6 agree, so FAIL as stated. The miss: informed at round 8, circ8_4 -> complete8, real
     -0.08 (95% CI -0.29 to 0.14, i.e. not distinguishable from 0) vs model +0.16. All-correct rises with
     density in both (ring8 0.20 -> circ 0.75 -> complete 0.90 real; 0.10 -> 0.85 -> 0.98 model).
  4. Curve error within 0.02 of best rival: 8/8 PASS (matches or beats the pooler everywhere).
  5. Discovery rates in 95% interval: 0/8 FAIL. Real swarms discover more than the model in every cell.
  Core: passes 1, 2 and 3 (6/6 signs) but fails 4 (2/8) and 5.
- Model choice by the pre-stated rule: choice (19) retained (mean curve 0.103 vs full 0.102; log -0.111 vs -0.103).
- Systematic pattern: the model under-predicts success in sparse and familiar networks (star all-correct 0.97 real
  vs 0.47 model; ring5 0.73 vs 0.60; ring10 0.15 vs 0.05) and slightly over-predicts in dense ones (complete8 0.90
  vs 0.98). The density effect is right in direction but exaggerated, which fits degree-dependent responses
  (Baumann and Starnini 2026). Any fix (e.g. degree-normalised testimony, already an option in the model) is
  post-validation: test it on development data and re-validate on a FRESH set.

## Status 12:30 (1 Dec 2026): both validations complete; GPT line-up passes 4 of 5; paper updated (48 pages)

**Plan 1, Kimi line-up, validation3 completed (240 swarms).** `scripts/restore_swarms.py` put back the 5 swarms
wrongly removed; the 4 broken ring10 swarms were re-run (--resume); 0 placeholders. drop_failed.py now never
overwrites an earlier backup (.orig2, ...). Old results kept as `validation-ls4-<m>-partial231.json`; new ones
`validation-ls4-<m>.json`; criteria `criteria-ls4-<m>-240.json`.
  - choice (retained) and full: C1 8/8 pass; C2 FAIL (all-correct 0.69, informed 0.74; was 0.74 on 231 swarms,
    one rank swap); C3 5/6 fail; C4 8/8 pass; C5 0/8 fail. Core: C1, C3 pass; C2, C4, C5 fail.
  - Means (log / curve): core -0.174 / 0.205; choice -0.113 / 0.103; full -0.105 / 0.102.

**Plan 2, GPT line-up (Kimi replaced by gpt-5.6-luna, reasoning off, T 0.7).** Separate configs
`learning_gpt.yaml` (+ `learning_gpt_degree.yaml`), data `data/learning_gpt`, runs `runs/learning_gpt`; nothing
hashed in the Kimi registrations was touched. Built by `scripts/build_gpt_lineup.py`: single-agent designs copied;
training-m1, training-m1b, pilot = same problems and seats with kimi -> gpt; NEW validation3 (seed 222, no problem
overlap).
  - GPT data: stage0 880 (120 evidence-only skipped), 1n 300, 2r 1,200, 2cr 400; swarms 15 + 30 + 45; replays
    4m1 1,980, 4m1b 3,960 (all four LLMs). No failed calls. GPT Stage 0: pooled 1.00, misled 0.88, reports fail.
  - Same-problem swarms: all-correct 0.58 (Kimi) -> 0.50 (GPT); biggest change star (pilot 0.80 -> 0.53).
  - Fits (cloud): DeepSeek/GLM/Qwen on old single-agent runs + new replays, `--rule-from
    runs/learning/ls4-choice-fit/fit_report.json` (ALWAYS pass a rule file with --bootstrap 0; forgetting it
    flipped DeepSeek/GLM to R). GPT with --bootstrap 30: R rejected clearly, R'. Merged:
    `runs/learning_gpt/gptline-choice-plain-fit` (degree_norm by held-out: GLM, Qwen) and
    `gptline-choice-degree-fit` (forced on all).
  - Degree-normalisation test on development swarms (devcheck-plain/degree.json): identical (log -0.115 both;
    curve 0.095 vs 0.094); discovery under-predicted in every cell (~0.80 real vs ~0.53 model). Fix NOT adopted.
    Plain registered as `gptline-choice` (15:33:25 UTC, 1 s before the first validation call).
  - VALIDATION (fresh set, 240 swarms, 0 placeholders), `scripts/analysis/validation_criteria_gpt.py`,
    `runs/learning_gpt/criteria-gptline-choice.json`:
    C1 8/8 PASS; C2 PASS (0.93 / 0.93); C3 PASS (6/6); C4 8/8 PASS; C5 0/8 FAIL. Mean log -0.107, curve 0.086.
    All-correct real/model: ring5 .53/.45, star .53/.38, mixed6 .53/.32, ring8 .13/.10, circ8_4 .67/.67,
    complete8 .83/.98, ring10 .13/.07, deep .83/.58.
  - Readings: Kimi's star result (0.97 real) was line-up specific; discovery under-predicted in 15 of 16 cells
    across both line-ups (structural, likely the refuting clue carries more than the model's clue choice assumes;
    left as a stated limitation); top-end density gain overstated (complete8 0.98 vs 0.83).
  - Choice-scale weights (GPT line-up): GPT eta 48, eta*D 0.51 (lowest; Kimi 3.23), eta*kN 2.69 (highest), alpha
    0.04. DeepSeek/GLM/Qwen weights stable across the two line-ups.

**Paper** (Docs c6558319, rev 194; PDF 48 pages in paper/, previous kept as `learning_swarms_spec_v4_20261130.*`):
new "Where it stands" paragraph (section 0); 6.1 second line-up; 8.4 corrected (registered fits used no bootstrap,
rule kept; GPT tested with 30 replications); 9.7 pointer; NEW 9.8 Validation results (criteria table for 4 models,
per-cell table, four findings); B.16 restore note; NEW B.17 the GPT line-up (data, fit, weights, degree-norm test).

**Next:** theoretical density studies with `runs/learning_gpt/gptline-choice-plain-fit/params.json` (section 10).
Optional: paraphrase robustness check of Refute on the pilot.

## Status 13:00 (1 Dec 2026): the discovery miss located at round 0; paper corrected (Docs rev 198)

- `scripts/analysis/discovery_anatomy.py LINE S` (discovery-anatomy-<line>.json): truth stated at some round in
  0.99 of real AND model swarms. The C5 failure is a round-0 artifact: model first answers scattered (3.9 distinct
  per swarm vs 2.6; follow own Bayesian top 0.31 vs 0.76), so the truth is already in round 0 by chance in 0.48 of
  model swarms (real 0.16) and Definition 1 does not count those as discovery. Spread once stated matches (0.83 vs
  0.90). The earlier "refuting clue carries more" hypothesis was WRONG, as was "agents guess ahead of evidence".
- `scripts/analysis/round0_check.py LINE` (round0-check-<line>.json): same gap on Stage 1 itself (the fit's own
  data): real share naming own best-supported candidate 0.55-0.83, model 0.32-0.43 (with or without the sigma
  offset). Cause: one eta per type, utility linear in belief; flat round-0 beliefs (top ~0.3) give eta*diff ~1.
- Paper: 9.8 finding 3 rewritten; "Where it stands" and 9.8 closing corrected; 11.2 new open choice "Decisiveness
  when beliefs are flat" (remedies, NOT adopted: separate round-0 eta, one param per type, from Stage 1; or logit
  on log-belief). Any remedy: dev data first, then a FRESH validation set (~$22).

## Status 13:30 (1 Dec 2026): "mostly top" round-0 rule, development check (no API, registered code untouched)

- `scripts/analysis/round0_mostly.py S` (round0-mostly-dev.json), GPT line-up dev swarms (pilot + training, 90).
  Rule: at round 0 name the top of the EVIDENCE-based belief (no per-type offset) with prob q_g, else the model's
  answer conditioned on not-top; clue = model's given that answer; rounds >= 1 unchanged. q_g from Stage 1 (share
  naming fitted-belief top): DeepSeek 0.78, Qwen 0.87, GLM 0.91, GPT 0.62.
- Means over 6 cells (real / model now / mostly top): distinct round-0 answers 2.53 / 3.64 / 2.94; truth at r0
  0.19 / 0.46 / 0.24; discovery 0.81 / 0.52 / 0.74; collective 0.68 / 0.34 / 0.52; complete 0.42 / 0.17 / 0.27;
  curve error - / 0.094 / 0.079. Better or equal in all 6 cells. Dropping the offset alone does NOT help (3.65
  distinct); taking the top WITH the offset does not help either (the offset scrambles flat round-0 beliefs).
- Not adopted yet. To adopt: implement q_g in the model (round-0 choice), refit not needed (q from Stage 1), dev
  check, register, FRESH validation set (~$22).

## Status 16:20 (1 Dec 2026): round-0 rule ADOPTED in code; dev check passed; fresh validation ready for SM

- model.py: Params.q0 (default 0 = off, so every earlier params file behaves as before). In act(), at view t == 0:
  with prob q0 the answer is a top of the evidence-based belief (no offset; ties at random), else one of the
  others in proportion to the model's choice; clue = model's given that answer. round0_tops / round0_mix helpers.
  validate.one_step_logprob and learning_diagnose.model_step use the exact mixture at t == 0. Tests: 23 passed.
  Originals kept in _to_delete/*.before_round0_20261201.
- NOTE: code hashes changed, so the earlier registrations (ls4-*, gptline-choice) can no longer be re-validated;
  all their results are final and kept.
- scripts/set_round0.py -> runs/learning_gpt/gptline-choice-r0-fit (= gptline-choice-plain + q0: DeepSeek 0.777,
  Qwen 0.870, GLM 0.913, GPT 0.623, from Stage 1).
- devcheck-r0.json vs devcheck-plain.json (GPT dev swarms): log -0.115 both; curve 0.093 vs 0.095; rule 3
  (discovery rates in interval) 4/6 vs 0/6; discovery intervals now ~[0.60, 0.93] around observed 0.73-0.87.
- Fresh validation: learning_gpt_r0.yaml (data/learning_gpt_r0, runs/learning_gpt_r0, seed 333);
  scripts/build_fresh_validation.py builds it and asserts zero overlap with both earlier validation sets.

## Status 19:30 (1 Dec 2026): VALIDATION of the round-0 model (third fresh set) — 4 of 5; paper updated (49 pp)

- Registered gptline-choice-r0 (16:14:10, before the swarms); runs/learning_gpt_r0/20261201-161410-swarms-
  validation3-ls-4 (240, 0 placeholders); validation-gptline-choice-r0.json; criteria via
  scripts/analysis/validation_criteria_r0.py -> runs/learning_gpt_r0/criteria-gptline-choice-r0.json.
- C1 8/8 PASS; C2 PASS (0.92 / 0.90); C3 FAIL 4/6; C4 8/8 PASS; C5 PASS 7/8 (only miss: ring8 complete-discovery
  0.27 real vs [0, 0.17]). Mean log -0.111, curve 0.081 (best so far).
- Round 0 now matches (discovery-anatomy-r0.json): distinct answers 2.83 vs 2.63 real; own-top 0.80 vs 0.76;
  truth at r0 0.23 vs 0.20; discovery inside the interval in all 8 cells.
- C3 miss is the top of the density range: circ8_4 -> complete8 real 0.70 -> 0.70 (informed 0.39 -> 0.35), model
  0.67 -> 0.91. Over the three sets real +0.12 on average (+0.20, +0.16, 0.00), model +0.23 (+0.13, +0.31, +0.24);
  ring8 -> circ8_4 reproduced (real +0.48, model +0.63). Diminishing returns beyond ~4 neighbours, overstated ~2x.
- Paper (Docs rev 202): "Where it stands" rewritten; 4.2 new "Round 0" paragraph; 9.8 closing; NEW 9.9 (rule, dev
  check, criteria table before/after, round-0 match, density top-end pooled over 3 sets); 11.2 item updated.
- Model for section 10 (density studies): runs/learning_gpt/gptline-choice-r0-fit/params.json. Read results near
  full connection with the top-end bias in mind.

## Status 20:00 (1 Dec 2026): why the model overstates full connection (scripts/analysis/density_anatomy.py)

- Three validation sets pooled, circ8_4 vs complete8, real vs each set's registered model (density-anatomy.json).
- NOT an information problem: share of elimination clues held at round 8, complete8 real 0.84 vs model 0.88;
  distinct and new clues per round similar; echo (citing what a neighbour cites) similar (0.79 vs 0.70 late).
- IS herding: a wrong answer held by a majority at rounds 2-3: complete8 real 0.80 vs model 0.53 (circ 0.62 vs
  0.39); still a wrong majority at the end: complete8 real 0.13 vs model 0.02 (circ 0.08 vs 0.07). Real agents in
  the complete network hold the evidence but more often stay with a visible wrong majority (correct at round 8:
  0.73 real vs 0.86 model).
- Same phenomenon as the open item in 11.2 (agents adopt what all neighbours state more than the model predicts).
  Possible remedy (not adopted): a majority-conformity term not cancelled by a refuting record, identifiable from
  Stage 2 planted unanimous/majority neighbours; would need a fresh validation set.
- Paper updated (Docs rev 204, PDF 50 pp): 9.9 new paragraph "Why the top of the density range is overstated"
  (table: wrong majority early/late, correct at round 8) and the 11.2 item on testimony from real neighbours.
  Mechanism stated: in the model the disagreement cost with a neighbour's answer is zero when the agent's message
  CITES a record ruling that answer out (model.py options(): refuted = cited masks); one refutation therefore
  cancels a whole majority on one wrong answer. Records persist; only the displayed messages are limited to two
  rounds.

## Status 20:40 (1 Dec 2026): overload vs majority (scripts/analysis/overload_vs_majority.py) — it is the majority

- Real validation swarms (3 sets), 14,260 agent-rounds where the agent's record rules out every wrong candidate.
  Lapse (states a wrong answer anyway): complete8 0.3% with no wrong majority visible vs 19.5% with one; circ8_4
  0.7% vs 9.5%. Logistic: wrong majority z = 19; degree z = 0.2; prompt length z = 1.0 (corr degree-length 0.98);
  longest-prompt quartile has the FEWEST lapses. Not overload.
- Stuck swarms (12 real complete8 swarms ending on a wrong majority): exactly one agent held at r0 the record
  ruling out the majority's eventual answer; it never cited it in 10/12 (last round only in 2/12); at the end 5%
  of majority members held it. CORRECTION: the earlier paper sentence "its members hold the clues that refute it"
  was wrong and has been replaced.
- Paper (Docs rev 206, PDF rebuilt): 9.9 paragraph rewritten with the two effects (lapse under a visible majority;
  the lone holder does not send the decisive record) and why the model misses both; 11.2 item updated.

## Status 21:10 (1 Dec 2026): checks on the density explanation (scripts/analysis/majority_checks.py) — paper toned down

- The 20:40 explanation was exploratory (post hoc, on the validation swarms). Three checks (majority-checks.json):
  1. Lag removed (agents forced since >= previous round): lapse under a visible wrong majority complete8 18%
     (n=279) vs 0.1% without; circ8_4 5% vs 0.2% (about half the earlier 9.5% was lag). Model ~0. SURVIVES.
  2. Early wrong majorities are more frequent in real swarms in EVERY network (0.43-0.80 vs 0.17-0.53), not only
     dense ones.
  3. The refuting record DOES circulate: always held by someone at r0; cited by round 5 in 85% of real complete8
     runs vs 93% model; in sparser networks real sends it MORE than the model. The "lone holder never sends" story
     (12 stuck swarms) was a SELECTION ARTIFACT (stuck runs are by definition those where it was not sent): dropped.
- Paper (Docs rev 208, PDF 50 pp): 9.9 paragraph relabelled "an exploratory analysis", states it is post hoc;
  keeps the table and the three checks; the majority-pressure account is stated as a hypothesis requiring a
  fitted term and a fresh validation set. 11.2 item qualified the same way.
- HYPOTHESIS ONLY: majority pressure not fully cancelled by a refutation. Not adopted in the model.

## Status 11:40 (2 Dec 2026): PARSIMONY — a 10-parameter model predicts swarms as well as the 19

- fit.py SPECS gains "lean" (10 free: alpha, omega (P=R), betaR (=betaC), betaM, tau, eta, D, k (kO=kR),
  persistence (h=c), kN; betaT=betaF=kC=kD=jW=0) and seven "drop_*" specs (one group each). scripts/learning.py
  --spec accepts every SPECS key. Originals in _to_delete/*.before_lean_20261202.
- Fits on the GPT line-up data (same data, same rule files): runs/learning_gpt/lean-plain-fit, + round-0 rule
  -> lean-r0-fit (q0 unchanged: 0.777/0.870/0.913/0.623). Only drop_testimony was also fitted (20261202-080617/
  -080620); the other drop fits were stopped for CPU (not needed once lean passed).
- Single-agent likelihood: lean worse by 0.01-0.05 log points per trial; BIC favours 19 for every LLM (by 11
  DeepSeek, 62 GLM, 260 Qwen, 136 GPT).
- Swarms (devcheck, comparisons in runs/learning_gpt/parsimony/), lean vs 19 (both with round-0 rule):
  pilot log -0.115 vs -0.117, curve 0.087 vs 0.086; GPT validation set log -0.111 vs -0.107, curve 0.084 vs 0.086;
  round-0 validation set log -0.115 vs -0.111, curve 0.079 vs 0.080. Criteria identical on both validation sets
  (round-0 set: C1 8/8, C2 0.92/0.88 vs 0.92/0.90, C3 4/6, C4 8/8, C5 7/8; GPT set: all pass incl. 6/6 signs,
  C5 5/8 both). Within the retention margins (0.01 curve, 0.02 log) everywhere.
- Caveat: the validation sets were used before (as tests of the 19); lean was defined a priori and fitted only on
  single-agent data, but a clean confirmation is a fresh set (~$22). Not yet adopted in the paper.

## Status 14:30 (2 Dec 2026): 10 is the floor — dropping neighbour testimony costs the swarm curves

- fit.py SPECS gains lean9 (lean without neighbour testimony: betaR = betaC = 0) and lean8 (lean9 with exact
  eliminations, omega = 30). Fits: runs/learning_gpt/lean9-*, lean8-* (+ round-0 rule).
- Single-agent loglik per trial (19 / 10 / 9 / 8): DeepSeek -1.625/-1.638/-1.665/-1.667; GLM -0.224/-0.244/
  -0.364/-0.364; Qwen -2.057/-2.106/-2.262/-2.308; GPT -1.166/-1.197/-1.240/-1.266.
- Swarms (curve error, margin 0.01): pilot 0.086 / 0.087 / 0.113 / 0.114; GPT validation set 0.086 / 0.084 /
  0.107 / 0.107. Log scores unchanged (-0.11). 9 and 8 FAIL the margin (+0.02 to +0.03); round-0 set runs for
  9/8 stopped once both failed.
- Conclusion: neighbours' answers (beta_R, one weight) matter for swarm trajectories; exact eliminations add
  nothing on top. Retain LEAN (10). Next: fresh validation of lean-r0 (~$22), then paper.

## Status 17:10 (2 Dec 2026): FOURTH validation — 10-parameter model registered and tested; paper (52 pp) updated

- learning_gpt_lean.yaml (data/learning_gpt_lean, runs/learning_gpt_lean, seed 444); 240 new problems, zero overlap
  with the three earlier sets. Registered gptline-lean-r0 (14:29:03, before the swarms); swarms
  20261202-142904-swarms-validation3-ls-4: 240, 0 placeholders.
- Cloud evaluation (devcheck + criteria script; runs/learning_gpt_lean/cloud-check/). The official `validate`
  on the Mac is still to be run (command in the chat); its numbers may differ slightly (more simulations).
  10 params: C1 8/8 PASS; C2 PASS (0.79 / 0.83); C3 FAIL 4/6; C4 8/8 PASS; C5 FAIL 2/8. log -0.105, curve 0.099.
  19 params on the same swarms: C1 PASS; C2 PASS (0.71 / 0.83); C3 FAIL 4/6; C4 PASS; C5 FAIL 3/8; -0.106 / 0.100.
- Harder set for both (curve 0.10 vs 0.08). Discovery itself in range 6/8; misses are collective/complete rates:
  under-predicted in rings and mixed6, over-predicted in complete8.
- Top of density range, now 4 sets: real circ8_4 -> complete8 all-correct +0.20, +0.16, 0.00, -0.10 (mean +0.07);
  models ~+0.22. Ring8 -> circ8_4 real +0.49, models +0.63. Real swarms gain little or nothing beyond ~4
  neighbours each.
- RETAINED MODEL: runs/learning_gpt/lean-r0-fit/params.json (10 params per LLM + round-0 rule).
- Paper (Docs rev 210): NEW 9.10 "Ten parameters instead of nineteen" (19/10/9/8 table; fourth-set criteria table;
  4-set density result); "Where it stands" rewritten; 9.8 closing points to the 10-parameter model.

## Status 20:50 (2 Dec 2026): TOPOLOGY STUDY — classification, bounds, simulations, paper written
* **Question (SM):** for a fixed 16 agents, how do categories of topology shape information propagation and consensus
  in the theoretical model (lean-r0 parameters, `runs/learning_gpt/lean-r0-fit/params.json`)? No API calls.
* **Paper:** Claude Docs artifact `ff58fafc-b25b-4f11-8daa-7aeec1a85a31` (tab file `526db08d-70c2`, body
  `10fdadbc-001d`, rev 27). Sections: 1 task/protocol/model; 2 classification (7 invariants, 6 families, 41 networks);
  3 protocol bounds (Props 1-3: hop, holder pipeline, receiving bandwidth; LB = max over nodes; ideal relay IR);
  4 design + 7 pre-stated predictions; 5 results (5.1 tau vs IR, 5.2 star->cycle, 5.3 density, 5.4 shortcuts /
  modularity / heterogeneity / placement, 5.5 consensus, 5.6 one-type swarms, 5.7 scorecard); 6 discussion, limits,
  5 suggested real-swarm checks (~$10 each).
* **Code:** `swarm_lab/topology/{families,invariants,propagation}.py`, `scripts/topology/{run_topology,analyse_topology}.py`.
  `networkx>=3.0` added to requirements. Run: `TOPO_PARAMS=<params.json> python scripts/topology/run_topology.py
  runs/topology/main [--homogeneous --only FAMILY]`; resumable. `analyse_topology.py RUNDIR` -> `summary.json`.
* **Results:** `runs/topology/main/`: main 77 conditions x 600 runs (`runs.jsonl`, also `.gz`; `summary.json`);
  one-type runs, centralization + density families, 4 types x 180 runs (`runs_homog.jsonl`, `summary_homog.json`).
* **Findings:** tau ~= 3.18 x IR - 2.1 (R2 0.96, Spearman 0.97); distance / lambda2 govern, centralization per se does
  not (double star 20 vs absorption j=9 27 rounds at equal centralization); star 18 vs cycle 31 rounds; density
  saturates at d ~ 8 (tau ~12.3), complete 11.0; central holders save 1.2-3.6 rounds in all 18 networks; mixed swarms
  fail slowly when sparse, briefly agree on wrong answers when dense (wrong consensus 6.5% complete graph).
  One-type swarms: same network order for every type, but Qwen-only (79%) and GPT-only (44%) complete graphs lock
  onto wrong answers; GLM-only never. Predictions: 1,3,4 confirmed; 5,6 in direction; 2,7 not confirmed.
* **Open:** real-swarm checks of section 6.3 (SM runs them); PDF of the topology paper not yet built.

## Status 22:45 (2 Dec 2026): TOPOLOGY STUDY — composition and schedule experiments (paper section 6)
* **Code:** `scripts/topology/run_composition.py OUT [--runs 4 --T 30 --only dose|pairs|hub|schedule]` (TOPO_PARAMS as
  before; uses OUT/problems.json); `scripts/topology/analyse_composition.py OUT` -> `summary_comp.json`.
  Results in `runs/topology/main/{runs_comp.jsonl, summary_comp.json, conditions_comp.json}` (96 conditions x 240 runs).
  Schedules: `simulate_phases` switches adjacency at round s; a new neighbour's whole history becomes visible.
* **Paper:** new section 6 (6.1 dose, 6.2 pairs, 6.3 hub type, 6.4 schedules, 6.5 summary); Discussion renumbered 7;
  7.1 point 5 now "resistant agents protect"; 7.2 and 7.3 extended (checks 5-7). Exploratory, designed after section 5.
* **Findings (wrong majority at round 30):** Qwen-only 74% (complete) / 28% (d=8). With 8 neighbours, 2 GLM or
  DeepSeek among 14 Qwen cut it to ~5%; in the complete graph 2 GLM do nothing (73%), 4 give 38%, 8 give 1%.
  Qwen+GPT 8+8 still 47% -> mixing does not protect, resistant agents (GLM, partly DeepSeek) do. Hub type changes
  speed (GLM core 15.4 vs DeepSeek core 20.5 rounds) more than placement; little effect on correctness in sparse
  networks. No sparse-then-dense schedule beats the best fixed network (fixed d=8 for mixed swarms).

## Status 07:15 (3 Dec 2026): REAL-SWARM CHECK of the topology study — registered, ready for SM to run (paid)
* Design `data/topocheck/pilot/{problems,jobs}.json` (folder named pilot so `learning.py swarms --set pilot` runs it):
  5 cells x 20 swarms, 16 agents, T = 20, M = 1, first 20 topology problems. Config `topocheck.yaml` (run_dir
  runs/topocheck, budget 60 USD per command). Built by `scripts/topology/build_realcheck.py` (refuses to overwrite).
* Registration `runs/topocheck/registrations/realcheck1.json`: hashes, model predictions (40 runs per swarm), rules
  R1-R4 (paper 7.3). Predicted wrong majority at 20: K16-qwen16 0.76, K16-mixed 0.01, K16-qwen8gpt8 0.43,
  D8-qwen16 0.28, D8-qwen14glm2 0.05.
* Evaluate: `python scripts/topology/evaluate_realcheck.py RUN_DIR [RUN_DIR ...]` -> RUN_DIR/evaluation_realcheck1.json.
* Estimated cost ~9-11 USD per cell (6,720 calls each), ~45 USD for all five.

## Status 08:35 (3 Dec 2026): REAL-SWARM CHECK — lock-in prediction FAILS (paper 7.4)
* Run `runs/topocheck/20261203-073943-swarms-pilot-ls-4` (K16-qwen16, K16-mixed; 40 swarms, 2 filled messages).
  Evaluation `evaluation_realcheck1.json` in that folder.
* Wrong majority at round 20: Qwen-only complete 5% (model 76%), mixed complete 25% (model 1%). All correct: 95% vs
  55%. R1 fails (p = 0.99); R4 fails both cells. Remaining 3 cells not run (they presuppose lock-in).
* Diagnosis: real Qwen swarms do reach wrong unanimity (7/20) but then 43% of messages cite a record refuting the
  shared answer (model 17%) and they recover (86% correct vs model 3%). The model's disagreement penalty suppresses
  refuting records under a unanimous majority. Mixed real swarms recover worse (52%).
* Paper: 7.4 added; notes on 5.6, section 6 and 7.1 point 5 that these describe the model only. Topology results
  5.1-5.4 unaffected. Candidate model revision: refuting records exempt from / valued above the disagreement penalty.

## Status 09:45 (3 Dec 2026): after the real check — diagnosis and model variants (paper 7.5), exploratory, no API cost
* Failed mixed swarms (5/20): the refuting record was never cited by anyone; in all 5 its single holder was a GPT
  agent that kept the right answer but cited relayed records instead. GPT never cites 29% of its own elimination
  records (DeepSeek, GLM 0%; Qwen 13%). Scripts: `scripts/topology/diag_*.py` (run from repo root).
* Variants (refit on the same single-agent data, lean spec, R/R' held via --rule-from, q0 from lean-r0):
  `scripts/topology/variant_fit.py VARIANT learning.py-args` (in-memory change, registered code untouched; 'plain'
  reproduces lean-plain exactly) and `scripts/topology/eval_variants.py`. Params + evals in `runs/topocheck/variants/`.
  - degree (testimony averaged over neighbours, all types; config form_margin -1000): loglik -20; Qwen K16 0%/100%
    (real 5%/95%); mixed K16 0%/100% (real 25%/55%); validation3 curve MSE 0.0096 (lean 0.0100).
  - share (U / number of neighbours): loglik -62; Qwen worse (87% wrong majority); val3 0.0088.
  - both: loglik -162; Qwen fixed, mixed 5%.
* Candidate repair = degree for all types. Not adopted: needs registration + fresh real swarms (incl. dense), and the
  topology runs of section 5 redone with it. Nothing explains the GPT non-sharing; no variant reproduces mixed failure.

## Status 12:00 (3 Dec 2026): GPT replay test (paper 7.5) — the prompt is not the cause
* `scripts/topology/gpt_replay.py`, run `runs/topocheck/20261203-114727-gpt-replay` (800 calls): 40 real rounds where a
  GPT agent owned a record refuting the majority answer, replayed 10x each. Cites the refuting record: A (prompt as
  used) 15.8% (real 15%), B (+ clarification: own clues unknown to others, cited clues already known, verified
  records refute best) 18.0%. Instead GPT repeats its own previous clue (78% A, 72% B) and keeps its answer (98%).
* Diagnosis: GPT clue persistence (self-commitment), not prompt ambiguity. Model's h for GPT = 0.03 (far too small).
  Possible next test: replay with GPT's own earlier clue hidden from its view.

## Status 13:00 (3 Dec 2026): own-history replay and long-prompt trials (paper 7.5)
* Replay C/D (`runs/topocheck/20261203-120225-gpt-replay`): hiding GPT's own earlier clues cuts clue repetition
  78% -> 35% (C) / 31% (D) but refuting-record citation stays 17.5% / 15.5%. GPT picks other records instead, mostly
  ruling out other candidates. Hiding its own messages entirely (D) makes GPT join the wrong majority 46% (vs 1.5%).
* Long single-agent trials (`data/learning_gpt/stage2crlong`, run `runs/topocheck/20261203-120909-stage2crlong-ls-4`,
  300 trials x 4 types, 8/12/15 neighbours): GPT repeats last clue 6% -> 12/17/19%, keeps answer 22% -> 29/36/42%.
  Short-prompt fits predict long trials badly (per-trial loglik Qwen -12.7 vs -4.1 on short; GPT -7.4 vs -3.8).
  Refits (`runs/topocheck/variants/plus*.json`, `longonly*.json`, `eval_long.json`): plus-long halves Qwen lock-in
  (37%) but val3 curve error 0.0131 (vs 0.0100); long-only fails val3 (0.0815). Long-only weights fall like averaging
  (Qwen betaR 0.078 -> 0.021, D 0.20 -> 0.06); GPT h 0.03 -> 0.12.
* Conclusion: parameters depend on neighbourhood size; candidate form = neighbour weights / n^rho (rho per type),
  fitted on short + long trials. `scripts/topology/score_long_trials.py` (cloud paths) scores long trials.

## Status 14:45 (3 Dec 2026): neighbour-scaling form (paper 7.6) — best model so far, NOT validated
* Form: testimony terms (ST, SR, SF, NC) and disagreement count U divided by n^rho (n = visible neighbours), one rho
  per type; rest = lean 10-parameter model. `scripts/topology/variant_fit.py scale:RHO` (in-memory; act reads th.rho).
  Fit on single-agent data only: existing trials + long trials (stage2crlong); degree form disabled (form_margin 1000).
* Profile over rho in {0, .25, .5, .75, 1} (`runs/topocheck/variants/rho_profile.json`): best Qwen 0.5 (+423 loglik
  vs rho 0), DeepSeek 0.75 (+198), GLM 0.5 (+161), GPT 0.25 (+23). Params `runs/topocheck/variants/rho.json`
  (each type has "rho"; q0 from lean-r0 applied in eval).
* Real swarms (`eval_rho.json`): validation3 curve MSE 0.0078 (lean 0.0100, best of all variants); complete8 all
  correct 78% (real 60%, lean 99%); Qwen K16 wrong majority 19% (real 5%, lean 72%), wrong unanimity 29% (real 35%);
  mixed K16 1% (real 25%: GPT clue matching, not modelled).
* Not validation (both real sets seen). Next: register, fresh real swarms (5-10 agents and 16), rerun topology study.

## Status 18:00 (3 Dec 2026): topology study rerun with the neighbour-scaling model (paper 7.7)
* `scripts/topology/run_topology_rho.py` (wraps run_topology.py with variant scale, rho per type, q0 from lean-r0).
  Results `runs/topology/rho/` (main 77 conditions x 600; one-type density 28 x 180; summary.json, summary_homog.json).
* Topology results robust: rank correlation of tau across 41 networks 0.99; tau = 3.13 IR - 1.2 (R2 0.95); star 18.1,
  cycle 30.3, double star 21.4 vs j=9 27.2; density saturates at d=8 (12.9), complete 11.5; placement saves 0.7-3.1.
* Consensus: mixed complete wrong consensus 4.3% (was 6.5%). One-type lock-in shrinks: Qwen-only wrong majority at 30
  complete 11% (was 79%), d=8 1% (was 28%); GPT-only complete 12% (was 36%).

## Status 19:00 (3 Dec 2026): neighbour-scaling model "gptline-rho" — ready to register and test on FRESH swarms
* Params `runs/learning_gpt_rho/rho-fit/params.json` (lean + rho per type: Qwen .5, DeepSeek .75, GLM .5, GPT .25;
  q0 from lean-r0; meta.json gives provenance). Config `learning_gpt_rho.yaml` (seed validation3 555).
* Fresh designs: `data/learning_gpt_rho/validation3` (240 swarms, 5-10 agents, no overlap with any earlier set) and
  `data/learning_gpt_rho/pilot` (16 agents: K16-qwen16, K16-mixed, D8-qwen16; 20 fresh problems each, T = 20).
  Predictions for the 16-agent cells (rho and lean, 40 runs per swarm): `runs/learning_gpt_rho/predictions16.json`
  (wrong majority at 20: K16-qwen16 rho .12 vs lean .70; K16-mixed .01 vs .02; D8-qwen16 .03 vs .24).
* All steps: `scripts/topology/rho_model.py` design | register | validate | check16 (model change applied in
  memory by variant_fit.py 'scale'; both scripts hashed in the registration). Rules in the registration.

## Status 07:10 (4 Dec 2026): gptline-rho test — GPT KEY EXPIRED during both runs; Qwen cells valid
* Registration `runs/learning_gpt_rho/registrations/gptline-rho.json` (18:45:48, 3 Dec), before both runs. Cloud check:
  all 22 hashed files identical.
* Runs 20261203-184601 (validation3, $17.74) and 20261203-210515 (pilot, $26.26): every GPT call -> 401 key expired,
  messages filled (fixed answer, no clue). validation3 run INVALID (GPT in all 240 swarms); K16-mixed INVALID. Notes
  `INVALID_GPT.md` in both folders. check16 json in the pilot folder: use only the two Qwen rows.
* Valid: K16-qwen16 real wrong majority 0/20 (rho 12% [5,25], lean 70%), wrong unanimity 35% (rho 26%, lean 71%),
  all correct 100% (rho 88%); D8-qwen16 0/20 (rho 3% [0,10], lean 24%). Brier on 40 Qwen swarms rho 0.010, lean 0.288.
* TODO: renew GPT key in .env, `python scripts/provider_check.py`, then rerun validation3 and pilot --cells K16-mixed
  (new run folders; registration unchanged).
* Lesson: the runner keeps going on authentication errors; check provider_check before any paid run.

## Status 09:30 (4 Dec 2026): gptline-rho FINAL — better for 16-agent swarms, not for 5-10; not adopted (paper 7.8)
* Reruns (renewed key, clean): validation3 20261204-065545 ($20.87, 1 filled msg), pilot K16-mixed 20261204-081843
  ($11.79). Validation computed in the cloud on identical files: `runs/learning_gpt_rho/validation-gptline-rho.json`;
  criteria `criteria-gptline-rho-{rho,lean}.json/.txt` (`scripts/analysis/validation_criteria_rho.py MODEL S`; the
  lean run uses rho's validate file, so its C1/C4/C5 columns are rho's; only its curve MSE, C2, C3 are lean's).
* validation3: C1 8/8, C2 0.83/0.71 pass, C3 4/6, C4 8/8, C5 4/8. Curve MSE rho 0.0082 vs lean 0.0074 -> registered
  comparison FAILS. complete8 all correct real .67 / rho .81 / lean .96; circ8_4 real .80 / rho .62 / lean .77.
* 16 agents (`check16-gptline-rho-combined.json`): K16-mixed real wrong majority 6/20 (both models 1%; refuting holder
  GPT x4, Qwen x2, never cited); Brier rho 0.104 vs lean 0.289 (R2 pass); R1 fails.
* Verdict: rho for large/dense neighbourhoods, lean stays the reference for 5-10 agents. Open: decisive-record
  non-sharing in mixed swarms; no real gain from full connection (5th set: circ8_4 .80 vs complete8 .67).

## Status 12:30 (4 Dec 2026): influence shape and SATURATING form (paper 7.9) — candidate to register
* Mid-range single-agent trials `data/learning_gpt/stage2crmid` (5/6/7 neighbours), run
  `runs/topocheck/20261204-092946-stage2crmid-ls-4` ($1.44). Shape (`scripts/topology/influence_shape.py`,
  `runs/topocheck/variants/influence_shape_full.json`): unanimous pull rises over 3-4 neighbours then slowly; at 15
  neighbours ~1.9-2.9x one neighbour.
* Form: influence terms x 1/(1+(n-1)/K). Code `scripts/topology/variant_forms.py` ('sat:K' fit, 'sat' simulate);
  variant_fit.py kept unchanged (hashed in gptline-rho). Fits on all single-agent data incl. long + mid trials:
  `runs/topocheck/variants/sat_profile.json`; best K: DeepSeek 3, GLM 3, Qwen 5, GPT 8; shared K=5 nearly as good.
* All real swarms (`eval50_*.json`, `evalall_*.json`, `scripts/topology/eval_all_real.py`): curve MSE (50 sims) set444 /
  set555: current .0100/.0086, rho .0082/.0078, sat per type .0070/.0068, sat K=5 .0075/.0066. 16-agent Brier:
  .339 / .124 / .126 / .125. Candidate: sat K=5 shared (1 parameter).
* Correction: registered rho-vs-lean comparison used 10 sims (noise ~.001); with 50 sims rho beats lean. Verdict as
  recorded stands; future registrations: 50 model runs per swarm.

## Status 16:40 (4 Dec 2026): gptline-sat REGISTERED TEST — passes everything on 5-10 agents; R1 fails on mixed 16 only
* **Runs (SM, ~$51):** `runs/learning_gpt_sat/20261204-134904-swarms-validation3-ls-4` (240 swarms) and
  `20261204-144606-swarms-pilot-ls-4` (60 swarms). All four LLMs answered; registration 13:49:03 precedes both runs;
  every registered file verified by sha256 before evaluation (cloud copy of the registration with mapped paths).
* **Results:** C1 8/8, C2 0.77/0.98, C3 6/6, C4 8/8, C5 5/8 (`criteria-gptline-sat-sat.json`, script
  `scripts/analysis/validation_criteria_sat.py sat 50`). Curve MSE at 50 runs: sat .0075, rho .0080, current .0096
  (`curve50-gptline-sat.json`, `scripts/topology/curve50_sat.py`). 16 agents (`check16-gptline-sat.json`):
  Qwen16 real .10 vs sat .12 [0,.25] (current .75); K16-mixed .25 vs .01; D8-mixed .15 vs .01; Brier sat .156,
  rho .159, current .307 -> R2 pass, R1 fail (mixed only, anticipated in the registration note).
* **Diagnosis:** all 8 failing mixed swarms contain a record never sent by its single holder (GPT in 7, Qwen in 1;
  GPT holds 20 of 23 never-sent records). Real complete8 vs circ8_4 on this set: +0.07 (model +0.21).
* **Papers:** theory paper rewritten as a NEW doc presenting only the final model (Claude Docs
  caaff959-df06-4328-b4a3-5a7a88cbfea5, https://claude.ai/artifact/S2fZWYymjS199HzFZeBtRi); old spec doc c6558319 is
  the archive. Topology paper NEW doc 9e21eb6f (sections 1-4, 6 written; 5 and 7 wait for the sat topology rerun,
  cloud runs/topology/sat, resumable).

## Status 12:10 (5 Dec 2026): richer topology experiments and main study under the final model — topology paper sections 5, 7, annex written
* **Runs (SM's Mac, no API):** `runs/topology/sat` (77 conditions x 600, summary.json), `runs/topology/rich/{directed,
  evidence,silent,optimise}` (18, 47, 72, 20 conditions; optimise/chains.jsonl 16 chains). No errors (errors.log empty).
* **Main study under sat:** tau = 3.09 IR - 1.46 (R2 0.91); Spearman 0.99 with the additive model; star 18.1 vs cycle
  30.4; density flat from d=8 (12.2) to d=12, complete 10.9; wrong unanimity 8% complete, wrong majority <=1%;
  central holders save 1.1-3.8 rounds.
* **Rich:** placement within a network moves tau <=1.5 rounds (bridges/core best); searched networks overfit the 20
  training problems and do not beat random regular graphs on held-out problems; directed: listening-only decider right
  91-96% but others wrong, up + broadcast best tree (0.87 all correct), down-only/broadcast-only fail (wrong majority
  up to 0.31), one-way circulant = two-way, unheard holders lose evidence; silent GPT seats with 1 copy: all-correct
  0.30-0.37 everywhere, wrong majority worst in dense networks (complete 0.53); 2 copies 0.79-0.91, 3 copies 0.95-0.97.
* **Flaw found:** silent mode 'one-holder-per-record' draws per record, so with copies it often silences every copy of a
  block; not reported. New mode 'one-copy-per-block' added to run_rich.py (16 new conditions, resumable).
* **Still to run:** one-type swarms under sat (`run_topology_sat.py runs/topology/sat --runs 3 --T 30 --homogeneous
  --only centralization|density`) and the new silent conditions.

## Status 13:30 (5 Dec 2026): BUG — the "sat" topology study ran the additive model; real-swarm test of redundancy prepared
* **Bug:** `run_topology_sat.py` relied on TOPO_PARAMS; unset, run_topology.py loaded lean-r0 params (no K), so the
  saturation factor was 1. runs/topology/sat (main + one-type) duplicated the additive model. Moved to
  `runs/topology/sat_INVALID_lean_params/` (INVALID.md). Runner now defaults to sat params and stops if K is missing.
  Check under the real sat model: Qwen-only complete graph, 30 problems: wrong majority 0.20 (additive 0.78).
  `run_rich.py` (directed, evidence, silent, optimise) loads the sat parameters itself: those results stand.
  Topology paper: correction note at the top of section 5; 5.1-5.4, first paragraph of 5.5, 5.9 to be replaced.
* **Copies test (paid, ~$55):** `scripts/topology/copies_test.py` + `learning_gpt_copies.yaml`. 30 problems x 4 cells
  (complete / 8-regular x one / two copies of each record), mixed line-up, T = 20, paired by problem. Primary rule H1:
  fewer wrong majorities with two copies (paired permutation test, p < 0.05). Predictions: sat model and sat with GPT
  seats silent.

## Status 18:30 (5 Dec 2026): COPIES TEST PASSES; second topology-runner bug (macOS workers)
* **Copies test** (registered 15:05:31, run 15:07:06, $60.27, all four LLMs answered): `runs/learning_gpt_copies/
  20261205-150706-swarms-pilot-ls-4/evaluation-copies-test.json`. Wrong majority: complete 0.17 -> 0.07, 8-regular
  0.10 -> 0.00; H1 p = 0.031 PASS, mechanism (never-sent records 7.5% -> 3%) p = 0.004 PASS, H2 PASS. Every failing
  swarm had a never-sent record held only by GPT agents; swarms with a GPT-only record fail 10/42, others 0/78; the two
  two-copy failures had both copies on GPT agents. Evaluated in the device VM with paths mapped (/tmp/copies_reg_vm.json).
* **Bug 2:** run_topology_sat.py applied the sat form only under __main__; macOS spawn workers never got it and ran the
  additive model with sat-fit parameters (GLM-only complete wrong majority 0.60, mixed complete 0.41). Set aside as
  `runs/topology/sat_INVALID_unscaled_sat_params/`. Fixed: change applied at import, asserted in every worker; checked
  with the spawn start method (complete graph, mixed: wrong majority 0, tau 9.9). run_rich.py and copies_test.py apply
  the change inside each worker and were correct. The 'rho' topology runs were made in the cloud (fork) and stand.
* **Papers:** topology paper 6.4 (copies test) added, correction note in section 5 updated; model paper section 10
  updated with the test.

## Status 20:00 (5 Dec 2026): main topology study under the final model — VALID rerun; topology paper section 5 corrected
* `runs/topology/sat/` (77 x 600 + one-type 48 x 180), summary.json. tau = 2.98 IR - 0.33 (R2 0.91); Spearman 0.99
  with the additive model for mixed swarms (sat slower by 0.5 round). Density: 18.7, 14.3, 13.1, 13.1, 12.9, 11.7
  (d = 4..15). Mixed wrong unanimity <= 2%. One-type, complete graph, wrong majority: Qwen 0.12 (additive 0.79), GPT
  0.01 (0.36), DeepSeek 0, GLM 0; real all-Qwen complete 3/60. Central holders save 0.9-3.1 rounds.
* Topology paper: 5.1-5.5, 5.9, abstract replaced; correction note removed.

## Status 10:00 (6 Dec 2026): JOINT-REASONING TASK — generator and calibration (stage B)
* Design doc: Claude Docs f22b2e70 (https://claude.ai/artifact/WuS8Hex1V9Q45Ln3QsSodk); PDF paper/joint_reasoning_design_20261206.pdf.
* Generator `swarm_lab/joint/problems.py` (rules, keys, facts; exact deduction `eliminated`, `matched`; checks J1-J7;
  6 levels L2/L3 x 0/4/8 distractors), tests `tests/test_joint_problems.py`, examples `paper/joint_reasoning_examples.md`.
* Calibration `scripts/joint/calibrate.py` (design/run/report; `--think` = scratchpad arm). Run
  `runs/joint/20261206-091343-calibration` (1,920 calls, 3 unreadable). All-clue accuracy: DeepSeek 0.26-0.68, GLM
  0.40-0.70, GPT 0.15-0.50, Qwen 0.68-0.97 (L2-d0 -> L3-d8). Failures: mostly ruling x* out wrongly (time direction and
  categorical errors; GPT also "eliminates" with witness or irrelevant facts). Replies are JSON-only (260-320 chars)
  except Qwen (1,000 chars, reasons first) -> scratchpad confound; `--think` arm prepared.
* Generator fix: a rule and a fact showing x* matches it are no longer dealt to the same seat (J3 now also forbids a
  seat pointing positively at x*); affected 8 of 960 seat trials in the run above.

## Status 12:30 (7 Dec 2026): JOINT-REASONING SWARMS, VERIFIED RESULTS

Authoritative record: design doc https://claude.ai/artifact/WuS8Hex1V9Q45Ln3QsSodk, section 0.

- Single agents: one seat's records 3-15% (chance 10%); lone agent with own records, swarm prompt, 9 rounds,
  hearing no one: 7-9%, never rules out a rival; all records with a scratchpad 88-100% (DeepSeek, Qwen 100% even on
  H4-K12). Records forward intact, so "beyond an agent given everything" cannot be tested on this task.
- MAIN RESULT (balanced level H3-K10-bal, runs/joint/20261207-075243-swarms-bal, $20.44): swarm vs lone agents,
  share right at the end: complete 0.70 vs 0.09 (14/20 right majorities, p < 0.001); circulant-4 far 0.36 (8/20,
  p = 0.009); ring far 0.14 (5/20, p = 0.33). Majority right once the records are effectively gathered (best agent
  rules out 98% of rivals in complete). Swarms solve what no member can, by combining records across agents.
- CORRECTION: the first run (runs/joint/20261206-202429-swarms, H3-K10) had a generator cue (x* had 2.2 records
  showing it fits a rule, rivals 0.5). Its results (0.90 / 0.96 / 0.62, majority right before any proof) are
  inflated by the cue; "right ahead of the evidence" is withdrawn. Kept only as a measure of the cue.
- Running: --design long (circ4-far and ring-far, rounds 0-14), to tell slow from failing.
- Next: extend Model A as a strict generalisation of gptline-sat (Paper 1 and registered code untouched until the
  extension passes its own registered test); Paper 3 after that.
- Scripts: scripts/joint/{swarm_test, swarm_analysis, swarm_dynamics}.py; generator swarm_lab/joint/problems.py
  (levels H3-K10-bal, fit_balance); engine swarm_lab/joint/swarm.py.

## Status 14:50 (7 Dec 2026): 15-ROUND SPARSE RUN, EXTENDED MODEL
- runs/joint/20261207-122720-swarms-long ($17.47), balanced problems, rounds 0-14: circulant-4 far 0.81 right,
  17/20 right majorities (p < 0.001 vs lone agents), majority right at round 8.6 on average: slow, not failing.
  Ring far 0.19, 2/20 (p = 0.14): after 14 rounds the typical agent rules out only 49% of rivals.
- Extended Model A: swarm_lab/joint/modelx.py (psi, phi, nu). Reduction check passed: identical to gptline-sat on
  17,995 hidden-profile decisions (runs/joint/reduction/summary.txt). Next: planted single-agent trials for psi, phi, nu.

## Status 13:00 (8 Dec 2026): EXTENDED MODEL REPRODUCES THE DEVELOPMENT SWARMS
Full record: "Extended Agent Model for Joint-Reasoning Swarms: Specification and Development Record",
https://claude.ai/artifact/Q26cspbsjP2surMU4Zbp9G (protocols, equations, usefulness table, common audience,
every parameter and its origin, estimation, development path with ablations, results, files).
- Targeted protocol run: runs/joint/20261207-185703-swarms-targeted ($19.54): complete 0.39, circulant 0.20, ring 0.12
  (broadcast 0.70 / 0.36 / 0.14).
- Model after 5 steps (report-likelihood fix; witnesses discounted and q0 recalibrated; usefulness table; common
  audience): broadcast 0.75 / 0.36 / 0.16 / lone 0.09; targeted 0.37 / 0.16 / 0.11; 15 rounds 0.73 / 0.27
  (real 0.81 / 0.19). Development result: next is a registered test on fresh problems (140 swarms, ~$45).
- Parameters: runs/joint/fit-sending-ca/extra.json. Reduction check still passes.

## Status 21:00 (8 Dec 2026) - registered test 1 prepared, not yet registered

Files added/changed (cloud -> Mac): swarm_lab/joint/swarm.py (CONF_LINE, `{conf}` placeholder; broadcast prompt
byte-identical when conf is off), scripts/joint/swarm_test.py (`--design test`, budget 70, `conf_instr` per job),
scripts/joint/register_test.py (design / register / evaluate), data/joint/swarms-test/{problems,jobs}.json
(20 new H3-K10-bal problems, seed 6061; 160 swarms in 8 cells; see the docstring of register_test.py).
Checks on the Mac: joint tests 10 passed; reduction check vs gptline-sat PASSED (600 decisions, diff 0).
The cloud dry run (random replies) was deleted and never copied.

Order (SM runs):
  1. python scripts/joint/register_test.py register      (no API; writes data/joint/swarms-test/registration.json once)
  2. report the registration sha256, commit it to git BEFORE step 4
  3. python scripts/provider_check.py
  4. python scripts/joint/swarm_test.py run --design test   (PAID, about $50, budget 70)
  5. python scripts/joint/register_test.py evaluate --run <run dir>
Version under test: jx-5. Pass = C1-C5; C6 (confidence-instruction control) reported only.
Do not edit any hashed file (modelx, swarm, versions, problems, register_test, variant_forms, learning/model.py)
until step 5 is done.
Paper 1 v7 draft created as a new doc (v6 untouched): https://claude.ai/artifact/EGiBmLrLnHJtMTr9tYMyc2
(Part A general model, Part B hidden profiles as in v6, Part C joint reasoning with C.7 result PENDING, Annex = named
versions and corrections). Spec doc section 11 updated with the test as prepared.

## Status 14:00 (9 Dec 2026) - registered test 1 evaluated: FAILED (C1, one cell)
Run runs/joint/20261209-071039-swarms-test (160 swarms, $43.13; same served models as development). Registration
b4be5b6f...b09bd (commit a399750), hashed files unchanged. evaluation.json in the run dir.
C1 fail: bc-complete mean gap 0.104 > 0.10 (real turns right early: 0.45 vs 0.24 at round 3; end 0.74 vs 0.71).
C2 3/3, C3 7/7, C4 0.12 no majority, C5 0.31 in [0.24,0.50] all pass. C6 control -0.03 inside; control fitted within 0.015.
jx-5 stands as failed; no edits to registered files. Next model = jx-6 with a new registered test.
Recorded in Paper 1 v7 C.7 + abstract and spec doc section 11. Run dir and evaluation not yet committed.

## Paper series (9 Dec 2026, agreed with SM)
Paper 1 = v6 model paper (hidden profiles), unchanged: doc caaff959 / paper/learning_swarms_model_v6_20261206.pdf.
Paper 2 = topology on hidden profiles (doc 9e21eb6f), title now ends ": Hidden-Profile Puzzles"; repo PDF is older
  (lacks the 8 Dec companion paragraph).
Paper 3 (draft) = joint reasoning: the former "Paper 1 v7" doc, restructured (https://claude.ai/artifact/EGiBmLrLnHJtMTr9tYMyc2):
  Part A extended model, Part B short summary of what it takes from Paper 1, Part C task/real swarms/estimation/test.
Paper 4 (later) = extended model over topologies and evidence distributions; waits for a model version that passes.

## Paper 4 design (9 Dec 2026): https://claude.ai/artifact/WVjCSAYLAkwwN9pWPP7K9r
Model-only topology/evidence-distribution study with jx-5 (exploratory), speed-miss diagnosis on decisions, then registered test 2. Awaiting SM decisions A-D (section 10). Nothing run yet.
Status 15:30 (9 Dec): SM decisions A grow puzzles (K=20 at 16, 40 at 32), B 10 sims, C one-LLM later, D 32 on sparse nets.
New: swarm_lab/joint/topo.py (stage-1 networks, distributions, grown puzzles, ideal assembly, knowledge measures),
scripts/joint/topo_knowledge_check.py (+ result runs/joint/20261209-071039-swarms-test/knowledge_check_jx-5.json),
scripts/joint/topo_round1_sends.py. FINDING: bc-complete speed miss is a flow miss - round 1 real agents send own/needed
records (new to others 4.2/agent), model forwards just-received records (1.2/agent): k^N not gated by common audience.
Paper 3 C.7 corrected (earlier "not more evidence" claim was wrong). Next: judge "news value only for records the
sender cannot assume its neighbours hold" on individual decisions -> candidate jx-6; then stage-1 sweep script.

## Status 19:30 (9 Dec 2026) - news gate tested: better decisions, worse swarm -> NOT adopted (jx-5g)
modelx: new switch kNg (apply_news_gate); kNg=0 identical to before (0 diff on decisions; reduction check PASSED on Mac).
fit_sending.py: --gate, --test-runs (all decisions of those runs held out, scored separately); copies gate fields.
Fit runs/joint/fit-sending-jx6/{extra.json, fit_comparison.json}: gate improves held-out LL for all 4 LLMs
(dev +8/+67/+85/+31; test-1 decisions +67/+473/+717/+352 for DeepSeek/GLM/GPT/Qwen).
Swarm sim (knowledge_check_jx-5g.json): bc-complete end 0.62 vs real 0.74 (jx-5 0.74); other cells ~unchanged.
Version 'jx-5g' = candidate, not adopted. jx-5 remains the working version. Design doc section 8 updated.

## Status 20:15 (9 Dec 2026) - stage-1 topology sweep ready (jx-5, no API)
scripts/joint/topo_sweep.py + data/joint/topo-stage1/{design,jobs,problems}.json (seed 9091; 25 networks x 3 distributions x 2 protocols x 10 puzzles x 10 sims = 15,000 swarms, rounds 0-15). Timing: 16-agent complete broadcast ~67 s/swarm, 8 neighbours ~39 s, sparse 2-12 s, targeted <1 s: ~18 core-hours. SM runs: python scripts/joint/topo_sweep.py run (resumable with --resume RUN_DIR).

## Status 16:45 (10 Dec 2026) - topology stage 1 complete and analysed
Run runs/joint/20261210-070103-topo-stage1 (jx-5): 1,410 job files (jobs/*.json), 90 targeted-on-one-way jobs not
applicable (not_applicable.json). Earlier run 20261209-201014 lost its results (single file emptied) -> _to_delete.
Analysis: scripts/joint/topo_analyse.py; write-up in Paper 4 design doc section 11. Key: anchors reproduce real 8-agent
swarms; algebraic connectivity best predictor (+0.77..+0.92), centralization none; hubs fail; second copy strongest
lever; one-way nets fail; sparse 16-agent nets unfinished at round 15; complete-broadcast-16 stall = known round-1 flaw.
_transfer/topo_jobs_20261210*.tgz are scratch copies (gitignored), can go.

## Status 17:30 (10 Dec 2026) - stage 2 ready; reproducibility finding
Stage-1 analysis saved: runs/joint/topo-stage1-analysis/{rows.json, table.txt}.
FINDING: simulations depend on Python's string-hash seed (sets of record ids), so stage 1 (and earlier simulation
runs, incl. the registered predictions) are valid random draws but not repeatable bit for bit. Stage 2 fixes
PYTHONHASHSEED=0 in every worker (verified: identical results whatever the parent's hash seed).
Stage 2: scripts/joint/topo_sweep_stage2.py, data/joint/topo-stage2 (815 jobs, 4,645 swarms, rounds 0-30):
 A 16 agents, 17 unfinished two-way nets, random + second copy, both protocols, 5 sims;
 B 32 agents (40 candidates; problems.EXTRA_NAMES used only for K > 24, stage-1 puzzles regenerate identically),
   targeted 6 nets x 2 dists x 10 puzzles x 10 sims; broadcast 3 nets, random, 5 puzzles x 3 sims.
topo_analyse.py: --data option, r@T and best@T columns.

## Status 07:45 (11 Dec 2026) - topology stage 2 complete and analysed
Run runs/joint/20261210-164644-topo-stage2: all 815 jobs; analysis runs/joint/topo-stage2-analysis/{rows.json,table.txt};
write-up Paper 4 design doc section 12. Stage 1 replicates (rounds 0-15: mean |diff| 0.017, corr 0.987). Given 30
rounds, 4-link-per-agent networks succeed (0.47-0.77, right majorities 46-88%); ring fails (0.11); hub halves outcome
at equal links; broadcast > targeted in every non-complete 16-agent network; redundancy strongest lever; 32 agents
with 40 candidates mostly at chance by round 30 (still rising). Candidate real checks in section 12.5.

## PAUSE POINT (11 Dec 2026) - where everything stands
Papers (Claude Docs; PDFs in paper/ dated 20261211 unless noted):
 - Paper 1 v6, model + hidden-profile validation: unchanged (paper/learning_swarms_model_v6_20261206.pdf).
 - Paper 2 v3, topology on hidden profiles (paper/paper2_topology_hidden_profiles_v3_20261209.pdf).
 - Paper 3 draft, joint reasoning (doc https://claude.ai/artifact/EGiBmLrLnHJtMTr9tYMyc2; doc name still says
   "Paper 1 v7" but the content is Paper 3): real swarms, extended model jx-5, registered test 1 (C2-C5 pass,
   C1 0.104 in bc-complete; post-test knowledge check in C.7).
 - Paper 4 draft, topology on joint reasoning (doc https://claude.ai/artifact/KWMoitDMqs7CbKLw4b9YfS): stages 1+2.
 - Records: joint spec (section 13 = after test 1), Paper 4 design + results record (sections 11-12), joint design.
Code: model jx-5 (working); jx-5g (news gate) recorded, not adopted. Joint tests pass; reduction check passes;
 pytest.ini (collect tests/ only) and tests/conftest.py (restore prompt version per test) fix the full-suite run.
Open items when resuming:
 1. Choose and register real checks from Paper 4 section 6.3 (hub vs random, second copy on sparse 8-agent,
    16-agent random 4-regular for 30 rounds).
 2. The model's round-1 flaw in fully connected broadcast (agents forward received records instead of own pieces).
 3. Optional: rename the Paper 3 doc (still titled "Paper 1 v7 (draft)..." in the doc list).
