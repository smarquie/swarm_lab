# Learning swarms: code for the specification

This package implements the specification *Learning Swarms: Specification of the Theoretical Model, the LLM
Protocol and Their Joint Fit* (paper/learning_swarms_spec.pdf): Model A (the game), Model B (the LLM protocol),
estimation from single agents (Stages 0 to 2), and validation on real swarms (section 9). It sits beside the earlier
code and changes none of it.

| File | Specification | What it does |
| --- | --- | --- |
| `swarm_lab/learning/problems.py` | 1, 6.2 | hidden-profile generator; H1, H2 (eliminating form), H3 checked by computation |
| `swarm_lab/learning/model.py` | 2-4 | belief by Lemma 1, utility, logit choice over (answer, citations), Dirichlet report |
| `swarm_lab/learning/swarm.py` | 2.4, 5.1, 6.4 | the swarm engine shared by Model A and Model B: records, views, protocol enforcement, outcomes |
| `swarm_lab/learning/protocol.py` | 6.3, 6.5 | prompts (neutral instruction, three display arms), JSON replies, LLM agent, dry-run agent |
| `swarm_lab/learning/planted.py` | 8.1-8.3 | Stage 0, 1 and 2 trial designs (Stage 2 coherence rules enforced) |
| `swarm_lab/learning/fit.py` | 8.4 | exact likelihood with analytic gradient, MLE, bootstrap by problem, test of R, functional-form checks, the omega rule |
| `swarm_lab/learning/benchmark.py` | 3.7 | the ideal testimony weight beta_T* |
| `swarm_lab/learning/validate.py` | 9 | registration, 200 simulations per problem, rivals, the four decision rules, the overall verdict |
| `swarm_lab/learning/runner.py` | 6 | running Model B: single-agent trials and swarms, resumable JSONL |
| `scripts/learning.py` | | one command line for every step |
| `scripts/learning_size.py` | | how often the true model passes a cell (size of the decision rules) |
| `tests/test_learning.py` | | Annex A traces, Lemmas 1 and 3, Lemma 4 / Proposition 1, Propositions 2 and 3, generator, protocol, gradient, parameter recovery, registration |
| `learning.yaml` | | agents, temperature 0.7, sample sizes, seeds, cells |

## Commands, in order

Run from the repository root in the PyCharm terminal (the project's `.venv`). Steps marked **paid** call the APIs.
Every paid step is resumable: if it stops (a provider error, an exhausted balance), run the same command again with
`--resume <its run folder>` and only the missing calls are made.

```
python -m pytest -q tests/test_learning.py           # 18 tests, about 10 s
python scripts/learning.py dryrun                    # every step below, simulated, at no cost (about 2 min)

python scripts/learning.py make                      # all designs, fixed seeds, written once to data/learning/
python scripts/learning.py cost                      # calls and estimated USD per step

python scripts/learning.py trials --stage 0          # paid. Stage 0
python scripts/learning.py stage0 --run runs/learning/<stage0 folder>
python scripts/learning.py trials --stage 1          # paid. Stage 1, 300 trials per type
python scripts/learning.py trials --stage 2          # paid. Stage 2, 1,200 trials per type
python scripts/learning.py fit --stage0 <folder> --stage1 <folder> --stage2 <folder>

python scripts/learning.py swarms --set training     # paid. coverage only
python scripts/learning.py coverage --run runs/learning/<training folder>

python scripts/learning.py register --params runs/learning/<fit folder>/params.json --name v1
python scripts/learning.py swarms --set validation   # paid. all eleven cells (or --cells name,name)
python scripts/learning.py validate --registration runs/learning/registrations/v1.json --swarms <folder> [<folder> ...]
```

`--limit N` on `trials` or `swarms` runs a small pilot first. `--types deepseek` restricts trials to one model.
`register` hashes the package, `learning.yaml`, the parameter file and the validation design, and refuses to write
over an existing registration; `validate` refuses to run if any hashed file has changed, and never overwrites
results.

## Choices made in the code that the specification leaves open

1. **Clues.** Witness clues are binary attributes ("has a beard") with a stated reliability r, so lambda is r or
   1 - r; reliabilities are distinct, so the candidates are strictly ordered when there are at least log2(K)
   witnesses. Each elimination clue names the candidate(s) it rules out. One elimination clue per rival of x\*,
   split among `depth` holders; since x\* is strictly last under the witnesses, the depth is exactly the number of
   holders. Stage 1 varies the number of witnesses from 1 to 3; with one witness rivals can tie, so Stage 1 clue
   banks are only required to be eliminating.
2. **Unreadable replies.** One retry with a short correction. A trial still unreadable is dropped from estimation;
   in a swarm the agent repeats its previous message (flagged `filled` in the log).
3. **Citations.** Only elimination clues in the record count (shared witness clues are in everyone's record, so
   citing one changes nothing). Invalid identifiers are dropped and counted.
4. **Rivals.** They use what agents see: in the evidence-only arm, plurality and most-confident have no visible
   answers and reduce to staying. Most-confident carries the source's confidence forward.

## Five findings from building and dry-running the code that bear on the specification

Decided on 27 November 2026, before any paid run: finding 1, the specified check is reported with the
model-consistent one and no automatic fallback; finding 4, the extended Stage 2 levels are adopted
(`learning.yaml`); finding 5, rule 3 uses 95% predictive intervals (`validation.rule3_interval`).
After the first fit (27 November 2026): the citation cost is split into k^O (own clues) and k^R (relayed clues),
ten parameters per type. The LLMs cite 1 to 3 clues per turn whether or not anyone disagrees, mostly their own;
Qwen almost never relays. The single cost could not represent this, and relaying is what moves a clue beyond one
edge. Stage 0 check 3 now falls back to answer frequencies only if it also fails against the logit of the mean
report.

1. **Stage 0 check 3 rejects agents that follow Model A exactly.** Under Model A the answer follows
   softmax(eta x belief), not the belief, so answer frequencies are sharper than mean reports. In the dry run, with
   agents that obey Model A by construction, three of four types fail the 0.15 threshold (0.147 to 0.162). The code
   reports the specified check and a model-consistent one (frequencies against softmax(eta x mean report), with one
   eta per type, plus how often the modal answer is the top report). The fallback to "beliefs from frequencies" is
   applied only with `fit --report-fallback`.
2. **The Dirichlet report needs care at the floor.** Read literally, a report entry at the floor (0.005) of a tiny
   component makes tau look about 1.5 to 2 times larger than it is. The likelihood therefore merges the candidates
   the belief puts below 0.05 into one block (exact, by the aggregation property of the Dirichlet), treats a block
   reported entirely at the floor as censored, and uses a smooth floor so that the gradient exists. With this, all
   nine parameters are recovered (dry run: within a few percent for belief and report parameters, within about 15%
   for the choice parameters).
3. **beta_T\* is about 0 in the main design.** At round 1, what an ideal agent learns from a neighbour's message is
   mostly which candidates that neighbour has eliminated (moving off the decoy reveals a clue against it), and the
   message likelihood of section 3.3, which can only raise the stated answer, cannot represent that. The best weight
   in that family is then 0 (mean KL 0.99 at 0, 1.44 at 1). The ratio beta_T / beta_T\* is not reported; beta_T is
   reported in absolute terms with the KL curve.
4. **The planted ranges are predicted to fail the coverage check.** In dry-run swarms about half of all displays at
   rounds 1 to 8 show a neighbour who changed answer twice or more, and about 15% hold more than three relayed
   clues, both outside the Stage 2 levels. The rule of section 8.5 would then extend Stage 2 after the training
   swarms. `learning.yaml` has the extension ready (rounds 1-5, up to 5 relayed clues, a "changed twice" history);
   adopting it now, before any paid run, avoids paying for Stage 2 twice.
5. **The decision rules reject a correct model about a quarter of the time.** `scripts/learning_size.py` simulates
   real swarms from Model A with known parameters and validates Model A with those same parameters (12 replications
   of 60 problems per cell). A correct model passed core-ring5-full 10 times in 12, core-mixed6-full 11, core-ring5-
   evidence 12 and star5-full 9. Rules 1, 2 and 4 always passed; every failure came from rule 3, which requires
   three discovery rates to fall inside 90% intervals at once. With a pass rate near 0.87 per cell, the overall rule
   (5 of 6 core cells and 4 of 5 new cells) validates a correct model only about 70% of the time. Widening rule 3 to
   95% intervals, or requiring each rate inside its interval in most cells rather than every cell, would fix this;
   it has to be decided before registration. (Rule 4 compares the predicted *report* of x\*, floor and noise
   included, with the observed report; comparing the latent belief instead failed in the dry run.)

After the training swarms (27 November 2026): 10.5% of real displays fell outside Stage 2 (limit 10%), and over
half showed a neighbour at 100% confidence, a level Stage 2 never planted. A supplement, Stage 2b (400 trials per
type: confidences 20% to 100%, a neighbour who changed answer three times, testimony at 100% against an elimination
clue), is fitted together with Stage 2 (`fit --stage2b`).

## Version 2 (27 November 2026, after the first validation failed)

The first registered model (v1) failed validation: 0 of 6 core cells and 1 of 5 new-setup cells. The record is in
`runs/learning/validation-v1.json` and in Annex B of the specification. Version 2 changes the model in three ways,
each resting on single-agent data or training swarms, not on the validation swarms:

- **A prior** (`lam`, `sigma`): a leaning towards candidates listed early, shared by agents of a type, and each
  agent's persistent reading of a problem, drawn once per agent and problem and kept for every round.
- **Two layers of report noise** (`tau_call`, `sigma`): call-to-call noise measured from the Stage 0 repeated calls;
  the rest of the report's departure from the belief formula is persistent, not redrawn at every round.
- **Consistency terms in the utility** (`h`, `c`): a value for citing again the clues cited in one's own last
  message, and for stating again one's last answer. Measured in Stage 2c, where the agent's own earlier messages vary.

A diagnostic fit adds "this candidate is the truth" to the belief; it is reported (`truth_tilt_diagnostic` in
`fit_report.json`) and never used in simulation.

Commands for v2, in order:

```
python scripts/learning.py make                       # adds stage2c, dev and validation2; existing designs kept
python scripts/learning.py trials --stage 2c          # paid, about $3
python scripts/learning.py swarms --set dev           # paid, about $5: 60 development swarms
python scripts/learning.py fit --stage0 <s0> --stage1 <s1> --stage2 <s2> --stage2b <s2b> --stage2c <s2c>
python scripts/learning.py devcheck --params <fit>/params.json --swarms <dev run> <training run>
python scripts/learning.py register --params <fit>/params.json --name v2
python scripts/learning.py swarms --set validation2   # paid, about $56: fresh problems
python scripts/learning.py validate --registration runs/learning/registrations/v2.json --swarms <run> [<run>]
```

## Things to check on the first real calls

- Run `trials --stage 1 --limit 5 --types <model>` for each model and read `raw` in the output: the reply should be
  one JSON object with a probability per candidate.
- Kimi runs at its fixed 0.6 (from config.yaml); this is recorded in every call of the ledger.
- `learning.yaml` sets `budget_usd` per command; the ledger stops before exceeding it.
