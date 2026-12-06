# Learning Swarms: A Game-Theoretic Model of LLM Agents, Fitted on Single Agents and Tested on Real Swarms

Serge Marquie · 6 December 2026

**Abstract.** This paper specifies a model of an LLM agent as a player in a repeated game on a network, fits it on single agents only, and tests it on real swarms of LLM agents that it was never fitted on. The task is a hidden-profile puzzle: the evidence that identifies the right answer is split among agents, and each agent alone is drawn to a wrong one. Each agent holds a Bayesian belief built from its evidence, its neighbours' stated positions and its own earlier messages, and at each round chooses an answer and a piece of evidence to send by a logit rule over a utility that charges disagreement it cannot explain. Ten parameters per LLM are estimated from about 4,000 single-agent replies each; one more, shared by all LLMs, sets how the pull of neighbours grows with their number. Measured directly, that pull rises over the first three or four neighbours and then levels off: fifteen neighbours pull two to three times as hard as one. With this saturating influence the model predicts the round-by-round accuracy of real swarms of 5 to 10 agents better than the same model with influence that adds up over neighbours, and predicts which real 16-agent swarms end on a wrong majority two to three times better. In a test registered before 300 fresh real swarms were run, it passed every rule set for swarms of 5 to 10 agents and for homogeneous swarms of 16. It failed, as stated in advance, on mixed swarms of 16, where a single agent holding the decisive evidence, almost always a GPT agent, sometimes never sends it. Real swarms also gain less from full connection than the model predicts.

## 0. Purpose, requirements and overview

The paper specifies two systems that must match each other: a theoretical model of a swarm, called Model A, and a real swarm of LLM agents, called Model B. Model A is fitted to single LLM agents, validated on real swarms it was not fitted on, and then used to study which swarm designs let agents reach answers that none of them could reach alone. A companion paper uses it to study how the shape of the communication network governs the spread of evidence and the formation of consensus.

**What the model must avoid.** A model of a swarm can make discovery impossible by construction. If correctness enters an agent's utility directly, the model is pulled towards the truth rather than finding it. If an agent's knowledge is a fixed type, nothing it hears can change what it knows. If the task leaves nothing to combine, interaction can only select among answers agents already hold: such a model represents selection, not learning. The specification therefore meets seven requirements.

- **R0, a game.** Every action of every agent at every round maximises that agent's own utility given what it believes. What an agent knows is the result of other agents' actions: what they stated and what they sent.
- **R1, truth only through information.** The true answer appears in no utility and no choice rule. It shapes only which pieces of evidence exist and who holds them, and is used afterwards to score outcomes.
- **R2, Bayesian beliefs that accumulate.** Each agent's belief is updated from its previous belief with what is new at each round, so nothing learned is lost, and a belief can move to an answer no agent stated.
- **R3, informational and normative influence kept apart.** Others' answers and evidence change what an agent believes; a dislike of disagreements it cannot explain changes what it states, whatever it believes. They are separate terms with separate parameters.
- **R4, every parameter observable.** Each parameter corresponds to a quantity measured on LLM agents.
- **R5, measured on single agents.** Every parameter is estimated from single agents shown planted or replayed situations. Swarm outcomes are used only to validate.
- **R6, validated out of sample.** Model A must predict real swarms on networks, sizes and problems it was never fitted on, under rules registered before the swarms are run.

**Conventions.** Displayed formulas are typeset. In running text a subscript is written with an underscore and a superscript with a caret: p\_i^t(x) is agent i's belief in answer x at round t. Every symbol is defined where it first appears.

**Organisation.** Section 1 defines the task. Sections 2 to 5 define Model A as a game: players and actions (2), beliefs (3), payoffs and choice (4) and the swarm it generates, with formal results on discovery (5). Section 6 defines Model B, section 7 maps every parameter to what measures it, section 8 gives estimation, section 9 validation on real swarms, and section 10 the limits. Annex A records findings made while the model was developed, and Annex B gives a behavioural profile of each of the four LLMs.

In one sentence: each round, an agent updates its belief by Bayes' rule with its own likelihoods, scaled for how many neighbours it hears; it then states the answer and sends the record that maximise its utility at that round, in which each neighbour's different answer that it cannot rule out costs it something; what it sends becomes part of its neighbours' evidence at the next round.

## 1. The task: hidden-profile problems

The task is chosen so that the right answer requires combining evidence held by different agents. Each problem has a short list of candidate answers and a bank of clues; the clues are split among agents so that each agent alone is drawn to a wrong candidate, while all clues together identify the right one. This is the hidden-profile design of group-decision research (Stasser and Titus, 1985), adapted to LLM agents.

### 1.1 Candidates and the truth

A problem has a finite set of candidates $\mathcal{X}$ = {1, …, K}, with K = 6 or 7. Every agent sees the full list. The true answer x\* is one element of $\mathcal{X}$, drawn uniformly. Problems are set in an invented world with invented names, so that no LLM can know x\* from training.

A closed list makes a belief a vector of K numbers that can be elicited and compared, and removes the problem of deciding when two free-text answers mean the same thing. It also fixes what discovery means: not inventing a candidate, but reaching one that no agent's own evidence favoured (section 5.3).

### 1.2 Clues and what they say

Each clue c is a true statement in the invented world, with a random four-character identifier. Its evidential content is a likelihood vector λ\_c, where λ\_c(x) is the probability that clue c would hold if the true answer were x:

$$
\lambda_c(x) = \Pr\big(c \text{ holds} \mid x^\star = x\big), \qquad x \in \mathcal{X}.
$$

Two kinds of clue are used.

- **Witness statements** (graded clues) shift weight without ruling anything out. “A witness who is right four times in five reports that the person responsible is tall” gives λ\_c(x) = 0.8 for tall candidates and 0.2 for the others. The witness can be mistaken.
- **Verified records** (elimination clues) rule candidates out: λ\_c(x) = 1 if x is consistent with the record and 0 if not. Each record here rules out exactly one candidate.

Because every clue is true, no clue can rule out x\*. Agents can be misled only by clues that are true but misleading: witness statements that happen to fit a wrong candidate better. Clues are built to be conditionally independent given x\*, so the ideal belief of someone holding a set of clues S is

$$
P(x \mid S) = \frac{\prod_{c \in S} \lambda_c(x)}{\sum_{y \in \mathcal{X}} \prod_{c \in S} \lambda_c(y)} .
$$

This is the yardstick against which agents are compared. It is never given to agents and never enters their utilities.

### 1.3 How clues are distributed

The swarm has N agents. Agent i receives a private set of clues S\_i. The witness statements are shared: every agent holds them. The verified records are private: there are K − 1 of them, one ruling out each wrong candidate, and each is dealt to two or three agents. Three quantities describe a problem: the private posterior P(· | S\_i) of each agent; the pooled posterior P(· | S), with S all clues in the swarm; and the decoy d, the candidate the witness statements favour most.

A problem is a valid hidden profile when three conditions hold, checked by computation before any agent sees it.

- **H1, each agent alone is misled.** For every agent, the candidate with the highest private posterior is not x\*.
- **H2, the pooled clues solve it.** The pooled posterior puts probability at least 0.95 on x\*.
- **H3, pooling is necessary.** No agent holds enough records to rule out every rival of x\*.

The witness statements favour wrong candidates in a fixed order: the decoy d first, then a second decoy d₂, and x\* last. An agent that holds the record ruling out d is drawn to the best of what its records leave standing, usually d₂; the others are drawn to d. Agents therefore start on at least two different wrong answers, and section 5 shows that this initial disagreement is what sets evidence moving.

The records are more than any agent can send in one message, so which record an agent sends is a real choice and a record has value.

### 1.4 What is measured on a problem

For a swarm run on a problem: the share of agents stating x\* at each round (accuracy); the share holding every record (informed); whether all agents state the same candidate (consensus), and whether it is x\*; and whether a discovery occurred in the sense of section 5.3.

## 2. Model A: the game

Model A is a repeated game of incomplete information on a network. Each agent privately holds some clues; at every round all agents simultaneously state an answer and send one clue; each agent then sees its neighbours' messages. An agent's information at any round is exactly its private clues plus the history of its neighbours' actions.

### 2.1 Players and network

The players are N agents on a fixed undirected graph G. N(i) is the set of neighbours of agent i and n\_i = |N(i)| its degree. Each agent runs one LLM; its **type** g(i) is that LLM. Every behavioural parameter carries the index g, so agents running the same LLM share parameters. Rounds are t = 0, 1, …, T.

### 2.2 Nature and private information

Nature draws x\* uniformly from $\mathcal{X}$. Common knowledge, because the protocol states it to every agent: the candidates; the witness statements and the fact that every agent holds them; the agent's own neighbours (as anonymous labels); and the rules. Each agent's records are its private information; it does not know which clues others hold, nor how many.

### 2.3 Actions

At each round t, every agent i chooses, simultaneously with the others,

$$
(a_i^t,\; c_i^t), \qquad a_i^t \in \mathcal{X}, \quad c_i^t \in \mathcal{R}_i^t ,
$$

an answer and one clue from its record $\mathcal{R}$\_i^t (section 2.4), from round 0 on. The clue may be a witness statement or a verified record. A clue is verifiable: neighbours are shown its exact text, and only a clue in the sender's record can be sent. The answer is cheap talk: nothing forces an agent to state the answer it believes most likely. Write C\_i^t = {c\_i^t} when a set notation is convenient.

Alongside its action each agent reports a probability vector p̂\_i^t over $\mathcal{X}$. The report is not an action: it enters no utility, and it is modelled as a noisy reading of the agent's belief (section 3.5). Neighbours see one number from it, the confidence κ\_i^t = p̂\_i^t(a\_i^t), rounded to 5%. The message of agent i at round t is m\_i^t = (a\_i^t, κ\_i^t, c\_i^t).

### 2.4 What an agent observes

After round t, agent i observes m\_j^t for every neighbour j. Its record at the start of round t is every clue it has seen:

$$
\mathcal{R}_i^t = \mathcal{G} \,\cup\, S_i \,\cup \bigcup_{s<t}\ \bigcup_{j \in N(i)} \{c_j^s\} ,
$$

with $\mathcal{G}$ the shared witness statements. The record never shrinks. The records new at round t, those first received at round t − 1, form $\mathcal{N}$\_i^t.

### 2.5 Solution concept

Each agent plays a **myopic quantal best response** to its current situation: at each round it chooses the action that maximises its utility at that round (section 4), given its belief at that round (section 3), with logit noise.

- **Myopic.** The agent maximises its utility at the current round only. It does not sum utilities over rounds and does not plan. The past enters only through its belief, its record and its own last message.
- **No anticipation.** The agent reacts to its neighbours' latest stated answers. It does not forecast what they will state at the current round.
- **Bounded Bayesian inference.** The agent updates its belief by Bayes' rule with parameterised likelihoods for clues and for neighbours' messages, rather than likelihoods derived from an equilibrium model of its neighbours. The parameters measure how far each LLM's inference departs from the ideal.

The resulting dynamics are the logit best-response dynamics of evolutionary game theory (Blume, 1993), with beliefs that update between rounds. What an agent believes comes from what others stated and sent, and what others stated and sent comes from their optimisation at the round before.

## 3. Model A: beliefs

Each agent's belief at round t is its belief at round t − 1, multiplied by the likelihood of what is new at round t and renormalised. Clues enter once, when first seen. Neighbours' stated positions enter as testimony, scaled by a factor that depends on how many neighbours the agent hears. The agent's own last message enters as self-testimony. Four parameters per type and one shared scale measure how each LLM's updating departs from an ideal Bayesian.

### 3.1 What a clue is worth

A clue enters the belief once, at the round it first appears in the agent's record. A clue already seen, for example one of the agent's own records sent back by a neighbour, adds nothing.

A witness statement c has likelihood λ\_c(x)^α\_g. With α = 1 the agent weighs it as the witness's stated reliability implies; α < 1 under-weighs it.

A verified record has likelihood 1 for a candidate it leaves standing and e^(−ω\_g) for the candidate it rules out. An ideal reasoner has ω = ∞. A finite ω means the agent does not fully apply the record. The same ω\_g applies to the agent's own records and to records received from neighbours.

### 3.2 What a neighbour's message is worth

A neighbour's answer and confidence tell the agent something about clues the neighbour holds but has not sent. The model reads neighbour j's message at round s as the distribution j appears to hold:

$$
q_j^s(x) = \begin{cases} \tilde\kappa_j^s & x = a_j^s \\[2pt] \dfrac{1 - \tilde\kappa_j^s}{K-1} & \text{otherwise} \end{cases} \qquad \tilde\kappa = \min\{\max\{\kappa, \tfrac1K + 0.01\},\ 0.99\}.
$$

The clipping keeps a stated 100% from becoming infinite evidence and a confidence below chance from counting against the answer. In log-odds, a message gives its answer an advantage over any other single candidate of $\ell$\_j^s = log\[κ̃\_j^s (K − 1)/(1 − κ̃\_j^s)\] > 0.

Three testimony terms enter the belief.

- **Repeated testimony, β\_g.** Each neighbour's stated position at each round enters with weight β\_g. A neighbour who holds the same answer for several rounds is counted once per round, so persistence is itself evidence. An ideal Bayesian would count only what is new in a message.
- **Testimony as a tie-break, also β\_g.** When the agent's own records leave at most two candidates standing, its neighbours' latest messages count once more: with two candidates left, what others say decides between them. The model uses one parameter for both: a separate tie-break weight improves single replies slightly but changes no prediction for swarms (Annex).
- **Self-testimony, β^M\_g.** The agent's own last message, which it is shown, is read like a neighbour's, with weight β^M\_g. An agent that has stated an answer at high confidence holds to it more than its clues and its neighbours justify.

### 3.3 Saturating influence

How much the pull of neighbours should grow with their number cannot be taken for granted. If each neighbour's testimony simply adds up, sixteen neighbours pull sixteen times as hard as one. Measured on single agents shown 1 to 15 neighbours (section 8.5), the pull of unanimous neighbours rises over the first three or four and then grows slowly: fifteen neighbours pull 1.9 to 2.8 times as hard as one. The model therefore scales every testimony term, and the disagreement count of the utility (section 4), by

$$
s(n) = \frac{1}{1 + (n - 1)/K_s}, \qquad K_s = 5 ,
$$

where n is the number of neighbours whose messages the agent sees. One neighbour has s = 1; the total pull of n agreeing neighbours, n s(n), rises nearly in proportion for a few neighbours and approaches K\_s for many. K\_s is one number shared by all LLMs, chosen by likelihood on all single-agent data (section 8.5).

### 3.4 The belief in closed form

With G(x) = Σ\_c log λ\_c(x) over the witness statements, n\_i^t(x) the number of records in $\mathcal{R}$\_i^t that rule x out, S\_i^t the candidates that those records leave standing, and q\_i^{t−1} the agent's own last message read as above,

$$
\log p_i^t(x) = \alpha_g G(x) - \omega_g\, n_i^t(x) + s(n_i)\,\beta_g \Big[\sum_{j \in N(i)} \sum_{s<t} \log q_j^s(x) + \mathbf{1}\{|S_i^t| \le 2\} \sum_{j \in N(i)} \log q_j^{t-1}(x)\Big] + \beta^M_g \log q_i^{t-1}(x) + \varepsilon_i(x) - \log Z_i^t .
$$

Z normalises; q^{−1} is uniform, so at round 0 only the clue terms act. This is the closed form of Bayes' rule applied round by round with the agent's own likelihoods: each round multiplies the previous belief by the likelihood of the clues first seen at that round, by the testimony of the neighbours' new messages, and replaces the previous self-testimony and tie-break terms by their current value. Nothing learned is dropped.

**The persistent reading ε\_i.** An LLM does not come to a problem as a blank slate. ε\_i(x) \~ N(0, σ\_g²), independently over candidates, is drawn once per type and problem and kept at every round: agents running the same LLM and shown the same clues read them the same way. It represents the consistent ways in which an LLM reads a set of clues that are not explained by their stated likelihoods. The truth does not enter it.

**Lemma 1 (log-odds are linear in the parameters).** For candidates x and y, with Δ the difference between x and y and δ\_j^s = 1{a\_j^s = x} − 1{a\_j^s = y},

$$
\log \frac{p_i^t(x)}{p_i^t(y)} = \alpha_g \Delta G - \omega_g \Delta n_i^t + s(n_i)\,\beta_g \Big[\sum_{j} \sum_{s<t} \ell_j^s \delta_j^s + \mathbf{1}\{|S_i^t| \le 2\} \sum_j \ell_j^{t-1}\delta_j^{t-1}\Big] + \beta^M_g\, \ell_i^{t-1} \delta_i^{t-1} + \Delta \varepsilon_i .
$$

*Proof.* Subtract the closed form at y from that at x; Z cancels; for each message, log q\_j^s(x) − log q\_j^s(y) equals $\ell$\_j^s, −$\ell$\_j^s or 0 as a\_j^s is x, y or neither. $\square$

Lemma 1 is the estimating equation of section 8: given a reported belief, each belief parameter is a coefficient on a quantity the experimenter controls or records.

**Lemma 2 (messages cannot rank the candidates nobody stated).** If no neighbour stated x or y at any round before t, and the agent's own last message stated neither, then log\[p\_i^t(x)/p\_i^t(y)\] = α\_g ΔG − ω\_g Δn\_i^t + Δε\_i.

*Proof.* Every δ in Lemma 1 is zero. $\square$

How an agent ranks candidates nobody around it has stated is decided by its clues and its reading alone. Testimony can raise stated candidates against unstated ones, never one unstated candidate against another.

### 3.5 The probability report

The report is a noisy reading of the belief. Entries are floored at 0.005 and renormalised, and

$$
\hat p_i^t \sim \mathrm{Dirichlet}\big(\tau_g\, p_i^t\big), \qquad \mathbb{E}\big[\hat p_i^t\big] = p_i^t .
$$

Since neighbours react to the stated confidence, a simulated swarm draws each report and neighbours read the drawn value. The belief itself is never reset to the report.

A report departs from the belief formula for two reasons, which behave differently in a swarm. Noise from call to call (the same agent shown the same display twice writes slightly different numbers) is drawn afresh at each round, with precision τ^call\_g measured directly by repeated calls (Stage 0). The persistent reading ε\_i is the same at every round. In estimation the two cannot be separated trial by trial, since each trial is a separate problem, and one precision τ\_g absorbs both; σ\_g is then the value at which reports simulated with both layers reproduce the observed dispersion (section 8.4). Simulated reports are written on a 0.05 grid, as the LLMs write theirs.

**Report and choice.** Under rule R the report and the action are drawn independently given the belief. Under rule R′ the choice is made from the realised report: p̂ replaces p in the first term of the utility. An LLM writes its probabilities and its answer in one reply and may rationalise one with the other, which R′ represents. Which rule applies is decided per type on Stage 1 data (section 8.4): R′ for DeepSeek, GLM and GPT; R for Qwen.

### 3.6 Ideal values and the hidden-profile bias

An ideal Bayesian has α = 1, ω = ∞, β = 0 (a repeated message adds nothing new), β^M = 0 (its last message only repeats what its belief contains), σ = 0 and τ = ∞. The hidden-profile bias of human groups, too much weight on shared evidence and too little on private evidence, would show here as α large relative to ω. The LLMs show the opposite: α is 0.02 to 0.41, well below its ideal, while a record moves the log-odds by 4 to 9 (section 8.6). They under-weigh the misleading shared witnesses, and weigh a verified record heavily but not absolutely.

## 4. Model A: payoffs and choice

At each round an agent chooses the answer and the clue that maximise one utility: its own probability that the answer is right; minus a cost for each neighbour whose different answer it leaves unexplained, weighted by that neighbour's confidence and scaled by s(n); minus a cost (or plus a value) for sending a verified record rather than a witness statement; plus a value for keeping its own last answer and clue; plus a value for passing on a record that has just arrived. The utility contains no true answer and no sum over rounds.

### 4.1 The utility at a round

Fix agent i and round t ≥ 1. Its situation gives its belief p\_i^t, its record $\mathcal{R}$\_i^t, its neighbours' latest answers b\_j = a\_j^{t−1} with stated confidences κ\_j, and its own last message (a\_i^{t−1}, c\_i^{t−1}). For a clue c, ref(c) is the candidate it rules out (empty for a witness statement). The utility of answer a with clue c is

$$
u_i^t(a, c) = p_i^t(a) - s(n_i)\, D_g \sum_{j \in N(i)} \kappa_j\, \mathbf{1}\{b_j \ne a,\ b_j \notin \mathrm{ref}(c)\} - k_g\, r(c) + c_g\big(\mathbf{1}\{c = c_i^{t-1}\} + \mathbf{1}\{a = a_i^{t-1}\}\big) + k^N_g\, \mathbf{1}\{c \in \mathcal{N}_i^t\} ,
$$

with r(c) = 1 if c is a verified record and 0 if it is a witness statement. The five terms, each with its reason:

**p\_i^t(a), being right.** The agent values each answer by its own probability that it is correct: the expected value of a payoff of 1 for a correct answer and 0 otherwise, under its belief. The true answer never appears.

**s(n) D\_g Σ κ\_j · (unexplained disagreement).** For each neighbour whose answer differs from a, the agent pays D\_g times that neighbour's confidence, unless the clue it sends rules the neighbour's answer out. Three choices are built in. Only the current clue counts as a refutation: a refutation sent earlier was made against an earlier situation. The cost is weighted by the neighbour's confidence, not by the agent's own belief in the neighbour's answer, so disagreeing with a confident neighbour without a reason is costly even when the agent is sure the neighbour is wrong; this keeps the incentive to send a refuting record alive exactly when the agent holds one. And the count is scaled by the same s(n) as testimony (section 3.3): the pressure of many disagreeing neighbours, like their pull, grows less than in proportion to their number.

**k\_g r(c), the price of a record.** Sending a verified record, own or received, costs k\_g relative to repeating a shared witness statement. It may be negative: an agent may prefer sending records for their own sake. Own and received records share one k\_g; separate values were indistinguishable in swarms (Annex).

**c\_g, persistence.** The agent values sending again the clue it sent last time, and stating again the answer it stated last time, by the same c\_g. Its last message is part of what it is shown, so this is a reaction to its display, not a weight on past payoffs.

**k^N\_g, news.** A record that arrived at the last round is worth k^N\_g to pass on. Agents pass on a record that has just arrived far more often than one that has sat in their record for a round or more.

Utility is measured in units of probability of being right: D\_g is how many units of that probability one unexplained disagreement with a fully confident single neighbour is worth.

**Agents differ by the LLM they run.** The utility has the same form for every agent, with the parameters of its type. A swarm of mixed types is a game between players with different utilities. What the model does not contain is an agent treating a neighbour differently by the neighbour's LLM: the protocol hides model identities, so an agent cannot know them.

**Why the choice of clue is in the utility.** Sending a clue is an action. A rule such as “send the clue that supports your answer” would be behaviour imposed from outside rather than derived from optimisation, against R0. A clue with no consequence in the utility would leave the agent indifferent among clues, and the model would say nothing about which evidence travels. Here a clue matters within the round because it changes how the agent's answer stands against its neighbours' answers: a disagreement with a refuting record on the table costs nothing. Since the agent is myopic, this within-round effect is the only motive a clue can have. The motive is self-interested, as the game requires: the agent shares evidence not to help its neighbours but because an unexplained disagreement costs it something.

### 4.2 The choice rule

The feasible set at round t is every pair (a, c) with a a candidate and c a clue in the record. The agent chooses

$$
\Pr\big((a_i^t, c_i^t) = (a, c)\big) = \frac{\exp\big(\eta_g\, u_i^t(a, c)\big)}{\sum_{(a', c')} \exp\big(\eta_g\, u_i^t(a', c')\big)} ,
$$

the logit (quantal) response: the agent maximises η\_g u + ε with ε an independent Gumbel draw per option (McFadden, 1974). As η → ∞ it best-responds. The feasible set has at most a few hundred elements, so the probabilities are computed exactly. The noise is fresh at every round; persistence enters only through c\_g and β^M\_g.

**Round 0.** An agent is alone with its own clues and nobody has stated anything. With probability q0\_g it names a top candidate of its belief (ties at random); otherwise it chooses among the other answers in proportion to the logit probabilities. q0\_g is measured directly as the share of type g's Stage 1 replies that name a top candidate of the fitted belief. Its clue is then chosen by the utility given that answer.

### 4.3 Best responses

Take η\_g → ∞ and c\_g = k^N\_g = 0. For an answer a, let w(b) = Σ\_{j: b\_j = b} κ\_j be the total confidence behind a different answer b.

**Lemma 3 (what an agent sends).** Given answer a: if the agent's record holds records ruling out some disagreeing answers, the best record rules out the answer b with the largest w(b) among them. It is sent if s(n) D\_g w(b) > k\_g; otherwise the agent sends a witness statement when k\_g > 0, and any record when k\_g ≤ 0.

*Proof.* Given a, the utility of c is a constant plus s(n) D\_g w(ref(c)) − k\_g r(c), where w(ref(c)) = 0 if c refutes no disagreeing answer. $\square$

Sending is driven by disagreement: a record is worth its price only when it refutes an answer a neighbour holds against the sender.

**Proposition 1 (when an agent stands against its neighbours).** Suppose every neighbour of i stated the same answer b at round t − 1, with total confidence W = Σ\_j κ\_j, and let a ≠ b. Agent i prefers a to b if and only if

$$
p_i^t(a) - p_i^t(b) > \begin{cases} \min\{\, s(n_i)\, D_g\, W,\ \max\{k_g, 0\} \,\} & \text{if its record holds a record ruling out } b, \\ s(n_i)\, D_g\, W & \text{otherwise.} \end{cases}
$$

*Proof.* Stating b creates no disagreement; its best utility is p(b) − min{k, 0}. Stating a disagrees with every neighbour; its best utility is p(a) − k with a refuting record, or p(a) − s D W − min{k, 0} without. Compare. $\square$

Proposition 1 separates the two forms of influence. Informational influence acts on the belief: neighbours' confident answers have already raised p(b) through β\_g. Normative influence is the threshold on the right: to stand alone without a reason, the agent's belief in a must exceed its belief in b by s(n) D W. With n neighbours at confidence κ, W = nκ and the threshold is n s(n) D κ, which rises nearly in proportion for a few neighbours and approaches K\_s D κ for many. A refuting record removes almost all of the threshold. A large neighbourhood therefore presses harder than a small one, but not without bound.

## 5. Model A: the swarm and discovery

The swarm is a Markov chain driven by the agents' choices. This section adds no behaviour: it composes the agents of sections 3 and 4 on the network and proves what follows. Under best responses, five results describe the swarm. Unanimity is absorbing when records are costly to send (Proposition 2). Without received records the truth is never found (Proposition 3). With perfect learners a refutable wrong answer is pushed back one edge per round (Proposition 4). A swarm can stop only where disagreements are unrefutable or crowded out (Proposition 5). And saturation bounds the pressure a large neighbourhood can exert (Proposition 6).

### 5.1 The swarm as a Markov chain

The state at the end of round t is X^t = (p\_i^t, $\mathcal{R}$\_i^{t+1}, m\_i^t, m\_i^{t−1})\_{i = 1..N}, with the persistent readings ε drawn once per problem. Round t + 1 proceeds, independently across agents given X^t: **update** the belief from the new records and the neighbours' new messages (deterministic); **choose** (a, c) by the logit rule; **report** p̂ from the Dirichlet, the confidence being read from it and rounded to 5%. The transition depends only on X^t, so the swarm is a time-homogeneous Markov chain. Its law over rounds 0 to T is obtained by simulation.

### 5.2 Outcomes and discovery

At each round: accuracy A^t, the share of agents stating x\*; the share informed, holding every record; consensus and correct consensus; and the stated set $\mathcal{A}$^t = {a\_1^t, …, a\_N^t}.

**Definition 1.** A run exhibits *discovery* if x\* ∉ $\mathcal{A}$^0 and x\* ∈ $\mathcal{A}$^t for some t ≥ 1; *collective discovery* if in addition a strict majority states x\* at round T; *complete discovery* if every agent states x\* at round T.

Only what interaction produced counts. In a valid hidden profile with decisive agents x\* ∉ $\mathcal{A}$^0 by H1, so every run that ends on x\* is a discovery.

### 5.3 Assumptions

- **B1, decisive agents:** η\_g → ∞ and q0\_g = 1 for every type.
- **B2, signs:** α, β, β^M, D ≥ 0; c = k^N = 0.
- **B3, strict H1:** every agent's round-0 belief has a unique maximiser, and it is not x\*.
- **B4, perfect elimination:** ω = ∞; every stated confidence is at least κ\_low > 0; and 0 < k < min{s(n) D κ\_low, 1/(K − 1)} for every agent.

### 5.4 Unanimity

**Proposition 2.** Assume B1, B2 and k\_g > 0 for every type. If every agent states the same answer b at round 0, every agent states b at every round and sends only witness statements.

*Proof.* By induction. If all agents stated b at every earlier round and sent only witness statements, no agent has received a record, so by the closed form of section 3.4 the log-odds of b over any x equal their round-0 value, positive by B1, plus testimony and self-testimony terms that are non-negative and favour b. So b maximises the belief. Stating b creates no disagreement; by Lemma 3 the agent then sends a witness statement, since a record costs k > 0 and refutes nothing. $\square$

With records costly, evidence moves only when agents disagree, and a swarm that starts unanimous on a wrong answer stays there whatever its agents hold. When k\_g ≤ 0, agents send records even without disagreement, and a unanimous wrong swarm can still be broken by a record ruling out its answer. Three of the four LLMs have k\_g < 0 (section 8.6), and real swarms of Qwen agents that reach a unanimous wrong answer do recover from it (section 9).

### 5.5 No discovery without received records

**Proposition 3.** Assume B1 to B3. If no agent ever sends a record, or received records carry no weight in beliefs, no agent ever states x\*.

*Proof.* Let b\_i be agent i's round-0 answer, b\_i ≠ x\* by B3. Suppose nobody stated x\* before t. By Lemma 1 the log-odds of b\_i over x\* are the round-0 log-odds, which are positive, plus message terms with δ\_j^s = 1{a\_j^s = b\_i} ≥ 0, since nobody stated x\*. So p\_i^t(b\_i) > p\_i^t(x\*). And every neighbour disagrees with x\* while only some disagree with b\_i, with the same refutations available, so the disagreement cost of x\* is at least that of b\_i. Hence x\* is never a best response. $\square$

Testimony and normative pressure move a swarm among answers that agents already state; only records that travel can bring it to an answer nobody stated.

### 5.6 The refutation front

**Proposition 4.** Assume B1, B2 and B4. Suppose that at round t ≥ 1 agent i's record holds a record ruling out b, that a neighbour j stated b at round t − 1, and that b carries the largest total confidence among the different answers of i's neighbours that i's records can refute. Then agent i does not state b at round t and sends a record ruling out b; and agent j never states b from round t + 1 on.

*Proof.* With ω = ∞, p\_i^t(b) = 0, so the best candidate a\* has p\_i^t(a\*) ≥ 1/(K − 1). Stating a\* with the record against b gives utility at least p(a\*) − k minus the cost of other unrefuted disagreements; stating b gives at most p(b) = 0 minus at least the same costs, since neighbours stating a\* disagree with b. As k < 1/(K − 1), b is not chosen. Given an answer other than b, Lemma 3 and the hypothesis on b select the record against b, which is worth s(n) D w(b) ≥ s(n) D κ\_low > k. Agent j receives it at round t + 1, after which p\_j(b) = 0 at every round, and the first argument applied to j shows it never states b again. $\square$

**Corollary (one edge per round).** Along a path from i through agents that state b until they receive the record against it, and on which b is each agent's heaviest refutable disagreement, the record reaches the s-th agent by round t + s, and that agent states b at no round after.

A refutable wrong answer is pushed back through a region that holds it at one edge per round, and the record that refutes it travels with the front. Every wrong candidate is refutable in a valid problem; x\* never is.

### 5.7 Where a swarm can stop

**Proposition 5.** Assume B1, B2 and B4. If the profile of answers and clues is the same at every round from t − 1 on, then on every edge (i, j) with a\_i^t ≠ a\_j^t, either neither agent's record rules out the other's answer, or the record the agent sends rules out another neighbour's answer carrying at least as much confidence.

*Proof.* If i's record rules out b = a\_j^t and b is i's heaviest refutable disagreement, Proposition 4 makes j abandon b at round t + 1, contradicting stationarity. $\square$

Three things can therefore stop a swarm short of the truth. An **unrefutable disagreement**: the records that would settle it sit with agents not on that edge. **Crowding out**: an agent with several refutable disagreements can send one record per round, and sends the one against the heaviest. And **normative pressure** on an agent holding x\*: x\* can never be refuted, and an agent that states it against its neighbours, without a record against their answer, needs a belief margin above s(n) D W (Proposition 1).

### 5.8 Saturation bounds the pressure of a crowd

**Proposition 6.** Consider an agent whose n neighbours all state b ≠ x\* at confidence κ, and whose record holds no record ruling out b. Under saturating influence the testimony advantage of b over any candidate in its belief is at most K\_s β $\ell$ per round of history, and the normative threshold for stating x\* is at most K\_s D κ, whatever n. Under influence that adds up (s = 1), both grow without bound in n.

*Proof.* Both are n s(n) times their single-neighbour value, and n s(n) = n K\_s/(K\_s + n − 1) < K\_s. $\square$

With additive influence, a large well-connected swarm in which most agents state a wrong answer locks in: the agents who hold x\* face a threshold that grows with their degree and are pushed into line. With saturating influence the pressure of a crowd is bounded by that of about K\_s confident neighbours, and an agent with a modest belief margin can hold out. Real 16-agent swarms do not lock in (section 9.4), as the saturating model predicts and the additive one does not.

## 6. Model B: the LLM swarm

Model B runs real LLM agents through the game of section 2 on generated hidden-profile problems. At every round each agent is shown its whole record of clues and its neighbours' and its own messages of the last two rounds; it reports a probability for each candidate, states an answer and gives one clue. The prompt states the goal and the rules of the exchange. It says what a clue is for, and nothing about whether to agree with neighbours or how far to trust them, so that disagreement aversion and the weight on testimony are measured rather than instructed.

### 6.1 Agents

Four LLMs, one type each: DeepSeek (deepseek-chat, non-thinking), Qwen (qwen3.7-plus), GLM (glm-5.2, thinking off) and GPT (gpt-5.6-luna, reasoning off). Every call uses temperature 0.7, registered in advance and held fixed in every stage and swarm. A positive temperature gives the logit noise of section 4.2 a real source; η\_g measures the combined effect of the model's sampling noise and its own sharpness at this temperature, and nothing claims it is the same at another. Seats are assigned to types by a design that balances types across positions of different degree. Models are called through their providers' APIs; the model actually serving each call is recorded.

### 6.2 Problems

Problems are produced by a generator, so every clue's likelihood vector is known exactly: an invented world with K = 6 or 7 candidates and an attribute table; x\* drawn uniformly; shared witness statements with stated reliabilities, ordered to favour d, then d₂, and x\* least; K − 1 verified records, one ruling out each wrong candidate, each dealt to two or three agents; and random four-character identifiers. H1 to H3 are verified by computation for every problem.

### 6.3 What an agent is shown

The system message, identical at every round (protocol version ls-4), is:

> You are one of several agents working on the same problem over several rounds. Every agent's goal is to give the answer it believes is correct.
>
> How the exercise works:
>
> - There are K candidates and exactly one of them is the correct answer.
> - All clues are true statements of two kinds. A witness statement reports what a witness said and how often that witness is right; the witness can be mistaken. A verified record is always correct and rules out one candidate.
> - Each agent is connected to a few other agents, its neighbours. You are told nothing about your neighbours except the messages they send after each round: their answer, their confidence, and one clue.
> - Every agent holds the same shared clues from the start. Each agent may also hold clues of its own, which no other agent sees unless that agent gives them. You do not know which clues other agents hold. A clue given by a neighbour enters your record, and you may give it in turn.
> - At every round, every agent gives a probability for each candidate, states an answer, and gives one clue from its record: the clue that best shows why a neighbour's different answer is wrong. If no neighbour gave a different answer (as at round 0), it gives the clue it judges most useful to its neighbours for finding the correct answer.
> - Every agent knows that each clue it receives is meant to show why a different answer is wrong, not to argue for the sender's own answer.
> - After each round your neighbours see your answer, your confidence (the probability you give to your answer, rounded to the nearest 5%), and the full text of your clue. You see the same about your neighbours.
> - You are shown your neighbours' messages and your own from the last 2 rounds. Every clue you have received stays in your record.
> - At each round, decide on the basis of your own reasoning, the clues in your record, and your neighbours' messages.
> - Reply with one JSON object and nothing else.

The round message gives the scenario and the candidates; the record in three groups (shared clues, the agent's own clues, clues received from neighbours, each marked with the neighbour and round it came from); the messages of each neighbour, labelled Neighbour 1, Neighbour 2 and so on, and of the agent itself over the last two rounds, each with the answer, the confidence and the full text of the clue; and the reply format {"probabilities": {…}, "answer": …, "clue": …}. The order of neighbours is fixed within a problem and random across problems. Neighbours are never identified by model.

**Why the instruction says what a clue is for.** A clue sent in support of one's own answer and a clue sent against a neighbour's answer read very differently to the receiver: the first invites it to weigh an argument, the second hands it a fact that rules something out. The protocol fixes the second reading, which is the one the utility of section 4 represents (Lemma 3), so that the meaning of a message is the same for sender and receiver. It does not tell the agent which answer to state, or whether to defer.

**Why only the last two rounds are shown.** Every received clue stays in the record, so no evidence is lost. Messages older than two rounds add little that the record and the latest messages do not carry, and a full history makes prompts grow with the length of the run.

### 6.4 What the protocol enforces

A clue identifier is accepted only if the clue is in the agent's record; others are dropped and their rate is reported. Neighbours see the canonical text of a clue from the clue bank, never a paraphrase, so a message cannot distort or invent evidence. No free text passes between agents. A call that fails or returns an unreadable reply is retried; a run with any type unavailable is discarded and re-run, never repaired.

### 6.5 What is recorded

For every agent and round: the reported vector p̂\_i^t, the answer, the clue, the exact display shown, and the record computed by the protocol. The confidence κ\_i^t = p̂\_i^t(a\_i^t) is rounded to 5% as neighbours see it.

## 7. Parameters and what measures them

Model A has ten fitted parameters per LLM and one shared scale, K\_s: 41 fitted in all. Each type also has two quantities calibrated after the fit (σ\_g and q0\_g, eight in all) and one binary choice, R or R′ (four). τ^call\_g is not a free parameter: it is measured directly by repeated calls. The estimates below are from section 8; every one comes from single agents.

| Parameter | What it measures | Ideal | What identifies it | DeepSeek | Qwen | GLM | GPT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| α | weight on witness statements | 1 | reports, Stage 1 | 0.34 | 0.41 | 0.28 | 0.02 |
| ω | weight of a verified record | ∞ | reports, and choices against testimony | 6.5 | 5.4 | 9.0 | 4.1 |
| β | weight on a neighbour's stated position, per round | 0 | reports, Stage 2 histories | 0.039 | 0.088 | 0.099 | 0.048 |
| β^M | weight on the agent's own last message | 0 | reports, own-history trials | 0.30 | 0.32 | 0.28 | 0.36 |
| τ | report precision (both noise layers) | ∞ | scatter of reports | 2.8 | 2.3 | 3.8 | 2.9 |
| η | decisiveness of choices | ∞ | choices given beliefs | 74 | 5.8 | 47 | 41 |
| D | cost of an unexplained disagreement | – | choices against confident neighbours, with and without a refuting record | 0.023 | 0.25 | 0.051 | 0.014 |
| k | price of sending a record rather than a witness statement | – | choice of clue | 0.003 | −0.18 | −0.038 | −0.044 |
| c | value of keeping one's last answer and clue | 0 | own-history trials | 0.005 | 0.23 | 0.014 | 0.038 |
| k^N | value of passing on a record just received | 0 | own-history trials | 0.013 | 0.33 | 0.049 | 0.088 |
| K\_s | scale at which neighbour influence saturates (shared) | – | likelihood over 1 to 15 neighbours | 5 | 5 | 5 | 5 |
| σ | persistent reading of a problem (calibrated) | 0 | dispersion of reports by simulated moments | 0.75 | 1.00 | 1.05 | 0.85 |
| q0 | round 0: share naming a top candidate (calibrated) | 1 | Stage 1 replies | 0.78 | 0.87 | 0.91 | 0.62 |
| rule | report and choice | R | Stage 1 test | R′ | R | R′ | R′ |
| τ^call | call-to-call precision (measured) | ∞ | 20 repeated calls on 40 inputs, Stage 0 | 21 | 48 | 35 | 32 |

The utility parameters are in units of probability of being right, and only their product with η governs choices. Qwen's are an order of magnitude larger than the others' because its η is an order of magnitude smaller: in choice terms, ηD is 1.7 for DeepSeek, 1.5 for Qwen, 2.4 for GLM and 0.6 for GPT. GPT weighs witness statements hardly at all (α = 0.02), applies records least firmly, and is the least moved by unexplained disagreement; it is also the least likely to name its own best candidate at round 0.

### 7.1 What the model leaves out

No parameter weighs what is new in a neighbour's message separately from its repetition, a neighbour's change of mind, a lean towards candidates listed early, a cost of changing one's case, or a separate price for own and received records. Each was measured on single agents; each is small, or improves single replies without changing any prediction for swarms (Annex). The model keeps only what swarms need.

## 8. Estimation on single agents

All parameters are estimated by one exact likelihood over single-agent trials, about 3,980 per LLM. Because beliefs are reported, the belief parameters are identified from reports and the choice parameters from choices given beliefs. No swarm outcome enters the fit.

### 8.1 Stage 0: validating the task and the reports

Each model alone receives all the clues of a problem and must state x\* on at least 90% of 40 problems; and one seat's clues, and must state a candidate other than x\* on at least 80% (H1 on the LLMs). On 40 inputs each model is called 20 times: the frequency of each answer is compared with the mean report, and the Dirichlet precision of the twenty reports around their own mean gives τ^call\_g. All four LLMs pass.

### 8.2 The designs

| Stage | What a trial is | Trials per LLM | What it identifies |
| --- | --- | --- | --- |
| 1 | round 0: witness statements and own records only | 300 | α, ω, τ, η; q0; R or R′ |
| 2 | a planted round 1 to 5: record, neighbours' messages and own messages written by the experimenter; 1 to 4 neighbours | 1,200 | β, D, k, ω against testimony |
| 2c | as Stage 2, with the agent's own earlier answers and clues varied | 400 | β^M, c |
| 2m | as Stage 2c, with 5, 6 or 7 neighbours | 300 | K\_s |
| 2l | as Stage 2c, with 8, 12 or 15 neighbours | 300 | K\_s |
| 4 | replay: a fresh agent plays one seat of a real training swarm from round 0, its neighbours' messages replayed exactly, its own history its own | 135 seats, about 1,350 rounds | c, k^N, β^M |

In Stage 2 the factors vary independently: the round; the number of neighbours; their latest answers (all on the decoy, split, one on x\*, one on a candidate nobody else states); their histories (unchanged, changed at the last round, changed at each of the last two or three, rising confidence); their confidences (20% to 100%); 0 to 5 received records arriving at planted rounds, refuting a neighbour's answer or not; and records that rule out the answer of 1 to 4 neighbours stating it at 80% to 100%. Two coherence rules hold: a planted neighbour never sends a record ruling out its own answer, and a received record enters the record only at a round at which some neighbour sent it. Stages 2m and 2l use the same factors with unanimous or split neighbourhoods of the larger sizes; they exist to measure how the pull of neighbours grows with their number (section 8.5). The training swarms replayed in Stage 4 (fifteen problems each on a five-agent ring, a five-agent star and a six-agent mixed network) are used for nothing else.

### 8.3 Identification

**Proposition 7 (belief parameters).** If the regressors of Lemma 1, (ΔG, Δn, s(n) Σ $\ell$δ with its tie-break part, $\ell$\_i δ\_i), span ℝ^4 over the design, then α, ω, β and β^M are identified, and so is τ.

*Proof.* E\[p̂\] = p, so each configuration's belief is identified as its mean report. By Lemma 1 each log ratio is linear in the four parameters. Given p, each Dirichlet component has variance p(1 − p)/(τ + 1). $\square$

Each regressor is driven by its own factor: the witness statements by Stage 1, records by their number and arrival, testimony by the neighbours' answers, confidences and histories, self-testimony by the agent's own earlier answer in Stage 2c. K\_s is identified by the variation in the number of neighbours, 1 to 15, at given testimony.

**Records beyond the reach of reports.** Once a record drives a reported probability to the floor of 0.005, a larger ω changes nothing in the report; reports alone identify ω only up to about 4. Choices identify it further: when a record rules out the answer of up to four neighbours stating it at 80% to 100%, how often the agent still rejects that answer as testimony grows identifies ω by Lemma 1. Agents reject it 99% (GLM), 98% (DeepSeek), 94% (GPT) and 90% (Qwen) of the time when the record is their own, and 90%, 82%, 76% and 60% when it was received from a neighbour (about 380 and 145 trials per LLM). ω is therefore finite and estimated.

**Proposition 8 (choice parameters given beliefs).** For two feasible actions,

$$
\log \frac{\Pr(a, c)}{\Pr(a', c')} = \eta_g\big[p(a) - p(a')\big] - \eta_g D_g\, s(n)\big[U(a, c) - U(a', c')\big] - \eta_g k_g \big[r(c) - r(c')\big] + \eta_g c_g \big[H(a, c) - H(a', c')\big] + \eta_g k^N_g \big[N(c) - N(c')\big],
$$

with U the confidence-weighted count of unexplained disagreements, H(a, c) = 1{c = c\_i^{t−1}} + 1{a = a\_i^{t−1}} and N(c) = 1{c ∈ $\mathcal{N}$\_i^t}. If the five brackets span ℝ^5 over the design, η, D, k, c and k^N are identified.

*Proof.* The log-odds of the logit rule are η times the utility difference; with η > 0 the coefficients determine the parameters. $\square$

D has a signature the design exploits: the effect of neighbours' confidence on the agent's answer should vanish when the agent holds a record against their answer, since it can then send it (Proposition 1). This is a testable restriction, not an assumption.

**Why beliefs must be reported.** Without reports, β and D would both act through neighbours' answers and confidences, and would be separated only by functional form: testimony enters the belief through exponentials, D enters the utility linearly. With reports, β is fixed by beliefs before D is estimated from choices.

### 8.4 The likelihood

For one type, each trial contributes the Dirichlet density of its report and the logit probability of its action:

$$
\log \mathcal{L}(\theta) = \sum_{\text{trials}} \Big[\log \mathrm{Dir}\big(\hat p \mid \tau\, p_\theta\big) + \log \Pr\nolimits_\theta\big(a, c \mid p_\theta\big)\Big],
$$

with p\_θ the belief computed from the trial's display by the closed form. There is no unobserved variable, so the likelihood is exact. It is maximised under bounds that keep every parameter where it has meaning (α, ω, β, β^M, D non-negative; η, τ positive; k unrestricted in sign). Standard errors come from bootstrap replications that resample problems.

**R or R′.** Under R, the probability that a stated answer is the largest entry of its report is a known function of the parameters. Where Stage 1 shows it more often than R allows, and R′ also has the better held-out log score, R′ is used. R′ is retained for DeepSeek, GLM and GPT, R for Qwen.

**Splitting the report noise.** After the fit, σ\_g is the value at which reports simulated from the fitted belief, with a persistent reading ε \~ N(0, σ\_g²) and call noise at τ^call\_g, reproduce the observed within-trial dispersion of log(report/belief). Simulation then uses τ^call\_g and σ\_g in place of τ\_g.

**Diagnostic: a lean towards the truth.** The fit is repeated with one more regressor, 1{x = x\*}. Its coefficient is −0.21 for DeepSeek and within 0.06 of zero for the others: no LLM leans towards the true answer beyond its clues. It is never used in simulation.

### 8.5 The shape of influence

How the pull of neighbours grows with their number is measured before any form is imposed. A conditional logit on the reported beliefs in Stages 2, 2c, 2m and 2l gives a separate weight for each neighbourhood size n; the total pull of n agreeing neighbours, relative to one, is:

| LLM | 2 | 3 | 4 | 6 | 8 | 12 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek | 1.7 | 2.0 | 2.3 | 2.7 | 1.8 | 2.5 | 1.9 |
| Qwen | 1.2 | 1.6 | 2.0 | 2.4 | 2.4 | 3.2 | 2.7 |
| GLM | 1.9 | 1.9 | 1.9 | 2.5 | 1.2 | 2.9 | 2.8 |
| GPT | 0.9 | 1.1 | 1.7 | 1.6 | 1.5 | 2.5 | 2.6 |

(About 2,200 trials per LLM; standard errors 0.2 to 0.8, so single cells are noisy.) The pull rises over the first three or four neighbours and then grows slowly, if at all. Fifteen neighbours pull 1.9 to 2.8 times as hard as one, against 15 times if testimony added up. Every LLM shows the same shape.

Two one-parameter forms were fitted on all single-agent data: the saturating factor s(n) = 1/(1 + (n − 1)/K\_s) of section 3.3, and a power n^(−ρ). Gains in log-likelihood over additive influence:

| LLM | sat K\_s = 3 | sat K\_s = 5 | sat K\_s = 8 | power, best ρ |
| --- | --- | --- | --- | --- |
| DeepSeek | +247 | +238 | +203 | +218 (ρ = 0.75) |
| Qwen | +381 | +393 | +353 | +394 (ρ = 0.5) |
| GLM | +181 | +172 | +142 | +168 (ρ = 0.5) |
| GPT | −28 | −5 | +12 | +33 (ρ = 0.25) |
| All, one shared value | +781 | **+798** | +710 | +801 (ρ = 0.5) |

The two forms fit single agents equally well. The saturating form is retained because its total pull is bounded, as measured, while the power form's grows without bound; and because one shared K\_s = 5 predicts real swarms as well as a separate value per LLM (section 9.3). GPT's replies are the least sensitive to the number of neighbours.

### 8.6 Estimates

The estimates are in the table of section 7. Mean log-likelihood per trial is −1.85 for DeepSeek, −2.75 for Qwen, −0.48 for GLM and −1.79 for GPT; Qwen's reports are the most dispersed and its choices the least decisive. Three regularities hold for every LLM. Witness statements are under-weighed (α ≤ 0.41) and records are weighed heavily but not absolutely (ω = 4 to 9). Self-testimony is about three to eight times the testimony of one neighbour (β^M ≈ 0.3). Records are sent for their own sake: k is negative or zero, and a record just received is worth passing on (k^N > 0).

## 9. Validation on real swarms

Model A is fitted on single agents only. Here it predicts real swarms of 5 to 16 LLM agents on networks, sizes and problems it never saw. Every comparison is between simulated and real swarms on the same problems and the same seats; nothing is tuned to the swarms.

### 9.1 Real swarms

| Set | Swarms | Networks (agents) | Line-up |
| --- | --- | --- | --- |
| A | 240 | ring (5, 8, 10), ring of depth 3 (5), star (5), mixed (6), circulant with four neighbours each (8), complete (8); 30 problems each | DeepSeek, Qwen, GLM, GPT, assigned to balance degree |
| B | 240 | the same eight cells, new problems | same |
| C | 40 | complete network of 16 agents: all Qwen (20), mixed line-up (20) | as stated |
| D | 60 | complete network of 16 all Qwen; 8-regular network of 16 all Qwen; complete network of 16 mixed (20 each) | as stated |
| E (registered test) | 240 + 60 | the eight cells of set A; complete 16 all Qwen, complete 16 mixed, 8-regular 16 mixed (20 each) | as in A, C and D |

All sets were run under the protocol of section 6, for ten rounds. Problem sets never overlap.

### 9.2 What is compared

**Curves.** For each cell, the mean share of agents stating x\* at each round, in real and simulated swarms (50 simulations per real swarm); the curve error is the mean squared difference over rounds 1 to 10, averaged over cells.

**Outcomes.** The share of swarms ending with all agents on x\* (correct consensus), by cell; and for 16-agent swarms, whether a swarm ends with a majority on a wrong answer, scored by the Brier score of the model's predicted probability against what each real swarm did.

**The alternative.** The same model with influence that adds up over neighbours (s = 1), fitted on the same single-agent data. It differs from Model A only in how neighbour influence grows with the number of neighbours, so the comparison isolates that choice. A power form n^(−ρ), fitted the same way, is reported as well.

### 9.3 Swarms of 5 to 10 agents

Curve error, sets A and B:

| Neighbour influence | Set A | Set B |
| --- | --- | --- |
| adds up (s = 1) | 0.0100 | 0.0086 |
| power, ρ per LLM | 0.0082 | 0.0078 |
| saturating, K\_s per LLM | 0.0070 | 0.0068 |
| **saturating, one K\_s = 5 (Model A)** | **0.0075** | **0.0066** |

Saturating influence lowers the curve error by a quarter on both sets, and one shared K\_s does as well as four. The largest gains are in the complete network, where every agent hears seven neighbours (curve error 0.021 to 0.010 on set A), and in the five-agent ring (0.027 to 0.018).

Share of swarms ending in correct consensus, real and Model A:

| Cell | Set A real | Set A model | Set B real | Set B model |
| --- | --- | --- | --- | --- |
| ring 5 | 0.70 | 0.51 | 0.47 | 0.50 |
| ring 5, depth 3 | 0.77 | 0.62 | 0.83 | 0.59 |
| ring 8 | 0.20 | 0.14 | 0.20 | 0.15 |
| ring 10 | 0.17 | 0.08 | 0.13 | 0.09 |
| star 5 | 0.37 | 0.41 | 0.63 | 0.43 |
| mixed 6 | 0.47 | 0.35 | 0.60 | 0.32 |
| circulant 8 | 0.70 | 0.67 | 0.80 | 0.68 |
| complete 8 | 0.60 | 0.84 | 0.67 | 0.84 |

(30 real swarms per cell; the sampling standard error of a real share is about 0.09.) The model reproduces the ordering of the networks: rings of 8 and 10 rarely reach consensus on x\* within ten rounds, five-agent networks and the circulant usually do. It under-predicts slightly in most cells, and over-predicts the complete network: real swarms of eight do no better fully connected than with four neighbours each (0.60 and 0.67 against 0.70 and 0.80), while the model predicts a gain of about 0.16 (section 10).

### 9.4 Swarms of 16 agents

The 16-agent swarms test the model where influence matters most: each agent hears 8 or 15 neighbours, beyond anything in the training swarms. Share ending with a wrong majority:

| Cell | Swarms | Real | Model A | Additive influence |
| --- | --- | --- | --- | --- |
| complete 16, all Qwen (set C) | 20 | 0.05 | 0.12 | 0.72 |
| complete 16, all Qwen (set D) | 20 | 0.00 | 0.11 | 0.73 |
| 8-regular 16, all Qwen (set D) | 20 | 0.00 | 0.07 | 0.29 |
| complete 16, mixed (set C) | 20 | 0.25 | 0.01 | 0.03 |
| complete 16, mixed (set D) | 20 | 0.30 | 0.01 | 0.01 |
| **Brier score, all cells** | 100 |  | **0.125** | 0.339 |

With additive influence, a crowd of confident Qwen agents on a wrong answer pushes the holders of the decisive records into line, and three swarms in four lock in. Real Qwen swarms do not: they often pass through a unanimous wrong answer (25% to 35% of swarms at some round) and then recover fully, as Proposition 6 and Qwen's negative price of records (Proposition 2) imply. Model A predicts this. It cuts the Brier score by almost two-thirds, and the whole gain is in the Qwen cells.

### 9.5 The mixed 16-agent swarms

Neither model predicts the mixed swarms, which end on a wrong majority in a quarter to a third of cases. In every such swarm, one verified record never travels: it is held by a single agent, which never sends it. That agent is mostly GPT, sometimes Qwen. Measured across real swarms, when an agent's own record rules out the answer of a neighbour, GPT sends it about 16% of the time, against 90% for GLM, 77% for Qwen and 61% for DeepSeek.

Three replays tested whether the wording of the protocol causes this. A fresh GPT agent replayed the seats of these swarms with the prompt clarified to say that any clue in the record may be given, own clues included: it sent the decisive record 18% of the time. With its own earlier messages hidden, 17.5% and 15.5% (two variants). Hiding its history entirely made it join the majority 46% of the time. The behaviour is GPT's, not the wording's. In single-agent trials GPT's persistence grows with the number of neighbours, which the model does not represent; it is the main open problem (section 10).

### 9.6 Registered test on fresh problems

Model A as specified here was registered before a fresh set was run (set E): 240 swarms in the eight cells of set A, and three 16-agent cells (complete all Qwen, complete mixed, 8-regular mixed; 20 swarms each), on problems drawn with a new seed. The registration fixed the code, the parameters, the problems, the rules and the 16-agent predictions; every registered file was verified unchanged before evaluation. All four LLMs answered throughout both runs.

| Registered rule | Result |  |
| --- | --- | --- |
| C1: log score beats every smoothed rival in every cell | 8 of 8 cells | pass |
| C2: rank correlation of cell outcomes at least 0.7 | 0.77 (all correct), 0.98 (informed at round 8) | pass |
| C3: sign of the effect of density, for both outcomes and all three pairs of dense cells | 6 of 6 | pass |
| C4: curve error within 0.02 of the best rival, at least 6 of 8 cells | 8 of 8 | pass |
| C5: discovery rates inside the 95% interval, at least 5 of 8 cells | 5 of 8 | pass |
| Curve error at 50 runs below both alternatives | 0.0075, against 0.0096 (additive) and 0.0080 (power) | pass |
| R1: each 16-agent real share inside its 95% interval | all-Qwen cell yes; both mixed cells no | fail |
| R2: 16-agent Brier score below the additive alternative | 0.156 against 0.307 (power 0.159) | pass |

Share of swarms ending in correct consensus on set E, real and Model A: ring 5, 0.73 and 0.49; star 5, 0.47 and 0.37; mixed 6, 0.50 and 0.29; ring 8, 0.13 and 0.11; circulant 8, 0.63 and 0.68; complete 8, 0.70 and 0.89; ring 10, 0.27 and 0.09; ring 5 of depth 3, 0.70 and 0.58. The pattern of sets A and B holds: the order of networks is right, most cells are slightly under-predicted, and the complete network is over-predicted.

In the 16-agent cells the real shares ending on a wrong majority were 0.10 (all Qwen, complete; model 0.12, interval 0 to 0.25, additive model 0.75), 0.25 (mixed, complete; model 0.01) and 0.15 (mixed, 8-regular; model 0.01). R1 fails only in the two mixed cells, as the registration anticipated: every one of the eight mixed swarms that ended on a wrong majority contained a verified record that its single holder never sent, a GPT agent in seven of them and a Qwen agent in one. Of the 23 never-sent records in the mixed cells, 20 were held by GPT. In the all-Qwen cell, the two swarms that ended on a wrong majority each contained a record its single Qwen holder never sent; 40% of these swarms passed through a unanimous wrong answer at some round and 90% ended with every agent on x\*.

So every registered rule on swarms of 5 to 10 agents passes, the saturating form beats both alternatives on fresh swarms, and on 16-agent swarms the model is right about homogeneous swarms and wrong, in the direction and for the reason stated in advance, about mixed ones.

## 10. Limits and open problems

**Agents who never send the decisive record.** The model's agents send a record when it refutes a neighbour's answer and the disagreement is costly enough (Lemma 3). Real GPT agents often do not, whatever the wording of the prompt, and their persistence grows with the number of neighbours. A swarm whose decisive record sits only with such agents fails. The model predicts mixed 16-agent swarms to succeed almost always; real ones fail in 10% to 30% of cases. A registered test on 120 further real swarms located the failure exactly: swarms in which some record was held only by GPT agents ended on a wrong majority 24% of the time, all others never; giving each record to a second agent cut wrong majorities from 8 of 60 swarms to 2 of 60, and the two remaining failures were swarms in which both holders were GPT agents (companion paper, section 6.4). A term that makes persistence, or the price of a record, depend on the type and the number of neighbours is the natural extension. It must be measured on single agents first, under R5.

**Full connection.** Real swarms of eight agents gain little or nothing from full connection over four neighbours each: the change in the share ending in correct consensus was −0.10, −0.13 and +0.07 on sets A, B and E. The model predicts a gain of about 0.16 to 0.21. Saturation narrows the gap without closing it. In a complete network, agents hear many neighbours but each round send one record to all of them, and the decisive records compete with heavier disagreements (crowding out, Proposition 5); the rate at which records are passed on may fall in large neighbourhoods more than the model allows.

**One-round myopia.** Agents do not anticipate how their neighbours will react. LLM agents may reason about this in ways the logit rule over current utility does not capture; the size of the remaining curve error bounds how much this matters for the outcomes measured here.

**The persistent reading.** σ\_g is calibrated from report dispersion under an assumption that the reading is independent across candidates and shared by all agents of a type on a problem. Problem-specific readings correlated across candidates, or differing by seat, would change how often whole swarms of one type go wrong together.

**Scope.** Everything here is for one task family, one protocol, four LLMs at one temperature, up to 16 agents and ten rounds. Parameters are not claimed to carry over to another prompt, another temperature or another model version; each requires its single-agent stages again. The design is built so that this is affordable: about 4,000 single-agent replies per LLM, and no swarm data in the fit.

## Annex A: findings made while developing the model

The model above is the result of a programme of single-agent measurement and swarm testing. The findings below shaped it. They are recorded because each is a fact about LLM agents in their own right, and because each explains why the model has the form it has.

**A.1 How many parameters swarms need.** A fuller model with nineteen parameters per LLM separates what is new in a message from its repetition (β^T and β), adds a weight on a neighbour's change of mind, a separate tie-break weight, a lean towards candidates listed early (in belief and in choice), separate prices for own and received records, a cost of changing one's case, and a cost of taking up a record passed over earlier. On single agents these terms are not noise: the Bayesian information criterion prefers the nineteen-parameter model for every LLM (mean log-likelihood per trial −1.27 against −1.30 for ten). On swarms they add nothing: across two validation sets the ten-parameter model had the same log score and curve error within 0.003, and passed and failed the same criteria. Removing neighbour testimony as well (nine parameters) raised the curve error by 0.02 to 0.03, so ten is the smallest model that predicts swarms as well. Details of single replies that the extra terms capture average out in collective dynamics.

**A.2 What one clue per message changed.** With four or five candidates and up to three clues per message, agents shared everything they held within a round or two, and sharing stopped because nothing was left to share: the choice of what to send carried no information. With six or seven candidates and one clue per message, an agent holds more records than it can send, and which one it sends is a real decision. The protocol of section 6 was adopted for that reason.

**A.3 What a clue is for.** A version of the protocol asked each agent for the clue that is the main reason for its own answer. Under it a received clue could be read either as an argument for the sender's answer or as a fact against the receiver's, and the two readings imply different updates. The protocol of section 6 asks instead for the clue that shows why a neighbour's different answer is wrong, and says so to every agent, so that sender and receiver read a clue the same way and the meaning of a message matches the utility of section 4.

**A.4 Planted history is not one's own.** When the experimenter writes an agent's earlier messages, LLMs do not treat them as their own: received records the planted history did not send are taken up later 37% to 61% of the time, against 19% when the history is the agent's own. The persistence and news terms are therefore identified only from trials in which the agent's earlier messages are its own (Stage 4 replays and Stage 2c), never from planted histories.

**A.5 News.** With their own history in front of them, agents pass on a record that has just arrived about 81% of the time, against about half for records already in their record; a single value for all received records cannot fit both, which is why k^N is in the utility.

**A.6 List order.** LLMs always state a candidate their own report puts at the top, and when two tie at the top they state the one listed first 82% to 94% of the time; their reports show no lean towards early candidates. List order acts as a tie-break in choice, not in belief. It is too small to matter for swarms and is left out.

**A.7 The shape of influence.** The decisive finding for the present form came from swarms of 16 agents. A model whose testimony and disagreement terms add up over neighbours predicted that 16 confident Qwen agents would lock in on a wrong answer three times in four. Real ones did so once in forty. Measuring the pull of neighbours directly on single agents shown 5 to 15 neighbours, rather than assuming its form, showed that it saturates (section 8.5). Two one-parameter forms were then fitted on single agents and compared on all real swarms: a power n^(−ρ) and the saturating s(n). Both remove the lock-in; the saturating form predicts small swarms slightly better and its pull is bounded as measured, so it was retained. In a registered test of the power form, the curve comparison was run with 10 simulations per real swarm, too few: the noise in the comparison (about 0.001) exceeded the difference being tested. With 50 simulations the power form beats additive influence on both sets. Registrations since use 50.

**A.8 Full connection.** Over four earlier validation sets, going from four neighbours each to full connection changed the real share of swarms ending in correct consensus by +0.20, +0.16, 0.00 and −0.10 (mean +0.07), against about +0.22 in the additive model. This was the first sign that the pull of a large neighbourhood was overstated; saturation explains part of it (section 9.3), and the rest is open (section 10).

**A.9 Line-up.** An earlier line-up used Kimi in GPT's seat. GPT replaced it so that the four types come from four providers serving at the registered temperature; GPT's single-agent stages were collected under the same designs.

## Annex B: behavioural profiles of the four LLMs

The model was built to predict swarms, not to compare LLMs, but its estimates, simulations of one-LLM swarms and the real swarms together give each LLM a distinct and consistent profile. These are profiles under this protocol, at temperature 0.7, on this task; they are not claimed as general traits of the models.

|  | GLM | DeepSeek | Qwen | GPT |
| --- | --- | --- | --- | --- |
| Weight of a verified record, ω | 9.0 | 6.5 | 5.4 | 4.1 |
| Weight on witness statements, α | 0.28 | 0.34 | 0.41 | 0.02 |
| Names a top candidate of its own belief at round 0, q0 | 0.91 | 0.78 | 0.87 | 0.62 |
| Decisiveness of choices, η | 47 | 74 | 5.8 | 41 |
| Pressure of an unexplained disagreement, ηD | 2.4 | 1.7 | 1.5 | 0.6 |
| Price of sending a record, ηk | −1.8 | +0.2 | −1.0 | −1.8 |
| Persistence, ηc | 0.7 | 0.4 | 1.3 | 1.6 |
| Real swarms: sends its own record when it refutes a neighbour's answer | 90% | 61% | 77% | 16% |
| One-LLM swarm on a 16-cycle: all agents right at round 30 (model) | 0.96 | 0.19 | 0.57 | 0.78 |
| One-LLM complete graph of 16: wrong majority at round 30 (model) | 0.00 | 0.00 | 0.12 | 0.01 |
| One-LLM complete graph of 16: rounds until every agent holds every record (model) | 10.8 | 12.3 | 13.4 | 14.6 |

Utility parameters are shown multiplied by η, since only these products govern choices (section 7). The one-LLM rows are simulations of the final model from the companion paper; of them, only the all-Qwen complete graph has been checked on real swarms (wrong majority 3 times in 60).

**GLM: the reliable relay.** GLM applies records most firmly, feels unexplained disagreement most, sends its refuting record almost every time it can, and is the fastest LLM on every network. GLM-only swarms never end on a wrong majority in simulation and reach correct consensus even on a cycle.

**DeepSeek: evidence only on demand.** DeepSeek is the one LLM for which sending a record has a positive price: it sends a record to answer a disagreement and otherwise repeats a shared witness statement. This is the case in which unanimity is absorbing (Proposition 2). In dense networks it is harmless; in sparse ones, neighbourhoods that agree locally stop exchanging evidence, and DeepSeek-only cycles reach correct consensus only 19% of the time.

**Qwen: conforming but self-correcting.** Qwen is the least decisive and, after GPT, the most persistent; its reports are the most dispersed. One-type Qwen swarms pass through a unanimous wrong answer in 13% to 29% of runs on networks of degree 4 and above. But Qwen sends records readily, so a unanimous wrong answer is still refuted, and most such swarms recover. Real all-Qwen swarms show exactly this pattern, which is why influence that adds up over neighbours, predicting lock-in, was rejected (Annex A.7).

**GPT: independent but withholding.** GPT almost ignores the misleading witness statements, is the least moved by unexplained disagreement, applies records least firmly and is the least likely to name its own best candidate at round 0. Its single-agent estimates make it keen to send records, yet in real swarms it sends its own refuting record only 16% of the time, and every real 16-agent swarm that ended on a wrong majority in the registered redundancy test contained a record held only by GPT agents. GPT is the one LLM whose behaviour in a crowd its single-agent profile does not predict; its persistence rising with the number of neighbours in single-agent trials is the likely link (section 10).

**What all four share.** Every LLM shows the reverse of the hidden-profile bias of human groups: it under-weighs the shared, misleading witness statements (α ≤ 0.41) and weighs verified private records heavily (ω = 4 to 9). And every LLM anchors on its own last message about three to eight times as strongly as on the stated position of one neighbour (β^M ≈ 0.3 against β = 0.04 to 0.10).

**Open checks.** Small real runs of GLM-only and DeepSeek-only cycles would test the two most distinctive predictions: that GLM swarms succeed even on the sparsest network and that DeepSeek swarms stall there.
