# Learning Swarms: Specification of the Theoretical Model, the LLM Protocol and Their Joint Fit

Nov 26, 2026 · @SM

## 0. Purpose and overview

This document specifies two models that must match each other: a theoretical model of a swarm (Model A) and a real swarm of LLM agents (Model B). Model A is fitted to Model B, validated on setups it was not fitted on, and only then used to study which swarm designs let agents discover answers that none of them could reach alone.

**Where it stands.** Fitted on single agents only, Model A was tested on four fresh validation sets of 240 swarms each. Ten parameters per LLM predict swarms as well as nineteen (section 9.10). The model beats every rival on next moves in every cell of all four sets, matches the round-by-round accuracy curves as well as the best rival, and ranks the eight test networks in nearly the same order as the real swarms (rank correlations 0.71 to 0.93). A measured rule for round 0 corrected its agents' too-scattered first answers (section 9.9). Two weaknesses remain. It under-predicts how often sparse swarms end fully on the truth and over-predicts it for the complete network. And real swarms gain little or nothing from connections beyond about four neighbours each, while the model keeps predicting gains; the exploratory analysis of section 9.9 links this to agents yielding to a visible majority. Model A is therefore a directional model of swarm design, reliable for comparing protocols and moderately dense structures, and not an exact replica of any swarm.

**What the model must avoid, and the requirements that follow.** A model of a swarm can make discovery impossible by construction. If correctness enters each agent's utility directly, the model is pulled towards the truth rather than finding it. If an agent's knowledge is a fixed type, nothing it hears can change what it knows. If the task leaves nothing to combine, interaction can only select among the answers agents already hold. Such a model represents selection, not learning. The specification therefore satisfies seven requirements.

1. **R0, a game.** Every action of every agent, at every round, is the choice that maximises that agent's own utility given what it believes. The information an agent has is the result of other agents' actions: what they stated and what they cited.
2. **R1, truth only through information.** The true answer appears in no utility and in no choice rule. It shapes only which clues exist and who holds them, and it is used afterwards to score outcomes.
3. **R2, Bayesian beliefs that accumulate.** Each agent's belief is updated from its previous belief with whatever is new at each round, so nothing it has learned is lost. Discovery is possible: a belief can move to an answer that no agent stated.
4. **R3, informational and normative influence kept apart.** Others' answers and clues change what an agent believes (informational influence). A dislike of disagreements it cannot explain changes what it states, whatever it believes (normative influence). They are separate terms with separate parameters.
5. **R4, every parameter observable.** Each parameter of Model A corresponds to a quantity measured in Model B.
6. **R5, measured on single agents.** Every parameter is estimated from single agents: given planted environments, or given the real messages of reserved training swarms replayed to one fresh agent. Swarm outcomes are used only to check coverage and to validate.
7. **R6, validated out of sample in design space.** Model A must predict Model B on networks, group sizes and clue allocations it was never fitted on, under registered rules, before it is used to explore designs.

**Conventions.** Displayed formulas are typeset. In running text, a subscript is written with an underscore and a superscript with a caret: p\_i^t(x) is agent i's belief in answer x at round t. Every symbol is defined where it first appears, and the definitions are not repeated later.

**How the document is organised.** Section 1 defines the task. Sections 2 to 5 define Model A as a game: who the players are and what they can do (2), how they update beliefs (3), what they maximise (4), and what the swarm does, with formal definitions of discovery (5). Section 6 defines Model B, section 7 maps every parameter to its observable, section 8 gives identification and estimation, section 9 validation, section 10 the design problem, section 11 the risks and the choices left open, and section 12 an experiment on how the clue instruction shapes the swarm.

&#91;embedded content: one agent's round in Model A · four inputs, belief, choice, message\]

Each round, the agent updates its belief by Bayes' rule from its previous belief, the clues new to its record and what is new in its neighbours' messages. It then chooses the answer and citations that maximise its utility at that round, in which its neighbours' latest answers set the cost of each disagreement it cannot refute. What it sends becomes part of its neighbours' history and records at the next round.

## 1. The task: hidden-profile problems

The task is chosen so that the right answer requires combining evidence held by different agents. Each problem has a short list of candidate answers and a bank of clues; the clues are split among agents so that each agent alone is drawn to a wrong candidate, while all clues together identify the right one. This is the hidden-profile design of group-decision research (Stasser and Titus, 1985), adapted to LLMs.

### 1.1 Candidates and the truth

A problem has a finite set of candidates 𝒳 = {1, …, K}, with K between 4 and 6. Every agent sees the full list. The true answer x\* is one element of 𝒳. From the agents' point of view it is drawn from a prior π\_0 on 𝒳; in all designs below π\_0 is uniform, π\_0(x) = 1/K, and the problems are fictional so that no model can know x\* from training.

A closed list of candidates is a deliberate choice. It makes a belief a vector of K numbers that can be elicited and compared, and it removes the problem of deciding when two free-text answers mean the same thing. It also changes what discovery means: discovery is not inventing a candidate, but reaching a candidate that no agent's own evidence favoured (section 5.3).

### 1.2 Clues and what they say

The clue bank is a finite set 𝒞. Each clue c ∈ 𝒞 is a short statement of fact, true in the fictional world, with an identifier such as C7. Its evidential content is a likelihood vector λ\_c, where λ\_c(x) is the probability that clue c would hold if the true answer were x:

```latex
\lambda_c(x) \;=\; \Pr\big(c \text{ holds} \,\big|\, x^\star = x\big), \qquad x \in \mathcal{X}.
```

Two kinds of clue are used.

- **Elimination clues** rule candidates out: λ\_c(x) = 1 if x is consistent with c and λ\_c(x) = 0 if not. Example: “The person responsible was in Lyon on the 3rd” eliminates every candidate who was elsewhere that day.
- **Graded clues** shift weight without eliminating: λ\_c(x) takes values in (0, 1\]. Example: “A witness, right four times in five, saw a tall person” gives λ\_c(x) = 0.8 for tall candidates and 0.2 for the others.

Because every clue is true, no clue can rule out the true answer: λ\_c(x\*) > 0 for every clue c, and an elimination clue never eliminates x\*. Agents can therefore be misled only by clues that are true but misleading, namely graded clues that happen to fit a wrong candidate better.

The designer chooses the clues so that they are conditionally independent given x\*. The ideal (Bayesian) belief of someone who holds a set of clues S ⊆ 𝒞 is then

```latex
P(x \mid S) \;=\; \frac{\pi_0(x)\,\prod_{c \in S} \lambda_c(x)}{\sum_{y \in \mathcal{X}} \pi_0(y)\,\prod_{c \in S} \lambda_c(y)}.
```

This is the yardstick against which agents are compared. It is never given to agents and never enters their utilities.

### 1.3 How clues are distributed

The swarm has N agents, indexed i = 1, …, N. Agent i receives a private set of clues S\_i ⊆ 𝒞. Some clues are shared (held by every agent) and some are unique (held by one agent). Write S = S\_1 ∪ … ∪ S\_N for all clues in the swarm. Three quantities describe a problem:

- the **private posterior** of agent i, P(· | S\_i);
- the **pooled posterior**, P(· | S), what a single reasoner holding every clue would believe;
- the **decoy**, the candidate d ≠ x\* that the shared clues favour.

A problem is a valid hidden profile when it satisfies three conditions, checked by computation before any agent sees it.

1. **H1, each agent alone is misled.** For every agent i, the candidate with the highest private posterior is not x\*. In most designs it is the decoy d.
2. **H2, the pooled clues solve it.** The pooled posterior puts probability at least 1 − ε on x\*, with ε = 0.05.
3. **H3, pooling is necessary.** For a chosen integer k ≥ 2, no set of fewer than k agents holds enough clues for their joint posterior to favour x\*. The integer k is the **depth** of the problem: k = 2 means two agents suffice, k = N means everyone's clues are needed.

In the main design the shared clues are graded clues that favour wrong candidates in a fixed order, the decoy d first, then a second decoy d₂, and x\* last. The unique clues are elimination clues; every candidate other than x\* is eliminated by at least one of them, and each such clue is held by exactly one agent. An elimination clue is held by one agent, so an agent that holds the clue eliminating d cannot be drawn to d: it is drawn to the candidate the graded clues favour most among those its own clues leave standing, usually d₂. The others are drawn to d. H1 holds because no agent's clues eliminate every rival of x\* and the graded clues favour some surviving rival over x\*. H2 holds because the pooled clues eliminate every rival. H3 with k ≥ 2 implies H1; H1 is listed separately because it is also checked on the LLMs themselves (section 8.1). A consequence matters later: agents start on at least two different wrong answers, and section 5 shows that this initial disagreement is what sets evidence moving.

Depth is the main design dial of the task. Problems of depth 2 to N, on several networks, are what Model A will be asked to predict.

### 1.4 What is measured on a problem

For a swarm run on a problem, the outcomes are: the share of agents stating x\* at each round (accuracy); whether all agents state the same candidate (consensus), and whether it is x\*; and whether a discovery occurred in the sense of section 5.3. The pooled posterior defines the best any procedure could do; the private posteriors define what the agents would do without interacting.

## 2. Model A: the game

Model A is a repeated game of incomplete information on a network. Each agent privately holds some clues; at every round all agents simultaneously state an answer and cite clues; each agent then sees its neighbours' messages. An agent's information at any round is therefore exactly its private clues plus the history of its neighbours' actions.

### 2.1 Players and network

The players are N agents, i = 1, …, N, on a fixed undirected graph G. N(i) is the set of neighbours of agent i, not including i, and d\_i = |N(i)| its degree. Each agent runs one LLM; its **type** g(i) is that LLM. Every behavioural parameter carries the index g, so agents running the same LLM share parameters. Rounds are t = 0, 1, …, T.

### 2.2 Nature and private information

Nature draws the true answer x\* from the uniform prior π\_0 on 𝒳 (section 1.1). The following are common knowledge among the agents, because the protocol states them to every agent: the candidates 𝒳; the shared graded clues 𝒢, and the fact that every agent holds them; the network as each agent sees it (its own neighbours); and the rules of the protocol. Each agent's unique elimination clues S\_i are its private information. Agent i does not know which clues others hold, nor how many.

### 2.3 Actions

At each round t, every agent i chooses, simultaneously with the others, an **action**

```latex
(a_i^t,\; C_i^t), \qquad a_i^t \in \mathcal{X}, \quad C_i^t \subseteq \mathcal{E}_i^t, \quad |C_i^t| \le M ,
```

where a\_i^t is its **answer**, C\_i^t the set of clues it **cites**, ℰ\_i^t the elimination clues in its record (section 2.4), and M the citation limit: 3 in every cell except the pilot cells of section 9.6, where it is 1. At round 0 no clue is cited, C\_i^0 = ∅: no neighbour has stated anything yet, so there is nothing to argue against (section 4.3 shows that a citation then has no value under the utility). Citations are **verifiable**: the protocol shows neighbours the canonical text of a cited clue, and only a clue in the agent's record can be cited. Answers are **cheap talk**: nothing forces an agent to state the answer it believes most likely.

Alongside its action, each agent reports a probability vector p̂\_i^t over 𝒳. The report is not an action of the game: it does not enter any utility, and it is modelled as a noisy, truthful reading of the agent's belief (section 3.6). Neighbours see one number from it, the agent's **confidence** κ\_i^t = p̂\_i^t(a\_i^t), rounded to the nearest 5%.

The **message** of agent i at round t is what its neighbours see: m\_i^t = (a\_i^t, κ\_i^t, C\_i^t).

### 2.4 What an agent observes: its record and its environment

After round t, agent i observes m\_j^t for every j ∈ N(i). Its **record** of clues at the start of round t is every clue it has seen so far:

```latex
\mathcal{R}_i^t \;=\; \mathcal{G} \,\cup\, S_i \,\cup \bigcup_{s=0}^{t-1}\, \bigcup_{j \in N(i)} C_j^s .
```

The record never shrinks: a clue once seen is kept. The **new clues** of round t are those seen for the first time, 𝒩\_i^t = ℛ\_i^t \\ ℛ\_i^{t−1} (with ℛ\_i^{−1} = ∅, so 𝒩\_i^0 = 𝒢 ∪ S\_i). ℰ\_i^t is the set of elimination clues in ℛ\_i^t.

The **environment** of agent i at round t ≥ 1 is what it uses to choose: its belief at the end of round t − 1, its record ℛ\_i^t, and its neighbours' two latest messages m\_j^{t−1} and m\_j^{t−2} (the second only for t ≥ 2). The latest message carries the neighbour's current position; the one before tells the agent what is new in it (section 3.3).

### 2.5 Solution concept

An agent's behaviour is a **myopic quantal best response** to its current environment: at each round it chooses the action that maximises its utility at that round (section 4), given its belief at that round (section 3), with logit noise. Three features of this concept are deliberate.

1. **Myopic.** The agent maximises its utility at the current round only. It does not sum utilities over rounds and does not plan for later rounds. The past enters only through its belief and its record.
2. **No anticipation.** The agent reacts to its neighbours' latest stated answers, the ones it can see. It does not forecast what they will state at the current round.
3. **Bounded Bayesian inference.** The agent updates its belief by Bayes' rule with likelihoods for clues and for neighbours' messages that are parameterised (section 3), rather than derived from a full equilibrium model of the neighbours' strategies. The parameters measure how far each LLM's inference departs from the ideal.

The resulting dynamics are the logit best-response dynamics of evolutionary game theory (Blume, 1993), with beliefs that update between rounds. The swarm's evolution, and everything in it, follows from the agents' optimisation: what an agent believes comes from what others stated and cited, and what others stated and cited comes from their optimisation at the round before.

## 3. Model A: beliefs

Each agent's belief at round t is its belief at round t − 1, multiplied by the likelihood of what is new at round t and renormalised. Clues enter once, when first seen; a neighbour's message enters through what it adds to that neighbour's previous message. Eight parameters per type measure how each LLM's updating departs from an ideal Bayesian: five weigh clues and neighbours' messages, and three weigh the agent's own last message, a neighbour's change of answer, and testimony when few candidates remain (section 3.3).

### 3.1 The update in general form

Write p\_i^t for agent i's belief at round t, a probability vector over 𝒳. For t ≥ 1,

```latex
p_i^t(x) \;=\; \frac{p_i^{t-1}(x)\; L_i^{t,\mathrm{clues}}(x)\; L_i^{t,\mathrm{msgs}}(x)}{\sum_{y \in \mathcal{X}} p_i^{t-1}(y)\; L_i^{t,\mathrm{clues}}(y)\; L_i^{t,\mathrm{msgs}}(y)} ,
```

where L^clues is the likelihood the agent attaches to the clues new at round t (section 3.2) and L^msgs the likelihood it attaches to what is new in its neighbours' messages (section 3.3). At round 0 the agent starts from the prior and applies only the clue likelihood, for the clues it holds at the start (section 3.4). This is Bayes' rule with the agent's own likelihoods. The whole history is carried by p\_i^{t−1}: nothing learned is ever dropped.

### 3.2 What a clue is worth to the agent

A clue enters the belief once, at the round it first appears in the record (it is then in 𝒩\_i^t). A clue the agent has already seen, for example one of its own clues cited back to it by a neighbour, adds nothing.

- **Graded clue c** (shared, so it enters at round 0): its likelihood is λ\_c(x)^(α\_g). With α = 1 the agent weighs it exactly as the witness's reliability implies; α < 1 under-weighs it, α > 1 over-weighs it.
- **Elimination clue c**: its likelihood is 1 for a candidate it leaves standing and e^(−ω) for a candidate it eliminates. An ideal reasoner has ω = ∞: the candidate drops to probability zero. A finite ω means the agent does not fully trust or apply the clue. The weight is ω\_g^P for the agent's own clues and ω\_g^R for relayed ones, clues it first saw because a neighbour cited them.

Thus

```latex
L_i^{t,\mathrm{clues}}(x) \;=\; \exp\!\Big(\, -\,\omega_g^{R} \!\!\sum_{c \in \mathcal{N}_i^t \cap \mathcal{E}}\!\! \mathbf 1\{\lambda_c(x) = 0\} \Big), \qquad t \ge 1 ,
```

where ℰ is the set of all elimination clues. At t ≥ 1 every new clue is a relayed elimination clue: graded clues are shared and so enter at round 0, and the agent's own clues also enter at round 0.

### 3.3 What a neighbour's message is worth to the agent

A neighbour's answer and confidence tell the agent something about the clues the neighbour holds but has not cited. The model reads neighbour j's message at round s as the distribution j appears to hold,

```latex
q_j^s(x) \;=\; \begin{cases} \tilde\kappa_j^s & \text{if } x = a_j^s, \\[2pt] \dfrac{1 - \tilde\kappa_j^s}{K - 1} & \text{otherwise,} \end{cases} \qquad \tilde\kappa = \min\{\max\{\kappa, \tfrac{1}{K} + 0.01\},\; 0.99\},
```

with q\_j^{−1}(x) = 1/K for every x, meaning “no message yet”. The clipping prevents a stated 100% from becoming infinite evidence and a confidence below chance from counting against the answer. In log-odds, a message gives its answer an advantage over any other single candidate of ℓ\_j^s = log\[ κ̃\_j^s (K − 1) / (1 − κ̃\_j^s) \] > 0.

At round t, the agent has already absorbed neighbour j's earlier messages; what is new is the change from m\_j^{t−2} to m\_j^{t−1}. The likelihood of the messages is

```latex
L_i^{t,\mathrm{msgs}}(x) \;=\; \prod_{j \in N(i)} \Big(\frac{q_j^{t-1}(x)}{q_j^{t-2}(x)}\Big)^{\beta_g^{T}} \big(q_j^{t-1}(x)\big)^{\beta_g^{R}} .
```

The first factor is the **new information** in the neighbour's message, weighted by β\_g^T. If the neighbour repeats exactly the same answer and confidence, it equals one: nothing new is learned. The second factor is a **repetition effect**, weighted by β\_g^R: an agent with β^R > 0 counts the neighbour's current position again at every round, even when it has not changed. An ideal Bayesian has β^R = 0.

**Three further message terms.** Three terms complete the reading of messages. Each depends only on the latest messages and on the record, like the new-information factor, so it enters the belief once, with its latest value, and is replaced at the next round (Lemma 1).

- **Self-testimony, β\_g^M.** The agent's own last message, which it is shown, is read like a neighbour's: q\_i^{t−1} is built from its own last answer and confidence, and enters with weight β\_g^M. An agent that has stated an answer at high confidence then holds to it more than its clues and its neighbours alone justify. An ideal Bayesian has β^M = 0, since its last message only repeats what its belief already contains.
- **Fresh testimony, β\_g^F.** A neighbour whose latest answer differs from its previous one gets the extra weight β\_g^F on its latest message: a change of mind is read as a sign that the neighbour has learned something. Ideal value 0, since the change is already the new information weighed by β^T.
- **Testimony as a tie-break, β\_g^C.** When the agent's own record leaves at most two candidates standing, its neighbours' latest messages get the extra weight β\_g^C: with two candidates left, what others say decides between them. Ideal value 0.

With f\_j^{t−1} = 1{a\_j^{t−1} ≠ a\_j^{t−2}} (zero when t < 2) and S\_i^t the set of candidates that no elimination clue in ℛ\_i^t rules out, the three terms add to log p\_i^t(x)

```latex
\beta_g^{M} \log q_i^{t-1}(x) \;+\; \beta_g^{F} \!\sum_{j \in N(i)}\! f_j^{t-1} \log q_j^{t-1}(x) \;+\; \beta_g^{C}\, \mathbf 1\{|S_i^t| \le 2\} \!\sum_{j \in N(i)}\! \log q_j^{t-1}(x),
```

with q\_i^{−1} uniform (no last message at round 0).

### 3.4 The belief at round 0

At round 0 the agent applies the clues it holds at the start, the shared graded clues and its own elimination clues:

```latex
\log p_i^0(x) \;=\; \log \pi_{0,i}(x) \;+\; \alpha_g \sum_{c \in \mathcal{G}} \log \lambda_c(x) \;-\; \omega_g^{P}\, n_i^{P}(x) \;-\; \log Z_i^0 ,
```

where n\_i^P(x) is the number of the agent's own elimination clues that eliminate x, and Z\_i^0 normalises.

**The prior.** An LLM does not come to a problem as a blank slate. Its training gives it leanings that are not in the clues, and they persist from one round to the next. The prior has two parts, up to a constant:

```latex
\log \pi_{0,i}(x) \;=\; \lambda_g\, \mathrm{pos}(x) \;+\; \varepsilon_i(x), \qquad \varepsilon_i(x) \sim N(0, \sigma_g^2) \text{ independently over } x .
```

The first part is shared by every agent of type g: pos(x) is minus the place of x in the list of candidates as displayed (0 for the first, −1 for the second, and so on), so λ\_g > 0 is a leaning towards candidates listed early. Because every agent is shown the same list, this part makes agents of a type lean the same way. The second part, ε\_i, is the persistent reading of the problem by the agent's LLM: it is drawn once per type and problem, when the problem is posed, shared by the agents of that type, and kept at every round (agents running the same LLM and shown the same clues read them the same way). It represents the consistent ways in which an LLM reads a given set of clues, which repeat whenever the same problem is shown and are not explained by the clues' stated likelihoods.

The true answer does not enter the prior. In these problems the truth is placed at random among invented names, so nothing in an agent's training can point to it; whether agents nonetheless lean towards it beyond what their clues justify is tested as a diagnostic (section 8.4).

In estimation ε\_i is not separately observed, since each single-agent trial is a separate problem: it is part of the dispersion of the report around the belief formula, and its size σ\_g is estimated from that dispersion (sections 3.6 and 8.4). In simulation ε is drawn once per type and problem.

### 3.5 Three properties of the update

Write G(x) = Σ\_{c ∈ 𝒢} log λ\_c(x) for the graded evidence, and n\_i^R,t(x) for the number of relayed elimination clues in ℛ\_i^t that eliminate x.

**Lemma 1 (the belief in closed form).** For every t ≥ 0,

```latex
\log p_i^t(x) \;=\; \log \pi_{0,i}(x) + \alpha_g G(x) - \omega_g^{P}\, n_i^{P}(x) - \omega_g^{R}\, n_i^{R,t}(x) + \beta_g^{T} \!\sum_{j \in N(i)}\! \log q_j^{t-1}(x) + \beta_g^{R} \!\sum_{j \in N(i)} \sum_{s=0}^{t-1}\! \log q_j^{s}(x) + \beta_g^{M} \log q_i^{t-1}(x) + \beta_g^{F} \!\sum_{j \in N(i)}\! f_j^{t-1} \log q_j^{t-1}(x) + \beta_g^{C}\, \mathbf 1\{|S_i^t| \le 2\} \!\sum_{j \in N(i)}\! \log q_j^{t-1}(x) - \log Z_i^t ,
```

with Z\_i^t the normalising constant and q\_j^{−1} uniform (so that at t = 0 the two message terms are constants).

*Proof.* By induction on t. At t = 0 it is the round-0 equation, the message terms being constant in x and absorbed in Z\_i^0. Suppose it holds at t − 1. Taking logs of the update of section 3.1 adds three terms. (i) The clue term subtracts ω^R times the number of new relayed clues eliminating x; added to n\_i^R,t−1(x) this gives n\_i^R,t(x), since every relayed clue in the record entered exactly once. (ii) The new-information term adds β^T\[log q\_j^{t−1}(x) − log q\_j^{t−2}(x)\]; added to β^T log q\_j^{t−2}(x) it gives β^T log q\_j^{t−1}(x). (iii) The repetition term adds β^R log q\_j^{t−1}(x), extending the sum to s = t − 1. (iv) The three further terms of section 3.3 depend only on the latest messages and on the record; the update replaces their value at round t − 1 by their value at round t, as the new-information term does. Constants in x go into the normaliser. ∎

Lemma 1 shows what the two message parameters do. With β^R = 0, the belief contains each neighbour's **latest** message exactly once, however many rounds the neighbour has repeated it: the Bayesian treatment of a repeated message. With β^R > 0, a neighbour who holds the same answer for many rounds is counted once per round, so persistence alone becomes evidence.

**Lemma 2 (log-odds are linear in the parameters).** For candidates x and y, with Δ denoting the difference between x and y,

```latex
\log \frac{p_i^t(x)}{p_i^t(y)} \;=\; \alpha_g\, \Delta G \;-\; \omega_g^{P}\, \Delta n_i^{P} \;-\; \omega_g^{R}\, \Delta n_i^{R,t} \;+\; \beta_g^{T} \!\sum_{j \in N(i)}\! \ell_j^{t-1} \delta_j^{t-1} \;+\; \beta_g^{R} \!\sum_{j \in N(i)} \sum_{s=0}^{t-1}\! \ell_j^{s} \delta_j^{s} \;+\; \beta_g^{M} \ell_i^{t-1} \delta_i^{t-1} \;+\; \beta_g^{F} \!\sum_{j \in N(i)}\! f_j^{t-1} \ell_j^{t-1} \delta_j^{t-1} \;+\; \beta_g^{C}\, \mathbf 1\{|S_i^t| \le 2\} \!\sum_{j \in N(i)}\! \ell_j^{t-1} \delta_j^{t-1} \;+\; \lambda_g\, \Delta \mathrm{pos} \;+\; \Delta \varepsilon_i ,
```

where δ\_j^s = 1{a\_j^s = x} − 1{a\_j^s = y} ∈ {−1, 0, 1}, and ℓ\_i^{t−1} and δ\_i^{t−1} are the same quantities for the agent's own last message.

*Proof.* Subtract Lemma 1 at y from Lemma 1 at x. Z\_i^t cancels, and the prior contributes λ\_g Δpos + Δε\_i. For each message, log q\_j^s(x) − log q\_j^s(y) equals ℓ\_j^s if a\_j^s = x, −ℓ\_j^s if a\_j^s = y, and 0 otherwise, because q\_j^s gives the same probability to every candidate other than a\_j^s. ∎

Lemma 2 is the estimating equation of section 8: given reported beliefs, each of the nine belief parameters (α, ω^P, ω^R, β^T, β^R, β^M, β^F, β^C, λ) is a coefficient on a quantity the experimenter controls or records, and Δε\_i is part of the report's departure from the formula (section 3.6).

**Lemma 3 (messages cannot rank the candidates nobody has stated).** If no neighbour of agent i stated x or y at any round before t, and the agent's own last message stated neither, then

```latex
\frac{p_i^t(x)}{p_i^t(y)} \;=\; \exp\!\big(\alpha_g\, \Delta G \;-\; \omega_g^{P}\, \Delta n_i^{P} \;-\; \omega_g^{R}\, \Delta n_i^{R,t} \;+\; \lambda_g\, \Delta \mathrm{pos} \;+\; \Delta \varepsilon_i\big).
```

*Proof.* In Lemma 2, every δ\_j^s is zero. ∎

How an agent ranks candidates that nobody around it has stated is therefore decided by clues and its prior alone. Messages can raise stated candidates against unstated ones, but never one unstated candidate against another.

### 3.6 The probability report

The report p̂\_i^t is a noisy reading of the belief. Entries are floored at 0.005 and renormalised, and

```latex
\hat p_i^t \;\sim\; \mathrm{Dirichlet}\big(\tau_g\, p_i^t(1), \dots, \tau_g\, p_i^t(K)\big), \qquad \mathbb{E}\big[\hat p_i^t\big] = p_i^t ,
```

with precision τ\_g > 0. Since neighbours react to the reported confidence, a simulated swarm draws each report from this distribution, and the testimony of section 3.3 uses the drawn value. The belief p\_i^t itself is never reset to the report: the agent's belief and its noisy report are different objects.

**Two layers of departure from the belief formula.** A report differs from the belief formula of section 3.5 for two reasons, and they behave differently in a swarm. One is noise from call to call: the same agent shown the same display twice writes slightly different numbers. The other is the agent's persistent reading of the problem, ε\_i of section 3.4, which is the same at every round. In simulation the first is drawn afresh at every round with precision τ\_g^call, the second once per type and problem with standard deviation σ\_g. A simulated report is also written on a grid of 0.05 and renormalised, as the LLMs write theirs (58% to 91% of their stated probabilities are multiples of 0.05), so that ties at the top occur as they do in real reports:

```latex
\hat p_i^t \;\sim\; \mathrm{Dirichlet}\big(\tau_g^{\mathrm{call}}\, p_i^t\big), \qquad p_i^t \text{ computed with } \varepsilon_i \text{ in the prior.}
```

The distinction matters because noise drawn afresh at every round makes agents switch answers at random and stumble on candidates by chance, whereas a persistent reading makes them consistent. In estimation the two are not separable trial by trial, because each trial is a separate problem: the likelihood of section 8.4 uses one precision τ\_g for both. τ\_g^call is measured directly by sending the same display many times (Stage 0, section 8.1), and σ\_g is then the value at which reports simulated from the fitted belief with both layers reproduce the observed dispersion (section 8.4).

**Assumption R (report and choice are independent given the belief).** The report p̂\_i^t and the action (a\_i^t, C\_i^t) are drawn independently given p\_i^t. This is what makes the likelihood of section 8.4 a product of two factors. It is a strong assumption for an LLM, which writes its probabilities and its answer in the same reply: the stated answer may coincide with the largest entry of the report more often than independent draws allow, because the model rationalises one with the other. Section 8.4 tests R in Stage 1 and registers an alternative, **R': the choice is made from the realised report**, with p̂\_i^t in place of p\_i^t in the first term of the utility. Under R' the belief still evolves as in sections 3.1 to 3.5; only the link between belief, report and choice changes.

### 3.7 The ideal values, and the hidden-profile bias

| Parameter | What it measures | Ideal value |
| --- | --- | --- |
| α\_g | weight on graded clues | 1 |
| ω\_g^P | weight of an own elimination clue | ∞ |
| ω\_g^R | weight of a relayed elimination clue | ∞ |
| β\_g^T | weight on what is new in a neighbour's message | β^T\*, defined below |
| β\_g^R | re-counting of an unchanged message | 0 |
| β\_g^M | weight on the agent's own last message | 0 |
| β\_g^F | extra weight on a neighbour's message when its answer has just changed | 0 |
| β\_g^C | extra weight on testimony when at most two candidates remain | 0 |
| τ\_g | precision of the probability report | (a measurement parameter, no ideal) |

The ideal β^T needs a definition, because it depends on what a neighbour's confidence reflects. If it reflected only clues independent of the agent's own, β^T = 1 would be right. In a hidden profile it does not: every neighbour's first message also reflects the shared graded clues, which the agent has already counted through αG, so β^T = 1 counts the shared evidence again once per neighbour. This is correlation neglect (Eyster and Rabin, 2010), which in groups of people produces the common-knowledge effect (Gigone and Hastie, 1993).

**The ideal weight β^T\*.** The generator (section 6.2) defines a joint distribution over the truth, the clues and their allocation to seats. Consider an ideal agent that knows this distribution and knows that each neighbour's round-0 message is the answer and confidence of a decisive agent applying the ideal update (α = 1, ω = ∞) to its own clues. At round 1 its posterior is

```latex
\bar\pi_i^1(x) \;=\; \Pr\big(x^\star = x \,\big|\, \mathcal{G},\, S_i,\, (m_j^0)_{j \in N(i)}\big),
```

computed by enumerating, or sampling, the allocations of unique clues that are consistent with what agent i holds. The ideal testimony weight is the weight that brings the model's round-1 belief closest to this posterior, with the other belief parameters at their ideal values, on average over the problems the generator produces:

```latex
\beta^{T\star} \;=\; \arg\min_{\beta \ge 0}\; \mathbb{E}\Big[\, \mathrm{KL}\big(\bar\pi_i^1 \,\big\|\, p_i^1(\beta)\big) \Big],
```

where p\_i^1(β) is the belief of Lemma 1 at round 1 with α = 1, ω^P = ω^R = ∞, β^R = 0 and β^T = β, and KL is the Kullback–Leibler divergence. β^T\* is computed for each design by simulation; it is lower the larger the share of a neighbour's confidence that comes from shared clues. An LLM's estimate is reported as the ratio β^T / β^T\*: above 1 the LLM over-counts its neighbours' answers, below 1 it under-uses them. The benchmark is defined at round 1, where neighbours' messages depend only on their own clues. At later rounds an ideal agent would also need a model of how its neighbours had updated, and no single ideal weight exists; there the estimate is reported without a benchmark.

## 4. Model A: payoffs and choice

At each round an agent chooses the answer and the citations that maximise one utility: its own probability that the answer is right, minus a cost for each neighbour it disagrees with without refuting that neighbour's answer, weighted by how confident that neighbour is, minus a small cost (or plus a small value) per clue cited, plus a value for keeping the clues and the answer of its own last message, minus a cost for changing its case while keeping its answer, a cost for taking up a clue it held at its last message but did not cite then, and a value for passing on a clue that has just arrived. The utility contains no true answer and no sum over past rounds; history enters through the belief, the record and the agent's own last message as displayed to it.

### 4.1 The utility at a round

Fix agent i and round t ≥ 1. Its environment gives its updated belief p\_i^t (section 3), its record ℛ\_i^t, and its neighbours' latest answers b\_j = a\_j^{t−1} with displayed confidences κ\_j = κ\_j^{t−1}, j ∈ N(i). For an answer a ∈ 𝒳 and a set of clues C ⊆ ℰ\_i^t with |C| ≤ M, define:

- **Refuted answers.** ref(C) is the set of candidates eliminated by at least one clue in C: ref(C) = {b ∈ 𝒳 : λ\_c(b) = 0 for some c ∈ C}.
- **Unexplained disagreements.** Neighbour j is in unexplained disagreement with (a, C) if b\_j ≠ a and b\_j ∉ ref(C): it states a different answer, and the agent cites nothing against it.

The utility of (a, C) at round t is

```latex
u_i^t(a, C) \;=\; p_i^t(a) \;-\; D_g \!\!\sum_{j \in N(i)}\!\! \kappa_j \,\mathbf 1\{b_j \neq a\}\,\mathbf 1\{b_j \notin \mathrm{ref}(C)\} \;-\; k^O_g\, |C^O| \;-\; k^R_g\, |C^R| \;+\; h_g\, |C \cap C_i^{t-1}| \;+\; c_g\, \mathbf 1\{a = a_i^{t-1}\} \;+\; \lambda^c_g\, \mathrm{pos}(a) \;-\; k^C_g\, \mathbf 1\{a = a_i^{t-1},\, C \neq C_i^{t-1}\} \;-\; k^D_g\, |C \cap \mathcal{D}_i^t| \;+\; k^N_g\, |C \cap \mathcal{N}_i^t| .
```

At round 0 there is no neighbour message and no citation, and u\_i^0(a) = p\_i^0(a).

The nine terms, each with its reason:

1. **p\_i^t(a), being right.** The agent wants its answer to be correct. It does not know which answer is correct, so it values each answer by its own probability that it is. This is the expected value of a payoff of 1 for a correct answer and 0 otherwise, computed under the agent's belief; the true answer itself never appears.
2. **D\_g Σ κ\_j · (unexplained disagreement), the cost of disagreeing without a reason.** For each neighbour whose latest answer differs from a, the agent pays D\_g times that neighbour's displayed confidence, unless it cites, in this round, a clue that eliminates the neighbour's answer. Three choices are built in.
   - Only the current round's citations count as a refutation. A refutation from an earlier round was made against an earlier situation and does not carry over.
   - The cost is weighted by the neighbour's confidence, not by the agent's own belief in the neighbour's answer. Disagreeing with a confident neighbour without a stated reason is costly even when the agent is sure the neighbour is wrong. This keeps the incentive to cite alive in exactly the case that matters: an agent that holds a decisive clue still gains by putting it on the table. A cost weighted by the agent's own belief would vanish there, since holding the clue already makes the agent believe the neighbour is wrong.
   - The neighbour's confidence carries that neighbour's history, through its own Bayesian updating.
3. **k^O\_g |C^O| + k^R\_g |C^R|, effort.** A cost per clue cited, one for the agent's own clues (C^O, the cited clues it held from the start) and one for clues it received from neighbours (C^R, the cited clues it would be relaying), with C = C^O ∪ C^R. The two costs are separate because an agent may treat passing on its own evidence and passing on evidence it was given differently, and the difference decides whether a clue travels more than one edge. The costs may be negative: an agent may like citing for its own sake, as a justification of its answer. With both costs positive, an agent cites only when citing pays.
4. **h\_g |C ∩ C\_i^{t−1}|, consistency of justification.** The agent values citing again a clue it cited in its own last message. Its last message is part of what it sees (section 6.3), so this is a reaction to its display, like every other term. An agent that has given its reasons dislikes changing them. With h\_g > 0 and the citation limit binding, an agent keeps citing the same clues, and a clue that reaches it later is passed on less readily.
5. **c\_g 1{a = a\_i^{t−1}}, consistency of answer.** The agent values stating again the answer it stated in its last message, beyond what its belief already implies.
6. **λ^c\_g pos(a), list order.** A small value for answers listed early. The LLMs always state a candidate their own report puts at the top (100% of trials), and when two candidates tie at the top (7% to 12% of reports) they state the one listed first 82% to 94% of the time; their reports themselves show no lean towards early candidates. List order therefore acts on the choice, as a tie-break, not on the belief.
7. **k^C\_g 1{a = a\_i^{t−1}, C ≠ C\_i^{t−1}}, keeping one's case.** A cost of citing a different list while stating the same answer as in the last message. An agent that keeps its answer keeps its justification; when it changes its answer the cost is waived, and it rebuilds its case from its whole record. In the swarms, an agent that kept its answer changed its citation list 5% of the time, one that changed its answer 60%.
8. **k^D\_g |C ∩ 𝒟\_i^t|, declined clues.** 𝒟\_i^t is the set of clues that were in the agent's record at its last message and that it did not cite then (from t = 2; clues that arrived at the last round are not in it). Each cited clue of this kind costs k^D\_g. A clue an agent passes over when it arrives is rarely taken up later: in the swarms, a relayed clue a neighbour lacked was passed on 56% to 75% of the time in the round after it arrived, 11% to 26% one round later, and 0% to 2% after two or more rounds.
9. **k^N\_g |C ∩ 𝒩\_i^t|, news.** 𝒩\_i^t is the set of relayed clues that arrived at the last round (cited by a neighbour at round t − 1). Each cited clue of this kind is worth k^N\_g. With their own history in front of them, agents pass on a clue that has just arrived far more often than in planted trials (81% in Stages 3 and 4 under the revised prompt, against 50% to 52% in Stages 2 and 2c), and a single value for all relayed clues cannot fit both; this term separates them (Annex B.10).

The consistency and news terms (h, c, k^C, k^D and k^N) do not give the agent's past actions a weight in a sum over rounds, and they do not make the agent value past payoffs. The utility is still the utility of the current round, maximised at the current round; what enters is the agent's own last message as displayed to it, in the same way as its neighbours' last messages enter the disagreement term. At round 0 there is no last message and both terms are zero. All may be zero; their values are estimated (sections 8.3 and 8.6).

**Own history.** The terms h, k^C, k^D and k^N concern the agent's own past citations, and they apply only when the earlier messages it is shown are its own. In a swarm, and in Stages 3 and 4 (sections 8.6 and 8.7), they always are. In the planted trials of Stages 2 to 2c the experimenter writes the agent's earlier messages, and the LLMs do not treat them as their own: relayed clues that the planted history did not cite are cited later 37% to 61% of the time, against 19% when the history is the agent's own. In those trials the four terms are set to zero, as for an agent with no past. Self-testimony (β^M) and the consistency of answer (c) are kept there, since a planted earlier answer is still a message the agent reads.

Utility is measured in units of probability of being right: D\_g is how many units of that probability one unexplained disagreement with a fully confident neighbour is worth, and k^O\_g and k^R\_g the same for one citation of each kind; h\_g and c\_g are values of the same units.

**Agents differ by the LLM they run.** The utility has the same form for every agent, but its parameters are those of the agent's type: agent i maximises its utility with D\_{g(i)}, k^O\_{g(i)}, k^R\_{g(i)}, h\_{g(i)} and c\_{g(i)}, chooses with noise η\_{g(i)}, holds the prior λ\_{g(i)} and σ\_{g(i)}, and updates its beliefs with α\_{g(i)}, ω\_{g(i)}^P, ω\_{g(i)}^R, β\_{g(i)}^T and β\_{g(i)}^R. Two agents in the same environment therefore believe and act differently when they run different LLMs: one may eliminate firmly with a relayed clue and dislike unexplained disagreement, another may defer to confident neighbours and rarely cite. A swarm of mixed types is a game between players with different utilities. What the model does not contain is an agent treating a neighbour differently according to the neighbour's LLM: the protocol hides model identities (section 6.3), so an agent cannot know them. Showing identities, and letting β^T and D depend on the pair of types, is a possible extension. It would multiply those parameters by the number of neighbour types and needs its own Stage 2 design.

**Why the choice of citations is part of the utility.** Citing is an action: at each round the agent decides which of the clues it has seen, if any, to put in front of its neighbours. Requirement R0 says every action is the choice that maximises the agent's utility, so the utility must say what a citation is worth to the agent. There are three ways to treat the decision, and only the third meets R0.

1. **A rule**, such as “cite the clues that support your answer”. This is behaviour imposed from outside rather than derived from optimisation, which R0 excludes, and its parameters would describe the rule rather than the agent.
2. **Citations with no consequence in the utility.** Every citation set would then be worth the same, apart from the effort cost. With k > 0 the agent would cite nothing, and with k = 0 it would be indifferent among all sets. The model would predict either no sharing or nothing about which clues are shared, and the channel on which discovery depends would be undetermined.
3. **Citations with a consequence in the utility.** This is the choice made here. A citation changes how the agent's own answer stands against its neighbours' answers: a disagreement with a refuting clue on the table costs nothing, one without costs D\_g κ\_j. The agent therefore cites exactly the clues that refute answers its neighbours hold against it, and no others (Lemma 4).

The consequence has to be of this kind because the agent is myopic (section 2.5). It does not value a citation for what the citation will make its neighbours believe at the next round, so the motive must act within the current round, and the only effect a citation has within the round is on the agent's standing against its neighbours' current answers. In words, agents explain their disagreements, as a person asked to defend a position cites the fact that rules out the alternative. The motive is self-interested, as the game requires: the agent shares evidence not to help its neighbours but because an unexplained disagreement costs it something. Whether LLMs behave this way is an empirical question, answered directly by the evidence-only arm, where no disagreement is visible (section 6.5), and by the sign of k (section 8.4). If LLMs cite as much without visible disagreement, the motive lies elsewhere and the utility must change.

**Under the justified-clue protocol** (section 6.8), every message carries exactly one clue, from round 0, and the clue may be any clue in the record, a shared witness statement included. The feasible set is then the pairs (a, c) with c one clue of the record, and the utility gains one term, + j^W\_g · w(a, c): w(a, c) = +1 if c is a witness statement naming a, −1 if it is a witness statement that does not, and 0 for a verified record. The other nine terms are unchanged. The disagreement term carries the logic of a refutation: a record that rules out a neighbour's different answer explains that disagreement and lowers its cost. Under the earlier protocols j^W\_g = 0.

### 4.2 The choice rule

The feasible set at round t ≥ 1 is 𝒜\_i^t = {(a, C) : a ∈ 𝒳, C ⊆ ℰ\_i^t, |C| ≤ M}. The agent chooses (a, C) with probability

```latex
\Pr\big((a_i^t, C_i^t) = (a, C)\big) \;=\; \frac{\exp\big(\eta_g\, u_i^t(a, C)\big)}{\sum_{(a', C') \in \mathcal{A}_i^t} \exp\big(\eta_g\, u_i^t(a', C')\big)} ,
```

and at round 0 it chooses a with probability proportional to exp(η\_g p\_i^0(a)). This is the logit (quantal) response: equivalently, the agent maximises η\_g u + ε with ε an independent standard Gumbel draw for each option (McFadden, 1974). As η\_g → ∞ the agent best-responds; as η\_g → 0 it chooses uniformly. With K ≤ 6 candidates and a record of at most about a dozen elimination clues, the feasible set has at most a few thousand elements, so these probabilities are computed exactly.

The noise is fresh at every round. Persistence enters only through the consistency terms of the utility and the self-testimony term of the belief, each estimated; any persistence beyond them shows up as a systematic error of the model (section 11).

**Round 0.** At round 0 an agent is alone with its own clues and its beliefs are flat. There the choice follows a separate rule: with probability q0\_g the agent names a top candidate of its evidence-based belief (ties at random); otherwise it chooses among the other answers in proportion to the logit probabilities above. The clue it sends is the model's own, given that answer. q0\_g is not estimated in the fit: it is the share of type g's Stage 1 replies that name a top candidate of the fitted belief (DeepSeek 0.78, Qwen 0.87, GLM 0.91, GPT 0.62). From round 1 on, the logit rule applies unchanged (section 9.9).

### 4.3 Best responses

The results below take η\_g → ∞. For an answer a, let B\_i^t(a) = {b\_j : j ∈ N(i), b\_j ≠ a} be the answers of the disagreeing neighbours, and w(b) = Σ\_{j: b\_j = b} κ\_j the total confidence behind answer b.

**Lemma 4 (what an agent cites).** Fix an answer a and suppose both citation costs are positive and h\_g = c\_g = k^C\_g = k^D\_g = k^N\_g = 0; below, k\_g stands for the cost of the clue concerned (k^O\_g for an own clue, k^R\_g for a relayed one). In a best response C to a:

1. every cited clue eliminates at least one answer in B\_i^t(a) that no other cited clue eliminates;
2. if every neighbour states a, nothing is cited;
3. if a clue in the record eliminates b ∈ B\_i^t(a), and no other answer in B\_i^t(a) competes for the limit M, then a clue eliminating b is cited if and only if D\_g w(b) > k\_g.

*Proof.* Given a, the utility of C is a constant plus D\_g Σ\_{b ∈ ref(C) ∩ B(a)} w(b) − k\_g |C|. (1) If a cited clue eliminated no answer of B(a) left unrefuted by the others, removing it would leave the first sum unchanged and raise utility by k\_g > 0. (2) If every neighbour states a, B(a) is empty, and the best C is the one with the smallest cost, C = ∅. (3) Adding one clue that eliminates b changes utility by D\_g w(b) − k\_g when b was unrefuted and the limit is not binding. ∎

Citation is thus driven entirely by disagreement. An agent puts a clue on the table only to refute an answer that a neighbour holds against it.

**Proposition 1 (when an agent stands against its neighbours).** Suppose every neighbour of agent i stated the same answer b at round t − 1, with total displayed confidence W = Σ\_{j ∈ N(i)} κ\_j, and let a ≠ b. Compare stating a, with the best citations, to stating b. Agent i prefers a if and only if

```latex
p_i^t(a) - p_i^t(b) \;>\; \begin{cases} \min\{D_g W,\; k_g\} & \text{if its record contains a clue that eliminates } b, \\[2pt] D_g W & \text{otherwise.} \end{cases}
```

*Proof.* Stating b creates no disagreement, so its best utility is p(b), with C = ∅. Stating a disagrees with every neighbour. If the agent can refute b, its best choice for a is either to cite one clue eliminating b, paying k\_g, or to cite nothing and pay D\_g W, whichever is smaller; that gives p(a) − min{D\_g W, k\_g}. If it cannot refute b, its utility for a is p(a) − D\_g W. Comparing with p(b) gives the condition. ∎

Proposition 1 separates the two forms of influence. **Informational** influence acts on p\_i^t: neighbours' confident answers have already raised the agent's belief in b through β^T and β^R. **Normative** influence is the threshold on the right: the agent needs its belief in a to exceed its belief in b by D\_g W to stand alone without a reason, but only by k\_g when it has a reason it can cite. The normative threshold grows with the number and the confidence of the neighbours who disagree, so well-connected agents face the strongest pressure, and a refuting clue removes almost all of it.

## 5. Model A: the swarm and discovery

The swarm is a Markov chain driven by the agents' choices. Under best responses, four results describe it. A swarm that starts unanimous never moves (Proposition 2). Without relayed clues the truth is never found (Proposition 3). With perfect learners, a refutable wrong answer is pushed back one edge per round (Proposition 4). And a swarm can stop only where every remaining disagreement is unrefutable (Proposition 5). Evidence moves only along disagreements, and normative pressure is what can still stop the truth.

**This section adds no behaviour.** The swarm is nothing but the agents of sections 3 and 4, each optimising its own utility at every round, connected by the fixed network G: what one agent sends at round t is part of what its neighbours see at round t + 1. Section 5.1 writes this composition down as a Markov chain. The propositions that follow are consequences of the utility, the belief update and the network, proved from them, not rules added to them. Assumptions B1 to B5 state when each result holds; they change nothing in the model. Annex A works through two swarms round by round, deriving every answer and every citation from the agents' optimisation.

### 5.1 The swarm as a Markov chain

The state at the end of round t is

```latex
X^t \;=\; \big(\, p_i^t,\; \mathcal{R}_i^{t+1},\; m_i^t,\; m_i^{t-1} \,\big)_{i = 1, \dots, N} ,
```

the beliefs, the records each agent will start the next round with, and the two latest messages (m^{−1} empty). Round t + 1 proceeds as follows, for every agent independently given X^t:

1. **Update.** The belief p\_i^{t+1} is computed from p\_i^t, the new clues 𝒩\_i^{t+1} and the neighbours' messages m\_j^t, m\_j^{t−1} (section 3). This step is deterministic.
2. **Choose.** The action (a\_i^{t+1}, C\_i^{t+1}) is drawn from the choice rule (section 4.2).
3. **Report.** The report p̂\_i^{t+1} is drawn from the Dirichlet distribution (section 3.6), independently of the choice given the belief, and the confidence κ\_i^{t+1} = p̂\_i^{t+1}(a\_i^{t+1}) is rounded to 5%.

The transition from X^t to X^{t+1} depends only on X^t, so (X^t) is a time-homogeneous Markov chain. Its law over rounds 0 to T is obtained by simulation, which section 9 compares with Model B.

### 5.2 Outcomes of a run

At each round t: **accuracy** A^t = (1/N) Σ\_i 1{a\_i^t = x\*}, the share of agents stating the truth; **consensus**, every agent stating the same candidate, and **correct consensus**, that candidate being x\*; **agreement along edges**, the share of edges whose ends state the same candidate; and the **stated set** 𝒜^t = {a\_1^t, …, a\_N^t}.

### 5.3 Discovery

**Definition 1.** A run exhibits **discovery** if x\* ∉ 𝒜^0 and x\* ∈ 𝒜^t for some t ≥ 1; **collective discovery** if, in addition, a strict majority states x\* at round T; and **complete discovery** if every agent states x\* at round T.

Only what interaction produced counts: the truth was absent from every first answer and appears later. In a valid hidden profile with decisive agents, x\* ∉ 𝒜^0 by H1, so every run that ends on x\* is a discovery.

### 5.4 Assumptions for the results

- **B1, decisive agents:** η\_g → ∞ for every type (best responses).
- **B2, signs:** α, β^T, β^R, D ≥ 0 and k > 0 for every type.
- **B3, shared graded clues:** every graded clue is in 𝒢, as in the main design.
- **B4, strict H1:** for every agent, its round-0 belief has a unique maximiser, and that maximiser is not x\*.
- **B5, perfect elimination and enough room:** ω^P = ω^R = ∞; every displayed confidence is at least some κ\_low > 0; both citation costs are positive, below D\_g κ\_low and below 1/(K − 1), and h\_g = c\_g = k^C\_g = k^D\_g = k^N\_g = 0; and M ≥ Δ(G), the largest degree in G.

### 5.5 Unanimity is absorbing

**Proposition 2.** Assume B1 and B2. If every agent states the same answer b at round 0, then every agent states b and cites nothing at every round.

*Proof.* By induction on t ≥ 1. Suppose all agents stated b at every round before t and nobody cited anything. Then no agent has a relayed clue, and every neighbour of every agent stated b at every earlier round. By Lemma 1, for x ≠ b, log p\_i^t(b) − log p\_i^t(x) equals the round-0 log-odds of b over x, which are positive because b was agent i's best response at round 0 (B1), plus β^T Σ\_j ℓ\_j^{t−1} and β^R Σ\_j Σ\_s ℓ\_j^s, which are non-negative by B2 and ℓ > 0. So b maximises p\_i^t. Stating b with C = ∅ gives utility p\_i^t(b), since no neighbour disagrees; any other action (x, C) gives at most p\_i^t(x) < p\_i^t(b), since the cost terms are non-negative. So every agent states b, and by Lemma 4(2) cites nothing. ∎

Under this utility, evidence moves only when agents disagree. A swarm whose agents all start on the same wrong answer stays there, whatever clues they hold, because nobody has a reason to cite anything. In the main design this case cannot arise, because the agent holding the clue that eliminates the decoy starts elsewhere (section 1.3). With finite η it is not absorbing but can be very persistent; a design that forces some initial diversity is a lever of section 10.

### 5.6 No discovery without relayed clues

**Proposition 3.** Assume B1 to B4. If ω\_g^R = 0 for every type, no agent ever states x\*.

*Proof.* Let b\_i be agent i's round-0 answer, the unique maximiser of p\_i^0 (B1, B4), so b\_i ≠ x\*. Suppose no agent stated x\* at any round before t; we show none states it at t. (i) Beliefs: by Lemma 2 applied to b\_i and x\*, the clue terms give the round-0 log-odds, which are strictly positive; the relayed term is zero because ω^R = 0; each message term has δ\_j^s = 1{a\_j^s = b\_i} − 1{a\_j^s = x\*} = 1{a\_j^s = b\_i} ≥ 0, since nobody stated x\*. So p\_i^t(b\_i) > p\_i^t(x\*). (ii) Costs: for any feasible C, every neighbour disagrees with x\*, since none stated it, while only those not stating b\_i disagree with b\_i; refutation by C is the same for both. So the cost of (x\*, C) is at least that of (b\_i, C). Hence u(b\_i, C) > u(x\*, C) for every C, and x\* is not a best response. ∎

Testimony and normative pressure can move a swarm among answers that agents already state; only relayed clues can bring it to an answer nobody stated.

### 5.7 The refutation front

**Proposition 4.** Assume B1, B2 and B5. Suppose that at round t ≥ 1 agent i's record contains a clue that eliminates a candidate b, and that a neighbour j stated b at round t − 1. Then:

1. agent i does not state b at round t, and cites a clue that eliminates b;
2. agent j's record contains a clue eliminating b from round t + 1 on, and j does not state b at any round from t + 1 on.

*Proof.* (1) With ω = ∞, a clue eliminating b sets p\_i^s(b) = 0 at every round s from its arrival on. Let a\* maximise p\_i^t; since p\_i^t(b) = 0, p\_i^t(a\*) ≥ 1/(K − 1). Let C' be a best citation set for b. By Lemma 4(1) each clue in C' refutes a distinct answer held by a neighbour disagreeing with b, so |C'| ≤ d\_i − 1, since j agrees with b. Let C'' = C' ∪ {c\_b}, with c\_b in the record eliminating b; then |C''| ≤ d\_i ≤ M by B5. Under (a\*, C''), neighbours stating b are refuted, neighbours stating a\* agree, and every other neighbour is refuted under C'' whenever it was under C'. Under (b, C'), the neighbours stating a\* or other answers are at best refuted as under C'. Hence u(a\*, C'') − u(b, C') ≥ p\_i^t(a\*) − p\_i^t(b) − k = p\_i^t(a\*) − k ≥ 1/(K − 1) − k > 0 by B5. So b is not a best response. Agent i states some a ≠ b, and b is among the answers of its disagreeing neighbours, with total confidence at least κ\_j ≥ κ\_low. Since M ≥ d\_i, the limit does not bind, and adding a clue eliminating b, if none is cited yet, raises utility by at least Dκ\_low − k > 0. So a clue eliminating b is cited. (2) Agent j sees i's citations of round t at round t + 1, so its record contains a clue eliminating b from then on, records never shrinking. Applying the first claim of (1) to j at each later round shows that j never states b again. ∎

**Corollary (one edge per round).** Under the same assumptions, let i = v\_0, v\_1, …, v\_r be a path, let v\_0's record eliminate b at round t, and suppose each v\_s (s ≥ 1) states b at every round until its record eliminates b. Then v\_s's record eliminates b by round t + s, and v\_s states b at no round from t + s on.

*Proof.* By induction on s, using Proposition 4 with i = v\_{s−1} at round t + s − 1 and j = v\_s, which stated b at round t + s − 2. ∎

A refutable wrong answer is pushed back through a region that holds it at one edge per round, and the clue that refutes it travels with the front. Every wrong candidate is refutable in an eliminating problem; x\* never is, since no true clue eliminates it.

### 5.8 Where a swarm can stop

**Proposition 5.** Assume B1, B2 and B5. If the profile of answers is the same at every round from t − 1 on, then on every edge (i, j) with a\_i^t ≠ a\_j^t, neither agent's record at round t contains a clue that eliminates the other's answer.

*Proof.* Suppose that on such an edge agent i's record at round t contains a clue eliminating b = a\_j^t. Since the profile is constant from t − 1 on, j stated b at round t − 1. By Proposition 4(2), j does not state b at round t + 1, so the profile changes at t + 1, a contradiction. The same argument applies with i and j exchanged. ∎

Two things can therefore stop a swarm short of the truth. One is an unrefutable disagreement, where the clues that would settle it sit with agents who are not on that edge and have no disagreement of their own to carry them across. The other is normative pressure on an agent that holds x\*: x\* can never be refuted, but an agent that states it without a refuting clue against its neighbours' answer, and whose belief margin is below D\_g W (Proposition 1), is pushed back into line. Both are measurable, and both are design targets (section 10).

## 6. Model B: the LLM swarm

Model B runs real LLM agents through the game of section 2 on generated hidden-profile problems. At every round each agent is shown everything it has seen so far (every clue in its record and every message its neighbours have sent), and it reports a probability for each candidate, states an answer, and cites up to three clues. The prompt states the goal and the rules, and nothing about how to behave towards neighbours, so that disagreement aversion and citation effort are measured rather than instructed.

### 6.1 Agents

The agent models are four LLMs (DeepSeek, Qwen, GLM, Kimi), one type each. Seats are assigned to types by a design that balances types across positions of different degree. Every call uses the same fixed temperature, 0.7, registered in advance; a model that only runs at its own fixed temperature keeps it, and this is recorded. A positive temperature gives the logit noise of section 4.2 a real source. At temperature 0, choices are nearly deterministic within a problem, and the model would have no account of how the remaining variation arises. The decisiveness η\_g is estimated at this temperature, and it measures the combined effect of the model's sampling noise and its own sharpness. Nothing in the specification claims that η\_g is the same at another temperature: the temperature is held fixed in every stage, every swarm and every design of section 10.

**A second line-up.** For the final validation, a second line-up replaces Kimi with GPT (gpt-5.6-luna, reasoning off, at the same temperature 0.7), the other three seats unchanged. It tests whether results depend on one provider. GPT's single-agent stages were collected under the same designs, and the training and development swarms were re-run on the same problems and seats with GPT in Kimi's place (Annex B.17).

### 6.2 Problems

Problems are produced by a generator program, so that every clue's likelihood vector is known exactly.

1. **A fictional world.** K candidates (people, sites or projects with invented names) and a table of their attributes. Fiction ensures that no model can know x\* from training.
2. **The truth.** x\* is drawn uniformly from the candidates.
3. **Shared graded clues.** Witness statements with a stated reliability (“a witness who is right four times in five reports that …”), chosen so that they favour d, then d₂, and x\* least (section 1.3). Each λ\_c is computed from the stated reliability and the attribute table.
4. **Unique elimination clues.** True statements about x\*'s attributes, each inconsistent with one or more other candidates; every candidate except x\* is eliminated by at least one.
5. **Allocation.** Elimination clues are dealt to agents so that the problem has the intended depth (section 1.3), and H1, H2 in its eliminating form, and H3 are verified by computation.
6. **Identifiers.** Each clue has a random four-character identifier, so that a clue cannot be cited by guessing.

The generator's parameters (K, N, depth, numbers of shared and unique clues, witness reliabilities) are the design variables of sections 9 and 10.

**The one-clue standard.** All current work uses 6 or 7 candidates (5 or 6 verified records, each held by 2 or 3 agents) and at most one clue per message. With fewer candidates and three clues per message, sharing stopped mainly because nothing was left to share; with one clue per message and more records than an agent can send, a clue has value and sending it is a real choice. Earlier results with three clues per message are kept in Annex B as development history.

### 6.3 What an agent is shown

Every call returns a structured reply with a probability for each candidate, an answer, and (from round 1) a list of up to M clue identifiers (M = 3, or 1 in the pilot cells; the limit is stated in the system message and in the reply instructions).

**Round 0.** The scenario; the list of candidates; the rules (section 2.2), including that the shared clues are known to every agent and that its neighbours will see its answer, its confidence and the clues it cites; the shared clues; and its own clues. It is asked to report how likely each candidate is and to state its answer. No citation is asked for (section 2.3).

**Round t ≥ 1.** Everything shown at round 0, plus:

- **its record**: every clue it has seen, each with its identifier, its text, and its origin (shared, its own, or received from a neighbour at round s);
- **the history of its neighbours' messages**: for each neighbour, labelled “Neighbour 1”, “Neighbour 2” and so on, a row per earlier round with the answer, the confidence rounded to 5%, and the identifiers of the clues cited;
- **its own earlier messages**: answer, confidence and citations at each earlier round.

Showing the whole history at every round is what makes the agent's information accumulate as in section 3: the agent has, at every round, all the information its Bayesian belief is built from. The order of neighbours is fixed within a problem and drawn at random across problems. Neighbours are never identified by model.

**The instruction is neutral.** The agent is told that its goal is to give the answer it believes is correct, and how the protocol works. It is not told to justify disagreements, to agree with others, or to cite in any particular way. Whether and how much an LLM dislikes unexplained disagreement (D\_g) and how readily it cites its own and relayed clues (k^O\_g and k^R\_g) are what the experiment measures. An instruction such as “when you disagree with a neighbour, cite a clue that rules out its answer” would change those parameters; it is a design lever that needs its own measurement (section 10.3).

**The prompt as used (protocol version ls-1).** The system message, identical at every round, for the full arm (the other arms change only the two lines on what neighbours see):

```text
You are one of several agents working on the same problem over several rounds. Your goal is to give the answer you believe is correct.

How the exercise works:
- There are K candidates and exactly one of them is the correct answer.
- Every agent holds the same shared clues. Each agent may also hold clues of its own, which no other agent sees unless that agent cites them. You do not know which clues other agents hold.
- Each agent is connected to a few other agents, its neighbours. You are told nothing about them except their messages.
- At every round, every agent reports a probability for each candidate, states an answer, and, from round 1 on, may cite up to 3 clues from its record by their identifiers. Only clues in your record can be cited.
- After each round your neighbours see your answer, your confidence (the probability you give to your answer, rounded to the nearest 5%), and the full text of any clues you cite. You see the same about your neighbours.
- Cited clues are shown with their exact text. No other message passes between agents.

Reply with one JSON object and nothing else.
```

The round message opens with the scenario and the sentence “The clues are true statements; witness statements can be mistaken, verified records cannot.” It then lists the candidates; the record in three groups (shared clues, the agent's own clues, clues received from neighbours, each marked “cited by Neighbour k at round s”); every earlier message of every neighbour; the agent's own earlier messages; and the reply format, {"probabilities": {…}, "answer": "…", "cite": \[…\]}, with “cite lists 0 to 3 clue identifiers from your record”.

### 6.4 What the protocol enforces

- A cited identifier is accepted only if the clue is in the agent's record; others are dropped, and their rate is reported as a quality measure.
- Neighbours see the canonical text of a cited clue from the clue bank, never a paraphrase. A citation cannot distort or invent evidence.
- No free text passes between agents. Free text would carry inferences and opinions that Model A does not represent; it is a planned extension (section 11).

### 6.5 Display arms

The same protocol is run with three displays. They switch parts of the game on and off, so they test its mechanisms as well as its predictions.

| Arm | Neighbours' answers and confidences | Neighbours' cited clues | What Model A predicts |
| --- | --- | --- | --- |
| Full | shown | shown | the game as specified |
| Answers only | shown | hidden | informational and normative influence from answers; no clue is relayed, so by Proposition 3 no discovery |
| Evidence only | hidden | shown | no visible disagreement, so no reason to cite (Lemma 4); evidence moves only by noise |

The evidence-only arm is a direct test of the disclosure motive. If LLMs cite there as much as in the full arm, citation is not driven by disagreement, and the utility of section 4 is wrong in a specific, identifiable way.

### 6.6 What is recorded

For every agent and round: the reported vector p̂\_i^t, the answer a\_i^t, the citation list C\_i^t, the exact display shown, and the record ℛ\_i^t computed by the protocol. The confidence is κ\_i^t = p̂\_i^t(a\_i^t), rounded to 5% as neighbours see it.

### 6.7 A proposed revision of the prompt

A revised wording of the system message was adopted on 28 November 2026 as protocol ls-2, with agents still shown every earlier round. Every result in this document so far, and every fitted parameter, is for protocol ls-1 above; Stages 0 to 4, the training swarms and the development swarms are collected again under ls-2 before any validation, and data from the two protocols are never fitted together. The re-collection is done (Annex B.9 records what the new wording changed in the agents, B.10 the model fitted to it).

The revision has four aims: to state that every agent, not only this one, wants the right answer; to put the rule on clue quality in the system message rather than only in the round message; to say that neighbours' messages are sent after each agent decides and carry the clues it chooses to share; and to end with what each decision rests on. Four points of the first draft were corrected so that the text says exactly what the agent is shown.

1. **Shared clues and received clues are different.** “Shared clues” are the witness statements every agent holds from the start. Clues cited by neighbours are a third kind: they enter the record when cited, and can be cited on. A line saying that every agent holds the clues shared by its neighbours would merge the two.
2. **The whole history is shown.** The agent sees every earlier message of every neighbour and its own earlier messages, so the basis of a decision is “messages at earlier rounds”, not “at the immediately preceding round”. Showing only the last round would be a different design, with agents of one-round memory, and would remove the repetition term β^R.
3. **Citing stays optional.** “Must provide clues” would read as an obligation to cite and would change k^O and k^R; the agent may share none.
4. **The report is complete.** A message contains a probability for every candidate, an answer, and from round 1 up to three cited clues; confidence is the probability given to the answer, rounded to 5%.

All clues are true statements. A witness statement truly reports what a witness said and how often that witness is right, and the witness can be wrong (by design, the shared witnesses usually favour a wrong candidate); a verified record is always correct and rules out one candidate.

The revised system message (full arm):

```text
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

The wording leans towards sharing (“the clues they decide to share”), which may itself change how readily clues are relayed. That is acceptable, since the model is fitted to whatever the agents do, but the revision is a change of the experiment and not of the model, and it is decided before a validation is registered.

### 6.8 The prompt in use: one clue against a different answer

The protocol now in use (ls-4) asks every agent to give, with its answer, the one clue that best shows why a neighbour's different answer is wrong. Section 12 reports why: on identical problems and seats, this instruction nearly doubled the share of fully correct swarms over the optional sharing of section 6.7, while an instruction to justify one's own answer reduced it to almost nothing. Each agent sees its neighbours' messages and its own from the last two rounds; every clue received stays in its record. The system message, with K filled per problem:

```text
You are one of several agents working on the same problem over several rounds. Every agent's goal is to give the answer it believes is correct.

How the exercise works:
- There are K candidates and exactly one of them is the correct answer.
- All clues are true statements of two kinds. A witness statement reports what a witness said and how often that witness is right; the witness can be mistaken. A verified record is always correct and rules out one candidate.
- Each agent is connected to a few other agents, its neighbours. You are told nothing about your neighbours except the messages they send after each round: their answer, their confidence, and one clue.
- Every agent holds the same shared clues from the start. Each agent may also hold clues of its own, which no other agent sees unless that agent gives them. You do not know which clues other agents hold. A clue given by a neighbour enters your record, and you may give it in turn.
- At every round, every agent gives a probability for each candidate, states an answer, and gives one clue from its record: the clue that best shows why a neighbour's different answer is wrong. If no neighbour gave a different answer (as at round 0), it gives the clue it judges most useful to its neighbours for finding the correct answer.
- Every agent knows that each clue it receives is meant to show why a different answer is wrong, not to argue for the sender's own answer.
- After each round your neighbours see your answer, your confidence (the probability you give to your answer, rounded to the nearest 5%), and the full text of your clue. You see the same about your neighbours.
- You are shown your neighbours' messages and your own from the last 2 rounds. Every clue you have received stays in your record.
- At each round, decide on the basis of your own reasoning, the clues in your record, and your neighbours' messages.
- Reply with one JSON object and nothing else.
```

In the round message, each neighbour's line gives the round, the answer, the confidence and then "Clue against a different answer \[ID\]:" followed by the clue's full text. The reply is a JSON object with the probabilities, the answer and the field "clue"; a reply without a clue from the record is asked once more.

## 7. How the two models correspond

Each type has twenty estimated parameters (twenty-one under the justified-clue protocol of section 6.8, which adds j^W) and two that split the report noise, twenty-three per type and ninety-two in all for four LLMs, and every one is matched to a quantity recorded in Model B and estimated from single agents. Swarm outcomes are used only to check coverage and to validate.

### 7.1 Parameters

| Block | Parameter | Role in Model A | Observed in Model B as | Estimated in |
| --- | --- | --- | --- | --- |
| Belief | α\_g | weight on graded clues | how reported probabilities follow the shared witness clues | Stage 1 |
| Belief | ω\_g^P | weight of an own elimination clue | drop in the reported probability of a candidate one of the agent's own clues eliminates | Stage 1 |
| Belief | ω\_g^R | weight of a relayed elimination clue | the same drop when the clue arrived through a neighbour's citation | Stage 2 |
| Belief | β\_g^T | weight on what is new in a neighbour's message | shift of reported probabilities when a neighbour's answer or confidence changes | Stage 2 |
| Belief | β\_g^R | re-counting of unchanged messages | shift of reported probabilities with the number of rounds a neighbour has repeated the same message | Stage 2 |
| Report | τ\_g | precision of the probability report | scatter of reported vectors around the fitted belief | Stages 1 and 2 |
| Choice | η\_g | decisiveness | how sharply stated answers and citations follow utility | Stages 1 and 2 |
| Choice | D\_g | cost of an unexplained disagreement | stating neighbours' answer although the reported belief favours another, more so when the neighbours are confident and when the agent cannot refute them | Stage 2 |
| Choice | k\_g^O | cost of citing one of the agent's own clues | how many own clues are cited, given what they would refute | Stage 2 |
| Choice | k\_g^R | cost of citing a relayed clue | how many relayed clues are cited, given what they would refute, beside the own clues available | Stage 2 |
| Choice | h\_g | consistency of justification | citing again a clue cited in one's own last message, beside clues not cited before | Stage 2c |
| Choice | c\_g | consistency of answer | stating again one's own last answer beyond what the reported belief implies | Stage 2c |
| Choice | λ^c\_g | list order in the choice | which of the candidates tied at the top of the report is stated | Stages 1 and 2 |
| Prior | λ\_g | leaning towards candidates listed early | reported probabilities by the candidate's place in the displayed list | Stages 1 and 2 |
| Report | τ\_g^call | precision of call-to-call noise | scatter of reports when the same display is sent many times | Stage 0 |
| Prior | σ\_g | size of the agent's persistent reading of a problem | scatter of reports around the fitted belief beyond call-to-call noise | Stages 0 to 2 (simulated moments) |
| Belief | β\_g^M | self-testimony: weight on the agent's own last message | shift of reported probabilities towards the agent's own earlier answer, growing with its earlier confidence | Stages 2c, 3 and 4 |
| Belief | β\_g^F | fresh testimony: extra weight on a neighbour who has just changed answer | shift towards a neighbour's new answer beyond the shift towards an unchanged one | Stages 2, 2b and 3 |
| Belief | β\_g^C | testimony as a tie-break when at most two candidates remain | shift towards neighbours' answers when the agent's own record leaves one or two candidates standing | Stages 2, 3 and 4 |
| Choice | k^C\_g | cost of changing one's case while keeping one's answer | how often the citation list changes when the answer does not, against when it does | Stages 3 and 4 |
| Choice | k^D\_g | cost of taking up a clue declined at the last message | citing of clues held but not cited at the last message, against clues that have just arrived | Stages 3 and 4 |
| Choice | k^N\_g | value of passing on a clue that arrived at the last round (own history only) | citing of just-arrived clues, against clues held longer and against planted trials | Stages 3 and 4 |
| Choice | j^W\_g | value of a witness statement that names the answer (justified-clue protocol only) | choice of a witness statement naming the stated answer, against one that does not and against records | Stages 1, 2 and 4 |

### 7.2 What is fixed, not estimated

Nature's prior π\_0, from which the generator draws x\*, is uniform by design; the agents' prior π\_{0,i} of section 3.4 is a property of the LLMs and is estimated. The confidence clip \[1/K + 0.01, 0.99\], the probability floor 0.005, the citation limit M (3, or 1 in the pilot cells), the temperature 0.7 and the rounding of displayed confidence to 5% are protocol constants, registered once. Every clue's likelihood vector λ\_c is computed by the generator and is never estimated.

### 7.3 States

Every component of Model A's state X^t is recorded in Model B (records, messages, confidences) except the belief p\_i^t, which is latent and is measured through the report p̂\_i^t with the Dirichlet model of section 3.6. Model A has no other hidden variable: given the beliefs, actions and reports are drawn independently across agents and rounds.

## 8. Identification and estimation

All twenty parameters of a type (twenty-one under the justified-clue protocol, which does not use Stage 3) are estimated by one exact likelihood over single-agent trials: Stage 1 (round 0 only), Stage 2 (planted environments at later rounds), Stage 3 (short chains in which the agent's earlier messages are its own) and Stage 4 (replays of real training swarms to one fresh agent), after a validation stage (Stage 0). Because beliefs are reported, the belief parameters are identified from reports and the choice parameters from choices given beliefs (Propositions 6 and 7). Without reports, informational and normative influence would be separated only by functional form (the remark after Proposition 7).

### 8.1 Stage 0: validating the task and the reports

Each check has a threshold registered in advance.

1. **The pooled clues are usable.** Each model alone receives all the clues of a problem and states an answer. It must state x\* on at least 90% of 40 problems; otherwise the generator is simplified (fewer candidates or clues) until it does. If the models cannot combine clues when nothing needs sharing, no swarm result is about sharing.
2. **The hidden profile misleads the models.** Each model alone receives one seat's clues. It must state a candidate other than x\* on at least 80% of 40 problems: H1 checked on the LLMs.
3. **Reports track behaviour.** On 40 inputs, each model is called 20 times. The frequency of each answer is compared with the mean reported probability; if the mean absolute difference over candidates exceeds 0.15 for a model, that model's beliefs are measured by answer frequencies instead of reports. Because Model A has answers follow the logit of the belief rather than the belief itself, frequencies are sharper than mean reports even for an agent that obeys the model exactly; the check is therefore also computed against the logit of the mean report, with one decisiveness per model, and the switch to frequencies is made only if that version fails too. The same repeated calls measure the call-to-call precision τ\_g^call of section 3.6: the Dirichlet precision of the twenty reports on one input around their own mean, estimated by maximum likelihood over the forty inputs of a model.

### 8.2 Stage 1: round 0

Single agents receive round-0 prompts from generated problems, with the number of shared graded clues and of own elimination clues varied (300 trials per type). Only the round-0 terms are active. Stage 1 identifies α\_g and ω\_g^P from reports (Lemma 2 with the message terms at zero), τ\_g from their scatter, and η\_g from how answers follow beliefs (the choice set is the candidates; there is no citation at round 0).

### 8.3 Stage 2: planted environments

A single agent receives a round-t prompt in which the experimenter writes the whole history it is shown: its record, its neighbours' messages at every earlier round, and its own earlier messages (1,200 trials per type, 400 per display arm). The factors are varied independently:

| Factor | Levels |
| --- | --- |
| Round of the planted environment | 1 to 5 (one to five rounds of history) |
| Number of neighbours | 1, 2, 3, 4 |
| Neighbours' latest answers | all the decoy; split between the decoy and another candidate; one neighbour on x\*; one neighbour on a candidate nobody else states |
| Neighbours' histories | unchanged for every round; changed at the last round; changed at each of the last two rounds; same answer with rising confidence |
| Neighbours' latest confidences | 40%, 60%, 80%, 95% |
| Relayed elimination clues in the record | 0 to 5, arriving at planted rounds, each eliminating a neighbour's answer (refutable) or a candidate nobody states |
| Elimination against testimony | an elimination clue in the record (own or relayed) eliminates the answer that 1 to 4 neighbours state at 80% or 95% |
| Display arm | full, answers only, evidence only |

**Stage 2b, the coverage supplement.** 400 further trials per type extend the ranges above where real displays were found to fall outside them (section 8.5): neighbours' confidences of 20% and 100%, a neighbour who changed answer at each of the last three rounds, and testimony at 100% against an elimination clue in the record. Stage 2b is fitted together with Stage 2.

**Stage 2c, the agent's own earlier messages.** In Stages 2 and 2b the agent's own earlier messages are planted at a fixed answer and without citations, which leaves h\_g and c\_g of section 4.1 unidentified. In 400 further trials per type, at rounds 2 to 5, the agent's own earlier answer is varied (the answer its private clues favour, the decoy, a neighbour's answer, or another candidate) and so are its own earlier citations (zero to three clues that were in its record at the time and do not eliminate its answer then). Records hold up to five relayed clues, so the citation limit often binds and keeping or changing earlier citations is a real choice. Stage 2c is fitted together with Stages 1, 2 and 2b.

Two coherence rules hold throughout: a planted neighbour never cites a clue that eliminates its own answer, and a relayed clue appears in the record only at a round at which some neighbour cited it.

**Proposition 6 (the belief parameters are identified).** Suppose the configurations of the design give regressor vectors (ΔG, Δn^P, Δn^R, Σ\_j ℓ\_j^{t−1} δ\_j^{t−1}, Σ\_j Σ\_s ℓ\_j^s δ\_j^s) of Lemma 2 that span ℝ^5 over configurations and pairs of candidates. Then α\_g, ω\_g^P, ω\_g^R, β\_g^T and β\_g^R are identified, and so is τ\_g.

*Proof.* Under the measurement model, E\[p̂ | configuration\] = p, so each configuration's belief is identified as its mean report. By Lemma 2, each log ratio of the belief is linear in the five parameters with the regressor vector as coefficients. If these vectors span ℝ^5, the system has exactly one solution. Given p, each Dirichlet component has variance p(1 − p)/(τ + 1), which identifies τ. ∎

The design meets the rank condition because each regressor is driven by its own factor. In particular, β^T and β^R are separated by the neighbours' histories: a neighbour who has held the same message for three rounds moves the belief by β^T + 3β^R per unit of log-odds, and one who has just changed moves it by β^T plus re-counting of its earlier messages.

The three further belief weights of section 3.3 are identified in the same way, each by a regressor that the designs vary on its own: the agent's own earlier answer and confidence (Stages 2c, 3 and 4) for β^M, neighbours who changed answer at the last round (Stages 2, 2b and 3) for β^F, and records that leave one or two candidates standing (Stages 2, 3 and 4) for β^C.

**Elimination weights beyond the reach of reports.** Once a clue drives a reported probability to the floor of 0.005, a larger ω makes no difference to the report. With the other candidates equally likely this happens when e^(−ω) ≈ 0.005(K − 1), at ω ≈ 4.2 for K = 4 and 3.7 for K = 6, so reports alone identify ω only up to about 4. Choices identify it further. In the trials of the factor *elimination against testimony*, the eliminated candidate is the answer of up to four neighbours at 95% confidence. By Lemma 2 their testimony adds β^T Σ\_j ℓ\_j to that candidate's log-odds, where each ℓ\_j at 95% is log(0.95 × 3 / 0.05) ≈ 4.0 for K = 4, so up to about 16 β^T in all. How often agents still reject the candidate, as testimony grows, identifies ω up to that level by Lemma 2 and Proposition 7, β^T being identified from the other factors. If agents reject it at every level, ω is reported as exceeding 16 β^T. That bound is larger than any opposing evidence the designs of sections 9 and 10 can produce, since none gives a candidate more than four confident neighbours; ω is then set to ∞ in simulation, a choice registered with the bound that justifies it.

**Proposition 7 (the choice parameters are identified given beliefs).** For two feasible actions (a, C) and (a', C'), let U(a, C) = Σ\_j κ\_j 1{b\_j ≠ a} 1{b\_j ∉ ref(C)} be the confidence-weighted count of unexplained disagreements. Then

```latex
\log \frac{\Pr(a, C)}{\Pr(a', C')} \;=\; \eta_g\big[p_i^t(a) - p_i^t(a')\big] \;-\; \eta_g D_g \big[U(a, C) - U(a', C')\big] \;-\; \eta_g k^O_g \big[|C^O| - |C'^O|\big] \;-\; \eta_g k^R_g \big[|C^R| - |C'^R|\big] \;+\; \eta_g h_g \big[H(C) - H(C')\big] \;+\; \eta_g c_g \big[S(a) - S(a')\big] \;+\; \eta_g \lambda^c_g \big[\mathrm{pos}(a) - \mathrm{pos}(a')\big] \;-\; \eta_g k^C_g \big[X(a, C) - X(a', C')\big] \;-\; \eta_g k^D_g \big[|C \cap \mathcal{D}_i^t| - |C' \cap \mathcal{D}_i^t|\big] \;+\; \eta_g k^N_g \big[|C \cap \mathcal{N}_i^t| - |C' \cap \mathcal{N}_i^t|\big],
```

with H(C) = |C ∩ C\_i^{t−1}|, S(a) = 1{a = a\_i^{t−1}} and X(a, C) = 1{a = a\_i^{t−1}, C ≠ C\_i^{t−1}}. If the vectors of the ten brackets span ℝ^10 over the design, η\_g, D\_g, k^O\_g, k^R\_g, h\_g, c\_g, λ^c\_g, k^C\_g, k^D\_g and k^N\_g are identified. The three terms on the agent's own past citations (h, k^C, k^D, k^N) are identified from Stages 3 and 4, where the agent's earlier messages are its own (section 4.1, own history). The design separates the two citation costs because Stage 2 places relayed clues in the record beside the agent's own.

*Proof.* The log-odds of the logit rule are η times the utility difference, which is the displayed expression. If the bracket vectors span ℝ^3, the coefficients η, ηD and ηk are unique, and since η > 0 so are D and k. ∎

The design spans these directions because beliefs, neighbours' confidences, refutability and the size of the record vary independently. D has a distinctive signature that the design exploits: the effect of neighbours' confidence on the agent's answer should vanish when the agent holds a clue refuting their answer, since it can then cite it at cost k (Proposition 1). This is a testable restriction of the model, not an assumption of the estimation.

**Remark (why beliefs must be reported).** If only answers and citations were observed, the parameters that move beliefs (β^T, β^R) and the parameter that moves choices beyond beliefs (D) would both act through the neighbours' answers and confidences. They would then be separated only by functional form: testimony enters the belief through exponentials (section 3), D enters the utility linearly. Separation by functional form alone is fragile, since a modest error in either form would shift weight from one to the other. With reports, β^T and β^R are fixed by the beliefs (Proposition 6) before D is estimated from choices (Proposition 7).

### 8.4 The likelihood

For one type, θ is the twenty parameters of section 7.1 (twenty-one with j^W). Each trial contributes the Dirichlet density of its report and the logit probability of its action, independent given the belief:

```latex
\log \mathcal{L}(\theta) \;=\; \sum_{\text{trials}} \Big[ \log \mathrm{Dir}\big(\hat p \,\big|\, \tau\, p_\theta\big) \;+\; \log \Pr\nolimits_\theta\big(a, C \,\big|\, p_\theta\big) \Big],
```

where p\_θ is the belief computed from the trial's display by Lemma 1. There is no unobserved variable to integrate, so the likelihood is exact. It is maximised under bounds that keep every parameter where it has meaning (α, ω, β^T, β^R, D non-negative; η, τ positive; k unrestricted in sign, so that a taste for citing can show up as k < 0). Standard errors come from 200 bootstrap replications that resample problems, not trials.

**Checks on the functional forms.** 20% of Stage 2 trials, drawn before estimation, are held out. On them, two alternatives are compared by held-out log score: a linear belief update (belief as a weighted average of distributions) against the log-linear one, and testimony divided by the number of neighbours against testimony summed. An alternative replaces the specification only if it improves the held-out log score by more than 0.02 per trial, a threshold registered in advance.

**Test of assumption R.** Under R (section 3.6), the probability that a trial's stated answer is the largest entry of its report is a known function of the parameters: the answer and the report are drawn independently around the same belief. Stage 1 compares the observed frequency with this prediction, with a 95% interval from the bootstrap of section 8.4. If the observed frequency lies above the interval for a type, the alternative R' (the choice made from the realised report) replaces R for that type, provided it also has the better held-out log score. The decision is made for each type and registered before any swarm is run.

**Development fits and the registered fit.** While the model is being developed, fits are run without bootstrap replications, for speed. The test of R then cannot be run, and each type keeps the choice between R and R' made by the last fit that ran it (R' for DeepSeek, GLM and Kimi; R for Qwen). The registered fits of section 9.8 were run the same way, keeping these choices; GPT, which had no earlier fit, was tested with 30 replications and follows R' (Annex B.17).

**Splitting the report noise.** The likelihood above uses one precision τ\_g for every departure of a report from the belief formula. After the fit, τ\_g^call is taken from Stage 0 (section 8.1), and σ\_g is estimated by simulated moments: for each candidate value of σ\_g, reports are simulated for every trial from the fitted belief, with a persistent reading ε \~ N(0, σ\_g^2) per candidate and call-to-call noise at τ\_g^call, and σ\_g is the value at which the simulated within-trial dispersion of log(report / belief), over candidates where both exceed 0.02, equals the observed one. Simulation of swarms then uses τ\_g^call and σ\_g in place of τ\_g (section 3.6).

**Diagnostic: a lean towards the truth.** The fit is repeated with one more regressor in the belief, 1{x = x\*}. Its coefficient measures whether agents lean towards the true answer beyond what their clues and their prior justify. It is reported with a bootstrap interval and never used in simulation: Model A contains no knowledge of the truth.

### 8.5 Training swarms

A set of real swarms, on problems and setups reserved for this purpose and never used in validation, serves one purpose: coverage. The displays that real agents receive are compared with the planted ranges (numbers of neighbours, answer compositions, histories, confidences, relayed clues). If more than 10% of real displays fall outside them, Stage 2 is extended before validation (Stage 2b, section 8.3). No parameter is fitted on swarm outcomes. The training swarms also supply the displays that Stage 4 replays to single agents (section 8.7); the parameters are still fitted on those single agents' replies.

**Development swarms.** A second set of real swarms, also on reserved problems, is used to choose between revisions of the model before a validation is registered: the decision rules of section 9.4 are applied to them with the candidate parameters, as a check and not as a validation. Development swarms are never reused as validation swarms, and validation swarms, once their results have been seen, are never used to revise the model; a revised model is validated on a fresh set of problems.

### 8.6 Stage 3: short chains with the agent's own history

In Stages 2 to 2c the agent's earlier messages are written by the experimenter, and the LLMs do not treat them as their own (section 4.1, own history). Stage 3 measures the terms that concern the agent's own past. One agent is called at rounds 0, 1, 2 and 3 on the same problem, and at every round the earlier messages it is shown are its own replies. After its round-1 reply, one change is planted in what its neighbours say at round 1, chosen given the agent's round-1 answer:

| Condition | Share of chains | What the neighbours do at round 1 |
| --- | --- | --- |
| Quiet | 20% | repeat their round-0 messages |
| A record against another candidate | 30% | one neighbour cites a new verified record ruling out a candidate other than the agent's answer |
| A record against the agent's answer | 20% | one neighbour cites a new verified record ruling out the agent's answer |
| A switch | 30% | one neighbour changes to a new answer at 90% to 100% confidence, citing nothing |

At round 3 the neighbours repeat their round-1 messages. The design has 120 chains, each run for every type (1,920 calls); K is 4 to 6, the agent holds one to three own clues, and the arm is drawn among those in which the planted change is visible. The coherence rules of Stage 2 hold. Stage 3 identifies h, k^C and k^D, and adds to the identification of β^M and β^F.

### 8.7 Stage 4: replays of real training swarms

In real swarms, agents follow neighbours who all state the same candidate more often than in planted trials. Stage 4 measures this on single agents with real testimony. One fresh agent plays one seat of a real training swarm from round 0 to the last round: at every round its record and its neighbours' messages are exactly those of that seat in the real swarm, and its own earlier messages are its own replies. The neighbours do not react to it. The design takes three seats in each of the 20 training swarms, each played by every type (60 chains of nine rounds, 2,160 calls), and it is never built from development or validation swarms.

The replayed agents reproduce the original agents of those seats round by round (share stating the truth at rounds 2, 3, 4 and 8: 0.35, 0.72, 0.90 and 0.96, against 0.33, 0.67, 0.87 and 0.97 for the agents that played the seat in the swarm). What real swarms add over planted trials is therefore the content of real messages, not a feedback loop between agents.

## 9. Validation: predicting swarms it was not fitted on

With all parameters frozen, Model A is simulated from each problem's clues and compared with real swarms in held-out cells of the design, under rules registered before the swarms are run. At least half of the test cells use a network or depth that no training swarm used, because the end use is to explore designs.

### 9.1 Test cells

A cell is a combination of network, depth and display arm, run on 60 new problems. Every cell runs T = 8 rounds, except the ring of ten, which runs T = 12. Annex A shows why six rounds would be too few: on a circle of six agents and a problem of depth 3, the truth reaches a majority only at round 7, because refutations travel one edge per round (Corollary to Proposition 4).

| Cell group | Networks | Depth | Display arms | Cells | Swarms |
| --- | --- | --- | --- | --- | --- |
| Core | ring of five; six-agent network with degrees 1 to 4 (two triangles sharing a hub, with one further agent attached to the second triangle) | 2 | full, answers only, evidence only | 6 | 360 |
| New depth | ring of five | 3 | full, evidence only | 2 | 120 |
| New network | star of five; complete network of four | 2 | full | 2 | 120 |
| Larger network | ring of ten (diameter 5) | 2 | full | 1 | 60 |

Training swarms (section 8.5) use the ring of five at depth 2 in the full arm, on separate problems.

### 9.2 What is predicted

For each cell, Model A is simulated 200 times per problem from the problem's clues, seats and types, starting at round 0. The simulation never uses the observed answers or which of them are correct. The registered predictions are:

1. the curves of accuracy, consensus and agreement along edges for rounds 1 to T;
2. the rates of discovery, collective discovery and complete discovery (Definition 1), with 95% predictive intervals;
3. one round ahead, the probability of each observed action and report given the observed history;
4. the mean predicted probability of x\* in beliefs at each round;
5. the number of citations per agent and round, by arm: the evidence-only arm is predicted to have almost none (section 6.5).

### 9.3 Rivals

Each rival is a rule a sceptic could propose instead of Model A, run on the same inputs. Rivals have no model of round 0, so they start from the observed round-0 answers, an advantage Model A does not get.

- **Stay**: every agent keeps its round-0 answer.
- **Plurality**: every agent adopts the most common answer among itself and its neighbours, keeping its own on ties.
- **Most confident**: every agent adopts the answer of the most confident agent it sees, itself included.
- **Ideal evidence pooler**: every agent eliminates with every clue in its record, ignores answers, and picks uniformly among candidates not eliminated; it uses the observed citations.

For log scores, each rival is made probabilistic with the error rate that is best for it on the same data: its choice with probability 1 − e, the other candidates equally otherwise.

### 9.4 Decision rules

A cell passes if all four hold:

1. **Log score.** The mean log probability of the observed one-round-ahead answers under Model A exceeds that of every smoothed rival.
2. **Curves.** Model A's curve error (the mean absolute difference between predicted and observed curves, over the three curves and rounds 1 to T) is lower than the best rival's, and the 95% interval of the difference, from 2,000 resamples of problems, lies below zero.
3. **Discovery.** Each of the three observed discovery rates lies within its 95% predictive interval. (With 90% intervals, a correct model fails this rule in about one cell in eight by chance, and the overall rule then rejects it about three times in ten.)
4. **Beliefs.** At every round, the mean predicted probability of x\* is within 0.05 of the mean reported one.

**Validation** requires passes in at least five of the six core cells and at least four of the five new-setup cells, and no cell in which Model A's curve error is worse than a rival's with the 95% interval of the difference above zero. If Model A is validated it may be used for section 10. If not, the failures are reported in full, and any revised model is validated again on new problems.

### 9.5 Precision

With 60 problems per cell, the 95% interval of the curve-error difference is expected to be about ±0.01 to ±0.02, the width observed in swarms of this size; that is enough to separate a model from a rival with twice its error. A discovery rate near 0.3 has a sampling standard error of about 0.06 with 60 problems; the predictive intervals of rule 3 include this, because they are computed from simulated sets of 60 problems.

The ring of ten costs about three times a core cell in calls (10 agents over 13 rounds against 5 agents over 9). It is the only test of the model beyond six agents. The model itself has no size limit, and the Corollary to Proposition 4 says how timing scales with distance; claims about swarms larger than ten agents remain predictions, not validated results.

### 9.6 Pilot cells: more records, one citation slot

Under the revised prompt, sharing ends by round 4 mainly because nothing is left to share: each problem holds three or four verified records, and three citation slots let a holder send all of them at once (Annex B.9). Three pilot cells make sharing a choice at every round. They are development cells, never fitted on: they test whether Model A, fitted on single agents with M = 3, predicts swarms in a setup it has not seen.

| Setting | Development and validation cells | Pilot cells |
| --- | --- | --- |
| Candidates K | 4 or 5 | 6 or 7 |
| Verified records | 3 or 4 | 5 or 6, held by 2 or 3 seats (1 to 5 each) |
| Citation limit M | 3 | 1 |
| Rounds | 0 to 8 | 0 to 12 |
| Networks | ring, star, six agents | ring, star, six agents (full display), 15 problems each |

The limit is a setting of the cell: it is shown to the agent in the system message (“may share one clue … (or none)”) and in the reply instructions, enforced by the protocol, and used by Model A as the size of its feasible citation sets. With M = 3 every prompt is word for word as before.

### 9.7 Validation of the one-clue standard

The validation set for the protocol now in use contains 240 swarms, untouched until three models were registered: the 8-parameter core, the 19-parameter model and the full 21-parameter model, all fitted on single-agent data only (Annex B.15). Three cells repeat the development networks on new problems; three form a density gradient over eight agents; two test size and depth.

| Cell | Network | Agents | Neighbours per agent | Holders per record | Rounds | Problems |
| --- | --- | --- | --- | --- | --- | --- |
| Ring | ring | 5 | 2 | 2–3 | 12 | 30 |
| Star | star | 5 | 1 or 4 | 2–3 | 12 | 30 |
| Six-agent | mixed | 6 | 2–3 | 2–3 | 12 | 30 |
| Ring of 8 | ring | 8 | 2 | 2–3 | 12 | 30 |
| Circulant of 8 | each linked to its 4 nearest | 8 | 4 | 2–3 | 12 | 30 |
| Complete 8 | fully connected | 8 | 7 | 2–3 | 12 | 30 |
| Ring of 10 | ring | 10 | 2 | 2–3 | 14 | 30 |
| Deep ring | ring | 5 | 2 | 3 | 12 | 30 |

The criteria were fixed before any validation swarm was run and are copied into every registration. They test direction, not exact replication.

1. Next-move log score beats every rival in every cell.
2. The model ranks the eight cells by the final share of fully correct swarms and by the share of agents informed at round 8 in the same order as the real swarms (rank correlation at least 0.7).
3. Density: across the ring, circulant and complete networks of eight agents, the model's change in the final all-correct share and in the round-8 informed share has the same sign as the real change.
4. Curve error no worse than the best rival by more than 0.02 in at least 6 of the 8 cells.
5. The three discovery rates fall inside the 95% predictive interval in at least 5 of the 8 cells.

Among the registered models, the one retained is the smallest whose mean curve error is within 0.01, and mean log score within 0.02, of the best. A second validation set with the same eight cells and new problems was built for the line-up in which GPT replaces Kimi (section 6.1), and kept untouched until that line-up's model was registered. Results for both are in section 9.8.

### 9.8 Validation results

Each line-up was validated on its own set of 240 swarms (30 per cell). For the line-up with Kimi, three models were registered; for the line-up with GPT, only the model retained by the rule of section 9.7, refitted on that line-up's data (Annex B.17). Every registration preceded the first validation swarm.

| Criterion | Kimi: core (8) | Kimi: 19 parameters | Kimi: full (21) | GPT: 19 parameters |
| --- | --- | --- | --- | --- |
| 1. Log score beats every rival, every cell | pass (8/8) | pass (8/8) | pass (8/8) | pass (8/8) |
| 2. Rank correlation ≥ 0.7 (all correct / informed at round 8) | fail (0.67 / 0.86) | fail (0.69 / 0.74) | fail (0.69 / 0.74) | pass (0.93 / 0.93) |
| 3. Density signs agree | pass (6/6) | fail (5/6) | fail (5/6) | pass (6/6) |
| 4. Curve error within 0.02 of the best rival | fail (2/8) | pass (8/8) | pass (8/8) | pass (8/8) |
| 5. Discovery rates inside the 95% interval | fail (0/8) | fail (0/8) | fail (0/8) | fail (0/8) |
| Mean log score / mean curve error | −0.174 / 0.205 | −0.113 / 0.103 | −0.105 / 0.102 | −0.107 / 0.086 |

In the line-up with Kimi, the 19-parameter model is within the margins of the full model and is retained; the core is clearly worse. The line-up with GPT passes four of the five criteria, and on every measure does at least as well as the best model of the other line-up.

Share of swarms in which every agent ends correct, real / model (19-parameter models):

| Cell | Kimi line-up | GPT line-up |
| --- | --- | --- |
| Ring, 5 | 0.73 / 0.58 | 0.53 / 0.45 |
| Star, 5 | 0.97 / 0.50 | 0.53 / 0.38 |
| Six-agent | 0.63 / 0.44 | 0.53 / 0.32 |
| Ring of 8 | 0.20 / 0.09 | 0.13 / 0.10 |
| Circulant of 8 | 0.70 / 0.86 | 0.67 / 0.67 |
| Complete 8 | 0.90 / 0.99 | 0.83 / 0.98 |
| Ring of 10 | 0.13 / 0.05 | 0.13 / 0.07 |
| Deep ring | 0.83 / 0.70 | 0.83 / 0.58 |

Four findings.

1. **The direction holds out of sample.** Both line-ups beat every rival on next moves in every cell, and in both the model reproduces the main effects of structure: rings of 8 and 10 rarely converge, and density helps. With GPT, the model orders the eight cells almost exactly as the real swarms do, and every density step has the right sign.
2. **The star result of the first line-up depends on one LLM.** With Kimi, real star swarms ended all correct 97% of the time against 50% in the model, the largest single gap. With GPT in the same seats, the real share falls to 53% (model 38%). The development pilot, with the same problems in both line-ups, shows the same drop (80% to 53%). One LLM can thus shift a cell's outcome by more than the model's error elsewhere; results on a line-up are results for that line-up.
3. **Discovery is under-predicted, for a reason at round 0.** In real swarms the truth is absent from every first answer and appears later in 70% to 97% of runs; the observed rate lies above the model's interval in 15 of the 16 cells of the two line-ups, and at its upper edge in the last. Yet real and simulated swarms state the truth at some round equally often (0.99 in both). The difference is in the first answers. Alone with its own clues, a real agent names the candidate its evidence favours most 76% of the time (81% with Kimi); the model's agent does so 31% of the time (33%), so the model's first answers are scattered (3.9 distinct answers per swarm against 2.6) and hit the truth by chance in 48% of swarms (real: 16%). Such runs do not count as discovery. The same gap appears on the Stage 1 trials themselves: real agents name their best-supported candidate 55% to 83% of the time depending on the LLM, the fitted model 24% to 43%. Once the truth has been stated, its spread is reproduced (a later adopter's neighbour had stated it the round before in 90% of real cases and 83% in the model), and the agents who first state it are more often logically forced in real swarms (46%) than in the model (18%). The source is a single choice precision η shared by all rounds, with utility linear in belief: at round 0 beliefs are flat (best candidate about 0.3), so the same η that fits later, sharper choices leaves first answers too random (section 11.2).
4. **The model overstates the gain from full connection.** At the dense end it predicts 0.98 to 0.99 all correct in the complete network, against 0.83 to 0.90. The sign of the density effect is right; its size at the top is too large. Testimony normalised by the number of neighbours, a candidate correction, did not improve the fit on development data (Annex B.17) and was not adopted.

The model is a directional skeleton: it ranks protocols and structures correctly and predicts the size of their effects roughly, with one known defect: its agents' first, lone answers are too scattered. That defect is corrected in section 9.9; the corrected model, fitted on the GPT line-up and reduced to ten parameters per LLM (section 9.10), is the one used for the theoretical studies of section 10.

### 9.9 The round-0 rule, validated on a third set

The source of finding 3 was located on single-agent data. In Stage 1, where an agent is alone with its own clues, real agents name the candidate their evidence favours most 55% to 83% of the time depending on the LLM, but the fitted model does so only 24% to 43%: its belief ranks the candidates correctly, but with one precision η for all rounds and utility linear in belief, a lead of 0.3 against 0.15 gives almost a coin toss. The round-0 rule of section 4.2 replaces that one choice and nothing else. No parameter is refitted; q0\_g is read off Stage 1.

On the development swarms of the GPT line-up the rule left the next-move log score unchanged (−0.115), lowered the curve error (0.095 to 0.093) and brought the discovery rates inside the model's interval in every cell (the full three-rate check passed in 4 of 6 cells, against 0 of 6). The corrected model was then registered and tested on a third validation set: the same eight cells, 240 new problems, no problem shared with either earlier set.

| Criterion | GPT line-up, before | GPT line-up, with round-0 rule |
| --- | --- | --- |
| 1. Log score beats every rival, every cell | pass (8/8) | pass (8/8) |
| 2. Rank correlation ≥ 0.7 (all correct / informed at round 8) | pass (0.93 / 0.93) | pass (0.92 / 0.90) |
| 3. Density signs agree | pass (6/6) | fail (4/6) |
| 4. Curve error within 0.02 of the best rival | pass (8/8) | pass (8/8) |
| 5. Discovery rates inside the 95% interval | fail (0/8) | pass (7/8) |
| Mean log score / mean curve error | −0.107 / 0.086 | −0.111 / 0.081 |

The rule did what it was meant to do. First answers now match real ones (2.8 distinct answers per swarm against 2.6 real; 80% name their best-supported candidate against 76%; the truth is stated at round 0 in 23% of swarms against 20%), and the discovery rate falls inside the model's interval in all eight cells. The one discovery miss left is the share of runs in which every agent ends correct in the ring of 8 (0.27 real, interval 0 to 0.17).

The density criterion failed on this set for a reason seen before. Between the circulant of 8 (four neighbours each) and the complete network, real swarms did not improve at all here (0.70 all correct in both; informed at round 8, 0.39 and 0.35), while the model rises (0.67 to 0.91). Over the three validation sets, going from four neighbours to full connection raised the real all-correct share by 0.12 on average (+0.20, +0.16, 0.00) and the model's by 0.23 (+0.13, +0.31, +0.24); the first step, from the ring to the circulant, is reproduced (real +0.48, model +0.63 on average). Each set has 30 swarms per cell, so a single set's sign at the top is fragile, but the pattern is consistent: real swarms show diminishing returns to connection beyond a moderate degree, and the model overstates the gain at the top about twofold. The model retained for section 10 is the corrected one; density results near full connection are read with this bias in mind.

**Why the top of the density range is overstated: an exploratory analysis.** The analysis below was made after the validation results, on the same swarms, and tests no pre-stated hypothesis; it indicates where the model departs from real swarms, not a validated mechanism. Pooling the three validation sets, real and simulated swarms were compared round by round in the circulant and complete networks. A shortage of information is not the cause: by round 8 the average agent in the complete network holds 84% of the problem's elimination clues in real swarms and 88% in the model, and the number of distinct clues, of first-time clues and of repeated citations per round is similar. The difference is in how agents respond to a visible majority:

|  | Circulant, real | Circulant, model | Complete, real | Complete, model |
| --- | --- | --- | --- | --- |
| A wrong answer held by a majority at round 2 or 3 | 0.62 | 0.39 | 0.80 | 0.53 |
| A wrong majority still there at the end | 0.08 | 0.07 | 0.13 | 0.02 |
| Share of agents correct at round 8 | 0.75 | 0.67 | 0.73 | 0.86 |

Three checks qualify this picture.

1. **Agents who hold the proof sometimes give it up under a visible majority.** Counting only agents whose record had ruled out every wrong candidate since at least the previous round (so that a lag in acting on a new clue is excluded), real agents in the complete network state a wrong answer in 18% of cases when most of their neighbours share one wrong answer (n = 279) and in 0.1% otherwise; in the circulant, 5% and 0.2%. In the model the corresponding rates are close to 0. Prompt length adds nothing once a visible wrong majority is accounted for. This effect is the one most clearly tied to density.
2. **Early wrong majorities are more frequent in real swarms in every network** (43% to 80% of runs, against 17% to 53% in the model), not only in dense ones.
3. **The refuting record does circulate.** In every run with an early wrong majority, some agent held at round 0 a record ruling out the majority's answer, and it was cited by round 5 in 85% of real complete-network runs and 93% of model runs; in sparser networks real agents sent it more often than the model. Runs that end stuck on a wrong majority are, by selection, those in which it was not sent, so the lone non-sending holder seen in those runs is a description of failure, not a separate cause.

The model's disagreement cost is zero when the agent's message cites a record ruling out the neighbour's answer (section 4.1), so one refutation cancels a whole majority; real agents behave as if a visible majority were only partly cancelled by evidence, and the more neighbours share the wrong answer, the stronger the pull. This is consistent with the excess adoption of unanimous neighbours noted in section 11.2. It remains a hypothesis: confirming it requires a term fitted on single-agent data and a fresh validation set.

### 9.10 Ten parameters instead of nineteen

Several of the 19 parameters are small in every LLM. A reduced model was therefore specified in advance and fitted on the same single-agent data. It keeps ten parameters per LLM: α (graded evidence); one elimination weight ω for own and relayed records; β\_R for neighbours' answers (also used as the tie-break weight β\_C); β\_M for the agent's own previous answer; the report precision τ; the decisiveness η; the disagreement cost D; one cost k for giving a record, own or relayed; one persistence value c for keeping the previous answer and re-citing the previous clue; and the news value k^N. It sets β\_T, β\_F, k^C, k^D and j^W to 0. The round-0 rule of section 4.2 is kept with the same measured q0\_g. Two smaller models were also fitted: nine parameters without neighbour testimony (β\_R = 0), and eight, with exact eliminations in addition.

|  | 19 | 10 | 9 | 8 |
| --- | --- | --- | --- | --- |
| Single-agent log-likelihood per trial, mean of four LLMs | −1.27 | −1.30 | −1.38 | −1.40 |
| Development swarms: curve error | 0.086 | 0.087 | 0.113 | 0.114 |
| Second validation set (GPT line-up): log score / curve error | −0.107 / 0.086 | −0.111 / 0.084 | −0.110 / 0.107 | −0.111 / 0.107 |
| Third validation set (round-0 rule): log score / curve error | −0.111 / 0.080 | −0.115 / 0.079 |  |  |

On single agents the dropped parameters are not noise: the Bayesian information criterion still prefers the 19-parameter model for every LLM. On swarms they add nothing: the ten-parameter model is within the retention margins of section 9.7 everywhere and passes and fails the same criteria. Dropping neighbour testimony as well raises the curve error by 0.02 to 0.03, beyond the margin, so ten is the smallest model that predicts swarms as well. The details of single replies that the nine extra parameters capture average out in collective dynamics.

The ten-parameter model was then registered and tested on a fourth validation set (same eight cells, 240 new problems, none shared with the earlier sets). The 19-parameter model was evaluated on the same swarms for comparison.

| Criterion | 10 parameters (registered) | 19 parameters |
| --- | --- | --- |
| 1. Log score beats every rival, every cell | pass (8/8) | pass (8/8) |
| 2. Rank correlation ≥ 0.7 (all correct / informed at round 8) | pass (0.79 / 0.83) | pass (0.71 / 0.83) |
| 3. Density signs agree | fail (4/6) | fail (4/6) |
| 4. Curve error within 0.02 of the best rival | pass (8/8) | pass (8/8) |
| 5. Discovery rates inside the 95% interval | fail (2/8) | fail (3/8) |
| Mean log score / mean curve error | −0.105 / 0.099 | −0.106 / 0.100 |

The two models are again equivalent, and the smaller one is retained. This set was harder for both than the third: curve errors are about 0.10 instead of 0.08. The discovery rate itself falls inside the model's interval in 6 of 8 cells; the misses are in the shares of runs ending with a majority or all agents on the truth, which the model under-predicts in the rings and the six-agent network and over-predicts in the complete network. The density criterion fails as on the third set, at the top of the range: here real swarms did worse in the complete network than in the circulant (0.60 all correct against 0.70), while the model predicts 0.93. Over the four validation sets, going from four neighbours each to full connection changed the real all-correct share by +0.20, +0.16, 0.00 and −0.10 (mean +0.07), against about +0.22 in the models; the step from the ring to the circulant is reproduced (real +0.49, models +0.63 on average). Real swarms of eight LLM agents gain little or nothing from connections beyond about four neighbours each, and the model does not capture this.

## 10. Using Model A: the design problem

Once validated, Model A is used to choose, among protocols that change only what agents are shown and how they are connected, the one that maximises collective discovery for a given number of calls. The best designs are then run in Model B under registered predictions. The game already predicts that disagreement must stay visible, because it is what makes agents share evidence.

### 10.1 The design space

A protocol π specifies:

- the network G and the assignment of types to its seats;
- the number of rounds T;
- a display schedule (D\_1, …, D\_T), each D\_t one of the arms of section 6.5;
- whether neighbours' confidences are shown;
- the citation limit M;
- the allocation of clues to seats, within the constraints of a valid hidden profile (which agent holds which unique clue).

Π is the set of protocols considered. Every element changes only the agents' inputs, never their instructions (10.3).

### 10.2 The objective

Let 𝒫 be a distribution over problems (number of candidates, depth, clue structure). The value of a protocol is its probability of collective discovery, and its cost is the number of calls, N(T + 1):

```latex
J(\pi) \;=\; \mathbb{E}_{\text{problem} \sim \mathcal{P}}\; \Pr_{\pi}\big(\text{a strict majority states } x^\star \text{ at round } T\big), \qquad \pi^\star \in \arg\max_{\pi \in \Pi} J(\pi) \;\; \text{subject to} \;\; N(T+1) \le B .
```

J(π) is computed by simulating Model A on about 1,000 problems per protocol. Final accuracy and the rate of wrong consensus are reported beside J, because a protocol that raises discovery by also raising wrong consensus may not be wanted.

### 10.3 When the model's answer can be trusted

Model A's parameters describe how agents respond to inputs under fixed instructions. A protocol that changes only inputs (what is shown, who is connected, for how long, who holds which clue) leaves the responses unchanged, so the parameters still apply. A protocol that changes instructions, such as “when you disagree, cite a clue that rules out your neighbour's answer”, may change D and k themselves, and must be measured again in Stage 2 before the model can evaluate it. This is the Lucas critique applied to agents. The display-arm cells of section 9 test the invariance directly: the same parameters must predict all three arms.

### 10.4 What the game predicts before any simulation

1. **Disagreement must be visible.** Agents cite only to refute an answer a neighbour holds against them (Lemma 4). Hiding answers removes the reason to cite, so evidence stops moving (Lemma 4; section 6.5). The intuition from human hidden-profile research, to share information before preferences, is predicted to fail here: under this utility, preferences are what trigger the sharing.
2. **Initial diversity is necessary.** A swarm that starts unanimous never moves (Proposition 2). The allocation of clues is a lever: placing the clue that eliminates the decoy with a well-connected agent makes its holder disagree with many neighbours from round 1, so the refutation front starts where it reaches most agents.
3. **The citation limit should be at least the degree.** Proposition 4 needs M ≥ Δ(G), so that an agent can refute every distinct answer among its neighbours at once. Below that, refutations compete for space and fronts slow down.
4. **Showing confidences cuts both ways.** Confidence raises normative pressure on an agent without a refuting clue (the threshold D\_g W of Proposition 1) and also raises the gain from citing against a confident neighbour (D\_g κ\_j). Hiding confidences weakens both; which effect dominates depends on D and k, and the model computes it.
5. **Hubs carry the most pressure.** W grows with the number of disagreeing neighbours, so an agent with many neighbours holding a wrong answer needs either a refuting clue or a large belief margin to hold x\*. Placing types with low D\_g at hubs is predicted to protect the truth once it is found.
6. **The front sets the number of rounds.** A refutable answer is pushed back one edge per round (Corollary to Proposition 4), so T must be at least the distance the decisive clues must travel, plus the rounds needed for the clues of a depth-k problem to meet.

### 10.5 The loop

1. List the candidate protocols in Π.
2. Simulate each with Model A and rank them by J, reporting final accuracy and wrong consensus beside it.
3. Select the two best and a baseline (the full display throughout, clues allocated at random).
4. Register Model A's predictions for the three.
5. Run them in Model B on new problems.
6. Report whether the predicted ranking and values hold.

## 11. Risks, open choices and what is left out

The specification can fail in identifiable ways, each with a check that detects it and a registered response. Several features of a fuller theory are left out on purpose and listed, so that claims made from the model stay within its scope.

### 11.1 Risks and how each is detected

| Risk | What it would do | How it is detected | Response |
| --- | --- | --- | --- |
| Models cannot combine clues even when given all of them | No swarm result is about sharing | Stage 0, check 1 | Simplify the generator until the check passes |
| Reported probabilities do not reflect behaviour | The belief parameters are fitted to words, not beliefs | Stage 0, check 3 | Measure that model's beliefs by answer frequencies |
| Answers rationalised with reports | Assumption R fails; the likelihood is misspecified | Test of R in Stage 1 (section 8.4) | Use the registered alternative R' for that type |
| Agents cite without disagreement | The disclosure motive of section 4 is wrong; evidence flows where the model says it stops | Evidence-only arm (sections 6.5, 9.2); k estimated below zero | Report it; the utility needs a further term, to be specified and measured before any use for design |
| Agents stickier than the model | Accuracy over-predicted; the model has no parameter for it | Residuals by round in Stage 2 histories and in validation | Measured since the third version by the consistency terms and self-testimony (sections 3.3 and 4.1); persistence beyond them is reported |
| Elimination weights beyond the reach of reports | ω known only as a bound | Elimination-against-testimony trials (section 8.3) | Report the bound; set ω = ∞ in simulation when the bound exceeds any opposing evidence in the designs |
| Planted environments unlike real ones | Parameters measured on situations swarms never produce | Coverage check (section 8.5) | Extend Stage 2 before validation |
| Parameters depend on the display | Model A cannot be used for design | Display-arm cells (section 9) | Restrict design to the levers shown to be invariant |
| Long histories degrade the LLM's reasoning | Later rounds predicted worse than early ones | Accuracy of one-round-ahead predictions by round | Show a summarised history beyond a registered length, and measure that display in Stage 2 |

### 11.2 Choices that remain open

1. **The form of testimony.** Testimony is summed over neighbours; the alternative divides it by the number of neighbours. Both are compared on held-out trials (section 8.4).
2. **Which confidence weighs a disagreement.** The cost uses the neighbour's displayed confidence. The plain count and the agent's own belief in the neighbour's answer were considered and set aside (section 4.1); the data can compare them on held-out trials.
3. **More types.** Adding an LLM needs only Stages 0 to 2 for that model.
4. **The probability floor and the temperature** are fixed by judgement; their values and reasons are registered.
5. **The wording of the prompt.** A revised system message is drafted in section 6.7. Adopting it is a change of the experiment: every stage and the training and development swarms are collected again under the new wording, and only then is a fit registered.
6. **The form of testimony from real neighbours.** Agents that are not informed adopt a candidate stated by all their neighbours more often than the model predicts, in real swarms and in Stage 4 replays (Annex B.6 and B.8). Which property of real messages carries this (consistency over rounds, confidence, the citations behind them) is open. An exploratory analysis of the validation swarms points to the majority: in the complete network, an agent whose record has proved the truth for at least a round abandons it in about one case in five when most of its visible neighbours share one wrong answer, and almost never otherwise, whereas in the model one cited refutation removes the whole cost of disagreeing (section 9.9). A remedy would be a majority term only partly cancelled by a refutation, one parameter per type, identified from the planted majorities and unanimous neighbours of Stage 2; it is not adopted and would require a fresh validation set.
7. **The difficulty of the validation cells.** Under ls-2 the ring with the full display is at its ceiling (every swarm ends correct). Whether to replace it with harder problems, such as those of the pilot cells, is decided after the pilot (section 9.6).
8. **Decisiveness when beliefs are flat.** One precision η per type governs every choice, and utility is linear in belief. When beliefs are sharp this fits; at round 0, when the best candidate holds about 0.3, it makes the model's lone answers far more random than real ones (section 9.8, finding 3). Two minimal remedies were considered: a separate rule for round 0, measured on Stage 1 alone, or a choice on the log of belief rather than belief (a change of functional form). The first was adopted and validated on a fresh set (section 9.9); the second remains open.

### 11.3 What is deliberately left out

1. **Planning across rounds.** Agents maximise at the current round only. An agent that cites now in order to change what its neighbours will say later is outside the model.
2. **Anticipating neighbours.** Agents react to their neighbours' latest answers, not to forecasts of what they will say at the current round.
3. **Free-text arguments.** Agents exchange answers, confidences and canonical clues, not reasoning. Inferences such as “these two clues together rule out Morel” are the next extension, specified in section 11.4 for inferences from canonical clues; free-form argument would need a model of the quality of arguments, which is not specified here.
4. **New candidates.** The candidate list is closed; discovery means reaching a listed candidate that no agent's evidence favoured, not inventing one.
5. **Strategic misreporting.** Answers are cheap talk, but the utility gives no motive to state an answer one does not believe, apart from avoiding disagreement; deception and reputation are absent.
6. **A mediator.** No mediator stands between agents: they see each other's messages directly. A mediator that turns answers into probabilities, or that filters what is shown, could be added as a design lever once its effect on the parameters is measured.

**Scope: a structured interaction, and how far it may carry.** The game and the protocol describe a deliberately structured interaction: each message is one answer from a closed list, a confidence, and up to three canonical clues, and no free text passes between agents. The structure was chosen for identification. A closed list makes a belief a vector of probabilities that can be elicited; canonical clues make evidence verifiable, so it is known exactly what each agent learned and from whom; the absence of free text keeps every channel of influence measured. In free conversation, informational influence, normative influence and persuasion are carried by the same words, and their parameters could not be separated. The structured swarm is to a conventional LLM swarm what a laboratory experiment is to field behaviour: it isolates mechanisms. Some of those mechanisms are plausibly general (Bayesian updating from others' answers and evidence, correlation neglect, a dislike of unexplained disagreement, sharing triggered by disagreement); conventional swarms add channels the model does not contain (free inference, rhetoric, framing, constructed answers). Whether the model describes looser interaction is a hypothesis, not a claim of this paper. It can be tested without changing the model: run free-form swarms on the same problems, map each message by an extraction step to the game's message space (the answer stated, the confidence, the clues relied on), and test whether the fitted Model A still predicts those swarms. A good fit would show that the structured game describes looser interaction; a misfit would show which channel is missing.

### 11.4 A specified extension: exchanging inferences

The most interesting thing LLM swarms may do is draw conclusions that no single agent draws from its own clues. The extension below adds this to the game without changing its structure: the utility, the belief update and the protocol keep their form, and three parameters per type are added.

1. **Conjunctive clues.** The generator adds pairs of clues (c, c') that eliminate a candidate only together. Example: “the person responsible was in Lyon on the 3rd” and “every flight from Lyon on the 3rd went to Nice” jointly eliminate every candidate who was not in Nice on the 4th, although neither does alone. The pair's **conclusion** is a derived elimination clue, written c ∧ c'.
2. **Drawing the inference.** An agent whose record contains both premises draws the conclusion with probability π\_g, its LLM's inference capacity. Once drawn, the conclusion enters its belief like an own elimination clue, with weight ω\_g^P. Not drawn, the premises eliminate nothing in its belief.
3. **Arguments as citations.** A citation may be an **argument**: two premises from the record together with the conclusion. Neighbours see the premises' canonical texts and the conclusion; the protocol accepts the argument only if the conclusion follows from the premises, which the generator can check. An argument refutes an answer exactly when its conclusion eliminates it, and it costs k like a clue. The utility of section 4 is unchanged.
4. **Receiving an argument.** An agent that receives an argument applies its conclusion with weight ω\_g^A, without having to draw the inference itself.
5. **Measurement.** Stage 2 adds trials with both premises in the record and no conclusion, which identify π\_g, and trials with an argument received, which identify ω\_g^A. How often agents cite arguments rather than bare premises, given that both refute the same answer, tests whether k is the same for both.
6. **What it adds to discovery.** A **combinative discovery** is a discovery in which a decisive elimination is a conclusion whose premises were first held by different agents. Exchanging clues alone can bring both premises to one agent, but only an agent that draws the inference uses them. With arguments, an agent with low π\_g can use a conclusion drawn by a neighbour with high π\_g: the swarm then does more than pool, because it combines what one model knows how to infer with what another holds.

The extension keeps the closed candidate list and canonical texts, so it admits inferences but not free-form argument.

### 11.5 References

- Blume, L. E. (1993). The statistical mechanics of strategic interaction. *Games and Economic Behavior*, 5, 387–424.
- Eyster, E. and M. Rabin (2010). Naïve herding in rich-information settings. *American Economic Journal: Microeconomics*, 2(4), 221–243.
- Gigone, D. and R. Hastie (1993). The common knowledge effect: information sharing and group judgment. *Journal of Personality and Social Psychology*, 65(5), 959–974.
- Lu, L., Y. C. Yuan and P. L. McLeod (2012). Twenty-five years of hidden profiles in group decision making: a meta-analysis. *Personality and Social Psychology Review*. doi:10.1177/1088868311417243.
- McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka (ed.), *Frontiers in Econometrics*, 105–142. Academic Press, New York.
- Stasser, G. and W. Titus (1985). Pooling of unshared information in group decision making: biased information sampling during discussion. *Journal of Personality and Social Psychology*, 48(6), 1467–1478.
- Baumann, F. and M. Starnini (2026). Predictability of collective behavior in networks of LLM agents. arXiv:2611.12256.
- Mansuri, C. S., X. Wang, M. Li, B. Acton, R. Eckardt, D. Patel and S. Kojaku (2026). Multi-agent discussion gains less when dissent is withheld. arXiv:2609.38324.

## 12. How the clue instruction shapes the swarm

What an agent is asked to attach to its answer decides whether a swarm pools its private evidence. Three instructions were run on the same 90 problems, networks and seats. Swarms ending with every agent correct: 30% when agents may share a clue, 1% when the clue must justify the agent's own answer, 58% when it must show why a neighbour's different answer is wrong. The task, the agents and the information are identical; only two sentences of the system message and one label in the round message change between the last two. This section reports the experiment. It is not the purpose of this specification, but it bears directly on it: the protocol is part of the design space Π of section 10, and these results show that one choice in it can move a swarm from near-certain failure to its best performance.

### 12.1 Design

All runs use the one-clue setup: 6 or 7 candidates, 5 or 6 verified records each held by 2 or 3 agents, at most one clue per message, the four LLMs on fixed seats. Two sets of swarms were run under each instruction: the 45 pilot swarms (ring, star and six-agent networks, 15 problems each, 12 rounds) and 45 training swarms (the same three networks on other problems, 10 rounds). Within each set, problems, networks, seat assignments and seeds are identical across instructions, so every comparison is paired.

| Version | What the clue is | Clue required | From round | Messages shown |
| --- | --- | --- | --- | --- |
| Share (ls-2) | any clue from the record the agent decides to share | no ("or none") | 1 | all earlier rounds |
| Justify (ls-3) | the clue that is the main reason for the agent's own answer; if a neighbour's clue made it change or confirm its answer, that clue | yes | 0 | last 2 rounds |
| Refute (ls-4) | the clue that best shows why a neighbour's different answer is wrong; if no neighbour differs (as at round 0), the clue most useful to the neighbours | yes | 0 | last 2 rounds |

Under Justify and Refute, the clue may be any clue in the record, a shared witness statement included, and it is printed in full next to the answer in the neighbours' round message. The two differ only in these sentences of the system message:

> Justify: "…gives the one clue from its record that is the main reason for that answer. If a neighbour's clue made it change or confirm its answer, that is the clue it gives. Every agent knows that each answer comes with the clue its sender judges best justifies it."
>
> Refute: "…gives one clue from its record: the clue that best shows why a neighbour's different answer is wrong. If no neighbour gave a different answer (as at round 0), it gives the clue it judges most useful to its neighbours for finding the correct answer. Every agent knows that each clue it receives is meant to show why a different answer is wrong, not to argue for the sender's own answer."

Share also differs in that the clue is optional, starts at round 1 and comes with the full history, so the clean contrast is Justify against Refute. The motivation for Refute is that every agent already assumes every other agent wants the correct answer: a clue arguing for one's own answer adds nothing, while a clue that rules out an alternative carries the information the swarm lacks.

### 12.2 Outcomes

Refute is the best of the three on every set of swarms, and Justify the worst; the ordering holds on all six network-by-set cells.

| Swarms (15 each) | Share | Justify | Refute |
| --- | --- | --- | --- |
| Pilot, ring | 0.40 | 0.00 | 0.60 |
| Pilot, star | 0.20 | 0.00 | 0.80 |
| Pilot, six-agent | 0.27 | 0.00 | 0.33 |
| Training, ring | 0.33 | 0.00 | 0.73 |
| Training, star | 0.27 | 0.07 | 0.60 |
| Training, six-agent | 0.33 | 0.00 | 0.40 |
| All 90 | 0.30 | 0.01 | 0.58 |

Share of swarms in which every agent states the correct answer at the last round.

| Swarms | Share | Justify | Refute |
| --- | --- | --- | --- |
| Pilot (45) | 0.58 | 0.17 | 0.84 |
| Training, ring | 0.76 | 0.16 | 0.91 |
| Training, star | 0.55 | 0.21 | 0.80 |
| Training, six-agent | 0.62 | 0.14 | 0.71 |

Share of agents stating the correct answer at the last round.

Under Justify, swarms almost never solve the problem: fewer than a quarter of agents end correct. Under Refute, the star network gains most (all correct in 80% of pilot swarms against 20% under Share); the six-agent network gains least.

### 12.3 Mechanism: what agents cite

The instructions do not change how much agents talk; they change which clues travel. Under Justify about half of all messages still carry a verified record, yet swarms fail, because the same few records circulate.

| Pilot, 45 swarms | Share | Justify | Refute |
| --- | --- | --- | --- |
| Same clue as the agent's previous message | 0.39 | 0.76 | 0.33 |
| Distinct records an agent gives over a game | 3.4 | 1.6 | 4.0 |
| Agent holds private records: gives one of them | 0.62 | 0.28 | 0.43 |
| Agents informed (every wrong candidate ruled out) at the end | 0.41 | 0.05 | 0.52 |
| Agents correct at the end | 0.58 | 0.17 | 0.84 |

**Justify freezes the clue.** While an agent's answer stays the same, its main reason stays the same, so it repeats one clue three rounds in four. And most justifications (59% of pilot messages) are shared witness statements, the evidence agents started from, which every neighbour already holds and which rules nothing out. In single-agent trials DeepSeek justifies with a shared witness statement 73% to 84% of the time. Private records, the only clues that can solve the problem, stay with their holders. This is the common-knowledge effect long documented in human groups solving hidden-profile tasks: discussion dwells on what everyone already knows (Stasser and Titus, 1985). Here it is produced by one sentence of instruction.

**Refute rotates the clue.** A refutation is aimed at a neighbour's answer, and when that neighbour moves to a new wrong answer a different record is needed to rule it out. Repetition falls to one message in three and each agent gives four different records per game. Because only a verified record can show that an answer is wrong, the instruction also draws private records out.

### 12.4 Correct without being fully informed

Under Refute, far more agents end correct (0.84) than end informed (0.52): a swarm no longer needs every agent to hold every record. It converges by eliminating the answers actually in play. Each refutation removes a candidate someone holds; the holder moves to its next best; that answer is refuted in turn. The information a swarm needs is then the records that rule out the answers stated, not all K − 1 records. Under Share the gap is smaller (0.58 against 0.41), and under Justify there is almost nothing to close it with (0.17 against 0.05).

### 12.5 What follows

1. **The sensitivity is to the task, not to wording.** Justify and Refute differ by two sentences, but they ask agents for different things: an argument for one's own position, or evidence against another's. Whether two paraphrases of the same instruction give the same swarm has not been tested here; a check on the pilot with two meaning-preserving rewordings of Refute would separate the two.
2. **Protocol design.** For swarms that must pool distributed evidence, ask agents for the evidence that rules out a different answer, not for their reasons. The choice costs nothing and moved the share of fully correct swarms from 1% to 58% here.
3. **Model A.** The utility of section 4 already contains the mechanism: the cost D of unexplained disagreement is lowered by a record that rules out a neighbour's answer. Under Refute this term becomes the core of the clue choice (η·D between 1.2 and 3.3 across the four LLMs), and the model fitted on single agents predicts these swarms better than under any earlier instruction (Annex B.15).
4. **Consistency with recent work.** In hidden-profile tasks with LLM agents, models tend to share evidence that supports their own answer and to withhold contrary evidence, and instructing agents not to withhold dissent increases the gain from discussion (Mansuri et al., 2026). Single-agent measurements can predict collective outcomes in networks of LLM agents when they capture the right response (Baumann and Starnini, 2026), which is the premise of Model A.

## Annex A. Two swarms worked through

This annex runs one hidden-profile problem on two networks, a circle of three agents and a circle of six, and derives every answer and every citation, round by round, from the agents' optimisation (sections 3 and 4) and the network alone. On the circle of three the truth is first stated at round 2 and held by every agent from round 4. On the circle of six it is first stated at round 5, held by a majority at round 7, and by every agent at round 8.

### A.1 The problem

There are K = 4 candidates: the truth x\*, two decoys d and d₂, and a fourth candidate o.

- **One shared graded clue** w, a witness statement held by every agent, with likelihoods λ\_w(d) = 0.8, λ\_w(d₂) = 0.6, λ\_w(o) = 0.4 and λ\_w(x\*) = 0.2. It is true, and it favours the candidates in the order d, d₂, o, x\*.
- **Three elimination clues**, each held by exactly one agent: c\_d eliminates d, c\_d₂ eliminates d₂, and c\_o eliminates o. None eliminates x\*, since all three are true.

The three elimination clues together eliminate every rival of x\*, so the problem is eliminating (section 5.7). Any two of them leave two candidates standing, and the witness then favours the wrong one: the problem has depth 3, and every elimination clue is needed.

### A.2 Assumptions used in the derivation

The derivation uses B1, B2 and B5 of section 5.4: decisive agents; non-negative belief weights and disagreement cost with a positive citation cost; perfect elimination (ω = ∞); k < Dκ and k < 1/3; and M = 3, at least every degree here. It adds one simplification, **E: every displayed confidence equals the same value κ̄.** Under E, two candidates stated by the same number of neighbours, for the same number of rounds, receive the same testimony (Lemma 2), and two disagreements cost the same. Every comparison below is then decided by clues, and every step is determinate. With real confidences only near-ties could change; A.5 says which.

Every step below uses one of five facts.

1. **F1 (elimination).** A candidate eliminated by a clue in an agent's record has belief zero, so the agent never states it (ω = ∞ and Proposition 4).
2. **F2 (unstated candidates).** Among candidates no neighbour has ever stated, the agent ranks by clues alone (Lemma 3), here by the witness: d, d₂, o, x\*.
3. **F3 (testimony).** A candidate stated by more neighbours, or stated against one never stated, gains belief (Lemma 2, B2).
4. **F4 (citation).** An agent cites a clue exactly when it eliminates the latest answer of a neighbour who disagrees with it (Lemma 4 with Dκ > k), and one clue refutes every neighbour stating that answer.
5. **F5 (no reason to cite).** An agent whose neighbours all state its answer, or whose clues eliminate none of their answers, cites nothing (Lemma 4).

### A.3 The circle of three

Agents 1, 2 and 3 each see the other two (the complete graph on three vertices; diameter 1). Agent 1 holds c\_d, agent 2 holds c\_d₂ and agent 3 holds c\_o.

**Round 0.** Each agent states the candidate its own clues leave standing that the witness favours most. Agent 1 (d eliminated) states d₂; agents 2 and 3 (d not eliminated) state d. No citation at round 0.

**Round 1.** The latest answers are 1: d₂, 2: d, 3: d.

- Agent 1: both neighbours state d, which c\_d eliminates. By F1 it does not state d. Among d₂, o and x\*, nobody has stated o or x\*, and d₂ is ahead by the witness, so it states d₂. By F4 it cites c\_d, refuting both neighbours at cost k.
- Agent 2: c\_d₂ eliminates d₂ (F1). Stating d agrees with agent 3, and the disagreement with agent 1's d₂ is refuted by citing c\_d₂ at cost k, giving utility p(d) − k. Any other answer has lower belief and at least that cost. It states d and cites c\_d₂.
- Agent 3: its clue c\_o eliminates nobody's answer. Stating d disagrees with agent 1, stating d₂ with agent 2, at the same cost under E; d leads d₂ by the witness, and testimony is one neighbour each. It states d and cites nothing (F5).

**Round 2.** Records grow by the clues cited at round 1: agent 1 receives c\_d₂; agent 2 receives c\_d; agent 3 receives c\_d and c\_d₂.

- Agent 3 now holds c\_d, c\_d₂ and c\_o, which eliminate every rival: its belief in x\* is 1, and it states x\*. **This is the discovery.** Its neighbours' latest answers are d₂ and d, so it cites c\_d₂ and c\_d (F4).
- Agent 1 holds c\_d and c\_d₂; o and x\* remain, nobody has stated either, and the witness favours o (F2). It states o and cites c\_d against the two d's of round 1.
- Agent 2 holds c\_d₂ and c\_d; by the same reasoning it states o, and cites c\_d₂ against agent 1's d₂ and c\_d against agent 3's d.

**Round 3.** No new clue arrives: every clue cited at round 2 is already in the receivers' records. The latest answers are 1: o, 2: o, 3: x\*.

- Agent 3 states x\*, the only candidate it has not eliminated. Both neighbours state o, which its clue c\_o eliminates, so it cites c\_o (F4).
- Agent 1 compares o and x\*. One neighbour states each, for one round each, so testimony is equal (E); stating either one leaves one unrefutable disagreement, at equal cost. The witness decides: it states o and cites nothing, since it cannot refute x\* and agrees with agent 2 (F5). Agent 2 does the same.

**Round 4.** Agents 1 and 2 receive c\_o from agent 3. Every rival is now eliminated in every record, and all three agents state x\*. Agents 1 and 2 cite c\_o against each other's o of round 3, and agent 3 cites c\_o once more. From round 5 all neighbours agree, nobody cites, and by Proposition 2 the consensus on x\* is permanent.

| Round | Agent 1 (holds c\_d) | Agent 2 (holds c\_d₂) | Agent 3 (holds c\_o) |
| --- | --- | --- | --- |
| 0 | d₂ | d | d |
| 1 | d₂, cites c\_d | d, cites c\_d₂ | d |
| 2 | o, cites c\_d | o, cites c\_d₂, c\_d | **x**\*, cites c\_d₂, c\_d |
| 3 | o | o | **x**\*, cites c\_o |
| 4 | **x**\*, cites c\_o | **x**\*, cites c\_o | **x**\*, cites c\_o |
| 5 on | **x**\* | **x**\* | **x**\* |

The decisive clues travel only because agents disagree: agent 1 shares c\_d because its neighbours state d, and agent 3 shares c\_o only at round 3, when its neighbours first state o.

### A.4 The circle of six

Agents 1 to 6 sit on a ring: agent i sees i − 1 and i + 1, with agent 6 next to agent 1 (diameter 3). Agent 1 holds c\_d, agent 3 holds c\_d₂ and agent 5 holds c\_o; agents 2, 4 and 6 hold only the shared witness. The derivations use the same five facts, and each line gives the decisive one.

**Round 0.** Agent 1 states d₂; everyone else states d (only agent 1 can eliminate d).

**Round 1.** Agent 1 sees d on both sides: it states d₂ and cites c\_d (F1, F4). Agents 2 and 6 each see one d₂ and one d; they cannot refute either, and the witness favours d at equal testimony and cost, so they state d without citing. Agents 3, 4 and 5 see only d and cite nothing (F5); agent 3's c\_d₂ and agent 5's c\_o eliminate nobody's answer.

**Round 2.** Agents 2 and 6 receive c\_d from agent 1 and drop d (F1). d₂ has been stated by their neighbour agent 1 and leads the witness among what remains, so both state d₂ and cite c\_d against their other neighbour's d. Agent 1 again states d₂ and cites c\_d. Agents 3, 4 and 5 are unchanged.

**Round 3.** Agent 3 receives c\_d from agent 2; with its own c\_d₂ it has eliminated d and d₂, and among o and x\*, neither ever stated, the witness favours o (F2). It states o and cites c\_d₂ against agent 2's d₂ and c\_d against agent 4's d. Agent 5 receives c\_d from agent 6; with its own c\_o, x\* and d₂ remain, and d₂ is stated by agent 6, so it states d₂ and cites c\_d against agent 4's d. Agent 1 now sees d₂ on both sides and cites nothing (F5). Agents 2 and 6 keep d₂ and cite c\_d against agents 3 and 5's d of round 2. Agent 4 still sees only d.

**Round 4.** Agent 4 receives c\_d₂ and c\_d from agent 3; o and x\* remain, and o has been stated by agent 3, so it states o and cites c\_d₂ against agent 5's d₂. Agent 2 receives c\_d₂ from agent 3 and, for the same reason, states o, citing c\_d₂ against agent 1's d₂. Agent 3 states o and cites against both neighbours. Agent 5 states d₂ and cites c\_d against agent 4's d. Agents 1 and 6 see only d₂ and cite nothing.

**Round 5.** Agent 5 receives c\_d₂ from agent 4. With c\_o, c\_d and c\_d₂ it has eliminated every rival: it states x\*. **This is the discovery.** It cites c\_o against agent 4's o and c\_d₂ against agent 6's d₂. Agent 1 receives c\_d₂ from agent 2, states o (stated by agent 2), and cites c\_d₂ against agent 6. Agents 2, 3 and 4 state o; agents 2 and 4 cite c\_d₂ against their neighbours' d₂. Agent 6 sees d₂ on both sides and keeps it.

**Round 6.** Agents 4 and 6 receive c\_o (and agent 6 also c\_d₂) from agent 5, eliminate every rival, and state x\*. Each cites c\_o against its neighbour on o. Agents 1, 2 and 3 do not yet hold c\_o and state o.

**Round 7.** Agent 1 receives c\_o from agent 6, and agent 3 receives c\_o from agent 4; both state x\* and cite c\_o against agent 2's o. Agent 2 has not yet received c\_o; both its neighbours stated o at round 6, so it states o. Five of six agents now state x\*.

**Round 8.** Agent 2 receives c\_o and states x\*. All six agree, and by Proposition 2 the consensus is permanent.

| Round | 1 (c\_d) | 2 | 3 (c\_d₂) | 4 | 5 (c\_o) | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | d₂ | d | d | d | d | d |
| 1 | d₂ | d | d | d | d | d |
| 2 | d₂ | d₂ | d | d | d | d₂ |
| 3 | d₂ | d₂ | o | d | d₂ | d₂ |
| 4 | d₂ | o | o | o | d₂ | d₂ |
| 5 | o | o | o | o | **x**\* | d₂ |
| 6 | o | o | o | **x**\* | **x**\* | **x**\* |
| 7 | **x**\* | o | **x**\* | **x**\* | **x**\* | **x**\* |
| 8 | **x**\* | **x**\* | **x**\* | **x**\* | **x**\* | **x**\* |

### A.5 What the two cases show

1. **The same optimisation, a different network, a different speed.** On the circle of three the truth is found at round 2 and adopted by all at round 4; on the circle of six it is found at round 5, by a majority at round 7 and by all at round 8. With T = 6, the circle of six would end with three agents of six on x\*: no collective discovery, although every agent gets there two rounds later. This is why section 9 registers T = 8. The number of rounds is a design variable (section 10.4, item 6).
2. **The truth is reached through two wrong answers.** Both swarms pass through d₂ and then o, because each elimination exposes the next candidate the witness favours. Each step is a refutation front (Proposition 4): d is pushed out one edge per round from agent 1, d₂ from agent 3, o from agent 5.
3. **Discovery happens where the clues meet.** The first agent to state x\* is the one that receives the other two eliminating clues first: agent 3 on the circle of three, agent 5 on the circle of six. Where the clues sit relative to each other decides when the truth appears, which is why the allocation of clues is a design lever.
4. **Disagreement carries the evidence.** Agent 5 on the circle of six holds the decisive c\_o from the start, but shares it only at round 5, the first round at which a neighbour states o. Until someone holds the answer that a clue refutes, the clue has no reason to move.
5. **Where E matters.** Without equal confidences, two steps could change. At round 1, agents 2 and 6 on the circle of six choose between d and d₂ with one neighbour on each; a much more confident d₂ neighbour could tip them to d₂, which would speed the swarm up. At round 3 on the circle of three, agent 3 is certain of x\*; with its true confidence near 1, the testimony and the cost of disagreeing with it may move agents 1 and 2 to x\* one round earlier. Neither change touches the mechanism: in both cases the truth arrives through clues relayed along disagreements.

## Annex B. Development record

This annex records how the model reached its present form: what was measured, what failed, and what each change rests on. Section numbers refer to the body of this specification.

### B.1 The first version and its validation

The first version had ten parameters per type: the five belief parameters, τ, η, D, and the two citation costs. It had no prior (π\_0 uniform), one layer of report noise drawn afresh at every round, and no consistency terms. It was fitted on Stage 0, 1, 2 and 2b data for four LLMs, registered, and validated on 660 real swarms (eleven cells of 60 problems). It failed the rule of section 9.4: 0 of 6 core cells and 1 of 5 new-setup cells passed.

It predicted single moves well. In every cell it gave the answer an agent actually stated a probability of about 0.94 on average, against 0.70 for the best rival, and its accuracy, consensus and agreement curves were within 0.01 to 0.09 of the observed ones. Its failures were systematic and the same across cells:

1. **Too much randomness.** Given the same display twenty times, the LLMs gave their most frequent answer 87% to 94% of the time; the first version, on the same displays, 59% to 83%. At round 0 neighbours agreed on 42% to 69% of edges, against 29% to 39% predicted, in every cell. With answers only displayed, the model's agents reached the true answer by chance in about half the swarms, the real ones in 15%.
2. **Faster convergence in the middle rounds.** At round 3 on the ring of five, 81% of real agents were right against 69% predicted, and 35% of real swarms were unanimous against 9%.
3. **Clue flow that stopped early.** The share of agents whose record ended with every clue needed to rule out all rivals was 0.89 against 0.98 predicted on the ring of five, 0.75 against 0.86 on the six-agent network, 0.59 against 0.81 on the star. Of 527 wrong final answers, one came from an agent whose record ruled its answer out: the others had not received the refuting clue.

### B.2 The evidence for each change

The changes rest on single-agent data and on training swarms, never on the validation swarms.

- **The prior (section 3.4).** In Stage 1, the LLMs chose the first-listed candidate 28% to 37% of the time, the second 19% to 23%, the fourth 12% to 17%; the first version predicted about 21% for each place. The same order is shown to every agent, so the bias is shared, which explains part of the excess agreement at round 0 that the first version missed.
- **Two layers of report noise (section 3.6).** The single precision fitted to all reports was 2.4 to 8.0. Repeated calls on one display put the call-to-call precision at about 20 to 34. The rest of the dispersion is consistent from call to call on the same display, and a simulation that redraws it at every round produces the excess randomness of B.1.
- **Consistency of justification (section 4.1).** In the training swarms, when an agent had more than three clues it could cite, it cited again 97% of the clues it had cited in its last message and 13% of the others; its own clues 99% of the time; a clue that had just arrived 41% of the time. This habit, with the limit of three, explains why clues stopped travelling. Stage 2 had planted the agent's own earlier messages without citations, so the habit could not be measured there; Stage 2c was added for it, and for the consistency of answer.
- **The truth does not enter.** At round 0, real agents stated the true answer 5% to 14% of the time against 4% to 11% under the first version, and gave it a reported probability of 0.13 to 0.19 against 0.11 to 0.18. There is no lean towards the truth beyond what the clues give; the diagnostic of section 8.4 tests this on every fit.

### B.3 What stayed the same

The task, the protocol, the utility's first three terms, the Bayesian update and Lemma 1, the choice rule, the stages of estimation, the cells, the rivals and the decision rules are unchanged. The revised model is fitted on Stages 0 to 2c, checked on development swarms (section 8.5), registered, and validated on a fresh set of 660 swarms on new problems.

### B.4 The development check of the revision

The revised model was fitted on Stages 0 to 2c (50 bootstrap replications) and checked on the 60 development swarms and the 20 training swarms. Three findings changed its form before registration:

- **List order acts on the choice, not on the belief.** The fitted λ of the prior was small and of either sign (−0.15 to 0.04). Reports show no lean towards early candidates; answers do, through ties at the top of the report. List order was moved to the choice (λ^c, section 4.1), and simulated reports are written on the 0.05 grid on which the LLMs write theirs, so that such ties occur.
- **The persistent reading is shared by an LLM's agents.** Drawn per agent, it made agents with the same clues disagree; it is drawn per type and problem.
- **There is no lean towards the truth.** The diagnostic coefficient of 1{x = x\*} was −0.06 (DeepSeek, s.e. 0.04), −0.17 (GLM, 0.04), 0.08 (Kimi, 0.04) and 0.08 (Qwen, 0.09).

On the development swarms the revision predicts single moves better than the first version (mean log probability of the stated answer −0.06 to −0.09 against −0.10 to −0.18), and with answers only displayed its chance discoveries fall from a predictive interval of 0.33 to 0.73 to one of 0.07 to 0.43 (observed: 0). Its curves are not closer to the observed ones: real neighbours still agree more at round 0 (0.47 to 0.63 against 0.33 to 0.42 predicted), and real swarms still stop short of the agreement the model predicts by the last round. These two gaps remained open, and the revision was not registered; B.5 to B.8 record how they were diagnosed and what the third version changed.

### B.5 The diagnosis of the second version

The second version's gaps were diagnosed on the 60 development swarms and the 20 training swarms, with two comparisons. In the first, the model is given, on every real agent-round, the exact display the real agent had, and its action probabilities are compared with what the agent did; this tests the decision rule alone. In the second, whole model swarms are run on the same problems, seats and types. An agent is called informed when the clues in its record single out the true answer.

Deduction was right: an informed agent on a wrong answer moved to the truth, and an informed agent on the truth kept it, 100% of the time in both the swarms and the model. The gaps were in passing clues on and in following others.

1. **Clues stopped travelling.** Real agents repeated their exact citation list 88% of the time from round 2 on, against 49% in the model, and from round 3 they passed on a clue a neighbour lacked only 4% of the time even when a citation slot was free. The share of informed agents in the star stayed at 0.52 from round 3, while the model's rose to 0.80.
2. **Uninformed agents followed and then kept the answer.** When a neighbour switched to the truth, uninformed real agents followed 35% of the time, against 18% in the model's runs. Once on the truth they left it 6% of the time, against 45% for the model's one-step choice.

### B.6 What the two new stages showed

Stage 3 cost $2.58 and Stage 4 $3.45, with every reply readable.

- **A clue is passed on when it arrives, or almost never.** In Stage 3, 64% of new relayed clues were cited in the round after they arrived and 21% one round later. In the swarms the same pattern held: 56% to 75% in the round of arrival, 11% to 26% one round later, 0% to 2% later still.
- **The LLMs differ.** Qwen passes on received clues 2% to 5% of the time, new or old. DeepSeek, GLM and Kimi pass on 77% to 95% of new clues, 79% to 83% even with a full list of three, and afterwards rarely (2% to 21%).
- **Planted histories mislead about habits.** Relayed clues that a planted history did not cite were cited later 37% to 61% of the time; when the history was the agent's own, 19%. This is why the habit terms apply only to the agent's own history (section 4.1).
- **Answers follow the agent's own report.** The stated answer is the agent's top-reported candidate in 99.7% to 100% of trials, so for the three types under R' the model's answers carry the noise of the report, and one-step predictions are averaged over draws of the report.
- **Real testimony is followed more than planted testimony.** With all neighbours on a candidate still standing, uninformed agents adopted it 38% of the time in Stage 4, 26% to 36% in the swarms, and 16% to 20% in planted trials.

### B.7 The third version, and what was tried and dropped

The third version adds self-testimony β^M, fresh testimony β^F and the tie-break weight β^C to the belief, the costs k^C and k^D to the utility, and the rule that h, k^C and k^D apply only to the agent's own history. It is fitted on Stages 1, 2, 2b, 2c, 3 and 4 (3,320 trials per type).

| Type | α | β^T | β^M | β^F | β^C | τ | η | Choice rule |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek | 0.46 | 0.012 | 0.21 | 0.021 | 0.030 | 6.3 | 265 | R' |
| GLM | 0.48 | 0.048 | 0.30 | 0.011 | 0.094 | 7.5 | 212 | R' |
| Kimi | 0.41 | 0.022 | 0.36 | 0.018 | 0.036 | 7.8 | 1,000 (bound) | R' |
| Qwen | 0.71 | 0.000 | 0.47 | 0.072 | 0.164 | 2.5 | 7.0 | R |

Self-testimony carries most of the gain: with it, the single-agent log-likelihood rose by 66 to 231 over the second version on the same 2,300 trials. Qwen's citation terms are large (k^O = −0.55, k^R = 0.39, h = 0.67, k^C = 0.24): it cites its own clues, keeps them, and does not relay. The values are from a development fit; the registered fit adds bootstrap intervals.

Three variants were tried and dropped. A bonus for citing a clue that has just arrived took the wrong sign when it applied to every trial, because the planted stages contradict the agent's own history; the cost of a declined clue, applied to the own history only, replaced it. The same bonus restricted to the own history was later needed under the revised prompt (Annex B.10). A weight for confident testimony (neighbours at 90% or more) and a tie-break weight first fitted without Stage 4 came out at or near zero. Two earlier ideas were also dropped: reading beliefs from actions instead of reports, which made round 0 worse, and a deterministic choice, which matched round-0 agreement but made single moves far harder to predict.

### B.8 The development check of the third version

On the development swarms the third version predicts the flow of clues as the swarms show it, and its curves are closer to the observed ones than the second version's in four of five cells.

| Cell | Curve error, v2 | Curve error, v3 | Log score, v2 | Log score, v3 | Rules passed, v2 → v3 |
| --- | --- | --- | --- | --- | --- |
| Star, full | 0.070 | 0.068 | −0.090 | −0.062 | 2 → 3 |
| Six agents, full | 0.059 | 0.058 | −0.067 | −0.038 | 2 → 2 |
| Ring, evidence only | 0.073 | 0.041 | −0.060 | −0.048 | 3 → 1 |
| Ring, answers only | 0.041 | 0.041 | −0.070 | −0.079 | 2 → 3 |
| Ring, full (training) | 0.037 | 0.033 | −0.071 | −0.067 | 3 → 4 |

The log score is the mean log probability of the stated answer. The ring with the full display is a training cell, and Stage 4 was built from it, so its row is not out of sample. Rule 2 (curve error below the best rival) passes in three cells, against none for the second version.

In whole simulated runs, the repeated citation list rose from 49% to 83% (real 88%), and passing on a lacking clue at round 6 or later fell from 10% to 6% (real 1%). The share of informed agents at round 7 is 0.66 in the star (real 0.56; v2 0.80), 0.68 with six agents (0.64; 0.79), and 0.89 on the ring (0.86; 0.97).

Two gaps remain open. Late accuracy is low where few agents are informed (round 7: star 0.82 against 0.89, six agents 0.74 against 0.80), because uninformed agents still follow unanimous neighbours less than real ones (23% against 35% after a switch to the truth). The mean belief in the truth (Rule 4) is off in three cells, and the predicted discovery interval (Rule 3) misses in two.

### B.9 The revised prompt: what it changed in the agents

Everything was collected again under protocol ls-2 (section 6.7): Stages 0 to 4, the 20 training swarms and the 60 development swarms, on the same designs, seeds, seats and LLMs ($32.83; every reply readable). Stage 4 was rebuilt from the ls-2 training swarms. Stage 0 came out almost unchanged.

The swarms changed a great deal; round 0 did not.

| Swarms, development and training | ls-1 | ls-2 |
| --- | --- | --- |
| Ending with every agent correct: ring, full | 0.90 | 1.00 |
| Ending with every agent correct: ring, evidence only | 0.73 | 0.93 |
| Ending with every agent correct: six agents | 0.53 | 0.87 |
| Ending with every agent correct: star | 0.53 | 0.80 |
| Ending with every agent correct: ring, answers only | 0.00 | 0.00 |
| Neighbour agreement at round 0 | 0.47 to 0.63 | 0.43 to 0.57 |
| A clue a neighbour lacks, just arrived: passed on | 64% | 76% |
| A clue a neighbour lacks, held longer: passed on | 6% | 24% |
| Exact repeat of the last citation list | 88% | 76% |
| Clues cited per message | 1.95 | 2.25 |
| Uninformed agent follows a neighbour who switched to the truth | 35% | 44% |
| Uninformed agent follows a neighbour who switched to a wrong answer | 19% | 24% |

**Why sharing now stops.** Under ls-2, sharing ends mainly because nothing is left to share. The share of agent-rounds in which an agent holds a clue some neighbour lacks falls from 49% at round 2 to 27%, 14%, 7% and 5% at rounds 3, 4, 5 and 6 to 8. Under ls-1 it was still 17% at rounds 6 to 8, and those clues were passed on 2% of the time: a stall. A residue remains under ls-2. When an agent did not pass on a lacking clue, its three slots were full of clues its neighbours already had two times in three, and Qwen passes on lacking clues less than the others (47%, against 71% to 87%).

**How far the revision went, change by change.**

1. **The sharing wording** (“the clues they decide to share”, “you may share it in turn”) raised relaying without making it automatic. It is slightly short only where the network makes relaying costly: a quarter of the star's agents still never receive the decisive clues.
2. **Every agent's goal stated.** Following rose for right and wrong targets alike, keeping the ratio near two to one, with no sign of herding onto wrong answers: more swarms end correct, not fewer.
3. **The rule on clue quality** in the system message had no measurable effect: round 0 and Stage 0 are unchanged. The models already read the clues correctly.
4. **The decision basis** (all earlier rounds) changed nothing traceable.
5. **Difficulty**, a side effect of 1 and 2, went too far in one cell. In the ring with the full display every swarm now ends correct, so the cell no longer separates good models from bad. The star and the six-agent network still have room, and the answers-only ring stays at its floor under both prompts. Harder problems, not a softer wording, are the remedy (section 9.6).

### B.10 The third version under the revised prompt: the news term

Refitted on the ls-2 data, the third version predicted single moves better than under ls-1 in every cell. Its simulated swarms were too slow at rounds 2 to 4 (share informed at round 3 in the star 0.43, against 0.63) and still relayed late. The slowness came from relayed clues that have just arrived. With their own history, agents pass them on 81% of the time (Stages 3 and 4); in planted trials, 50% to 52% (Stages 2 and 2c). The model had one value for both, so it under-relayed in the swarms: 0.70 against 0.85 for GLM, Kimi and Qwen together.

Two changes followed. The news value k^N (section 4.1), on the agent's own history only. And the ceiling on the decision precision η, raised from 1,000 to 20,000, because DeepSeek and Kimi sat on it. The fit then puts the news value where the gap was. Measured as ηk^N, in units of the choice, it is 2.8 for GLM, 2.8 for Kimi, 2.4 for Qwen and 0.2 for DeepSeek, whose relaying was already right.

| Type | α | β^T | β^M | β^C | τ | η | ηk^N | Choice rule |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek | 0.52 | 0.018 | 0.16 | 0.086 | 5.3 | 3,630 | 0.21 | R' |
| GLM | 0.45 | 0.034 | 0.29 | 0.13 | 7.5 | 57 | 2.78 | R' |
| Kimi | 0.41 | 0.018 | 0.30 | 0.062 | 8.3 | 1,410 | 2.78 | R' |
| Qwen | 0.54 | 0.015 | 0.36 | 0.15 | 6.7 | 8.7 | 2.36 | R |

These are development values (Stages 1 to 4 under ls-2, 3,320 trials per type, no bootstrap, choice rule from the last fit that tested it).

The development check under ls-2 (curve error; best rival on the ls-2 swarms):

| Cell | ls-1, third version | ls-2, third version | ls-2, with k^N | Best rival | Log score, with k^N |
| --- | --- | --- | --- | --- | --- |
| Star, full | 0.068 | 0.070 | 0.044 | pooler 0.098 | −0.029 |
| Six agents, full | 0.058 | 0.124 | 0.059 | pooler 0.074 | −0.031 |
| Ring, evidence only | 0.041 | 0.123 | 0.058 | pooler 0.068 | −0.025 |
| Ring, answers only | 0.041 | 0.046 | 0.045 | stay 0.041 | −0.063 |
| Ring, full (training) | 0.033 | 0.091 | 0.041 | pooler 0.052 | −0.030 |

In every cell where clues travel, the model's curve error is now below the ideal pooler's. Rule 2 still fails, because with 15 problems per cell the 95% interval of the difference crosses zero; validation cells have 60. Rule 3 passes in four cells. The share informed at round 3 rises to 0.52 in the star (real 0.63), 0.52 with six agents (0.67), 0.66 on the ring (0.78) and 0.65 on the evidence-only ring (0.79). By round, the share of lacking clues passed on is 0.90, 0.80, 0.56 and 0.23 at rounds 1, 2, 3 and 6 to 8, against 1.00, 0.77, 0.47 and 0.00 in the swarms.

Three gaps remain: Qwen passes on its own clues at round 1 less in the model than in reality (0.70 against 1.00); round 3 is still slightly slow; and the model relays a little late, in situations that are rare.

### B.11 The pilot

The pilot cells of section 9.6 test the model, fitted with M = 3, on swarms with one citation slot and more records than one message carries. The 45 pilot swarms were run under ls-2 ($6.42; 3,120 replies, every one readable, never more than one clue cited). The model checked against them is the one of B.10, fitted with M = 3 and not refitted.

**What the swarms did.** With one slot and more records than one message carries, the swarms did much worse than with three slots and easier problems.

| Pilot cell | Ending with every agent correct | Share informed at round 12 | Accuracy at round 12 |
| --- | --- | --- | --- |
| Ring | 0.40 | 0.60 | 0.75 |
| Six agents | 0.27 | 0.33 | 0.48 |
| Star | 0.20 | 0.29 | 0.52 |

Agents left the slot empty 45% of the time, even when they held a clue some neighbour lacked (41% to 44% of those cases). When they did cite, they changed clue more often than with three slots: the same clue as at the last round 38% to 45% of the time, against 76% to 88% for whole lists with three slots. Sharing was still under way at the end: 20% to 32% of agent-rounds still held a clue a neighbour lacked at rounds 10 to 12.

**What the model predicted.** The model predicts single moves far better than every rival (log score −0.11 to −0.20, against −0.80 or worse for the best rival), and it predicts the collapse in direction. Its clue flow is too slow, however, and its curve errors are above the ideal pooler's in all three cells (0.158, 0.207 and 0.113, against 0.138, 0.085 and 0.087), so no cell passes Rule 2, 3 or 4.

| Pilot, all cells | Real | Model, same view | Model, whole runs |
| --- | --- | --- | --- |
| Clues cited per message | 0.56 to 0.60 | 0.76 to 0.79 | 0.89 to 0.91 |
| Same clue as at the last round | 0.44 | — | 0.74 |
| Own clue a neighbour lacks, passed on | 0.33 | 0.21 | 0.17 |
| Lacking clue passed on, round 2 | 0.36 | 0.24 | 0.24 |
| Lacking clue passed on, round 4 | 0.24 | 0.14 | 0.13 |
| Uninformed agent follows a switch to the truth | 0.26 | 0.14 | 0.10 |

Share informed at round 8: ring 0.56 real against 0.16 in the model, six agents 0.33 against 0.13, star 0.24 against 0.09.

**What this says about the utility.** With three slots, restating one's case costs nothing in information: there is room for news as well. The terms for keeping one's case (h, k^C) were estimated there, and they enter the utility clue by clue. With one slot, the model keeps restating, since the same per-clue values still apply. Real agents do not: they stop restating, rotate their single clue, and pass on news or nothing. The value an LLM puts on restating its case is therefore not a fixed value per clue. It looks like a value for having some justification on display, which a scarce slot gives up to news, and a single citation that is not news is often not worth sending at all. This is the next revision of the citation utility. Two kinds of data can estimate it on single agents: Stage 3 and Stage 4 chains run with M = 1, at about $7 for both. The pilot swarms remain a test that the model is not fitted on.

What followed the pilot is reported in B.12 to B.16: a test of over-specification, the one-clue standard and the diagnosis of its speed gap, and the change of instruction that largely closed it.

### B.12 Is the model over-specified?

No: on data none of the models was fitted on, every group of parameters added improves the predictions or leaves them unchanged. The concern was that twenty parameters per LLM, several added after looking at where the model failed on development swarms, might fit those swarms and fail elsewhere. Nested restricted versions were fitted on exactly the same single-agent data (three-clue setup, Share prompt), with the same choice rule and starting values, then compared on held-out trials, on the development and training swarms, and on the one-clue pilot, which was never used to choose terms.

- **Core (7 free):** graded-clue weight α, one testimony weight β^T, report precision τ, choice precision η, one citation pull shared by own and relayed clues, news bonus k^N, re-citing habit h; eliminations fixed at the cap (exact deduction); all other terms zero.
- **+ deduction (9):** the two elimination weights ω^P, ω^R estimated.
- **+ testimony (13):** repeated, fresh-switch, tie-break and self testimony.
- **+ choice (18):** disagreement cost D, separate relayed cost, answer consistency, case-change and declined-clue costs.
- **Full (20):** the two list-position terms.

| Model | Free | Held-out trials (log-lik. per trial) | Three-clue swarms: log score / curve error | One-clue pilot: log score / curve error |
| --- | --- | --- | --- | --- |
| Core | 7 | −0.774 | −0.080 / 0.072 | −0.241 / 0.175 |
| + deduction | 9 | −0.774 | −0.080 / 0.072 | −0.241 / 0.175 |
| + testimony | 13 | −0.718 | −0.047 / 0.068 | −0.145 / 0.167 |
| + choice | 18 | −0.545 | −0.037 / 0.052 | −0.141 / 0.160 |
| Full | 20 | −0.507 | −0.036 / 0.049 | −0.142 / 0.159 |

Four conclusions follow. The elimination weights are redundant: they sit at the cap, so deduction is exact and they can be fixed. The list-position terms help single-agent trials but not swarms. About sixteen parameters carry the swarm predictions; the testimony refinements improve next-move prediction most, the choice refinements the accuracy curves. Even the 7-parameter core beats every rival on next-move log score by a wide margin (rivals −0.30 to −1.8). The test cannot rule out over-fitting to the structures studied; that is what the untouched validation set of section 9.7 is for.

### B.13 The one-clue standard and the speed gap

The setup was then changed for good: 6 or 7 candidates, at most one clue per message. With three slots and four or five candidates, sharing stopped mainly because nothing was left to share; with one slot, a clue has value and sending it is a real choice. Every single-agent stage was re-collected in the new setup (Stage 1: 300 trials; Stage 2: 1,200; its consistency supplement: 400; Stage 3 chains with one slot: 120), together with one-clue training swarms (15 ring, 15 star, 15 six-agent) and replays of three seats per swarm.

A first attempt kept the three-clue data and refitted jointly with one-clue data. It helped the pilot and hurt the three-clue swarms (six-agent curve error 0.059 to 0.098), because real agents keep their cited list when slots are plentiful and rotate it when they are scarce (share of cited clues also cited at the previous round: 0.81 with three slots, 0.40 with one). A single habit parameter cannot do both, so the model was refitted on one-clue data alone.

On that basis the nested models again improved monotonically (pilot mean log score / curve error: core −0.227 / 0.145, +testimony −0.147 / 0.144, +choice −0.136 / 0.137, full −0.131 / 0.132). The full model beat every rival that must predict the whole run (stay, plurality, most confident) in all six development cells, and ranked the cells correctly by how fast information spread (rank correlation 0.94). But it was about twice too slow everywhere: at round 8 of the pilot ring, 0.23 of agents informed against 0.56 in the real swarms.

Three explanations were tested.

1. **Single agents behave differently from agents in a live swarm.** Rejected. The same LLM, shown the same real messages in a replay, follows a neighbour who has just moved to the truth as often as inside the swarm (0.29 and 0.29) and passes on a clue a neighbour lacks about as often (0.37 and 0.43).
2. **The planted trials outweigh the replays in the fit.** Rejected. Weighting the replays of real messages to equal the planted trials changed nothing; even on the replay rows it was fitted on, the model predicted following at 0.13 against 0.26.
3. **Updating is all-or-nothing.** Confirmed. An uninformed agent that follows a neighbour to the truth reports 0.76 on it and 0.11 on its old answer; one that does not follow barely moves (0.13 on the truth). The graded belief of Lemma 1 puts about 0.34 on the truth in both cases, so its agents switch too rarely. With one clue per message, information travels largely by agents adopting a neighbour's answer, and the graded rule slows the whole swarm.

The next step was not a new belief term but a change of instruction (section 12), after which the speed gap largely closed (B.15).

### B.13a The validation set kept untouched

The validation set designed for the three-clue setup was never run; it would have validated a setup that had been left. The one-clue validation set of section 9.7 replaced it before any model was registered.

### B.14 Justified clues: protocol and model

The Justify and Refute instructions of section 12 share one protocol, implemented as follows.

- **One clue with every answer, from round 0.** The reply carries a field "clue". Any clue in the sender's record counts, a shared witness statement included; under Share such a citation was discarded. A reply with no clue from the record is asked once more, with a one-line reminder, as for an unreadable reply.
- **Two rounds of history.** Each agent sees its neighbours' messages and its own from the last two rounds, enough to see a change of mind and the clue behind it. Every clue ever received stays in the record, so nothing usable is lost, and the prompt stays near 3,000 characters whatever the round.
- **The clue in full beside the answer.** A neighbour's line reads: answer, confidence, then the clue's identifier and full text, labelled "Justifying clue" (Justify) or "Clue against a different answer" (Refute).

Model A changes in three places. The options at each round are pairs (answer, one clue from the record), shared clues included. The testimony terms of Lemma 1 sum only over the last two rounds. And the utility gains one term, j^W\_g · w(a, c), where w(a, c) = +1 if c is a witness statement naming candidate a, −1 if it is a witness statement that does not, and 0 for a verified record. Everything else is unchanged; in particular the disagreement cost D, lowered by a record that rules out a neighbour's answer, now carries the logic of a refutation. Under the earlier protocols j^W is fixed at 0. A recovery test on simulated single-agent trials recovers j^W, k^O, k^R and D.

The single-agent designs were rebuilt so that planted messages follow the same rules. In Stage 2, every planted neighbour message carries exactly one clue coherent with its answer: with a probability set per trial (0.2, 0.5 or 0.8) a verified record that does not rule out that answer, which then enters the agent's record as received from that neighbour, otherwise a shared witness statement naming the answer. For Refute, the planted record is preferably one that rules out a different answer the neighbour saw at the previous round (the agent's or another neighbour's): 31% of planted clues are such refutations, and none contradicts its own sender. Stage 3 is not used: the replays of real swarms (Stage 4) cover an agent's own history with real messages. In Stage 0, six of the forty report-check inputs use the evidence-only display, which hides answers and has no counterpart here; they are skipped, and the other 34 inputs, each asked 20 times, measure call-to-call noise.

### B.15 The fit under Refute

Fitted on Refute single-agent data only, Model A predicts the Refute swarms better than in any earlier configuration: it beats every rival on next moves in all six development cells, and on accuracy curves it matches or beats even the pooler, which is handed the real flow of clues, in four of six. The data: Stage 0 (3,520 calls), Stage 1 (1,200), Stage 2 (4,800) and its consistency supplement (1,600), and replays of real training swarms (5,940).

| Model | Free | Pilot: log score / curve error | Training: log score / curve error |
| --- | --- | --- | --- |
| Core (with j^W) | 8 | −0.205 / 0.216 | −0.204 / 0.186 |
| + testimony and choice terms | 19 | −0.122 / 0.114 | −0.141 / 0.111 |
| Full | 21 | −0.118 / 0.113 | −0.128 / 0.111 |

By the rule fixed in advance (the smallest model within 0.01 of the best curve error and 0.02 of the best log score), the 19-parameter model is equivalent to the full one; the core is clearly worse. Cell by cell, for the full model:

| Cell | Log score: model / best rival | Curve error: model / pooler with real clue flow |
| --- | --- | --- |
| Pilot, ring | −0.110 / −0.920 | 0.106 / 0.181 |
| Pilot, star | −0.100 / −0.851 | 0.170 / 0.143 |
| Pilot, six-agent | −0.144 / −1.065 | 0.064 / 0.150 |
| Training, ring | −0.114 / −0.894 | 0.112 / 0.105 |
| Training, star | −0.139 / −1.031 | 0.114 / 0.137 |
| Training, six-agent | −0.132 / −1.065 | 0.107 / 0.150 |

The direction is right and the speed gap of B.13 has largely closed. The share of agents correct at the end is close in every cell (pilot six-agent 0.73 real, 0.75 model; ring 0.81, 0.88; training six-agent 0.71, 0.65). The model is still somewhat slow mid-game: at round 8, about 0.55 of agents correct in the model against 0.72 in the real swarms. Over the six cells, the rank correlation between real and model is 0.66 for the share correct at round 8, 0.77 at the end, and 0.77 for the share informed at round 8.

On the choice scale (each weight multiplied by η), the four LLMs differ as follows:

| LLM | η | η·D | η·k^O | η·k^N | η·j^W | η·c |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek | 98 | 1.40 | 0.33 | 0.32 | −0.19 | 0.69 |
| GLM | 70 | 1.89 | −1.81 | 1.66 | 0.52 | 1.67 |
| Kimi | 1,749 | 3.27 | −0.91 | 0.97 | 0.15 | 2.85 |
| Qwen | 5.9 | 1.23 | −1.31 | 1.88 | 0.36 | 1.74 |

A negative k^O is a pull towards giving one's own records. DeepSeek alone has none (η·k^O = +0.33) and little taste for news, consistent with its preference for witness statements. Kimi is close to deterministic and weighs unexplained disagreement most.

### B.16 Data integrity: a provider outage

During the Refute collection one provider stopped serving for about two hours (account balance exhausted). In single-agent trials a failed call is simply an unreadable row and is re-run. In swarms the runner filled each failed call with a placeholder (flat report, arbitrary answer, no clue) and continued, so the other agents talked to a dead seat. That corrupted all 15 ring training swarms and 8 of 30 star and six-agent swarms, and the replays built on them (180 of 180 and 96 of 360 chains). The pilot ran before the outage and was clean.

The repair removed failed rows and every swarm containing a placeholder, keeping the originals, and re-ran exactly those; the replays were rebuilt and re-run in full. Seats chosen for replay are now drawn in a fixed order of swarms, so a resumed run cannot change them. After repair no swarm contains a placeholder caused by a failed call. One genuine reply with all-zero probabilities but a valid answer and clue remains and is handled as everywhere else. An earlier outage of the same kind cost 96 of 1,200 trials of one LLM in Stage 2 of the Share collection; those failures were spread evenly across conditions and were dropped.

The lesson for the protocol: a swarm with a failed call must stop, not continue with a placeholder. A run is now checked for placeholders before any fit or validation.

A first version of the repair rule also removed five validation swarms whose only flaw was a genuine reply with unusable probabilities, and four swarms of the ring of 10 had been broken by failed calls. The rule was narrowed to placeholders from failed calls, the five swarms were restored from the kept original and the four re-run. Both validation sets are complete (240 swarms each) and contain no placeholder.

### B.17 The second line-up: GPT in place of Kimi

**Data.** GPT answered the same single-agent designs as the other LLMs: Stage 0 (880 calls, of which the 120 evidence-only displays are skipped as for every LLM), Stage 1 (300), Stage 2 (1,200) and its consistency supplement (400). The training swarms (15 ring, 30 star and six-agent) and the pilot (45) were re-run on the same problems and seats with GPT in Kimi's seat, and replayed for all four LLMs (1,980 and 3,960 chains). No call failed. GPT deduces like the others in Stage 0 (pooled evidence 1.00, misled check 0.88) and, like them, fails the precision check on its probability reports.

**Swarms on the same problems.** Replacing Kimi by GPT changes the development swarms only moderately: the share of swarms ending all correct falls from 0.58 to 0.50 over the 90 swarms, with similar final accuracy and discovery; the largest change is in the star (pilot 0.80 to 0.53).

**Fit.** DeepSeek, GLM and Qwen are refitted on their own single-agent data and the new replays, keeping their choice between R and R'. GPT, with no earlier fit, is tested with 30 bootstrap replications and follows R' clearly. The weights of the three LLMs common to both line-ups barely move between the two fits (for example η·D: DeepSeek 1.38 and 1.41, GLM 1.88 and 1.92, Qwen 1.24 and 1.19), which is a check on the stability of single-agent estimation.

| LLM | η | η·D | η·k^O | η·k^N | η·j^W | η·c | α |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek | 74 | 1.41 | 0.34 | −0.01 | −0.20 | 0.60 | 0.35 |
| GLM | 47 | 1.92 | −1.85 | 1.23 | 0.50 | 1.89 | 0.30 |
| GPT | 48 | 0.51 | −1.50 | 2.69 | −0.11 | 1.60 | 0.04 |
| Qwen | 6.5 | 1.19 | −1.31 | 1.88 | 0.40 | 1.49 | 0.46 |

GPT weighs unexplained disagreement least (η·D = 0.51, against 3.23 for Kimi in the other line-up), values news most, and gives almost no weight to its prior. Kimi, near-deterministic and the most averse to unexplained disagreement (in the 19-parameter fit of the other line-up), may hold a hub to a correct answer more firmly than the fitted model allows; this is one possible reading of the star result of section 9.8, not a tested one.

**Degree-normalised testimony.** In the first line-up the model overstated the gain from density. One candidate correction divides the testimony an agent receives by its number of neighbours. With the correction imposed on every LLM, and with each LLM's form chosen by held-out score (which selects it for GLM and Qwen only), the development results are the same: mean log score −0.115 in both, mean curve error 0.094 and 0.095, and the same under-prediction of discovery (about 0.80 real against 0.53 model) in every cell. The development cells contain no dense network, so this test bears on the size of the bias rather than on the density gradient itself. The form chosen by held-out score was registered.
