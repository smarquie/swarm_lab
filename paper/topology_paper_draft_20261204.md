# How Network Topology Shapes Information Propagation and Consensus in LLM Swarms

Serge Marquie · 4 December 2026 · working draft

**Abstract.** For swarms of 16 LLM agents solving a hidden-profile puzzle, this paper asks how the shape of the communication network governs how fast the decisive evidence spreads, whether the swarm reaches consensus, and whether that consensus is correct. Networks of fixed size are classified into six families, each moving along one structural property while the others stay nearly fixed. Exact bounds that hold for any agent are derived from the protocol alone. The dynamics are then simulated with an agent model fitted on single LLM agents only, in which the pull of neighbours grows with their number and then saturates. Simulated informing times are almost a linear function of an ideal relay's time on every network; distance and connectivity, not centralization, govern them; density stops helping beyond about eight neighbours. In sparse networks swarms fail by running out of time, in dense ones by brief premature agreement. Real 16-agent swarms confirm the model where it applies and expose one behaviour it lacks: in mixed swarms the single holder of a decisive record sometimes never sends it.

## 1. Task, protocol and agent model

### 1.1 Task

A puzzle has K candidates (K = 6 or 7), exactly one of which is true, x*. Every agent holds the same few graded witness clues, built so that x* ranks last on them. The truth is fixed by M = K − 1 verified elimination records, one ruling out each wrong candidate. These records are split into d disjoint blocks held by d distinct agents, the holders (d = 2 or 3, the depth); the other agents hold no record. An agent is *informed* when its records rule out every wrong candidate; only then does logic alone single out x*. No holder is informed at the start, so no agent can solve the puzzle alone.

### 1.2 Protocol

The agents sit on the nodes of an undirected connected graph G = (V, E), |V| = n. Rounds are t = 0, 1, …, T. At each round every agent states an answer, a probability for each candidate and exactly one record from its record set, and the same message goes to all its neighbours. A record received is kept for good. Each agent sees its neighbours' messages of the last two rounds, its own earlier messages and its record set. The instruction asks for the record that shows why a neighbour's different answer is wrong.

### 1.3 The agent model

Each agent is a myopic, boundedly rational player of a fixed type, its LLM. Types differ only in parameter values. All parameters are estimated on single-agent trials, in which one LLM answers one prompt whose neighbours' messages are planted by the experimenter, with 1 to 15 neighbours; no swarm data enter the fit.

**Belief.** Agent i of type g holds a belief p_i^t over candidates. In log-odds it is a sum of terms, each linear in a parameter:

$$
\log p_i^t(x) = \alpha_g G(x) - \omega_g\, n_i^t(x) + s(n_i)\,\beta_g \Big[\sum_{j \in N(i)} \sum_{s<t} \log q_j^s(x) + \mathbf{1}\{|S_i^t| \le 2\} \sum_{j \in N(i)} \log q_j^{t-1}(x)\Big] + \beta^M_g \log q_i^{t-1}(x) + \varepsilon_i(x) - \log Z_i^t
$$

where G(x) = Σ_c log λ_c(x) is the graded evidence of the witness clues, n_i^t(x) the number of records in i's record set that rule x out, q_j^s the distribution neighbour j's message of round s appears to hold (probability κ_j^s on its stated answer, the rest spread evenly), S_i^t the candidates that i's records leave standing, q_i^{t−1} i's own last message read the same way, ε_i a persistent per-problem reading of the clues, and Z normalises. The testimony term counts each neighbour's stated position once per round, and again when the agent's own records leave at most two candidates.

**Saturating influence.** The pull of neighbours is scaled by

$$
s(n) = \frac{1}{1 + (n-1)/K_{\mathrm{sat}}}, \qquad n\, s(n) = \frac{n}{1 + (n-1)/K_{\mathrm{sat}}},
$$

with n the number of neighbours whose messages the agent sees. The total pull of n agreeing neighbours, n s(n), grows almost in proportion while n is small and levels off near K_sat. One value, K_sat = 5, is shared by all types. This form is the central empirical fact behind the model: measured directly in single-agent trials, the pull of a unanimous group rises over the first three or four neighbours and then grows slowly, so that 15 neighbours pull 1.9 to 2.8 times as hard as one, not 15 times (adding up) and not once (averaging).

**Choice.** The agent chooses an answer a and a record c by a logit rule with precision η_g over the utility

$$
u_i^t(a, C) = p_i^t(a) - s(n_i)\, D_g \sum_{j \in N(i)} \kappa_j\, \mathbf{1}\{b_j \ne a,\ b_j \notin \mathrm{ref}(C)\} - k_g |C| + c_g \big(|C \cap C_i^{t-1}| + \mathbf{1}\{a = a_i^{t-1}\}\big) + k^N_g\, |C \cap \mathcal{N}_i^t|
$$

where C is the set of records cited (one record per message here), b_j and κ_j neighbour j's latest answer and displayed confidence, and ref(C) the candidates the cited records rule out: a neighbour whose different answer is not ruled out by what the agent cites is a disagreement left unexplained, costing D_g times that neighbour's confidence. k_g is a cost of citing, the c_g term rewards repeating one's own last answer and record, and $\mathcal{N}$_i^t is the set of records that arrived at the last round, whose passing on is worth k^N_g. At round 0 the agent names the candidate best supported by its own evidence with a measured probability q0_g, otherwise it chooses as above.

**Report.** The stated probabilities are a noisy reading of the belief: Dirichlet noise with precision τ_g around a persistent per-problem distortion of standard deviation σ_g. The answer follows either the belief or the noisy report, a choice made per type when fitting.

**Parameters.** Per type, ten parameters are estimated by maximum likelihood on single-agent trials: α (graded evidence), ω (eliminations), β^R (testimony), β^M (own earlier messages), τ (report precision), η (choice precision), D (unexplained disagreement), k (cost of giving a record), c (persistence) and k^N (news value). Two more are set after the fit, σ and q0, and one rule is chosen. K_sat is shared. For the four types used here (DeepSeek, GLM, Qwen and GPT) that is 41 estimated parameters, 8 calibrated values and 4 binary choices.

**Evidence that the model describes real swarms.** On two sets of 240 real swarms of 5 to 10 agents, none used in fitting, the model's round-by-round accuracy curves are closer to the real ones than those of the same model with influence that adds up over neighbours (mean squared error 0.0075 and 0.0066 against 0.0100 and 0.0086). On 100 real 16-agent swarms its per-swarm predictions of ending on a wrong majority have a Brier score of 0.125, against 0.339 for adding up. A registered test on fresh swarms is reported in section 6.

## 2. A classification of topologies

The classification is built so that each family moves along one structural property while the others stay nearly fixed. A difference in dynamics along a family can then be attributed to that property, which a catalogue of unrelated named graphs would not allow.

### 2.1 Invariants

For a connected graph G with n nodes, m edges and degrees k_1, …, k_n:

- **Density**: the mean degree 2m/n.
- **Centralization**: Freeman's degree centralization, Σ_i (k_max − k_i) / ((n − 1)(n − 2)): 1 for the star, 0 for any regular graph.
- **Diameter** and **mean distance**: the largest and the average number of hops between two nodes.
- **Clustering**: the mean local clustering coefficient.
- **Algebraic connectivity** λ₂: the second-smallest eigenvalue of the Laplacian L = diag(k) − A; small when the graph has a narrow cut.
- **Vertex connectivity** κ: the fewest nodes whose removal disconnects the graph, equal by Menger's theorem to the number of node-disjoint paths between the worst-connected pair.

### 2.2 Families

All networks have n = 16 nodes and are connected. Random constructions use three graphs each, with fixed seeds.

1. **Hub ring (centralization at constant edges).** k hubs on a cycle, the other 16 − k nodes split evenly as leaves of the hubs, k = 1, 2, 4, 8, 16: from the star (k = 1) through the double star (k = 2) to the cycle (k = 16). Decentralization replicates the hub.
2. **Absorption (centralization at constant edges, by stretching).** The centre of a star lies on a cycle through j further nodes, the other 15 − j remain its leaves, j = 0, 3, 6, 9, 12, 15. Decentralization draws leaves into a growing loop. At the same centralization (0.47 for the double star, 0.46 for j = 9) the diameter is 3 on the first path and 6 on the second, so the two paths separate centralization from distance.
3. **Density.** Circulants in which each node is linked to its d nearest on a circle, d = 2, 4, 6, 8, 10, 12, and the complete graph (d = 15). All nodes are equivalent, so only density and the distances it implies change.
4. **Shortcuts (distance at fixed degree).** The degree-4 circulant after r degree-preserving swaps, each replacing two short links by two long-range ones, r = 0, 2, 4, 8, 12: mean distance falls from 2.40 to about 1.96 and clustering from 0.50 to about 0.15.
5. **Modularity.** Four complete communities of four on a ring, joined by 1, 2 or 4 bridges per adjacent pair, and two communities of eight joined by 4 bridges.
6. **Heterogeneity at mean degree about 4.** Random 4-regular graphs, random graphs with 32 edges, preferential-attachment graphs and a core-periphery graph (complete core of 5, each other node linked to 2 core nodes).

The families share members where they meet (the star ends families 1 and 2; the cycle ends 1, 2 and 3; the degree-4 circulant begins 4 and anchors 6), so they form one connected map of 41 distinct networks:

| Family | Network | Edges | Mean degree [min, max] | Centralization | Diameter | Mean distance | Clustering | λ₂ | κ |
|---|---|---|---|---|---|---|---|---|---|
| Hub ring | k=1 (star) | 15 | 1.9 [1, 15] | 1.00 | 2 | 1.88 | 0.00 | 1.00 | 1 |
| Hub ring | k=2 (double star) | 15 | 1.9 [1, 8] | 0.47 | 3 | 2.28 | 0.00 | 0.20 | 1 |
| Hub ring | k=4 | 16 | 2.0 [1, 5] | 0.23 | 4 | 2.57 | 0.00 | 0.35 | 1 |
| Hub ring | k=8 | 16 | 2.0 [1, 3] | 0.08 | 6 | 3.13 | 0.00 | 0.25 | 1 |
| Hub ring | k=16 (cycle) | 16 | 2.0 [2, 2] | 0.00 | 8 | 4.27 | 0.00 | 0.15 | 2 |
| Absorption | j=3 | 16 | 2.0 [1, 14] | 0.91 | 3 | 1.97 | 0.00 | 0.64 | 1 |
| Absorption | j=6 | 16 | 2.0 [1, 11] | 0.69 | 4 | 2.38 | 0.00 | 0.28 | 1 |
| Absorption | j=9 | 16 | 2.0 [1, 8] | 0.46 | 6 | 3.04 | 0.00 | 0.18 | 1 |
| Absorption | j=12 | 16 | 2.0 [1, 5] | 0.23 | 7 | 3.70 | 0.00 | 0.15 | 1 |
| Density | d=4 | 32 | 4.0 [4, 4] | 0.00 | 4 | 2.40 | 0.50 | 0.74 | 4 |
| Density | d=6 | 48 | 6.0 [6, 6] | 0.00 | 3 | 1.80 | 0.60 | 1.97 | 6 |
| Density | d=8 | 64 | 8.0 [8, 8] | 0.00 | 2 | 1.47 | 0.64 | 3.97 | 8 |
| Density | d=10 | 80 | 10.0 [10, 10] | 0.00 | 2 | 1.33 | 0.67 | 6.74 | 10 |
| Density | d=12 | 96 | 12.0 [12, 12] | 0.00 | 2 | 1.20 | 0.77 | 10.15 | 12 |
| Density | d=15 (complete) | 120 | 15.0 [15, 15] | 0.00 | 1 | 1.00 | 1.00 | 16.00 | 15 |
| Shortcuts | r=2 (#1, #2, #3) | 32 | 4.0 [4, 4] | 0.00 | 4 to 5 | 2.07 to 2.27 | 0.34 to 0.44 | 0.52 to 0.90 | 2 to 3 |
| Shortcuts | r=4 (#1, #2, #3) | 32 | 4.0 [4, 4] | 0.00 | 3 | 1.97 to 2.05 | 0.19 to 0.34 | 0.97 to 1.36 | 4 |
| Shortcuts | r=8 (#1, #2, #3) | 32 | 4.0 [4, 4] | 0.00 | 3 | 1.94 to 1.98 | 0.16 to 0.22 | 1.07 to 1.37 | 3 to 4 |
| Shortcuts | r=12 (#1, #2, #3) | 32 | 4.0 [4, 4] | 0.00 | 3 | 1.92 to 2.02 | 0.03 to 0.28 | 1.08 to 1.59 | 3 to 4 |
| Modularity | 4 × 4, 1 bridge per pair | 28 | 3.5 [3, 4] | 0.04 | 5 | 2.63 | 0.75 | 0.35 | 2 |
| Modularity | 4 × 4, 2 bridges per pair | 32 | 4.0 [3, 5] | 0.08 | 4 | 2.15 | 0.57 | 0.80 | 3 |
| Modularity | 4 × 4, 4 bridges per pair | 40 | 5.0 [5, 5] | 0.00 | 3 | 1.87 | 0.30 | 2.00 | 5 |
| Modularity | 2 × 8, 4 bridges | 60 | 7.5 [7, 9] | 0.11 | 3 | 1.71 | 0.90 | 0.78 | 2 |
| Heterogeneity | random 4-regular (#1, #2, #3) | 32 | 4.0 [4, 4] | 0.00 | 3 | 1.93 to 1.98 | 0.06 to 0.12 | 1.10 to 1.45 | 4 |
| Heterogeneity | random G(16, 32) (#1, #2, #3) | 32 | 4.0 [1 to 2, 6 to 7] | 0.15 to 0.23 | 4 to 5 | 1.99 to 2.11 | 0.08 to 0.29 | 0.52 to 0.97 | 1 to 2 |
| Heterogeneity | preferential attachment (#1, #2, #3) | 28 | 3.5 [2, 9 to 12] | 0.42 to 0.65 | 3 to 4 | 1.93 to 2.10 | 0.27 to 0.37 | 0.78 to 1.06 | 2 |
| Heterogeneity | core of 5 + periphery | 32 | 4.0 [2, 9] | 0.38 | 3 | 1.93 | 0.79 | 1.25 | 2 |

## 3. What the protocol allows: exact bounds on propagation

The protocol alone limits how fast evidence can spread, whatever the agents are.

**Setup.** Write R_i^t for the record set of agent i at the start of round t, with R_i^0 its own records. At round t agent i sends one record c_i^t ∈ R_i^t to all its neighbours N(i), and

$$
R_i^{t+1} = R_i^t \,\cup\, \{\, c_j^t : j \in N(i) \,\}.
$$

The M elimination records form disjoint blocks B_h, one per holder h, of sizes m_h with Σ_h m_h = M. Agent i is informed at round t when R_i^t contains all M records; τ_i is the first such round and τ = max_i τ_i. d(u, v) is the graph distance.

**Proposition 1 (one hop per round).** If a record of holder h is in R_i^t, then t ≥ d(h, i).

*Proof.* A record enters R_i^{t+1} only if it is in some R_j^t with j ∈ N(i). By induction on t, the nodes holding it at the start of round t lie within distance t of h. $\square$

**Proposition 2 (one record per message: the holder pipeline).** For every holder h and every agent i ≠ h,

$$
\tau_i \;\ge\; d(h, i) + m_h - 1 .
$$

*Proof.* Every copy of a record of B_h descends from a message of h, which sends one record per round, so the last record of B_h leaves h at a round s ≥ m_h − 1. It is in the record sets of h's neighbours from round s + 1 and, by Proposition 1, in i's no earlier than round s + d(h, i). $\square$

**Proposition 3 (receiving bandwidth).** Agent i receives at most k_i records per round, one per neighbour, so

$$
\tau_i \;\ge\; \Big\lceil \frac{M - |R_i^0|}{k_i} \Big\rceil .
$$

More generally, if a set Z of nodes separates i from holders whose blocks hold m records together, those records cross Z at no more than |Z| per round, so τ_i ≥ ⌈m/|Z|⌉ plus the distances to and from Z. With a cut vertex the whole block behind it passes in single file.

**Corollary (the bound LB).** LB_i is the larger of the bounds of Propositions 2 and 3, and LB = max_i LB_i; it holds for any agents. Three cases show its shape. *Star, holders on leaves:* every other leaf hears only the centre, which forwards one record per round, so τ ≥ M + 1 = K although the diameter is 2: the star is short but narrow. *Cycle:* receiving bandwidth is 2 per round but distances reach 8, so τ reaches about 10. *Complete graph:* every agent hears every holder directly, but each holder still emits one record per round, so τ ≥ max_h m_h ≥ ⌈M/d⌉, that is 2 or 3 rounds, and no amount of connection goes below this. Once distances are 1 or 2 and every agent has more neighbours than records to collect, the binding limit is how fast each holder emits its block, which density does not change: returns to density diminish for structural reasons.

**Achievable times: the ideal relay.** As an achievable reference, the ideal relay fixes every agent's choice: each agent sends, among its records, the one missing from the most neighbours (ties broken by fewest holders, then at random). Its informing time IR satisfies LB ≤ IR, and the optimal schedule lies between them. Model agents choose records by their own utility, not to fill neighbours' gaps, so their informing time is at least the optimum.

**From information to consensus.** An informed agent of the model states the truth with high probability, but an uninformed one can state it earlier by following neighbours, and an informed one can be held back by unexplained disagreement. In an information-limited network correct consensus arrives soon after τ; in an influence-limited one, answers run ahead of or lag behind information. Both clocks are measured on every network.

## 4. Design

**Problems.** 60 problems are generated once for 16 agents (K = 6 or 7, depth 2 or 3, holders at random), and every network is run on the same problems with the same holder seats and the same seat-to-type assignment, so that differences between networks are paired comparisons on identical evidence.

**Runs.** For each network and problem the model is simulated 10 times for T = 30 rounds, under the refute instruction with one record per message. Seats are assigned to the four types in rotation across problems, so each type occupies each seat equally often. The ideal relay and LB are computed for each network and problem.

**Placement of the evidence.** On the 18 networks whose degrees differ, two more conditions place the holders on the highest-degree nodes (central) or on the lowest-degree nodes (peripheral).

**One-type swarms and composition.** On the centralization and density paths, every agent is also given the same type, for each type (3 runs per problem). Further experiments vary the mixture of types on dense networks, the type of the hub, and the timing of densification (section 5.6).

**Measures, per run.**

| Measure | Definition |
|---|---|
| τ₅₀, τ | First round at which half of the agents, and all agents, are informed (T + 1 if never) |
| Correct share by round | Share of agents stating x* at each round |
| All correct | All agents state x* at round T |
| Time to consensus | First round from which all agents state x* until round T |
| Wrong unanimity | At some round, all agents state the same wrong answer |
| Wrong majority | At round T, more than half the agents state the same wrong answer |

**Hypotheses from the bounds.** (H1) Along the circulants, LB, IR and the model's τ fall steeply from degree 2 to 4 or 6, then flatten. (H2) At equal edges the star informs faster than the cycle; whether its single relay erodes that advantage for model agents is open. (H3) At equal centralization the longer absorption network is slower than the hub ring; times follow distance more closely than centralization. (H4) At fixed degree, the first few shortcuts give most of the gain. (H5) Fewer bridges mean later information. (H6) Central holders inform faster than peripheral ones. (H7) Wrong agreement is most frequent where one node's answer reaches many agents early.

**Analysis.** Within each family, every measure against the path position, with 95% intervals by bootstrap over problems; across all networks, which invariant best predicts τ (descriptive, given 41 correlated networks). Every result is reported for the model, the ideal relay and the bound side by side.

**Computation.** One 16-agent run of 30 rounds takes about 0.3 s; the main design (77 conditions, 600 runs each) takes a few hours and no API calls. Code: swarm_lab/topology/ and scripts/topology/.

## 5. Results

*Section 5 (simulation results under the final model) and section 7 (discussion and limits) are being recomputed with the final, validated agent model and will be added when the runs finish.*

## 6. Real swarms: where the simulations can be checked

The simulations of section 5 are predictions of a model fitted on single agents. Two of their implications can be checked directly on real LLM swarms: how a large, fully connected swarm behaves, and whether density pays.

### 6.1 Swarms of 16 agents

Five cells of 20 real swarms each were run: the complete network of 16 all-Qwen agents (twice, on separate problem sets), an 8-regular network of 16 all-Qwen agents, and the complete network of 16 with the mixed line-up (twice). Share ending on a wrong majority:

| Cell | Real | Model (saturating) | Model (additive) |
|---|---|---|---|
| complete 16, Qwen | 0.05 | 0.12 | 0.72 |
| complete 16, Qwen, second set | 0.00 | 0.11 | 0.73 |
| complete 16, Qwen, registered test | 0.10 | 0.12 | 0.75 |
| 8-regular 16, Qwen | 0.00 | 0.07 | 0.29 |
| complete 16, mixed | 0.25 | 0.01 | 0.03 |
| complete 16, mixed, second set | 0.30 | 0.01 | 0.01 |
| complete 16, mixed, registered test | 0.25 | 0.01 | 0.01 |
| 8-regular 16, mixed, registered test | 0.15 | 0.01 | 0.00 |

The three cells marked “registered test” were run after the saturating model and its predictions were registered; in the all-Qwen cell the real share fell inside the registered 95% interval (0 to 0.25).

Real Qwen swarms do not lock in. A quarter to a third of them pass through a moment at which every agent states the same wrong answer, and all of those recover. This is what saturating influence predicts: the pressure of a crowd is bounded (paper 1, Proposition 6), and Qwen agents send records even when nobody disagrees with them, so a unanimous wrong answer is still refuted. Under influence that adds up over neighbours the model would predict lock-in three times in four. The topological results of section 5, which use the saturating model, inherit this: lock-in in large homogeneous networks is rare.

### 6.2 The decisive record that never travels

The mixed 16-agent swarms fail in 15% to 30% of cases, and neither form of the model predicts it. In every failing swarm one verified record is held by a single agent that never sends it. In the registered test, that agent was GPT in seven of the eight failing mixed swarms and Qwen in the eighth, and GPT held 20 of the 23 records that were never sent. GPT sends its own refuting record about 16% of the time when it could, against 61% to 90% for the other three LLMs. Replays of these seats with a clarified prompt (18%) or with its own history hidden (15.5% to 17.5%) do not change this; hiding its history entirely makes GPT join the majority 46% of the time. In single-agent trials GPT's persistence grows with the number of neighbours. The 8-regular mixed network fails less often than the complete one (0.15 against 0.25), consistent with smaller neighbourhoods putting less pressure on the holder.

For topology this means that, in real mixed swarms, a decisive record held by one agent is a single point of failure that no amount of connection repairs. The simulated results on redundancy (how many agents hold each record) are therefore optimistic for line-ups that include GPT: what matters is not only how many agents hold a record but whether any of them sends it.

### 6.3 Density in real swarms

Real swarms of eight agents gain little from full connection over a circulant with four neighbours each: correct consensus changed by −0.10, −0.13 and +0.07 on the three most recent validation sets (the last of them registered in advance), and by a mean of +0.07 over four earlier sets. The saturating model predicts gains of 0.16 to 0.21, smaller than the additive model's but still too large. The finding of section 5 that density saturates is therefore, if anything, conservative: in real swarms the saturation sets in at lower degree.