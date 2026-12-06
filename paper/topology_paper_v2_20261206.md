# How Network Topology Shapes Information Propagation and Consensus in LLM Swarms

Serge Marquie · 6 December 2026

**Abstract.** For swarms of 16 LLM agents solving a hidden-profile puzzle, this paper asks how the shape of the communication network governs how fast the decisive evidence spreads, whether the swarm reaches consensus, and whether that consensus is correct. Networks of fixed size are classified into six families, each moving along one structural property while the others stay nearly fixed, and exact bounds that hold for any agent are derived from the protocol alone. The dynamics are simulated with an agent model fitted on single LLM agents only and validated on real swarms, in which the pull of neighbours grows with their number and then saturates. Informing times are almost a linear function of an ideal relay's time on every network; distance and the number of paths, not centralization, govern them; density stops helping beyond about eight neighbours, and with saturating influence dense networks rarely lock onto wrong answers, even in one-type swarms. Where the evidence starts matters less than how many ways it can leave a region. A search over networks with a fixed number of links finds nothing better than random regular graphs. In one-way and hierarchical organisations, what matters is who hears whom: a decider that only listens is right but leaves everyone else wrong, reporting up with a broadcasting decider is the best hierarchy, and organisations where orders only flow down never reach the truth. When some holders of the evidence never send it, as some real LLM agents do, added links spread the wrong answer faster, while a second copy of each piece of evidence restores most of the loss. A registered test on 120 real 16-agent swarms confirms it: a second copy cut wrong majorities from 8 of 60 swarms to 2 of 60, and every failure involved a record held only by agents of the one LLM that tends not to send.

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

All results in this section are simulations of the final agent model (section 1.3), with the mixed line-up of four LLM types, 60 problems and 10 runs per problem (600 runs per condition) unless stated, over T = 30 rounds. Brackets are 95% intervals by bootstrap over problems; differences of less than about one round in τ are within noise.

### 5.1 Informing time follows the ideal relay

Across the 77 conditions of the main design, the model's informing time τ is almost a linear function of the ideal relay's time IR:

$$
\tau \approx 3.0\,\mathrm{IR} - 0.3, \qquad R^2 = 0.91,\quad \text{Spearman } 0.95 .
$$

Model agents take about three rounds for every round the ideal relay needs: they send the record that answers the heaviest disagreement, not the one their neighbours lack. The ordering of networks is the ideal relay's, so the protocol bounds of section 3 rank networks correctly even though they do not give the times. For mixed swarms the ranking hardly depends on how neighbour influence is modelled: informing times under the final model and under a model whose influence adds up over neighbours have Spearman correlation 0.99 across the 77 conditions, the final model being slower by 0.5 round on average. Where the two forms differ is in one-type swarms on dense networks (section 5.3).

### 5.2 Centralization and distance

| Network | Centralization | Diameter | τ | All correct at T |
|---|---|---|---|---|
| star (hub ring k = 1) | 1.00 | 2 | 17.8 [17.0, 18.5] | 0.94 |
| double star (k = 2) | 0.47 | 3 | 20.6 [19.7, 21.4] | 0.89 |
| hub ring k = 4 | 0.23 | 4 | 24.7 | 0.83 |
| hub ring k = 8 | 0.08 | 6 | 29.2 | 0.69 |
| cycle (k = 16) | 0 | 8 | 30.5 | 0.32 |
| absorption j = 3 | 0.91 | 3 | 19.6 | 0.92 |
| absorption j = 9 | 0.46 | 6 | 27.4 | 0.76 |
| absorption j = 12 | 0.23 | 7 | 29.6 | 0.54 |

At equal edges the star informs in 18 rounds and the cycle in 30, and only a third of cycles reach correct consensus within 30 rounds (H2). At equal centralization, the double star (0.47) informs in 21 rounds and the absorption network with j = 9 (0.46) in 27: distance, not centralization, sets the time (H3). Within each path τ rises with the diameter.

### 5.3 Density saturates

| Circulant degree d | 4 | 6 | 8 | 10 | 12 | 15 (complete) |
|---|---|---|---|---|---|---|
| τ | 18.7 | 14.3 | 13.1 | 13.1 | 12.9 | 11.7 |
| Rounds to correct consensus | 15.4 | 12.2 | 11.1 | 10.7 | 10.2 | 9.5 |
| Wrong unanimity at some round | 0.01 | 0.01 | 0.02 | 0.02 | 0.01 | 0.02 |

One-type swarms (3 runs per problem) show where the form of influence matters. Share ending on a wrong majority at round 30, final model (additive influence in brackets):

| Circulant degree d | 4 | 8 | 12 | 15 (complete) |
|---|---|---|---|---|
| Qwen only | 0.02 (0.00) | 0.06 (0.28) | 0.06 (0.69) | 0.12 (0.79) |
| GPT only | 0.01 (0.01) | 0.01 (0.01) | 0.01 (0.17) | 0.01 (0.36) |
| DeepSeek only | 0.01 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.02) |
| GLM only | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) |

Informing time falls steeply from degree 4 to 8 and then stays nearly flat until the complete graph (H1): beyond eight neighbours every holder is within two hops of everyone, and the binding limit is how fast each holder emits its block (section 3). Consensus keeps arriving slightly sooner with density. Mixed swarms almost never agree on a wrong answer, even briefly (at most 2% of runs). One-type Qwen swarms are the exception: they pass through a unanimous wrong answer in 13% to 29% of runs on networks of degree 4 and above, and the complete graph ends on a wrong majority 12% of the time. Under additive influence the model predicted lock-in for Qwen-only and GPT-only swarms in dense networks (79% and 36% on the complete graph); the final model predicts 12% and 1%, and real all-Qwen 16-agent swarms ended on a wrong majority 3 times in 60 on the complete graph (section 6.1). Density buys speed; with saturating influence it no longer buys lock-in.

### 5.4 Shortcuts, communities and heterogeneity

**Shortcuts.** On the degree-4 circulant (τ = 18.7), two degree-preserving rewirings bring τ to 16.9–18.0, four to 16.4–16.7, and eight or twelve to 15.7–16.3: the first few long-range links give most of the gain (H4).

**Communities.** Four cliques of four joined by 1, 2 or 4 bridges per adjacent pair inform in 23.6, 17.9 and 14.9 rounds, and two cliques of eight in 15.0 (H5). With one bridge per pair, 8% of swarms do not reach correct consensus in 30 rounds.

**Heterogeneity at mean degree 4.** Random 4-regular graphs inform in 15.6–16.3 rounds, faster than the regular circulant (18.7). Random graphs with the same 32 edges take 17.3–21.4 and preferential-attachment graphs 18.0–19.3: their low-degree nodes are slow to collect the records. The core-periphery graph takes 17.1.

### 5.5 Where the evidence sits

On the 18 networks whose degrees differ, placing the holders on the highest-degree nodes rather than the lowest saves 0.9 to 3.1 rounds (mean 1.9) in every network (H6). A separate experiment moved the holders within six fixed networks: all in one community or spread across communities, on bridge nodes or inside communities, as close together or as far apart as possible.

| Network | Random | Together | Spread | Spread, on bridges | Near | Far |
|---|---|---|---|---|---|---|
| 4 cliques of 4, 1 bridge | 23.5 | 23.5 | 23.3 | 22.4 | 23.6 | 23.5 |
| 4 cliques of 4, 2 bridges | 18.2 | 17.6 | 17.7 | 17.3 | 17.8 | 18.1 |
| 2 cliques of 8 | 15.5 | 14.8 | 14.8 | 14.1 | 15.0 | 14.9 |
| core of 5 + periphery | 17.3 | 16.8 | 17.2 | 15.8 | 16.4 | 17.4 |
| circulant d = 4 | 18.6 | 18.1 | 17.8 | 18.2 | 18.4 | 18.2 |
| small world, 4 shortcuts | 16.4 | 16.5 | 15.8 | 16.0 | 16.4 | 15.8 |

(τ in rounds; intervals ±0.5.) Placement moves τ by at most about 1.5 rounds within a network, while the networks themselves differ by 9 rounds. Holders on bridges, or in the core, are fastest, consistently but modestly; whether holders sit together or apart makes no measurable difference. With one clue per message, what limits propagation is the number of paths out of a region, not where in the region the evidence starts.

### 5.6 One-way and hierarchical organisations

In a directed network an agent hears some agents without being heard by them. Twelve organisations of 16 agents were simulated.

| Organisation | All agents right at T | Decider, hub or leaders right at T | Wrong majority at T |
|---|---|---|---|
| tree (root, 3 managers, 12 leaves), two-way | 0.77 | 0.97 | 0.03 |
| tree, reports up and root broadcasts to all | 0.87 | 0.98 | 0.03 |
| tree, reports up only | 0.00 | 0.91 | 0.12 |
| tree, orders down only | 0.00 | 0.09 | 0.23 |
| star, two-way | 0.92 | 0.98 | 0.02 |
| star, hub listens only | 0.00 | 0.96 | 0.13 |
| star, hub broadcasts only | 0.00 | 0.09 | 0.31 |
| cycle, two-way / one-way | 0.34 / 0.00 | – | 0.02 / 0.09 |
| circulant 4, two-way / one-way, hearing the next four | 0.97 / 0.98 | – | 0.01 / 0.00 |
| 12 on circulant 4 + 4 listen-only observers, holders among the 12 | 0.98 | observers 0.99 | 0.01 |
| the same, holders anywhere | 0.42 | observers 0.58 | 0.36 |
| teams of 4, leaders two-way / leaders only listen | 0.90 / 0.00 | leaders 0.99 / 0.98 | 0.02 / 0.12 |

Five regularities follow. A decider does not need to speak to be right: a hub or root that only listens is right 91% to 96% of the time, against 97% to 98% when it also speaks; but nobody else learns anything. Reporting up and broadcasting from the top is the best tree: more agents right (0.87 against 0.77) and consensus three rounds sooner, because every agent is one hop from the root. Organisations in which information only flows down fail: the evidence held below never reaches the top, and a hub that broadcasts without listening produces the most wrong majorities of any organisation (31%), by spreading its first guess. Direction as such costs nothing; how many agents each agent hears does: a one-way circulant in which each agent hears four others matches the two-way circulant, while a one-way cycle, in which distances double, never reaches correct consensus within 30 rounds. And evidence held by agents nobody hears is lost: listen-only observers learn as well as participants when they hold no evidence, but when they do, wrong majorities rise to 36%.

### 5.7 Holders who never send

Real mixed 16-agent swarms fail when the single holder of a decisive record never sends it (section 6). The model was given silent agents: a silent agent states answers and passes on records it receives, but never sends a record it was dealt. Each record was held by 1, 2 or 3 agents (copies of each holder's block given to agents who held no record), and the four GPT seats of the mixed line-up were made silent.

| Network | 1 copy | 1 copy, GPT silent | 2 copies, GPT silent | 3 copies, GPT silent |
|---|---|---|---|---|
| cycle | 0.37 | 0.10 | 0.24 | 0.32 |
| circulant 4 | 0.97 | 0.34 | 0.90 | 0.96 |
| circulant 8 | 1.00 | 0.35 | 0.90 | 0.97 |
| complete | 1.00 | 0.37 | 0.91 | 0.97 |
| star | 0.94 | 0.30 | 0.79 | 0.80 |
| small world, 4 shortcuts | 0.99 | 0.35 | 0.89 | 0.97 |
| 4 cliques of 4, 1 bridge | 0.92 | 0.32 | 0.81 | 0.79 |
| core of 5 + periphery | 0.98 | 0.33 | 0.88 | 0.95 |

(Share of swarms with all agents right at T.) With one copy and the GPT seats silent, every network fails about two times in three, and dense networks fail worst: wrong majorities at T are 0.45 for the degree-4 circulant, 0.47 for degree 8 and 0.53 for the complete graph. Connection cannot replace a record that is never sent; it only spreads the wrong answer faster. A second copy restores 0.79 to 0.91, a third 0.95 to 0.97 except where a single path limits the swarm (star, one-bridge cliques, cycle). Redundancy also speeds swarms with no silent agent: with three copies the complete graph informs in 4.5 rounds instead of 11.8.

The silent agents here never send what they were dealt, while real GPT agents send their own refuting record about 16% of the time, so these are bounds on the effect, not predictions of real failure rates.

### 5.8 The best network for a given number of links

For 24, 32, 48 and 64 links among 16 agents, a search moved one link at a time (staying connected) to maximise the mean share of agents right over 30 rounds on 20 training problems, four chains per budget, 150 steps each. The best two networks per budget were then evaluated on all 60 problems against standard networks with the same links.

| Links | Searched, best | Circulant | Random regular | Small world | Random G(16, m) |
|---|---|---|---|---|---|
| 24 | 21.0 | 20.0 (ring + diameters) | – | – | 26.9 |
| 32 | 17.8 | 18.4 | 16.0 | 16.2 | 21.4 |
| 48 | 14.3 | 15.2 | 14.3 | – | 14.2 |
| 64 | 13.3 | 13.6 | 12.9 | – | 13.2 |

(τ in rounds.) The search raised the training score substantially (for 32 links, from 0.69 to 0.79), but on new problems the searched networks do no better than random regular graphs. The training problems fix where the holders sit, and the search learned to connect those seats; with holders placed anew, that advantage disappears. What the searched networks share with the best standard ones is short mean distance (1.96 for 32 links, as for random 4-regular graphs) and high algebraic connectivity. The answer to “which network is best” is therefore an expander-like regular graph of the largest degree one can afford, up to about eight; any further gain depends on knowing where the evidence is.

### 5.9 Scorecard of the hypotheses

H1 (density saturates), H2 (star faster than cycle), H3 (distance, not centralization), H4 (first shortcuts give most), H5 (fewer bridges, later information) and H6 (central holders faster) are confirmed under the final model, as they were under the additive model. H7 (wrong agreement most frequent where one node reaches many early) is not confirmed for mixed swarms, in which wrong agreement is rare on every network; it holds only for one-type Qwen swarms, whose brief wrong unanimity rises with density.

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

### 6.4 A registered test of redundancy

Section 5.7 predicts that a second copy of each decisive record removes most failures caused by holders who never send. This was tested on 120 new real swarms of 16 agents with the mixed line-up, registered before they were run: 30 new problems, each run on the complete network and on the 8-regular circulant, with each record held by one agent or by two. The two-copy problem is the one-copy problem with every holder's records also given to one agent that held none, drawn at random; problems, seats, LLMs and seeds are otherwise identical, so every comparison is paired by problem.

| Cell | Wrong majority at round 20 | All agents right | Records never sent | Model | Model, GPT silent |
|---|---|---|---|---|---|
| complete, one copy | 0.17 | 0.70 | 0.10 | 0.00 | 0.37 |
| complete, two copies | 0.07 | 0.90 | 0.04 | 0.00 | 0.11 |
| 8-regular, one copy | 0.10 | 0.87 | 0.05 | 0.01 | 0.34 |
| 8-regular, two copies | 0.00 | 0.93 | 0.02 | 0.00 | 0.10 |

All three registered rules passed. Wrong majorities fell from 8 of 60 swarms to 2 of 60 (paired permutation test, p = 0.031); the share of records that no agent ever sent fell from 7.5% to 3% (p = 0.004); and with one copy the complete network failed at least as often as the 8-regular one (0.17 against 0.10), as section 5.7 predicts. The real one-copy failure rates lie between the model without silent agents and the model with the GPT seats silent, as anticipated in the registration.

The diagnosis is sharper than the test. Every one of the ten swarms that ended on a wrong majority contained a record held only by GPT agents that was never sent. Swarms in which some record was held only by GPT agents failed 10 times in 42 (24%); all other swarms, 0 times in 78. The second copy helped because it usually went to an agent of another LLM; in the 10 two-copy swarms where it went to a second GPT agent, 2 failed, the same rate as with one copy. Redundancy works through diversity: what protects a swarm is that every decisive record is held by at least one agent of an LLM that sends it.

### 6.5 Does the truth travel ahead of the evidence?

A swarm that reaches an answer none of its agents held could do so in two ways: by moving the evidence until some agents hold all of it, or by agents inferring the answer before they hold it. The real transcripts separate the two. For every agent and round in the valid real swarms with the current line-up and protocol (1,200 swarms of 5 to 10 agents in five validation sets, and 120 swarms of 16 agents), the agent's record at that round tells whether its records already rule out every wrong candidate (it is informed).

| Correct answers stated | 5–10 agents | 16 agents |
|---|---|---|
| by informed agents | 52% | 62% |
| by uninformed agents, after a neighbour had stated x* | 45% | 38% |
| by uninformed agents, no neighbour having stated x* | 4% | 1% |

About half of all correct answers come from agents that do not yet hold every record, almost always after a neighbour has stated x*. The sharpest view is of uninformed agents whose records leave two candidates, x* and one other that the shared witness statements favour:

| Share stating x* | No neighbour has stated x* | A neighbour has stated x* |
|---|---|---|
| Qwen | 0.12 | 0.70 |
| GLM | 0.15 | 0.65 |
| DeepSeek | 0.19 | 0.54 |
| GPT | 0.35 | 0.68 |

(5,600 to 9,400 agent-rounds per LLM with a neighbour having stated x*, 1,400 to 1,800 without.) On their own evidence agents follow the misleading witnesses; once a neighbour has stated the candidate those witnesses rank last, most switch to it. This is sound inference from testimony: a neighbour stating x* against the shared evidence signals that it holds records the agent lacks. It is the tie-break term of the agent model (testimony counts again when the agent's records leave at most two candidates), and it lets the answer spread faster than the records that justify it.

The first agent of a swarm to state x* is uninformed about half the time (602 of 1,238 first statements in the small swarms, 101 of 208 in the large), but most such agents have two candidates left and every neighbour stating a candidate they have already eliminated, and a third to two-fifths of them drop x* at the next round. GPT accounts for 42% of these uninformed first statements in the small swarms: it almost ignores the witness statements (α = 0.02), so between the last two candidates it states x* about a third of the time unprompted, against 12% to 19% for the others. The LLM least likely to send its own evidence is the one most willing to entertain the unpopular candidate.

Agents that state x* with no neighbour having done so, and without holding every record, do so at or below the rate of a random choice among the candidates their records leave standing. There is no sign in these swarms of agents reasoning their way to x* from partial evidence; the collective gain comes from moving the evidence and from reading neighbours' answers as evidence of evidence.

## 7. Discussion and limits

### 7.1 What the shape of a network does

1. **Distance and the number of paths, not centralization.** Informing times track the ideal relay's almost linearly, and the relay's time is set by distances and by how many paths lead out of each region. Centralization matters only through the distances it implies (section 5.2).
2. **Density helps up to about eight neighbours, then only shortens consensus.** Beyond that every holder is two hops from everyone, and each holder can emit only one record per round. Real swarms saturate earlier still (section 6.3).
3. **Where evidence starts matters less than how many ways it can leave.** Holders on high-degree nodes or bridges save one to four rounds; whether they sit together or apart makes no difference (section 5.5).
4. **The best affordable network is an expander-like regular graph.** A search over networks with a fixed number of links found nothing that beats random regular graphs on new problems (section 5.8).
5. **Hearing is what counts, not speaking.** One-way links lose nothing if each agent still hears enough others; organisations fail when evidence holders are not heard, or when the agent that decides is not the one that listens (section 5.6).
6. **Redundancy protects where connection cannot.** When some holders never send, adding links spreads the wrong answer faster, while a second copy of each record restores most of the loss (section 5.7).

**Pooling, not joint reasoning.** Every swarm here that reaches the truth reaches an answer none of its agents held at the start and that no vote over their initial answers would produce. But it does so by moving verified records and by agents reading neighbours' answers as evidence of evidence they lack (section 6.5); once an agent holds all the records, the last step is an elimination it can make alone, and an individual given every clue solves the problem more than 90% of the time. The task, built so that discovery could be defined and measured, cannot show a swarm reaching a conclusion that no single agent given all the evidence could reach. Testing that requires problems whose clues yield nothing alone and must be combined across agents to rule anything out, ideally without a fixed list of candidates.

### 7.2 For the design of LLM swarms

Three rules follow for a designer of a swarm that must combine dispersed evidence. Give every agent about eight neighbours chosen at random rather than by locality. Give every decisive piece of evidence to at least two agents, preferably of different LLMs, since the failure seen in real swarms is an LLM's, not a position's. And make whoever decides a listener with a broadcast channel: reporting up with a decider who broadcasts to all reaches the truth fastest of the hierarchies studied, while organisations in which orders flow down without reports flowing up never reach it.

### 7.3 Limits

**The model's known blind spots.** The agent model is fitted on single agents and validated on real swarms of 5 to 16 agents (companion paper), but it misses two behaviours of real swarms: single holders, mostly GPT agents, who never send a decisive record, and the absence of any real gain from full connection. Section 5.7 bounds the first; the second means the density results are optimistic for dense networks.

**Scope.** Sixteen agents, one task family with two or three holders per problem, one protocol (one record per message, the last two rounds shown), four LLMs at one temperature, thirty rounds. Larger swarms, other evidence structures and protocols that allow longer messages would move the bounds of section 3, and with them the results.

**Fixed networks.** Every network here is fixed in advance. Networks that agents rewire as they learn whom to listen to, or that change from round to round, are not studied.

**Searched networks.** The search of section 5.8 optimised on 20 problems with fixed holder seats and overfitted them. A search across problems drawn afresh at each step would answer the evidence-agnostic question directly.

### 7.4 Real-swarm checks still open

Three predictions of section 5 can be tested on real swarms at modest cost: that a second copy of each record removes most failures of mixed 16-agent swarms; that reporting up with a broadcasting decider beats a two-way tree; and that a random 8-regular network does as well as the complete graph.

## Annex: development findings

**Lock-in under additive influence.** Under an agent model whose neighbour influence adds up over neighbours, one-type swarms of Qwen agents on the complete graph locked onto a wrong answer 79% of the time, and GPT-only swarms 44%. Real all-Qwen 16-agent swarms did not (3 of 80 ended on a wrong majority). Measuring the pull of neighbours on single agents showed it saturates, which led to the final model used here. For mixed swarms the two models rank and time networks almost identically (Spearman 0.99), so the conclusions of section 5 do not depend on that choice.

**Composition (under the additive model).** With eight neighbours, two GLM or DeepSeek agents among fourteen Qwen agents cut wrong majorities from 28% to about 5%; mixing Qwen with GPT did not protect; the type of the hub changed speed more than correctness; and no schedule that starts sparse and becomes dense beat the best fixed network. These experiments have not been rerun under the final model.

**A placement bug.** In an early version of the evidence-placement experiment, “spread across communities” in a network with two communities placed only two holders when a problem had three, which silently made the problem unsolvable. It was corrected before the results reported here were produced.