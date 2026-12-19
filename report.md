# Monte Carlo Tree Search for Multiplayer Tron

**Team members:** Kevin Tran

## 1. Problem Statement

The goal of this project is to develop a competitive AI for the multiplayer Tron LightCycles game and investigate how Monte Carlo Tree Search (MCTS) can scale to simultaneous-move games with many players.

Similar to Snake, Tron is a grid-based game where players continuously move and leave permanent trails behind them. Each tick, players simultaneously choose to turn left, turn right, or continue straight. Players are eliminated when they collide with an obstacle, a trail, or another player. The goal is to outlast all other players.

There are two main challenges in implementing a competitive Tron bot. First, the number of possible joint actions grows exponentially with the number of players. With \(n\) players, there are up to \(3^n\) action combinations per game state, which leads to incredibly high branching factors. For comparison, chess has an average branching factor of 35 and Go has an average branching factor of 250.

The second major challenge is that Tron games tend to last a long time. A small 20x20 board with three players lasts for approximately 80 ticks and a large 80x80 board with 12 players lasts for approximately 400 ticks. In contrast, chess and Go last for around 40 and 250 moves respectively. Since the search tree is so large, randomized search algorithms like MCTS seem more promising than deterministic search algorithms.

## 2. Approach

### Monte Carlo Tree Search (MCTS)

Monte Carlo Tree Search is a search algorithm that estimates the quality of actions by repeatedly simulating possible future game states. Unlike exhaustive search algorithms, MCTS allocates computation toward promising branches of the search tree.

Each MCTS iteration consists of four steps:

- **Selection:** Traverse the existing search tree using a selection policy.
- **Expansion:** Add a previously unexplored successor state to the tree.
- **Simulation:** Estimate the outcome of the game by simulating additional moves from the newly added state.
- **Backpropagation:** Update the visit counts and reward statistics of nodes and actions encountered during the iteration.

After the computational budget is exhausted, the agent selects an action based on the accumulated search statistics.

### Upper Confidence Bound (UCB1)

UCB1 is an action selection algorithm originally developed for the multi-armed bandit problem. It balances the selection of actions with high estimated rewards against actions that haven't been sufficiently explored.

The UCB1 score of an action is:

$$UCB1(a) = Q(a) + √(2 ln(N) / n(a))$$

Where:

- $Q(a)$ is the average observed reward of action a.
- $N$ is the total number of visits to the parent node.
- $n(a)$ is the number of times action a has been selected.

The first term encourages exploitation, while the second encourages exploration. Unvisited actions receive an infinite score to encourage initial exploration.

### UCB1-Tuned

UCB1-Tuned extends UCB1 by incorporating the observed variance of an action's rewards into its exploration bonus.

$$UCB1-Tuned(a) = Q(a) + √((ln(N) / n(a)) × min(0.25, V(a)))$$

Where:

$$V(a) = σ²(a) + √(2 ln(N) / n(a))$$

Here, $σ²(a)$ is the empirical variance of the rewards received from selecting action $a$.

Unlike standard UCB1, UCB1-Tuned considers both the number of observations and the variability of those observations. Actions with more uncertain outcomes can receive additional exploration, up to the variance cap.

According to [2], MCTS algorithms guided by UCB1-Tuned tend to do better compared to other UCB variants, which is why it's included here.

### Decoupled Upper Confidence Bounds for Trees (DUCT)

Traditional MCTS assumes that players take turns making decisions, but Tron requires players to select moves simultaneously.

DUCT addresses this by maintaining separate action statistics for each player at every search node. Each player selects actions independently using their own UCB scores, and the selected actions are combined into a complete joint action.

Each living player's action statistics contain:

- Number of times the action was selected.
- Sum of observed rewards.
- Sum of squared rewards, used to calculate reward variance.

Simulations return a vector of rewards representing the estimated finishing rank of every player. During backpropagation, each player's statistics are updated using their respective reward.

### Progressive Widening

Even with decoupled action selection, a multiplayer search tree can contain too many children for MCTS to investigate effectively. For example, a ten-player game has 59,049 possible joint actions at every state, so a time-limited algorithm may not even expand nodes past the first depth before terminating.

Progressive widening addresses this by limiting the number of children that can be expanded at a node according to its visit count:

$B(N) = ⌈c × (N + 1)^α⌉$

Where:

- $B(N)$ is the maximum permitted number of children, capped by the number of possible joint actions.
- $N$ is the number of visits to the node.
- $c$ controls the rate of expansion.
- $α$ controls how quickly the branching limit grows.

When the number of existing children is below this limit, the algorithm attempts to generate a new joint action. Otherwise, it selects an existing child based on the product of the players' individual action probabilities. New joint actions are generated using an epsilon-greedy distribution derived from each player's UCB scores, with an additional probability of uniform exploration to encourage exploration.

The MCTS agent switches between unrestricted DUCT for small joint-action spaces ($B(n) \leq 81$) and progressive widening for larger ones.

### Geometric Guidance

Ordinary progressive widening does not distinguish between nearby opponents who directly threaten the controlled player and distant opponents whose immediate actions may have little effect on it.

The proposed geometric guidance algorithm uses spatial information to prioritize more relevant joint actions during expansion. The purpose of this is to avoid spending expansion opportunities on joint actions that differ only in the movements of distant players.

The algorithm works as follows:

1. Generate an ordinary joint-action proposal using the players' UCB-derived probabilities.
2. Use breadth-first search to identify the k nearest opponents.
3. Preserve the controlled player's proposed action.
4. Identify previously unexplored combinations of nearby opponents' actions for that particular controlled-player action.
5. Sample an unexplored combination with a weight equal to the product of the relevant opponents' individual action probabilities.
6. Replace the nearby opponents' actions in the original proposal.

Geometric guidance is applied probabilistically, allowing ordinary exploration to continue. If all relevant combinations have already been explored, the ordinary proposal is retained.

### Rollout Cutoff

Traditional MCTS simulations may run until a terminal game state is reached. However, Tron games can last hundreds of ticks, making complete simulations expensive.

The implementation instead simulates safe random actions for up to 10 ticks. If the game has not ended, a heuristic evaluation function estimates the outcome. This reduces the computational cost of each simulation, allowing MCTS to perform more iterations within its decision budget. However, the search quality becomes dependent on the accuracy of the heuristic evaluation function.

Safe random selection randomly select moves that will place the player in an open spot. This has been evaluated against other fast heuristics, like wall following and lazy selection, and is chosen as the rollout policy since it performs best against other bots overall.

### Voronoi Partitioning

Voronoi partitioning estimates how much territory each player can potentially control.

A breadth-first search is performed from the players' current positions to calculate their distances to unoccupied cells. Cells are assigned according to which player can reach them first, while accounting for obstacles and existing trails.

Players controlling larger territories generally have more movement opportunities and are more likely to survive longer.

However, territory size alone can overestimate survival potential because a player may not be able to visit every cell within its territory without crossing its own trail.

### Chamber Capacity Evaluation

Chamber capacity evaluation improves upon basic Voronoi territory estimation by considering the connectivity of the available space.

The algorithm identifies cut points, which are cells whose removal disconnects a region into multiple components. These points represent bottlenecks between chambers that may prevent players from traversing their entire territory. For example, if a player reaches a junction connecting two separate dead-end chambers, it may only be able to enter one of them before its trail prevents access to the other.

This method has been chosen for the MCTS agent since it more accurately evaluates free territory compared to voronoi partitioning without much increase in computation time.

### Flat Monte Carlo

Flat Monte Carlo is implemented as an additional baseline. Unlike MCTS, it does not maintain a search tree. Instead, it repeatedly simulates possible outcomes for the available root actions and compares their average rewards.

Although it cannot selectively investigate deeper branches, it avoids the computational and statistical costs of maintaining a large joint-action tree. Comparing Flat Monte Carlo against DUCT helps determine whether tree search provides a meaningful advantage in large multiplayer Tron games.

## 3. Description of the Software

The software is written in Rust and divided into six main modules:

### Game Engine (`src/engine/`)

The game engine implements the rules of Tron, including simultaneous movement, collision detection, player elimination, rankings, and procedural arena generation.

The main interface is `GameState` in `state.rs`, which stores the current arena, players, trails, and game tick. Its `step()` and `undo_step()` methods allow agents to simulate and reverse game transitions using the same rules as actual matches.

### AI Agents (`src/agents/`)

This module contains the game-playing agents, including heuristic baselines, Flat Monte Carlo, ordinary DUCT, geometric DUCT, and a ChatGPT-generated adversarial search agent.

All agents implement the `Agent` interface in `interface.rs`. Its `select_action()` method receives the current game state, player ID, and an `AgentContext` containing a random number generator and computational budget. The computational budget can limit either the maximum time or number of simulations per search. It returns an `AgentDecision` containing the selected action and reported computational work.

### Reusable Algorithms (`src/algorithms/`)

This module contains shared graph algorithms and movement heuristics, including breadth-first search, Voronoi partitioning, and chamber capacity estimation.

These algorithms are independent of the MCTS framework and can be reused by heuristic agents, state evaluators, rollout policies, and geometric guidance.

### MCTS Framework (`src/mcts/`)

The MCTS framework implements the search tree and the four stages of MCTS. The `SearchController` manages search iterations, computational budgets, backpropagation, and final action selection.

The framework uses several interchangeable interfaces:

| Interface             | Purpose                                                      |
| --------------------- | ------------------------------------------------------------ |
| `TreePolicy`          | Determines whether to expand or traverse an existing child.  |
| `SelectionPolicy`     | Calculates action preferences and selects existing children. |
| `JointActionProposal` | Generates candidate joint actions for expansion.             |
| `WideningPolicy`      | Determines when additional children can be expanded.         |
| `RolloutEvaluator`    | Simulates a continuation and returns estimated rewards.      |
| `RolloutPolicy`       | Selects actions during simulations.                          |
| `StateEvaluator`      | Estimates rewards directly from a game state.                |

Ordinary and geometry-guided DUCT share the same search framework and differ primarily in their implementation of `JointActionProposal`. This design makes it possible to test algorithmic changes without duplicating the search implementation.

### Tournament Runner (`src/runner/`)

The tournament runner evaluates agents under configurable game conditions.

The `MatchRunner` collects simultaneous actions from all living agents and advances the game engine. The `TournamentRunner` generates reproducible scenarios, manages multiple matches, rotates starting positions when enabled, and aggregates performance statistics.

Tournaments can be configured through TOML files and executed using the command-line application in `src/bin/tournament.rs`.

### Graphical Interface (`src/visualizer/`)

The graphical interface allows users to configure matches, observe agents playing, and navigate recorded game states. It uses the same game engine and agent interfaces as the tournament runner.

Simulation and visualization are separated so that tournaments can run without graphical overhead.

### Libraries, Testing, and Data

The main external libraries are `rand` for random number generation, `eframe` and `egui` for the graphical interface, `serde` and `toml` for configuration, and `divan` for performance benchmarking.

Unit tests are included alongside the implementations and performance benchmarks are located in `benches/`. No external training dataset is required because arenas are procedurally generated and agents use search algorithms and handcrafted heuristics rather than learned models.

## 4. Evaluation

### Experimental Setup

The agents were evaluated using automated tournaments and performance benchmarks. The main objectives were to determine whether geometric guidance improves DUCT, whether tree search remains effective as the number of players increases, and how different search parameters affect playing strength.

Four main multiplayer tournaments were conducted:

| Experiment        | Players | Arena   | Budget per Move | Matches |
| ----------------- | ------: | ------- | --------------: | ------: |
| Small multiplayer |       4 | 56 × 56 |          100 ms |      10 |
| Large multiplayer |      10 | 80 × 80 |          100 ms |       5 |
| Fixed simulations |      10 | 80 × 80 | 400 simulations |       5 |
| Strong baseline   |      10 | 80 × 80 |          100 ms |       5 |

Each tournament included ordinary DUCT, geometric DUCT, Flat Monte Carlo, and one or more Voronoi agents. The strong baseline tournament also included a ChatGPT-generated adversarial search agent, which uses a deterministic rollout simulator and multiple Tron-specific heuristics. For further details, the ChatGPT bot file (located at `src/agents/chatgpt_bot.rs`) includes a substantial comment describing the techniques used.

The configured obstacle density was 1%. All 25 main tournament matches finished without reaching the tick limit.

Performance was measured using win rate, average finishing rank, decision time, simulation throughput, and search tree statistics. Tied wins were divided between the winning agents.

### Multiplayer Tournament Results

The following table shows the average finishing rank of each agent. Lower ranks indicate better performance.

| Agent            | 4 Players | 10 Players | Fixed Simulations | Strong Baseline |
| ---------------- | --------: | ---------: | ----------------: | --------------: |
| DUCT MCTS        |      3.15 |       6.80 |              4.20 |            6.80 |
| Geometric DUCT   |      2.60 |       7.20 |              9.00 |            6.60 |
| Flat Monte Carlo |      2.65 |       5.80 |              4.40 |            4.60 |
| Voronoi          |      1.60 |       5.03 |              5.34 |            6.00 |
| ChatGPT Agent    |         — |          — |                 — |            1.00 |

The corresponding win rates were:

| Agent            | 4 Players | 10 Players | Fixed Simulations | Strong Baseline |
| ---------------- | --------: | ---------: | ----------------: | --------------: |
| DUCT MCTS        |       15% |        20% |                0% |              0% |
| Geometric DUCT   |       20% |         0% |                0% |              0% |
| Flat Monte Carlo |        5% |         0% |                0% |              0% |
| Voronoi          |       60% |      11.4% |             14.3% |              0% |
| ChatGPT Agent    |         — |          — |                 — |            100% |

Voronoi win rates are calculated per agent appearance rather than per match because several Voronoi agents participate in each ten-player game.

Geometric DUCT performed better than ordinary DUCT in the four-player tournament, but this advantage did not consistently appear in larger games. In the fixed-simulation tournament, geometric DUCT performed substantially worse despite receiving the same number of simulations.

Flat Monte Carlo achieved a better average rank than both MCTS variants in two of the three ten-player tournaments. Ordinary DUCT slightly outperformed Flat Monte Carlo in the fixed-simulation tournament.

The ChatGPT-generated agent won all five matches in the strong baseline tournament. This suggests that specialized heuristics and adversarial search can be more effective than general-purpose Monte Carlo search in this environment.

### Decision Time

The following table shows the average time required by each agent to select an action during the tournaments.

| Agent            | 4 Players | 10 Players | Fixed Simulations | Strong Baseline |
| ---------------- | --------: | ---------: | ----------------: | --------------: |
| DUCT MCTS        |  99.30 ms |   99.25 ms |          66.36 ms |        99.28 ms |
| Geometric DUCT   |  99.30 ms |   99.25 ms |          90.84 ms |        99.26 ms |
| Flat Monte Carlo |  99.08 ms |   99.10 ms |          70.37 ms |        99.11 ms |
| Voronoi          |   0.13 ms |    0.22 ms |           0.23 ms |         0.25 ms |
| ChatGPT Agent    |         — |          — |                 — |        42.76 ms |

In the fixed-simulation count tournament, geometric DUCT required approximately 37% more time per decision than ordinary DUCT.

### Performance Benchmarks

Separate benchmarks were conducted using Divan to measure computational performance under more controlled conditions. Each fixed-simulation benchmark performed 100 MCTS iterations per decision.

| Players | Arena     | DUCT Median Time | Geometric DUCT Median Time |
| ------: | --------- | ---------------: | -------------------------: |
|       2 | 40 × 40   |          5.65 ms |                    5.60 ms |
|       4 | 56 × 56   |         12.65 ms |                   13.02 ms |
|       8 | 80 × 80   |         26.32 ms |                   26.15 ms |
|      12 | 100 × 100 |         41.14 ms |                   42.16 ms |

The corresponding simulation throughput was:

| Players | DUCT Simulations/sec | Geometric DUCT Simulations/sec |
| ------: | -------------------: | -----------------------------: |
|       2 |               17,710 |                         17,870 |
|       4 |                7,899 |                          7,678 |
|       8 |                3,798 |                          3,822 |
|      12 |                2,430 |                          2,371 |

Both algorithms took approximately seven times longer to complete the same number of simulations when moving from the two-player configuration to the twelve-player configuration. The difference in median execution time between ordinary and geometric DUCT was less than 3% in every benchmark configuration. This indicates that geometric guidance adds relatively little computational overhead under the benchmark conditions.

### Search Scalability

The following statistics were collected during decisions where all players were still alive in the standard time-budget tournaments. Search depth excludes rollout steps.

| Players | Agent          | Simulations/sec | Mean Depth | Root Children |
| ------: | -------------- | --------------: | ---------: | ------------: |
|       4 | DUCT           |          12,613 |       2.86 |          65.9 |
|       4 | Geometric DUCT |          10,487 |       2.77 |          61.7 |
|      10 | DUCT           |           4,312 |       2.25 |          41.6 |
|      10 | Geometric DUCT |           4,066 |       2.24 |          40.4 |

Increasing the player count from four to ten, alongside the increase in arena size, substantially reduced simulation throughput and search depth. Ordinary DUCT performed approximately 66% fewer simulations per second in the ten-player tournament. Both algorithms could only investigate the tree up to depth 2-3.

Geometric guidance did not substantially improve search depth, branching, or simulation throughput. This suggests that prioritizing nearby opponent combinations during expansion is insufficient to overcome the underlying joint-action branching problem.

### Effect of Progressive Widening

Additional ten-player tournaments were conducted to investigate how the progressive widening coefficient affects search depth and playing strength.

The following results compare both MCTS variants when using identical widening coefficients. Each tournament consisted of five matches.

| Agent          | Coefficient | Mean Depth | Root Children | Mean Rank |
| -------------- | ----------: | ---------: | ------------: | --------: |
| DUCT           |         2.0 |       2.30 |          44.7 |      6.40 |
| Geometric DUCT |         2.0 |       2.30 |          43.6 |      6.40 |
| DUCT           |         1.0 |       2.96 |          20.9 |      8.00 |
| Geometric DUCT |         1.0 |       2.95 |          20.5 |      8.00 |

Search statistics are measured while all ten players are alive. Reducing the widening coefficient from 2.0 to 1.0 approximately halved the number of expanded children and increased average search depth by around 29%. However, both agents achieved worse finishing ranks.

A possible explanation is that restrictive widening reduces the diversity of opponent responses represented in the tree. Searching deeper into a smaller set of joint actions may produce misleading estimates of action quality.

Geometric guidance did not noticeably improve playing strength under either widening coefficient.

### Two-Player Evaluation

Additional head-to-head tournaments were conducted on 20 × 20 arenas. Each tournament consisted of 20 matches.

These experiments compared DUCT against other agents and investigated the effect of changing its state evaluation function.

| Opponent         | DUCT Evaluator    | DUCT Win Rate | Opponent Win Rate |
| ---------------- | ----------------- | ------------: | ----------------: |
| Flat Monte Carlo | Chamber capacity  |         70.0% |             30.0% |
| Voronoi          | Chamber capacity  |         57.5% |             42.5% |
| Voronoi          | Voronoi territory |         77.5% |             22.5% |
| ChatGPT Agent    | Chamber capacity  |         20.0% |             80.0% |
| ChatGPT Agent    | Voronoi territory |         32.5% |             67.5% |

DUCT performed considerably better in small arena two-player games than in larger multiplayer games. Its 70% win rate against Flat Monte Carlo suggests that maintaining a search tree becomes more useful when the joint-action space is small.

The following table shows the computational performance of DUCT in these tournaments.

| Opponent         | Evaluator         | Simulations/sec | Mean Depth |
| ---------------- | ----------------- | --------------: | ---------: |
| Flat Monte Carlo | Chamber capacity  |         192,899 |       5.80 |
| Voronoi          | Chamber capacity  |         209,903 |       5.28 |
| Voronoi          | Voronoi territory |         225,409 |       5.51 |
| ChatGPT Agent    | Chamber capacity  |         210,098 |       5.58 |
| ChatGPT Agent    | Voronoi territory |         235,081 |       5.50 |

Against Flat Monte Carlo, DUCT performed fewer simulations per second than its opponent, which achieved approximately 258,467 simulations per second. Nevertheless, DUCT won 70% of the matches. This indicates that selectively exploring future states can be more useful than simply performing a larger number of independent simulations in two-player games.

Replacing chamber capacity evaluation with basic Voronoi evaluation improved DUCT's observed win rate against both Voronoi and the ChatGPT agent. It also increased simulation throughput by approximately 7–12%. Although chamber capacity provides a more detailed representation of available space, its additional computation and assumptions did not produce better playing strength in these experiments.

### Evaluation Summary

The experiments produced several important findings:

- DUCT was competitive in two-player games but struggled as the number of players increased.
- Geometric guidance introduced little overhead in controlled benchmarks but did not consistently improve playing strength.
- Restrictive progressive widening increased search depth but reduced observed playing strength.
- Flat Monte Carlo remained competitive with MCTS in larger games despite not maintaining a search tree.
- Simpler evaluation functions and specialized heuristic agents often performed better than more computationally expensive approaches.

The multiplayer tournaments used relatively small sample sizes, so the results indicate observed trends rather than statistically conclusive differences between algorithms. Arena sizes also increased alongside player counts, meaning computational scaling cannot be attributed exclusively to the number of players.

## 5. Conclusion and Future Work

The project demonstrates the difficulty of scaling MCTS to multiplayer simultaneous-move games. Due to the immense size of the search space, DUCT could only simulate the game up to a few moves deep, which isn't a lot for a game that lasts for hundreds of moves.

Two methods were introduced to try to tame the search space. Progressive widening successfully increased search depth at the cost of search breadth, which decreased the performance of the agent. Geometric guidance attempted to increase the quality of selected moves by prioritizing actions from nearby enemies. However, the tournament results did not demonstrate a consistent improvement in playing strength.

DUCT only outperformed simple heuristical agents in two-player games, where the joint-action space is considerably smaller. In larger games, simpler approaches such as Flat Monte Carlo and Voronoi often performed better. This suggests that the attempts to reduce tree branching with progressive widening led to inaccurate assumptions of opponent behavior, which ultimately decreased the performance of DUCT.

Future directions for improvement include:

- Sharing search statistics between strategically similar joint actions to reduce fragmentation.
- Improving opponent modeling and rollout policies.
- Reusing search trees between consecutive game ticks.

## 6. References

1. Den Teuling, N. G. P., & Winands, M. H. M. (2012). _Monte-Carlo Tree Search for the Simultaneous Move Game Tron._ Computer Games Workshop at ECAI, pp. 126–141.
2. Lanctot, M., Wittlinger, C., Winands, M. H. M., & Den Teuling, N. G. P. (2013). _Monte Carlo Tree Search for Simultaneous Move Games: A Case Study in the Game of Tron._ BNAIC, pp. 104–111.
3. Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). _Finite-time Analysis of the Multiarmed Bandit Problem._ Machine Learning, 47, pp. 235–256.
4. OpenAI ChatGPT — AI-assisted development and generation of a competitive heuristic baseline agent.
