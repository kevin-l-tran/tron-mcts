# MCTS for Tron LightCycles

## Getting Started

Install a recent stable Rust toolchain with Cargo from [rustup.rs](https://rustup.rs/). Run the following commands from the repository root (the directory containing `Cargo.toml`).

### Visualizer

```sh
cargo run --release --bin tron-mcts
```

Configure the arena, agent roster, and decision budget in the GUI, then start a match.

### Tournaments

```sh
cargo run --release --bin tournament -- --config tournament.toml --mcts-stats
```

The tournament runner executes matches without rendering and prints win rates, average ranks, normalized scores, survival durations, decision times, and computational work. The `--mcts-stats` flag enables additional search diagnostics for MCTS bots.

To export results to CSV:

```sh
cargo run --release --bin tournament -- --config tournament.toml --mcts-stats --output-dir results
```

This writes `matches.csv`, `participants.csv`, and (with `--mcts-stats`) `mcts_decisions.csv` to the specified directory.

### Tournament configuration

Edit `tournament.toml` to change the arena, spawn constraints, agent roster, and computational budget. Another example is available at `src/runner/example_tournament.toml`.

The following is a complete four-player configuration:

```toml
seed = 12345
scenario_count = 5
rotate_seats = true
max_ticks = 1500
budget = { time_ms = 100 }

[arena]
width = 56
height = 56
obstacle_density = 0.01

[spawn]
min_spawn_distance = 8
min_boundary_distance = 2
min_reachable_region_proportion = 0.8
max_attempts = 2000

[[roster]]
name = "DUCT MCTS"
kind = "duct_mcts"
count = 1

[[roster]]
name = "Geometric DUCT MCTS"
kind = "geometric_duct_mcts"
count = 1

[[roster]]
name = "Flat Monte Carlo"
kind = "flat_monte_carlo"
count = 1

[[roster]]
name = "Voronoi"
kind = "voronoi"
count = 1
```

- `seed` controls scenario and agent random seeds. Time-limited searches may still vary with machine load.
- `scenario_count` controls the number of generated scenarios. With `rotate_seats = true`, each scenario is played once per cyclic seat rotation (20 matches in the example).
- `budget` specifies either a time limit (`{ time_ms = 100 }`) or a fixed number of simulations (`{ simulations = 400 }`). Individual roster entries can override the common budget.
- `count` specifies how many agents of a given kind participate. The total roster count determines the number of players.
- `max_ticks` limits match duration.

Available agent kinds:

| Kind                                   | Description                                                   |
| -------------------------------------- | ------------------------------------------------------------- |
| `random`, `safe_random`                | Random and collision-avoiding random movement                 |
| `simple`, `mobility`, `wall_following` | Lightweight movement heuristics                               |
| `voronoi`                              | Territory-based heuristic                                     |
| `flat_monte_carlo`                     | Independent simulations of root actions without a search tree |
| `duct_mcts`                            | Decoupled UCT with adaptive progressive widening              |
| `geometric_duct_mcts`                  | DUCT with spatially guided joint-action proposals             |
| `chatgpt` (or `chat_gpt`)              | ChatGPT-generated adversarial search and heuristic baseline   |

### Benchmarks and tests

```sh
# Run all performance benchmarks
cargo bench

# Run individual benchmark suites
cargo bench --bench agents
cargo bench --bench mcts
cargo bench --bench algorithms

# Run unit and integration tests
cargo test
```

Release builds are recommended for performance comparisons.

## Architecture

```mermaid
flowchart TD
    UI[Visualizer] --> R[Match and tournament runner]
    CLI[Tournament CLI] --> R
    R -->|Joint actions| E[Game engine]
    E -->|Game state| R
    R -->|State and budget| A[AI agents]
    A -->|Selected action| R
    A --> M[MCTS framework]
    M -->|Simulate transitions| E
    A --> G[Reusable algorithms]
    M --> G
```

| Directory            | Purpose                                                                         | Important files and interfaces                                                                                                  |
| -------------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `src/engine/`        | Game state, rules, simultaneous movement, collisions, and arena generation      | `state.rs`: `GameState`, `step()`, `undo_step()`, `outcome()`; `action.rs`: `Action`; `generate.rs`: arena and spawn generation |
| `src/agents/`        | Interchangeable game-playing agents                                             | `interface.rs`: `Agent`, `AgentContext`, `AgentDecision`, `SearchBudget`; `registry.rs`: `BotKind`                              |
| `src/algorithms/`    | Shared graph algorithms and movement heuristics                                 | `bfs.rs`, `voronoi.rs`, `block_cut_capacity.rs`                                                                                 |
| `src/mcts/`          | Search tree, selection, expansion, simulation, and backpropagation              | `controller.rs`: `SearchController`; `node.rs`: `SearchTree`; `analytics.rs`: `MctsSearchStats`                                 |
| `src/runner/`        | Headless match execution, scenario generation, statistics, and replay recording | `match_runner.rs`: `MatchRunner`; `tournament_runner.rs`: `TournamentRunner`, `TournamentConfig`; `replay.rs`: `Replay`         |
| `src/visualizer/`    | GUI, board rendering, match configuration, and playback                         | `app.rs`, `board.rs`, `config.rs`, `controls.rs`                                                                                |
| `benches/`, `tests/` | Performance benchmarks and integration tests                                    | Unit tests also live alongside their implementations                                                                            |

The two application entry points are `src/main.rs` (visualizer) and `src/bin/tournament.rs` (tournament CLI).

### Agent interface

Every bot implements the `Agent` trait in `src/agents/interface.rs`. Its `select_action()` method receives a game state, player ID, and mutable `AgentContext`, which contains a seeded random number generator and a `SearchBudget`. It returns an `AgentDecision` with the chosen action and reported work count. The optional `select_action_with_stats()` method exposes MCTS diagnostics.

To add a new bot, implement `Agent`, expose its module in `src/agents/mod.rs`, and register it in `src/agents/registry.rs` so it can be selected in tournaments and the visualizer.

### MCTS framework

`SearchController` manages the search loop and selects the final action based on observed mean rewards. The search tree stores complete joint-action edges and separate action statistics for each player. The search components are interchangeable:

| Interface             | Location (relative to `src/mcts/`) | Purpose                                                                  |
| --------------------- | ---------------------------------- | ------------------------------------------------------------------------ |
| `TreePolicy`          | `policies/interface.rs`            | Choose whether to expand a new joint action or traverse an existing edge |
| `SelectionPolicy`     | `selection.rs`                     | Compute UCB-derived action preferences and select actions or children    |
| `JointActionProposal` | `proposals/interface.rs`           | Generate candidate joint actions for expansion                           |
| `WideningPolicy`      | `widening.rs`                      | Limit the number of expanded children                                    |
| `RolloutEvaluator`    | `rollout.rs`                       | Simulate a continuation and return a reward vector                       |
| `RolloutPolicy`       | `rollout_policies.rs`              | Select actions during rollouts                                           |
| `StateEvaluator`      | `evaluation.rs`                    | Estimate rewards from a game state                                       |

The ordinary and geometric DUCT agents share UCB1-Tuned selection, adaptive progressive widening, and cutoff rollouts. Geometric DUCT changes the expansion proposal by using BFS to find nearby reachable opponents and prioritizing unexplored combinations of their actions.

To change search parameters, start with `src/agents/duct_mcts.rs` and `src/agents/geometric_duct_mcts.rs`. Progressive widening parameters are in `src/mcts/widening.rs`, while geometric guidance parameters are in `src/mcts/proposals/geometric.rs`. Both agents use safe random rollouts with a ten-tick cutoff and chamber capacity evaluation by default.

## Libraries

- `rand`: seeded random number generation.
- `egui` / `eframe`: graphical interface.
- `serde` / `toml`: tournament configuration.
- `divan`: performance benchmarks.

No external training data is required; arenas and starting positions are procedurally generated.
