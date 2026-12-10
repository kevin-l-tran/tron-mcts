use std::sync::Arc;

use divan::Bencher;
use rand::{SeedableRng, rngs::ChaCha8Rng};
use tron_mcts::{
    engine::{
        action::{Action, Direction},
        grid::Grid,
        state::{GameState, Spawn},
    },
    mcts::rollout::{RolloutEvaluator, SimpleRollout},
};

const SEED: u64 = 1234;

fn new_state(player_count: usize, board_size: usize) -> GameState {
    let arena = Arc::new(Grid::filled(board_size, board_size, false));

    // Match the arena and spawn layout in benches/agents.rs.
    let columns = (player_count as f64).sqrt().ceil() as usize;
    let rows = player_count.div_ceil(columns);
    let spawns = (0..player_count)
        .map(|i| Spawn {
            x: (i % columns + 1) * board_size / (columns + 1),
            y: (i / columns + 1) * board_size / (rows + 1),
            direction: Direction::VALUES[i % 4],
        })
        .collect();

    GameState::new(arena, spawns).unwrap()
}

fn bench_rollout(bencher: Bencher, state: &GameState) {
    let evaluator = SimpleRollout;

    // Seed the RNG outside the timed operation. Each sample evaluates
    // the same starting state with the same random sequence.
    bencher
        .with_inputs(|| ChaCha8Rng::seed_from_u64(SEED))
        .bench_local_values(|mut rng| {
            divan::black_box(evaluator.evaluate(divan::black_box(state), &mut rng));
        });
}

// Directly comparable starting states to the existing agent benchmarks.
#[divan::bench(args = [(2, 40), (4, 56), (8, 80), (12, 100)])]
fn simple_rollout(bencher: Bencher, case: (usize, usize)) {
    let (player_count, board_size) = case;
    let state = new_state(player_count, board_size);
    bench_rollout(bencher, &state);
}

// Vary player count while keeping board dimensions fixed.
#[divan::bench(args = [2, 4, 6, 8, 12])]
fn rollout_player_scaling(bencher: Bencher, player_count: usize) {
    let state = new_state(player_count, 80);
    bench_rollout(bencher, &state);
}

// Vary board dimensions while keeping player count fixed.
#[divan::bench(args = [20, 40, 56, 80, 100])]
fn rollout_board_scaling(bencher: Bencher, board_size: usize) {
    let state = new_state(4, board_size);
    bench_rollout(bencher, &state);
}

// Measure the evaluator when there are no simulated ticks left.
// This includes its internal state clone, outcome and reward calculation.
#[divan::bench(args = [(2, 40), (4, 56), (8, 80), (12, 100)])]
fn terminal_rollout(bencher: Bencher, case: (usize, usize)) {
    let (player_count, board_size) = case;
    let mut state = new_state(player_count, board_size);

    // Reach a terminal state outside the timed operation.
    while !state.is_terminal() {
        let mut actions = vec![None; player_count];
        for (id, _) in state.alive_players() {
            actions[id] = Some(Action::Straight);
        }
        state.step(&actions).unwrap();
    }

    bench_rollout(bencher, &state);
}

fn main() {
    divan::main();
}
