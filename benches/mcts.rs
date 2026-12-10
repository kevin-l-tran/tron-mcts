use std::sync::Arc;

use divan::Bencher;
use rand::{SeedableRng, rngs::ChaCha8Rng};
use tron_mcts::{
    agents::interface::SearchBudget,
    engine::{
        action::{Action, Direction},
        grid::Grid,
        state::{GameState, Spawn},
    },
    mcts::{
        controller::SearchController,
        policies::{
            adaptive::AdaptiveTreePolicy, duct::DuctTreePolicy,
            prog_duct::ProgressiveDuctTreePolicy,
        },
        proposals::ordinary::OrdinaryJointActionProposal,
        rollout::{RolloutEvaluator, SimpleRollout},
        selection::DecoupledUcb,
        widening::ProgressiveWidening,
    },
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

// No simulated gameplay or state evaluation. Returning an owned reward vector
// still incurs the allocation required by the RolloutEvaluator interface.
struct ConstantRollout;

impl RolloutEvaluator for ConstantRollout {
    fn evaluate(&self, state: &GameState, _rng: &mut ChaCha8Rng) -> Vec<f64> {
        vec![0.5; state.players.len()]
    }
}

fn new_tree_policy() -> AdaptiveTreePolicy<DuctTreePolicy, ProgressiveDuctTreePolicy> {
    // Match DuctMctsAgent::new(), including its current threshold of 27.
    AdaptiveTreePolicy {
        widening_threshold: 3usize.pow(3),
        unrestricted_policy: DuctTreePolicy {
            selection: DecoupledUcb::default(),
        },
        restricted_policy: ProgressiveDuctTreePolicy {
            selection: DecoupledUcb::default(),
            widening: ProgressiveWidening::default(),
            proposal: OrdinaryJointActionProposal::default(),
        },
    }
}

fn bench_search<R: RolloutEvaluator>(
    bencher: Bencher,
    case: (usize, usize),
    new_evaluator: impl Fn() -> R,
) {
    let (player_count, board_size) = case;
    let state = new_state(player_count, board_size);
    let budget = SearchBudget::Simulations(100);

    // Match benches/agents.rs: fresh policy and RNG for each decision.
    // Include controller initialization, search, final action and tree cleanup.
    bencher
        .with_inputs(|| {
            (
                new_tree_policy(),
                new_evaluator(),
                ChaCha8Rng::seed_from_u64(SEED),
            )
        })
        .bench_local_values(|(policy, evaluator, mut rng)| {
            let mut controller =
                SearchController::initialize(divan::black_box(&state), 0, policy, evaluator);
            controller.search(&budget, &mut rng);
            divan::black_box(controller.best_action(&mut rng));
            divan::black_box(controller.tree.nodes.len());
        });
}

// Isolate search infrastructure from rollout gameplay. Tree traversal still
// applies actual engine transitions and backs up a full reward vector.
#[divan::bench(args = [(2, 40), (4, 56), (8, 80), (12, 100)])]
fn search_mock_rollout(bencher: Bencher, case: (usize, usize)) {
    bench_search(bencher, case, || ConstantRollout);
}

// Matched control: same search setup, but with the actual rollout evaluator.
#[divan::bench(args = [(2, 40), (4, 56), (8, 80), (12, 100)])]
fn search_simple_rollout(bencher: Bencher, case: (usize, usize)) {
    bench_search(bencher, case, || SimpleRollout);
}

fn main() {
    divan::main();
}
