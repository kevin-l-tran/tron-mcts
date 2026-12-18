use std::{sync::Arc, time::Duration};

use divan::Bencher;
use rand::{SeedableRng, rngs::ChaCha8Rng};
use tron_mcts::{
    agents::{
        chatgpt_bot::ChatGPTAgent, duct_mcts::DuctMctsAgent, geometric_duct_mcts::GeometricDuctMctsAgent, interface::{Agent, AgentContext, SearchBudget}, simple::SimpleAgent,
    }, engine::{
        action::Direction,
        grid::Grid,
        state::{GameState, Spawn},
    },
};

const WORK_BUDGET: usize = 100;
const SEED: u64 = 1234;
const PLAYER_ID: usize = 0;

fn new_state(player_count: usize, board_size: usize) -> GameState {
    let arena = Arc::new(Grid::filled(board_size, board_size, false));

    // Match the starting positions used by the simulator benchmarks.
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

fn bench_agent<A: Agent>(
    bencher: Bencher,
    case: (usize, usize),
    budget: SearchBudget,
    new_agent: impl Fn() -> A,
) {
    let (player_count, board_size) = case;
    let state = new_state(player_count, board_size);

    // Prepare a fresh agent and seeded context outside the timed operation.
    // Each measured call is an independent decision on the same state.
    bencher
        .with_inputs(|| {
            (
                new_agent(),
                AgentContext {
                    rng: ChaCha8Rng::seed_from_u64(SEED),
                    budget,
                },
            )
        })
        .bench_local_values(|(mut agent, mut context)| {
            divan::black_box(agent.select_action(
                divan::black_box(&state),
                PLAYER_ID,
                &mut context,
            ));
        });
}

// simulation budget benchmarks
#[divan::bench(args = [(2, 40), (4, 56), (8, 80), (12, 100)])]
fn simple(bencher: Bencher, case: (usize, usize)) {
    bench_agent(bencher, case, SearchBudget::Simulations(0), || SimpleAgent);
}

#[divan::bench(args = [(2, 40), (4, 56), (8, 80), (12, 100)], items_count = WORK_BUDGET)]
fn duct_mcts(bencher: Bencher, case: (usize, usize)) {
    bench_agent(
        bencher,
        case,
        SearchBudget::Simulations(WORK_BUDGET),
        DuctMctsAgent::new,
    );
}

#[divan::bench(args = [(2, 40), (4, 56), (8, 80), (12, 100)], items_count = WORK_BUDGET)]
fn geometric_duct_mcts(bencher: Bencher, case: (usize, usize)) {
    bench_agent(
        bencher,
        case,
        SearchBudget::Simulations(WORK_BUDGET),
        GeometricDuctMctsAgent::new,
    );
}

#[divan::bench(args = [(2, 40), (4, 56), (8, 80), (12, 100)])]
fn chatgpt(bencher: Bencher, case: (usize, usize)) {
    bench_agent(
        bencher,
        case,
        SearchBudget::Simulations(WORK_BUDGET),
        ChatGPTAgent::new,
    );
}

// time budget benchmarks
#[divan::bench(args = [10, 100])]
fn duct_mcts_timed(bencher: Bencher, milliseconds: u64) {
    bench_agent(
        bencher,
        (4, 56),
        SearchBudget::Time(Duration::from_millis(milliseconds)),
        DuctMctsAgent::new,
    );
}

#[divan::bench(args = [10, 100])]
fn geometric_duct_mcts_timed(bencher: Bencher, milliseconds: u64) {
    bench_agent(
        bencher,
        (4, 56),
        SearchBudget::Time(Duration::from_millis(milliseconds)),
        GeometricDuctMctsAgent::new,
    );
}

#[divan::bench(args = [10, 100])]
fn chatgpt_timed(bencher: Bencher, milliseconds: u64) {
    bench_agent(
        bencher,
        (4, 56),
        SearchBudget::Time(Duration::from_millis(milliseconds)),
        ChatGPTAgent::new,
    );
}

fn main() {
    divan::main();
}
