use std::sync::Arc;

use divan::Bencher;
use rand::{SeedableRng, rngs::ChaCha8Rng};
use tron_mcts::{
    algorithms::{
        bfs::bfs_distances, simple_selection::simple_select_action, voronoi::voronoi_territory,
    },
    engine::{
        action::Direction,
        grid::Grid,
        state::{GameState, Spawn},
    },
};

const SEED: u64 = 1234;

fn new_state(player_count: usize, board_size: usize) -> GameState {
    let arena = Arc::new(Grid::filled(board_size, board_size, false));

    // Same open boards and spawn layout as benches/mcts.rs.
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

mod bfs {
    use super::*;

    // One BFS from player 0, on an almost entirely reachable board.
    #[divan::bench(args = [20, 40, 56, 80, 100])]
    fn board_scaling(bencher: Bencher, board_size: usize) {
        let state = new_state(4, board_size);
        let start = (state.players[0].x, state.players[0].y);

        bencher.bench_local(|| {
            divan::black_box(bfs_distances(
                divan::black_box(&state),
                divan::black_box(start),
            ));
        });
    }

    // Same-sized boards with and without a separating wall.
    // The distance grid is still allocated for the entire board.
    #[divan::bench(args = [false, true])]
    fn reachable_area(bencher: Bencher, partitioned: bool) {
        let mut arena = Grid::filled(80, 80, false);
        if partitioned {
            for y in 0..80 {
                arena[(40, y)] = true;
            }
        }

        let state = GameState::new(
            Arc::new(arena),
            vec![Spawn {
                x: 20,
                y: 40,
                direction: Direction::East,
            }],
        )
        .unwrap();

        bencher.bench_local(|| {
            divan::black_box(bfs_distances(divan::black_box(&state), (20, 40)));
        });
    }
}

mod simple_selection {
    use super::*;

    fn selection_state(board_size: usize, case: &str) -> GameState {
        let mut arena = Grid::filled(board_size, board_size, false);
        let x = board_size / 2;
        let y = board_size / 2;

        match case {
            "straight" => {}
            "forced_turn" => {
                arena[(x, y - 1)] = true;
                arena[(x - 1, y)] = true;
            }
            "trapped" => {
                arena[(x, y - 1)] = true;
                arena[(x - 1, y)] = true;
                arena[(x + 1, y)] = true;
            }
            "clearance" => {
                // Both turns are safe; on an even-width board the left
                // corridor is one cell longer than the right.
                arena[(x, y - 1)] = true;
            }
            "tie" => {
                // Even-width board: shorten the left corridor by one cell
                // so that both turns have exactly the same clearance.
                arena[(x, y - 1)] = true;
                arena[(0, y)] = true;
            }
            _ => unreachable!("unknown selection case"),
        }

        GameState::new(
            Arc::new(arena),
            vec![Spawn {
                x,
                y,
                direction: Direction::North,
            }],
        )
        .unwrap()
    }

    fn bench_selection(bencher: Bencher, state: &GameState) {
        bencher
            .with_inputs(|| ChaCha8Rng::seed_from_u64(SEED))
            .bench_local_values(|mut rng| {
                divan::black_box(simple_select_action(divan::black_box(state), 0, &mut rng));
            });
    }

    // Cover each branch of simple_select_action on the same board size.
    #[divan::bench(args = ["straight", "forced_turn", "trapped", "clearance", "tie"])]
    fn action_cases(bencher: Bencher, case: &str) {
        let state = selection_state(40, case);
        bench_selection(bencher, &state);
    }

    // Isolate the cost of scanning longer left/right corridors.
    #[divan::bench(args = [20, 40, 56, 80, 100])]
    fn clearance_scaling(bencher: Bencher, board_size: usize) {
        let state = selection_state(board_size, "clearance");
        bench_selection(bencher, &state);
    }

    // Measure the action-selection workload of one rollout tick,
    // excluding joint-action vector allocation and GameState::step.
    #[divan::bench(args = [(2, 40), (4, 56), (8, 80), (12, 100)])]
    fn all_players(bencher: Bencher, case: (usize, usize)) {
        let (player_count, board_size) = case;
        let state = new_state(player_count, board_size);

        bencher
            .with_inputs(|| ChaCha8Rng::seed_from_u64(SEED))
            .bench_local_values(|mut rng| {
                let state = divan::black_box(&state);
                for id in 0..state.players.len() {
                    divan::black_box(simple_select_action(state, id, &mut rng));
                }
            });
    }
}

mod voronoi {
    use super::*;

    // End-to-end evaluation, including worker creation, BFS, joining workers,
    // territory aggregation, and the function's allocations.
    #[divan::bench(args = [(2, 40), (4, 56), (8, 80), (12, 100)])]
    fn territory(bencher: Bencher, case: (usize, usize)) {
        let (player_count, board_size) = case;
        let state = new_state(player_count, board_size);

        bench_territory(bencher, &state);
    }

    #[divan::bench(args = [20, 40, 56, 80, 100])]
    fn board_scaling(bencher: Bencher, board_size: usize) {
        let state = new_state(4, board_size);
        bench_territory(bencher, &state);
    }

    #[divan::bench(args = [2, 4, 6, 8, 12])]
    fn player_scaling(bencher: Bencher, player_count: usize) {
        let state = new_state(player_count, 80);
        bench_territory(bencher, &state);
    }

    fn bench_territory(bencher: Bencher, state: &GameState) {
        bencher.bench_local(|| {
            divan::black_box(voronoi_territory(divan::black_box(state)));
        });
    }
}

fn main() {
    divan::main();
}
