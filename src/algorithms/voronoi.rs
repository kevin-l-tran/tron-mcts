use crate::engine::state::GameState;

pub fn voronoi_territory(state: &GameState) -> Vec<f64> {
    if state.players.len() > u64::BITS as usize {
        panic!("can't use voronoi estimation when player count > 64");
    }

    let mut scores = vec![0.0; state.players.len()];
    if !state
        .players
        .iter()
        .any(|player| player.eliminated_at.is_none())
    {
        return scores;
    }

    let width = state.arena.width;
    let height = state.arena.height;
    let size = state.arena.size();
    let mut distances = vec![usize::MAX; size];
    let mut owners = vec![0u64; size];
    let mut queue = Vec::with_capacity(size);

    // set occupied cells to have distance 0
    for y in 0..height {
        for x in 0..width {
            if state.is_occupied(x, y) {
                distances[y * width + x] = 0;
            }
        }
    }

    for (id, player) in state.players.iter().enumerate() {
        if player.eliminated_at.is_some() {
            continue;
        }

        let cell = player.y * width + player.x;
        if owners[cell] == 0 {
            queue.push(cell);
        }
        distances[cell] = 0;
        owners[cell] |= 1u64 << id;
    }

    // use a FIFO queue so all cells at distance d from a player are processed before cells at distance d+1
    let mut read = 0;
    while read < queue.len() {
        let cell = queue[read];
        read += 1;

        let x = cell % width;
        let y = cell / width;
        let next_distance = distances[cell] + 1;
        let mask = owners[cell];

        let mut visit = |neighbor: usize| {
            if distances[neighbor] == usize::MAX {
                distances[neighbor] = next_distance;
                owners[neighbor] = mask;
                queue.push(neighbor);
            } else if distances[neighbor] == next_distance {
                owners[neighbor] |= mask;
            }
        };

        if x > 0 {
            visit(cell - 1);
        }
        if x + 1 < width {
            visit(cell + 1);
        }
        if y > 0 {
            visit(cell - width);
        }
        if y + 1 < height {
            visit(cell + width);
        }
    }

    for i in 0..size {
        let (x, y) = state.arena.index(i);
        let cell = y * width + x;
        let mut mask = owners[cell];
        if distances[cell] == 0 || mask == 0 {
            continue;
        }

        let share = 1.0 / mask.count_ones() as f64;
        while mask != 0 {
            let id = mask.trailing_zeros() as usize;
            scores[id] += share;
            mask &= mask - 1;
        }
    }

    scores
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::engine::{
        action::Direction::East,
        grid::Grid,
        state::{GameState, Spawn},
    };

    use super::*;

    fn setup_game_state(arena: Grid<bool>, spawns: &[Spawn]) -> GameState {
        GameState::new(Arc::new(arena), spawns.to_vec()).unwrap()
    }

    mod voronoi_territory {
        use super::*;

        #[test]
        fn assigns_all_reachable_empty_cells_to_single_player() {
            let arena = Grid::filled(3, 3, false);
            let spawns = [Spawn {
                x: 1,
                y: 1,
                direction: East,
            }];
            let state = setup_game_state(arena, &spawns);

            // eight empty cells; the player's occupied starting cell is excluded.
            assert_eq!(voronoi_territory(&state), vec![8.0]);
        }

        #[test]
        fn splits_tied_cells_evenly_between_players() {
            let arena = Grid::filled(3, 3, false);
            let spawns = [
                Spawn {
                    x: 0,
                    y: 1,
                    direction: East,
                },
                Spawn {
                    x: 2,
                    y: 1,
                    direction: East,
                },
            ];
            let state = setup_game_state(arena, &spawns);

            // each player owns two cells and half of the three middle-column cells.
            assert_eq!(voronoi_territory(&state), vec![3.5, 3.5]);
        }

        #[test]
        fn respects_walls_separating_player_territories() {
            let mut arena = Grid::filled(5, 3, false);
            for y in 0..3 {
                arena[(2, y)] = true;
            }
            let spawns = [
                Spawn {
                    x: 0,
                    y: 1,
                    direction: East,
                },
                Spawn {
                    x: 4,
                    y: 1,
                    direction: East,
                },
            ];
            let state = setup_game_state(arena, &spawns);

            assert_eq!(voronoi_territory(&state), vec![5.0, 5.0]);
        }

        #[test]
        fn excludes_obstacles_and_existing_trails() {
            let mut arena = Grid::filled(3, 3, false);
            arena[(0, 0)] = true;
            let spawns = [Spawn {
                x: 1,
                y: 1,
                direction: East,
            }];
            let mut state = setup_game_state(arena, &spawns);
            state.trails[(2, 2)] = 1;

            assert_eq!(voronoi_territory(&state), vec![6.0]);
        }

        #[test]
        fn ignores_eliminated_players() {
            let arena = Grid::filled(3, 3, false);
            let spawns = [
                Spawn {
                    x: 0,
                    y: 1,
                    direction: East,
                },
                Spawn {
                    x: 2,
                    y: 1,
                    direction: East,
                },
            ];
            let mut state = setup_game_state(arena, &spawns);
            state.players[1].eliminated_at = Some(1);
            state.alive_count = 1;

            // eliminated player's last occupied cell remains blocked.
            assert_eq!(voronoi_territory(&state), vec![7.0, 0.0]);
        }

        #[test]
        fn does_not_modify_game_state() {
            let arena = Grid::filled(3, 3, false);
            let spawns = [Spawn {
                x: 1,
                y: 1,
                direction: East,
            }];
            let state = setup_game_state(arena, &spawns);
            let original = state.clone();

            let _ = voronoi_territory(&state);

            assert_eq!(state, original);
        }

        #[test]
        fn propagates_tied_ownership_down_a_shared_corridor() {
            let mut arena = Grid::filled(5, 5, true);
            for cell in [
                (1, 0),
                (3, 0),
                (1, 1),
                (3, 1),
                (2, 1),
                (2, 2),
                (2, 3),
                (2, 4),
            ] {
                arena[cell] = false;
            }
            let state = setup_game_state(
                arena,
                &[
                    Spawn {
                        x: 1,
                        y: 0,
                        direction: East,
                    },
                    Spawn {
                        x: 3,
                        y: 0,
                        direction: East,
                    },
                ],
            );

            // Each player owns one cell, plus half of four shared cells.
            assert_eq!(voronoi_territory(&state), vec![3.0, 3.0]);
        }

        #[test]
        fn splits_three_way_ties_without_counting_multiple_paths() {
            let state = setup_game_state(
                Grid::filled(5, 5, false),
                &[
                    Spawn {
                        x: 0,
                        y: 2,
                        direction: East,
                    },
                    Spawn {
                        x: 4,
                        y: 2,
                        direction: East,
                    },
                    Spawn {
                        x: 2,
                        y: 0,
                        direction: East,
                    },
                ],
            );
            let scores = voronoi_territory(&state);
            assert!((scores.iter().sum::<f64>() - 22.0).abs() < 1e-12);
        }

        #[test]
        fn returns_zero_for_all_eliminated_players() {
            let mut state = setup_game_state(
                Grid::filled(5, 5, false),
                &[
                    Spawn {
                        x: 1,
                        y: 2,
                        direction: East,
                    },
                    Spawn {
                        x: 3,
                        y: 2,
                        direction: East,
                    },
                ],
            );
            for player in &mut state.players {
                player.eliminated_at = Some(1);
            }
            state.alive_count = 0;
            assert_eq!(voronoi_territory(&state), vec![0.0, 0.0]);
        }
    }
}
