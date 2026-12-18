use std::collections::VecDeque;

use crate::engine::{
    action::Direction::{East, North, South, West},
    grid::Grid,
    state::GameState,
};

pub fn bfs_distances(state: &GameState, start: (usize, usize)) -> Grid<usize> {
    let mut distance_grid = Grid::filled(state.arena.width, state.arena.height, usize::MAX);
    distance_grid[start] = 0; // player is 0 distance from themselves

    let mut queue = VecDeque::from([(start, 0)]);

    while !queue.is_empty() {
        let ((x, y), distance) = queue.pop_front().unwrap();
        let deltas = [North, South, East, West].map(|d| d.delta());
        let neighbors = deltas.map(|(dx, dy)| (x.checked_add_signed(dx), y.checked_add_signed(dy)));

        for (x, y) in neighbors {
            let Some(x) = x else {
                continue;
            };
            let Some(y) = y else {
                continue;
            };

            if !state.is_occupied(x, y) && distance_grid[(x, y)] == usize::MAX {
                queue.push_back(((x, y), distance + 1));
                distance_grid[(x, y)] = distance + 1;
            }
        }
    }

    distance_grid
}

pub fn bfs_nearest_opponents(state: &GameState, player_id: usize, k: usize) -> Vec<usize> {
    let player = &state.players[player_id];
    let k = k.min(state.alive_count.saturating_sub(1));

    if player.eliminated_at.is_some() || k == 0 {
        return vec![];
    }

    let width = state.arena.width;
    let height = state.arena.height;

    let mut heads = Grid::filled(width, height, None);
    for (id, p) in state.alive_players() {
        if id != player_id {
            heads[(p.x, p.y)] = Some(id);
        }
    }

    let mut opponents = Vec::with_capacity(k);
    let mut seen = Grid::filled(width, height, false);
    let mut queue = VecDeque::from([(player.x, player.y)]);
    seen[(player.x, player.y)] = true;

    let deltas = [East, South, West, North].map(|d| d.delta());

    while let Some((x, y)) = queue.pop_front() {
        let neighbors = deltas.map(|(dx, dy)| (x.checked_add_signed(dx), y.checked_add_signed(dy)));

        for (x, y) in neighbors {
            let (Some(x), Some(y)) = (x, y) else {
                continue;
            };

            if x >= width || y >= height || seen[(x, y)] {
                continue;
            }

            seen[(x, y)] = true;

            if let Some(id) = heads[(x, y)] {
                opponents.push(id);

                if opponents.len() == k {
                    return opponents;
                }
            } else if !state.is_occupied(x, y) {
                queue.push_back((x, y));
            }
        }
    }

    opponents
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::engine::{
        action::Direction::{self, East},
        state::Spawn,
    };

    use super::*;

    fn setup_game_state(arena: Grid<bool>, spawns: &[Spawn]) -> GameState {
        GameState::new(Arc::new(arena), spawns.to_vec()).unwrap()
    }

    mod bfs_distances {
        use super::*;

        #[test]
        fn returns_shortest_distances_on_open_grid() {
            let arena = Grid::filled(3, 3, false);
            let spawns = [Spawn {
                x: 1,
                y: 1,
                direction: East,
            }];
            let state = setup_game_state(arena, &spawns);

            let distances = bfs_distances(&state, (1, 1));

            assert_eq!(distances, Grid::new(3, 3, vec![2, 1, 2, 1, 0, 1, 2, 1, 2]));
        }

        #[test]
        fn finds_detours_around_obstacles() {
            let mut arena = Grid::filled(5, 3, false);
            arena[(2, 0)] = true;
            arena[(2, 1)] = true;
            let spawns = [Spawn {
                x: 0,
                y: 1,
                direction: East,
            }];
            let state = setup_game_state(arena, &spawns);

            let distances = bfs_distances(&state, (0, 1));

            assert_eq!(distances[(2, 1)], usize::MAX);
            assert_eq!(distances[(2, 2)], 3);
            assert_eq!(distances[(3, 1)], 5);
        }

        #[test]
        fn marks_disconnected_cells_as_unreachable() {
            let mut arena = Grid::filled(5, 3, false);
            for y in 0..3 {
                arena[(2, y)] = true;
            }
            let spawns = [Spawn {
                x: 0,
                y: 1,
                direction: East,
            }];
            let state = setup_game_state(arena, &spawns);

            let distances = bfs_distances(&state, (0, 1));

            assert_eq!(distances[(1, 1)], 1);
            assert_eq!(distances[(2, 1)], usize::MAX);
            assert_eq!(distances[(3, 1)], usize::MAX);
        }

        #[test]
        fn treats_other_player_positions_as_blocked() {
            let arena = Grid::filled(4, 3, false);
            let spawns = [
                Spawn {
                    x: 0,
                    y: 1,
                    direction: East,
                },
                Spawn {
                    x: 1,
                    y: 1,
                    direction: East,
                },
            ];
            let state = setup_game_state(arena, &spawns);

            let distances = bfs_distances(&state, (0, 1));

            assert_eq!(distances[(0, 1)], 0);
            assert_eq!(distances[(1, 1)], usize::MAX);
            assert_eq!(distances[(2, 1)], 4);
        }

        #[test]
        fn treats_existing_trails_as_blocked() {
            let arena = Grid::filled(4, 3, false);
            let spawns = [Spawn {
                x: 0,
                y: 1,
                direction: East,
            }];
            let mut state = setup_game_state(arena, &spawns);
            state.trails[(1, 1)] = 1;

            let distances = bfs_distances(&state, (0, 1));

            assert_eq!(distances[(1, 1)], usize::MAX);
            assert_eq!(distances[(2, 1)], 4);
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

            let _ = bfs_distances(&state, (1, 1));

            assert_eq!(state, original);
        }
    }

    fn state() -> GameState {
        GameState::new(
            Arc::new(Grid::filled(10, 8, false)),
            vec![
                Spawn {
                    x: 2,
                    y: 2,
                    direction: Direction::East,
                },
                Spawn {
                    x: 4,
                    y: 2,
                    direction: Direction::West,
                },
                Spawn {
                    x: 2,
                    y: 4,
                    direction: Direction::North,
                },
                Spawn {
                    x: 8,
                    y: 5,
                    direction: Direction::South,
                },
            ],
        )
        .unwrap()
    }

    #[test]
    fn selects_k_nearest_players() {
        assert_eq!(bfs_nearest_opponents(&state(), 0, 0), vec![]);
        assert_eq!(bfs_nearest_opponents(&state(), 0, 1), vec![1]);
        assert_eq!(bfs_nearest_opponents(&state(), 0, 2), vec![1, 2]);
        assert_eq!(bfs_nearest_opponents(&state(), 0, 9), vec![1, 2, 3]);
    }

    #[test]
    fn bfs_respects_walls_and_detours() {
        let mut arena = Grid::filled(7, 5, false);
        for y in 0..4 {
            arena[(2, y)] = true;
        }
        let spawns = vec![
            Spawn {
                x: 1,
                y: 1,
                direction: Direction::South,
            },
            Spawn {
                x: 3,
                y: 1,
                direction: Direction::South,
            },
            Spawn {
                x: 0,
                y: 3,
                direction: Direction::East,
            },
        ];
        let state = GameState::new(Arc::new(arena.clone()), spawns.clone()).unwrap();
        assert_eq!(bfs_nearest_opponents(&state, 0, 1), vec![2]);
        assert_eq!(bfs_nearest_opponents(&state, 0, 2), vec![2, 1]);
        arena[(2, 4)] = true;
        let state = GameState::new(Arc::new(arena), spawns).unwrap();
        assert_eq!(bfs_nearest_opponents(&state, 0, 2), vec![2]);
        assert_eq!(bfs_nearest_opponents(&state, 1, 2), vec![]);
    }

    #[test]
    fn opponent_heads_are_not_passages() {
        let mut arena = Grid::filled(5, 3, true);
        for x in 0..5 {
            arena[(x, 1)] = false;
        }
        let state = GameState::new(
            Arc::new(arena),
            vec![
                Spawn {
                    x: 0,
                    y: 1,
                    direction: Direction::East,
                },
                Spawn {
                    x: 2,
                    y: 1,
                    direction: Direction::East,
                },
                Spawn {
                    x: 4,
                    y: 1,
                    direction: Direction::West,
                },
            ],
        )
        .unwrap();
        assert_eq!(bfs_nearest_opponents(&state, 0, 2), vec![1]);
    }
}
