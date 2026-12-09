use rand::{rngs::ChaCha8Rng, seq::IndexedRandom};

use crate::engine::{action::Action, state::GameState};

pub fn simple_select_action(
    state: &GameState,
    player_id: usize,
    rng: &mut ChaCha8Rng,
) -> Option<Action> {
    let player = state.players[player_id];
    let safe_actions = state
        .safe_actions(player_id)
        .expect("expected player_id to be valid");

    if safe_actions.is_empty() {
        None
    } else if safe_actions.contains(&Action::Straight) {
        Some(Action::Straight)
    } else {
        if !safe_actions.contains(&Action::Left) {
            return Some(Action::Right);
        } else if !safe_actions.contains(&Action::Right) {
            return Some(Action::Left);
        }

        let (l_dx, l_dy) = Action::Left.apply_to_direction(player.direction).delta();
        let (r_dx, r_dy) = Action::Right.apply_to_direction(player.direction).delta();

        let mut left = (player.x, player.y);
        let mut right = (player.x, player.y);

        // advance both directions before deciding which has more clearance
        let next_free = |(x, y): (usize, usize), dx: isize, dy: isize| {
            let x = x.checked_add_signed(dx)?;
            let y = y.checked_add_signed(dy)?;
            (!state.is_occupied(x, y)).then_some((x, y))
        };

        loop {
            match (next_free(left, l_dx, l_dy), next_free(right, r_dx, r_dy)) {
                (Some(next_left), Some(next_right)) => {
                    left = next_left;
                    right = next_right;
                }
                (Some(_), None) => return Some(Action::Left),
                (None, Some(_)) => return Some(Action::Right),
                (None, None) => return [Action::Left, Action::Right].choose(rng).copied(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rand::SeedableRng;

    use crate::engine::{action::Direction, grid::Grid, state::Spawn};

    use super::*;

    fn setup_game_state(arena: Grid<bool>, spawn: Spawn) -> GameState {
        GameState::new(Arc::new(arena), vec![spawn]).unwrap()
    }

    fn rng() -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(1234)
    }

    #[test]
    fn prefers_straight_when_safe() {
        let state = setup_game_state(
            Grid::filled(5, 5, false),
            Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            },
        );

        let action = simple_select_action(&state, 0, &mut rng());

        assert_eq!(action, Some(Action::Straight));
    }

    #[test]
    fn returns_none_when_no_safe_actions_exist() {
        let mut arena = Grid::filled(3, 3, false);
        for (x, y) in [(1, 0), (0, 1), (2, 1)] {
            arena[(x, y)] = true;
        }
        let state = setup_game_state(
            arena,
            Spawn {
                x: 1,
                y: 1,
                direction: Direction::North,
            },
        );

        let action = simple_select_action(&state, 0, &mut rng());

        assert_eq!(action, None);
    }

    #[test]
    fn turns_right_when_right_is_only_safe_action() {
        let mut arena = Grid::filled(5, 5, false);
        arena[(2, 1)] = true;
        arena[(1, 2)] = true;
        let state = setup_game_state(
            arena,
            Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            },
        );

        let action = simple_select_action(&state, 0, &mut rng());

        assert_eq!(action, Some(Action::Right));
    }

    #[test]
    fn turns_left_when_left_is_only_safe_action() {
        let mut arena = Grid::filled(5, 5, false);
        arena[(2, 1)] = true;
        arena[(3, 2)] = true;
        let state = setup_game_state(
            arena,
            Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            },
        );

        let action = simple_select_action(&state, 0, &mut rng());

        assert_eq!(action, Some(Action::Left));
    }

    #[test]
    fn chooses_left_when_left_has_more_straight_line_clearance() {
        let mut arena = Grid::filled(7, 5, false);
        arena[(4, 1)] = true;
        let state = setup_game_state(
            arena,
            Spawn {
                x: 4,
                y: 2,
                direction: Direction::North,
            },
        );

        let action = simple_select_action(&state, 0, &mut rng());

        assert_eq!(action, Some(Action::Left));
    }

    #[test]
    fn chooses_right_when_right_has_more_straight_line_clearance() {
        let mut arena = Grid::filled(7, 5, false);
        arena[(2, 1)] = true;
        let state = setup_game_state(
            arena,
            Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            },
        );

        let action = simple_select_action(&state, 0, &mut rng());

        assert_eq!(action, Some(Action::Right));
    }

    #[test]
    fn does_not_modify_original_game_state() {
        let mut arena = Grid::filled(5, 5, false);
        arena[(2, 1)] = true;
        let state = setup_game_state(
            arena,
            Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            },
        );
        let original = state.clone();

        let _ = simple_select_action(&state, 0, &mut rng());

        assert_eq!(state, original);
    }

    fn assert_random_tie_breaking(state: &GameState) {
        let mut saw_left = false;
        let mut saw_right = false;

        for seed in 0..64 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            match simple_select_action(state, 0, &mut rng) {
                Some(Action::Left) => saw_left = true,
                Some(Action::Right) => saw_right = true,
                action => panic!("expected a safe turn, got {action:?}"),
            }
        }

        assert!(
            saw_left && saw_right,
            "both equally safe turns should be possible"
        );
    }

    #[test]
    fn breaks_equal_obstacle_clearance_ties_randomly() {
        let mut arena = Grid::filled(5, 5, false);
        for (x, y) in [(2, 1), (0, 2), (4, 2)] {
            arena[(x, y)] = true;
        }
        let state = setup_game_state(
            arena,
            Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            },
        );

        assert_random_tie_breaking(&state);
    }

    #[test]
    fn breaks_equal_boundary_clearance_ties_randomly() {
        let mut arena = Grid::filled(5, 5, false);
        arena[(2, 1)] = true;
        let state = setup_game_state(
            arena,
            Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            },
        );

        // Regression: checking the left boundary first must not bias the tie.
        assert_random_tie_breaking(&state);
    }

    #[test]
    fn breaks_boundary_and_obstacle_clearance_ties_randomly() {
        for (spawn_x, obstacle_x) in [(2, 5), (4, 1)] {
            let mut arena = Grid::filled(7, 5, false);
            arena[(spawn_x, 1)] = true;
            arena[(obstacle_x, 2)] = true;
            let state = setup_game_state(
                arena,
                Spawn {
                    x: spawn_x,
                    y: 2,
                    direction: Direction::North,
                },
            );

            assert_random_tie_breaking(&state);
        }
    }

    #[test]
    fn tie_breaking_is_reproducible_with_same_seed() {
        let mut arena = Grid::filled(5, 5, false);
        for (x, y) in [(2, 1), (0, 2), (4, 2)] {
            arena[(x, y)] = true;
        }
        let state = setup_game_state(
            arena,
            Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            },
        );

        let mut first_rng = rng();
        let mut second_rng = rng();

        for _ in 0..16 {
            assert_eq!(
                simple_select_action(&state, 0, &mut first_rng),
                simple_select_action(&state, 0, &mut second_rng),
            );
        }
    }
}
