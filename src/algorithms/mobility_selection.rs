use rand::{rngs::ChaCha8Rng, seq::IndexedRandom};

use crate::engine::{action::Action, state::GameState};

// choose action that maximize the number of moves on the following tick
pub fn mobility_select_action(
    state: &GameState,
    player_id: usize,
    rng: &mut ChaCha8Rng,
) -> Option<Action> {
    select_by_mobility(state, player_id, rng, |mobility| mobility)
}

// choose action that maximizes the scoring function
pub(super) fn select_by_mobility(
    state: &GameState,
    player_id: usize,
    rng: &mut ChaCha8Rng,
    score: impl Fn(usize) -> usize, // score: num safe moves -> score value
) -> Option<Action> {
    if state.players[player_id].eliminated_at.is_some() {
        return None;
    }

    let safe_actions = state
        .safe_actions(player_id)
        .expect("expected player_id to be valid");

    let mut best_actions = [Action::Straight; 3];
    let mut best_count = 0;
    let mut best_score = 0;

    for &action in safe_actions.iter() {
        let player = &state.players[player_id];
        let direction = action.apply_to_direction(player.direction);
        let (dx, dy) = direction.delta();
        let x = player.x.checked_add_signed(dx).expect("safe action");
        let y = player.y.checked_add_signed(dy).expect("safe action");

        let value = score(
            Action::VALUES
                .iter()
                .filter(|&&next_action| {
                    let (dx, dy) = next_action.apply_to_direction(direction).delta();
                    let Some(nx) = x.checked_add_signed(dx) else {
                        return false;
                    };
                    let Some(ny) = y.checked_add_signed(dy) else {
                        return false;
                    };

                    state.arena.in_bounds(nx, ny) && !state.is_occupied(nx, ny)
                })
                .count(),
        );

        if value == best_score {
            best_actions[best_count] = action;
            best_count += 1;
        } else if value > best_score {
            best_score = value;

            best_actions[best_count] = action;
            best_count += 1;
        }
    }

    best_actions[..best_count].choose(rng).copied()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rand::SeedableRng;

    use crate::engine::{action::Direction, grid::Grid, state::Spawn};

    use super::*;

    fn state(blocked: &[(usize, usize)], x: usize, y: usize) -> GameState {
        let mut arena = Grid::filled(5, 5, false);
        for &(x, y) in blocked {
            arena[(x, y)] = true;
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

    fn rng() -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(1234)
    }

    #[test]
    fn prefers_highest_onward_mobility() {
        let state = state(&[(0, 2), (1, 3), (2, 0)], 2, 2);
        assert_eq!(
            mobility_select_action(&state, 0, &mut rng()),
            Some(Action::Right)
        );
    }

    #[test]
    fn counts_board_boundaries_as_blocked() {
        let state = state(&[(1, 1)], 1, 2);
        assert_eq!(
            mobility_select_action(&state, 0, &mut rng()),
            Some(Action::Right)
        );
    }

    #[test]
    fn returns_none_when_trapped() {
        let state = state(&[(2, 1), (1, 2), (3, 2)], 2, 2);
        assert_eq!(mobility_select_action(&state, 0, &mut rng()), None);
    }

    #[test]
    fn returns_only_safe_action_even_if_it_leads_to_dead_end() {
        let state = state(&[(2, 1), (3, 2), (0, 2), (1, 1), (1, 3)], 2, 2);
        assert_eq!(
            mobility_select_action(&state, 0, &mut rng()),
            Some(Action::Left)
        );
    }

    #[test]
    fn returns_none_for_eliminated_player() {
        let mut state = state(&[(2, 1)], 2, 2);
        state.step(&[Some(Action::Straight)]).unwrap();
        assert!(state.players[0].eliminated_at.is_some());
        assert_eq!(mobility_select_action(&state, 0, &mut rng()), None);
    }

    #[test]
    fn breaks_ties_randomly_and_reproducibly_without_mutating_state() {
        let state = state(&[(2, 1)], 2, 2);
        let original = state.clone();
        let mut first = rng();
        let mut second = rng();
        let mut saw_left = false;
        let mut saw_right = false;
        for _ in 0..64 {
            let action = mobility_select_action(&state, 0, &mut first);
            assert_eq!(action, mobility_select_action(&state, 0, &mut second));
            match action {
                Some(Action::Left) => saw_left = true,
                Some(Action::Right) => saw_right = true,
                _ => panic!("expected a safe turn"),
            }
        }
        assert!(saw_left && saw_right);
        assert_eq!(state, original);
    }
}
