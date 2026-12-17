use rand::rngs::ChaCha8Rng;

use crate::engine::{action::Action, state::GameState};

use super::mobility_selection::select_by_mobility;

// choose the action that minimizes the number of moves on the following tick,
// as long as 1 safe action still exists
pub fn wall_following_select_action(
    state: &GameState,
    player_id: usize,
    rng: &mut ChaCha8Rng,
) -> Option<Action> {
    select_by_mobility(state, player_id, rng, |mobility| {
        match mobility {
            0 => 0, // dead end: choose only if all safe moves are dead ends
            n => 4 - n,
        }
    })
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
    fn prefers_wall_adjacent_destination_with_onward_move() {
        let state = state(&[(0, 2), (1, 3), (2, 0)], 2, 2);
        // Left, straight and right have 1, 2 and 3 onward moves respectively.
        assert_eq!(
            wall_following_select_action(&state, 0, &mut rng()),
            Some(Action::Left)
        );
    }

    #[test]
    fn avoids_dead_end_even_when_it_has_more_adjacent_walls() {
        let state = state(&[(0, 2), (1, 3), (2, 0), (1, 1)], 2, 2);
        // Left has no onward moves, straight has one, right has three.
        assert_eq!(
            wall_following_select_action(&state, 0, &mut rng()),
            Some(Action::Straight)
        );
    }

    #[test]
    fn follows_board_boundary() {
        let state = state(&[], 1, 2);
        assert_eq!(
            wall_following_select_action(&state, 0, &mut rng()),
            Some(Action::Left)
        );
    }

    #[test]
    fn returns_none_when_trapped() {
        let state = state(&[(2, 1), (1, 2), (3, 2)], 2, 2);
        assert_eq!(wall_following_select_action(&state, 0, &mut rng()), None);
    }

    #[test]
    fn returns_only_safe_action_even_if_it_leads_to_dead_end() {
        let state = state(&[(2, 1), (3, 2), (0, 2), (1, 1), (1, 3)], 2, 2);
        assert_eq!(
            wall_following_select_action(&state, 0, &mut rng()),
            Some(Action::Left)
        );
    }

    #[test]
    fn returns_none_for_eliminated_player() {
        let mut state = state(&[(2, 1)], 2, 2);
        state.step(&[Some(Action::Straight)]).unwrap();
        assert!(state.players[0].eliminated_at.is_some());
        assert_eq!(wall_following_select_action(&state, 0, &mut rng()), None);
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
            let action = wall_following_select_action(&state, 0, &mut first);
            assert_eq!(action, wall_following_select_action(&state, 0, &mut second));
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
