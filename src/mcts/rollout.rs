use rand::rngs::ChaCha8Rng;

use crate::{
    algorithms::{
        mobility_selection::mobility_select_action, simple_selection::simple_select_action,
        wall_following_selection::wall_following_select_action,
    },
    engine::{action::Action, state::GameState},
};

pub trait RolloutEvaluator {
    fn evaluate(&self, state: &GameState, rng: &mut ChaCha8Rng) -> Vec<f64>;
}

pub fn calculate_rewards(placements: &[f64]) -> Vec<f64> {
    let num_players = placements.len();
    let mut rewards = Vec::with_capacity(num_players);

    for rank in placements.iter() {
        rewards.push((num_players as f64 - *rank as f64) / (num_players - 1) as f64);
    }

    rewards
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SimpleRollout;

impl RolloutEvaluator for SimpleRollout {
    fn evaluate(&self, state: &GameState, rng: &mut ChaCha8Rng) -> Vec<f64> {
        evaluate_with_policy(state, rng, simple_select_action)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct WallFollowingRollout;

impl RolloutEvaluator for WallFollowingRollout {
    fn evaluate(&self, state: &GameState, rng: &mut ChaCha8Rng) -> Vec<f64> {
        evaluate_with_policy(state, rng, wall_following_select_action)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MobilityRollout;

impl RolloutEvaluator for MobilityRollout {
    fn evaluate(&self, state: &GameState, rng: &mut ChaCha8Rng) -> Vec<f64> {
        evaluate_with_policy(state, rng, mobility_select_action)
    }
}

fn evaluate_with_policy(
    state: &GameState,
    rng: &mut ChaCha8Rng,
    select_action: impl Fn(&GameState, usize, &mut ChaCha8Rng) -> Option<Action>,
) -> Vec<f64> {
    let mut temp_state = state.clone();

    while !temp_state.is_terminal() {
        let mut actions = Vec::with_capacity(temp_state.players.len());

        for (player_id, _) in temp_state.players.iter().enumerate() {
            let action = select_action(&temp_state, player_id, rng);
            actions.push(action);
        }

        temp_state
            .step(&actions)
            .expect("rollout simulation shouldn't fail");
    }

    calculate_rewards(&temp_state.outcome().expect("game state should be terminal"))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rand::SeedableRng;

    use crate::engine::{action::Direction, grid::Grid, state::Spawn};

    use super::*;

    fn rng() -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(1234)
    }

    fn forced_turn_state() -> GameState {
        let mut arena = Grid::filled(7, 5, true);

        // Player 0 must go straight, then turn right.
        // Player 1 can go straight once before becoming trapped.
        for (x, y) in [(1, 3), (1, 2), (2, 2), (3, 2), (5, 3), (5, 2)] {
            arena[(x, y)] = false;
        }

        GameState::new(
            Arc::new(arena),
            vec![
                Spawn {
                    x: 1,
                    y: 3,
                    direction: Direction::North,
                },
                Spawn {
                    x: 5,
                    y: 3,
                    direction: Direction::North,
                },
            ],
        )
        .unwrap()
    }

    fn finish_forced_turn_game(mut state: GameState) -> GameState {
        assert!(!state.is_terminal());

        state
            .step(&[Some(Action::Straight), Some(Action::Straight)])
            .unwrap();
        assert!(!state.is_terminal());

        state.step(&[Some(Action::Right), None]).unwrap();
        assert!(state.is_terminal());

        state
    }

    #[test]
    fn selects_actions_using_current_simulated_state() {
        let state = forced_turn_state();
        let expected =
            calculate_rewards(&finish_forced_turn_game(state.clone()).outcome().unwrap());

        let rewards = SimpleRollout.evaluate(&state, &mut rng());

        // Reusing the initial straight actions would eliminate both players.
        assert_eq!(rewards, expected);
        assert!(rewards[0] > rewards[1]);
    }

    #[test]
    fn does_not_modify_original_game_state() {
        let state = forced_turn_state();
        let original = state.clone();

        let _ = SimpleRollout.evaluate(&state, &mut rng());

        assert_eq!(state, original);
    }

    #[test]
    fn returns_rewards_for_all_original_players() {
        let state = forced_turn_state();

        let rewards = SimpleRollout.evaluate(&state, &mut rng());

        assert_eq!(rewards.len(), state.players.len());
        assert!(rewards.iter().all(|reward| reward.is_finite()));
    }

    #[test]
    fn returns_existing_outcome_for_terminal_state() {
        let state = finish_forced_turn_game(forced_turn_state());
        let expected = calculate_rewards(&state.outcome().unwrap());

        let rewards = SimpleRollout.evaluate(&state, &mut rng());

        assert_eq!(rewards, expected);
    }

    #[test]
    fn is_reproducible_with_same_seed() {
        let mut arena = Grid::filled(7, 5, false);
        for (x, y) in [(2, 1), (0, 2), (4, 2)] {
            arena[(x, y)] = true;
        }
        let state = GameState::new(
            Arc::new(arena),
            vec![
                Spawn {
                    x: 2,
                    y: 2,
                    direction: Direction::North,
                },
                Spawn {
                    x: 5,
                    y: 2,
                    direction: Direction::North,
                },
            ],
        )
        .unwrap();

        let mut first_rng = rng();
        let mut second_rng = rng();

        assert_eq!(
            SimpleRollout.evaluate(&state, &mut first_rng),
            SimpleRollout.evaluate(&state, &mut second_rng),
        );
    }

    fn assert_terminal_rollout(evaluator: &impl RolloutEvaluator) {
        let state = forced_turn_state();
        let original = state.clone();
        let terminal = finish_forced_turn_game(state.clone());
        let expected = calculate_rewards(&terminal.outcome().unwrap());

        let rewards = evaluator.evaluate(&state, &mut rng());
        assert_eq!(rewards, expected);
        assert_eq!(rewards.len(), state.players.len());
        assert!(rewards.iter().all(|reward| reward.is_finite()));
        assert_eq!(state, original);
        assert_eq!(evaluator.evaluate(&terminal, &mut rng()), expected);
    }

    #[test]
    fn wall_following_rollout_returns_terminal_rewards() {
        assert_terminal_rollout(&WallFollowingRollout);
    }

    #[test]
    fn mobility_rollout_returns_terminal_rewards() {
        assert_terminal_rollout(&MobilityRollout);
    }
}
