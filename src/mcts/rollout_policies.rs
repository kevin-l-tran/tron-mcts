use rand::{rngs::ChaCha8Rng, seq::IndexedRandom};

use crate::{
    algorithms::{
        mobility_selection::mobility_select_action, simple_selection::simple_select_action,
        wall_following_selection::wall_following_select_action,
    },
    engine::{action::Action, state::GameState},
};

pub trait RolloutPolicy {
    fn select_action(
        &self,
        state: &GameState,
        player_id: usize,
        rng: &mut ChaCha8Rng,
    ) -> Option<Action>;
}

impl<F> RolloutPolicy for F
where
    F: Fn(&GameState, usize, &mut ChaCha8Rng) -> Option<Action>,
{
    fn select_action(
        &self,
        state: &GameState,
        player_id: usize,
        rng: &mut ChaCha8Rng,
    ) -> Option<Action> {
        self(state, player_id, rng)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct SafeRandomRolloutPolicy;

impl RolloutPolicy for SafeRandomRolloutPolicy {
    fn select_action(
        &self,
        state: &GameState,
        player_id: usize,
        rng: &mut ChaCha8Rng,
    ) -> Option<Action> {
        let safe_actions = state.safe_actions(player_id).unwrap();
        safe_actions.choose(rng).copied()
    }
}


#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct SimpleRolloutPolicy;

impl RolloutPolicy for SimpleRolloutPolicy {
    fn select_action(
        &self,
        state: &GameState,
        player_id: usize,
        rng: &mut ChaCha8Rng,
    ) -> Option<Action> {
        simple_select_action(state, player_id, rng)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct WallFollowingRolloutPolicy;

impl RolloutPolicy for WallFollowingRolloutPolicy {
    fn select_action(
        &self,
        state: &GameState,
        player_id: usize,
        rng: &mut ChaCha8Rng,
    ) -> Option<Action> {
        wall_following_select_action(state, player_id, rng)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct MobilityRolloutPolicy;

impl RolloutPolicy for MobilityRolloutPolicy {
    fn select_action(
        &self,
        state: &GameState,
        player_id: usize,
        rng: &mut ChaCha8Rng,
    ) -> Option<Action> {
        mobility_select_action(state, player_id, rng)
    }
}
