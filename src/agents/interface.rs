use std::time::Duration;

use rand::rngs::ChaCha8Rng;

use crate::{
    engine::{action::Action, state::GameState},
    mcts::analytics::MctsSearchStats,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SearchBudget {
    Simulations(usize),
    Time(Duration),
}

#[derive(Debug, Eq, PartialEq)]
pub struct AgentContext {
    pub rng: ChaCha8Rng,
    pub budget: SearchBudget,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AgentDecision {
    pub action: Option<Action>,
    pub simulation_count: usize,
}

pub trait Agent {
    fn select_action(
        &mut self,
        state: &GameState,
        player_id: usize,
        context: &mut AgentContext,
    ) -> AgentDecision;

    // optional method that produces MCTS statistics; only MCTS bots should use this
    fn select_action_with_stats(
        &mut self,
        state: &GameState,
        player_id: usize,
        context: &mut AgentContext,
    ) -> (AgentDecision, Option<MctsSearchStats>) {
        (self.select_action(state, player_id, context), None)
    }
}
