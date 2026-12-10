use crate::{
    agents::interface::{Agent, AgentContext, AgentDecision},
    algorithms::wall_following_selection::wall_following_select_action,
    engine::state::GameState,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct WallFollowingAgent;

impl Agent for WallFollowingAgent {
    fn select_action(
        &mut self,
        state: &GameState,
        player_id: usize,
        context: &mut AgentContext,
    ) -> AgentDecision {
        let action = wall_following_select_action(state, player_id, &mut context.rng);

        AgentDecision {
            action,
            simulation_count: 0,
        }
    }
}
