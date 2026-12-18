use rand::rngs::ChaCha8Rng;

use crate::{
    engine::state::GameState,
    mcts::{
        node::{JointAction, NodeId, SearchTree},
        selection::Preferences,
    },
};

pub trait JointActionProposal {
    fn initialize(&mut self, root_state: &GameState, player_id: usize);

    fn propose(
        &mut self,
        tree: &SearchTree,
        node_id: NodeId,
        current_state: &GameState,
        preferences: &Preferences,
        rng: &mut ChaCha8Rng,
    ) -> JointAction;

    fn observe(&mut self, joint_action: &JointAction, reward_vector: &[f64]);
}
