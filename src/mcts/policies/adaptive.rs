use rand::rngs::ChaCha8Rng;

use crate::{
    engine::state::GameState,
    mcts::{
        node::{JointAction, NodeId, SearchTree},
        policies::interface::{TreeDecision, TreePolicy},
    },
};

#[derive(Clone, Copy, Debug)]
pub struct AdaptiveTreePolicy<A, B>
where
    A: TreePolicy,
    B: TreePolicy,
{
    pub widening_threshold: usize,
    pub unrestricted_policy: A,
    pub restricted_policy: B,
}

impl<A: TreePolicy, B: TreePolicy> TreePolicy for AdaptiveTreePolicy<A, B> {
    fn initialize(&mut self, root_state: &GameState, player_id: usize) {
        self.unrestricted_policy.initialize(root_state, player_id);
        self.restricted_policy.initialize(root_state, player_id);
    }

    fn choose(
        &mut self,
        tree: &SearchTree,
        node_id: NodeId,
        current_state: &GameState,
        rng: &mut ChaCha8Rng,
    ) -> TreeDecision {
        let possible_joint_actions = 3usize.pow(
            current_state
                .alive_count
                .try_into()
                .expect("number of players should be less than u8::MAX"),
        );

        if possible_joint_actions <= self.widening_threshold {
            self.unrestricted_policy
                .choose(tree, node_id, current_state, rng)
        } else {
            self.restricted_policy
                .choose(tree, node_id, current_state, rng)
        }
    }

    fn observe_root(&mut self, joint_action: &JointAction, reward_vector: &[f64]) {
        self.unrestricted_policy
            .observe_root(joint_action, reward_vector);
        self.restricted_policy
            .observe_root(joint_action, reward_vector);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::{
            action::{Action, Direction},
            grid::Grid,
            state::{GameState, Spawn},
        },
        mcts::{
            node::{JointAction, NodeId, SearchEdge, SearchTree},
            policies::interface::TreeDecision,
        },
    };
    use rand::{SeedableRng, rngs::ChaCha8Rng};
    use std::sync::Arc;

    #[derive(Default)]
    struct SpyPolicy {
        initialized: Vec<(usize, usize)>,
        choices: Vec<(NodeId, usize)>,
        observations: Vec<(JointAction, Vec<f64>)>,
    }

    impl TreePolicy for SpyPolicy {
        fn initialize(&mut self, state: &GameState, player_id: usize) {
            self.initialized.push((state.alive_count, player_id));
        }

        fn choose(
            &mut self,
            _tree: &SearchTree,
            node_id: NodeId,
            state: &GameState,
            _rng: &mut ChaCha8Rng,
        ) -> TreeDecision {
            self.choices.push((node_id, state.alive_count));
            TreeDecision::Expand {
                joint_action: state
                    .players
                    .iter()
                    .map(|p| p.eliminated_at.is_none().then_some(Action::Straight))
                    .collect(),
            }
        }

        fn observe_root(&mut self, action: &JointAction, rewards: &[f64]) {
            self.observations.push((action.clone(), rewards.to_vec()));
        }
    }

    fn policy(threshold: usize) -> AdaptiveTreePolicy<SpyPolicy, SpyPolicy> {
        AdaptiveTreePolicy {
            widening_threshold: threshold,
            unrestricted_policy: SpyPolicy::default(),
            restricted_policy: SpyPolicy::default(),
        }
    }

    fn state(players: usize) -> GameState {
        let spawns = (0..players)
            .map(|i| Spawn {
                x: 2 * i + 1,
                y: 0,
                direction: if i == 0 {
                    Direction::North
                } else {
                    Direction::South
                },
            })
            .collect();
        GameState::new(Arc::new(Grid::filled(2 * players + 2, 5, false)), spawns).unwrap()
    }

    #[test]
    fn chooses_correct_policy_on_both_sides_of_threshold() {
        let mut policy = policy(81);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for players in [2, 4, 5, 8] {
            let state = state(players);
            let tree = SearchTree::new(&state);
            policy.choose(&tree, 0, &state, &mut rng);
        }
        assert_eq!(policy.unrestricted_policy.choices, vec![(0, 2), (0, 4)]);
        assert_eq!(policy.restricted_policy.choices, vec![(0, 5), (0, 8)]);
    }

    #[test]
    fn respects_custom_threshold() {
        let mut policy = policy(9);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for players in [2, 3] {
            let state = state(players);
            let tree = SearchTree::new(&state);
            policy.choose(&tree, 0, &state, &mut rng);
        }
        assert_eq!(policy.unrestricted_policy.choices, vec![(0, 2)]);
        assert_eq!(policy.restricted_policy.choices, vec![(0, 3)]);
    }

    #[test]
    fn switches_at_descendant_after_elimination() {
        let mut policy = policy(81);
        let mut state = state(5);
        let mut tree = SearchTree::new(&state);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        policy.initialize(&state, 2);
        policy.choose(&tree, 0, &state, &mut rng);
        let action = vec![Some(Action::Straight); 5];
        state.step(&action).unwrap();
        assert_eq!(state.alive_count, 4);
        let mut child = SearchTree::new(&state).nodes.remove(0);
        child.parent_edge = Some(0);
        child.action_stats[0] = None;
        tree.nodes.push(child);
        tree.edges.push(SearchEdge { action, child: 1 });
        tree.nodes[0].outgoing_edges.push(0);
        let decision = policy.choose(&tree, 1, &state, &mut rng);
        assert_eq!(policy.restricted_policy.choices, vec![(0, 5)]);
        assert_eq!(policy.unrestricted_policy.choices, vec![(1, 4)]);
        match decision {
            TreeDecision::Expand { joint_action } => assert_eq!(
                joint_action,
                vec![
                    None,
                    Some(Action::Straight),
                    Some(Action::Straight),
                    Some(Action::Straight),
                    Some(Action::Straight)
                ]
            ),
            TreeDecision::Traverse { .. } => panic!("expected forwarded Expand"),
        }
    }

    #[test]
    fn initializes_both_policies() {
        let mut policy = policy(81);
        policy.initialize(&state(5), 3);
        assert_eq!(policy.unrestricted_policy.initialized, vec![(5, 3)]);
        assert_eq!(policy.restricted_policy.initialized, vec![(5, 3)]);
    }

    #[test]
    fn forwards_observations_to_both_policies() {
        let mut policy = policy(81);
        policy.initialize(&state(4), 0);
        let action = vec![Some(Action::Left); 4];
        let rewards = vec![1.0, 0.5, 0.5, 0.0];
        policy.observe_root(&action, &rewards);
        policy.observe_root(&action, &rewards);
        let expected = vec![(action, rewards); 2];
        assert_eq!(policy.unrestricted_policy.observations, expected);
        assert_eq!(policy.restricted_policy.observations, expected);
    }
}
