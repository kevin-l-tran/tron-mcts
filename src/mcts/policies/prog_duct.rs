use rand::rngs::ChaCha8Rng;

use crate::{
    engine::state::GameState,
    mcts::{
        node::{JointAction, NodeId, SearchTree},
        policies::interface::{TreeDecision, TreePolicy},
        proposals::interface::JointActionProposal,
        selection::{DecoupledUcb, SelectionPolicy},
        widening::{ProgressiveWidening, WideningPolicy},
    },
};

const MAX_PROPOSAL_ATTEMPTS: usize = 10;

#[derive(Clone, Copy, Debug)]
pub struct ProgressiveDuctTreePolicy<P> {
    pub selection: DecoupledUcb,
    pub widening: ProgressiveWidening,
    pub proposal: P,
}

impl<P: JointActionProposal> TreePolicy for ProgressiveDuctTreePolicy<P> {
    fn initialize(&mut self, root_state: &GameState, player_id: usize) {
        self.proposal.initialize(root_state, player_id);
    }

    fn choose(
        &mut self,
        tree: &SearchTree,
        node_id: NodeId,
        current_state: &GameState,
        rng: &mut ChaCha8Rng,
    ) -> TreeDecision {
        let node = &tree.nodes[node_id as usize];
        let action_stats = &node.action_stats;
        let outgoing_edges = &node.outgoing_edges;
        let preferences = self.selection.get_preferences(action_stats, node.visits);
        let possible_joint_actions = 3usize.pow(
            current_state
                .alive_count
                .try_into()
                .expect("num players should be less than u8::MAX"),
        );

        if self
            .widening
            .can_expand(node.visits, outgoing_edges.len(), possible_joint_actions)
        {
            for _ in 0..MAX_PROPOSAL_ATTEMPTS {
                let joint_action =
                    self.proposal
                        .propose(tree, node_id, current_state, &preferences, rng);

                let existing_edge_id = outgoing_edges
                    .iter()
                    .copied()
                    .find(|&edge_id| tree.edges[edge_id as usize].action == *joint_action);

                if existing_edge_id.is_none() {
                    return TreeDecision::Expand { joint_action };
                }
            }
        }

        // if expansion is unavailable or retries failed, revisit existing child
        assert!(
            !outgoing_edges.is_empty(),
            "a nonterminal progressively widened node must permit expansion or have an existing child"
        );

        let expanded_actions = outgoing_edges
            .iter()
            .map(|&edge_id| &tree.edges[edge_id as usize].action)
            .collect::<Vec<_>>();

        let selected_index =
            self.selection
                .select_existing_child(&preferences, &expanded_actions, rng);

        TreeDecision::Traverse {
            edge_id: outgoing_edges[selected_index],
        }
    }

    fn observe_root(&mut self, joint_action: &JointAction, reward_vector: &[f64]) {
        self.proposal.observe(joint_action, reward_vector);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcts::node::{ActionStats, EdgeId, SearchEdge, SearchNode};
    use crate::{
        engine::{
            action::{Action, Direction},
            grid::Grid,
            state::{GameState, Spawn},
        },
        mcts::{
            policies::ordinary::OrdinaryDuctTreePolicy,
            proposals::ordinary::OrdinaryJointActionProposal,
        },
    };
    use rand::SeedableRng;
    use std::sync::Arc;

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

    fn node(state: &GameState, parent_edge: Option<EdgeId>) -> SearchNode {
        let action_stats = state
            .players
            .iter()
            .map(|player| {
                if player.eliminated_at.is_some() {
                    None
                } else {
                    Some(std::array::from_fn(|_| ActionStats::new(0, 0.0, 0.0)))
                }
            })
            .collect();
        SearchNode {
            visits: 0,
            action_stats,
            outgoing_edges: vec![],
            parent_edge,
        }
    }

    fn tree(state: &GameState) -> SearchTree {
        SearchTree {
            root: 0,
            nodes: vec![node(state, None)],
            edges: vec![],
        }
    }

    fn add_edge(
        tree: &mut SearchTree,
        parent: NodeId,
        state: &GameState,
        action: JointAction,
    ) -> EdgeId {
        let edge_id = tree.edges.len() as EdgeId;
        let child = tree.nodes.len() as NodeId;
        let mut successor = state.clone();
        successor.step(&action).unwrap();
        tree.nodes.push(node(&successor, Some(edge_id)));
        tree.edges.push(SearchEdge { action, child });
        tree.nodes[parent as usize].outgoing_edges.push(edge_id);
        edge_id
    }

    // Give every living player exactly one uniquely preferred action.
    fn prefer(node: &mut SearchNode, actions: &JointAction) {
        node.visits = 30;
        for (stats, action) in node.action_stats.iter_mut().zip(actions) {
            if let (Some(stats), Some(action)) = (stats, action) {
                for (i, stat) in stats.iter_mut().enumerate() {
                    let reward = if i == action.value_index() { 10.0 } else { 0.0 };
                    *stat = ActionStats::new(10, reward, reward);
                }
            }
        }
    }

    fn assert_expand(decision: TreeDecision, expected: &JointAction) {
        match decision {
            TreeDecision::Expand { joint_action } => assert_eq!(&joint_action, expected),
            TreeDecision::Traverse { .. } => panic!("expected Expand"),
        }
    }

    fn assert_traverse(decision: TreeDecision, expected: EdgeId) {
        match decision {
            TreeDecision::Traverse { edge_id } => assert_eq!(edge_id, expected),
            TreeDecision::Expand { .. } => panic!("expected Traverse"),
        }
    }

    use rand::RngExt;

    fn policy(epsilon: f64, uniform: f64, coefficient: f64) -> OrdinaryDuctTreePolicy {
        OrdinaryDuctTreePolicy {
            selection: DecoupledUcb { epsilon },
            widening: ProgressiveWidening {
                widening_coeff: coefficient,
                widening_exp: 0.5,
            },
            proposal: OrdinaryJointActionProposal {
                uniform_exploration_prob: uniform,
            },
        }
    }

    #[test]
    fn expands_empty_node() {
        let state = state(5);
        let tree = tree(&state);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        match policy(0.1, 0.1, 2.0).choose(&tree, 0, &state, &mut rng) {
            TreeDecision::Expand { joint_action } => {
                assert_eq!(joint_action.len(), 5);
                assert!(joint_action.iter().all(Option::is_some));
            }
            TreeDecision::Traverse { .. } => panic!("expected Expand"),
        }
        assert!(tree.edges.is_empty());
    }

    #[test]
    fn expands_new_action_below_cap() {
        let state = state(5);
        let mut tree = tree(&state);
        let expected = vec![Some(Action::Right); 5];
        prefer(&mut tree.nodes[0], &expected);
        add_edge(&mut tree, 0, &state, vec![Some(Action::Straight); 5]);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        assert_expand(
            policy(0.0, 0.0, 2.0).choose(&tree, 0, &state, &mut rng),
            &expected,
        );
    }

    #[test]
    fn retries_duplicate_then_expands_new_action() {
        let state = state(5);
        let mut tree = tree(&state);
        tree.nodes[0].visits = 1;
        let mut policy = policy(0.1, 1.0, 2.0);
        let preferences = policy
            .selection
            .get_preferences(&tree.nodes[0].action_stats, 1);
        // Find a seed whose first two uniform proposals differ. No dependence on
        // the exact joint actions generated by a particular rand version.
        let (seed, first, second) = (0..100u64)
            .find_map(|seed| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let first = policy
                    .proposal
                    .propose(&tree, 0, &state, &preferences, &mut rng);
                let second = policy
                    .proposal
                    .propose(&tree, 0, &state, &preferences, &mut rng);
                (first != second).then_some((seed, first, second))
            })
            .expect("expected two distinct proposals");
        add_edge(&mut tree, 0, &state, first);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        assert_expand(policy.choose(&tree, 0, &state, &mut rng), &second);
    }

    #[test]
    fn traverses_existing_edge_at_cap_without_proposing() {
        let root_state = state(6);
        let mut tree = tree(&root_state);
        let action = vec![Some(Action::Straight); 6];
        let root_edge = add_edge(&mut tree, 0, &root_state, action.clone());
        let child = tree.edges[root_edge as usize].child;
        let mut state = root_state.clone();
        state.step(&action).unwrap();
        assert_eq!(state.alive_count, 5);
        let expected = vec![
            None,
            Some(Action::Right),
            Some(Action::Left),
            Some(Action::Straight),
            Some(Action::Right),
            Some(Action::Left),
        ];
        prefer(&mut tree.nodes[child as usize], &expected);
        let other = vec![
            None,
            Some(Action::Left),
            Some(Action::Left),
            Some(Action::Straight),
            Some(Action::Right),
            Some(Action::Left),
        ];
        // At 30 visits, coefficient 0.2 yields a cap of 2.
        let other_id = add_edge(&mut tree, child, &state, other);
        let expected_id = add_edge(&mut tree, child, &state, expected);
        assert_ne!(other_id, expected_id);
        assert_ne!(expected_id, 1); // selected index is 1, not this edge ID
        let mut policy = policy(0.0, 1.0, 0.2);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut expected_rng = ChaCha8Rng::seed_from_u64(42);
        let n = &tree.nodes[child as usize];
        let preferences = policy.selection.get_preferences(&n.action_stats, n.visits);
        let actions = n
            .outgoing_edges
            .iter()
            .map(|&id| &tree.edges[id as usize].action)
            .collect::<Vec<_>>();
        assert_eq!(
            policy
                .selection
                .select_existing_child(&preferences, &actions, &mut expected_rng),
            1
        );
        assert_traverse(policy.choose(&tree, child, &state, &mut rng), expected_id);
        assert_eq!(rng.random::<u64>(), expected_rng.random::<u64>());
    }

    #[test]
    fn falls_back_after_exactly_max_duplicate_attempts() {
        let state = state(5);
        let mut tree = tree(&state);
        let preferred = vec![Some(Action::Right); 5];
        prefer(&mut tree.nodes[0], &preferred);
        let edge = add_edge(&mut tree, 0, &state, preferred.clone());
        let mut policy = policy(0.0, 0.0, 2.0);
        assert!(policy.widening.can_expand(30, 1, 243));
        let preferences = policy
            .selection
            .get_preferences(&tree.nodes[0].action_stats, 30);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut expected_rng = ChaCha8Rng::seed_from_u64(42);
        // With epsilon = uniform = 0, every proposal is the existing child.
        for _ in 0..MAX_PROPOSAL_ATTEMPTS {
            assert_eq!(
                policy
                    .proposal
                    .propose(&tree, 0, &state, &preferences, &mut expected_rng),
                preferred
            );
        }
        policy
            .selection
            .select_existing_child(&preferences, &[&preferred], &mut expected_rng);
        assert_traverse(policy.choose(&tree, 0, &state, &mut rng), edge);
        assert_eq!(rng.random::<u64>(), expected_rng.random::<u64>());
        assert_eq!(tree.edges.len(), 1);
    }

    #[test]
    fn preserves_dead_player_slots_in_new_proposals() {
        let mut state = state(6);
        state.step(&vec![Some(Action::Straight); 6]).unwrap();
        assert_eq!(state.alive_count, 5);
        let tree = tree(&state);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        match policy(0.1, 0.1, 2.0).choose(&tree, 0, &state, &mut rng) {
            TreeDecision::Expand { joint_action } => {
                assert_eq!(joint_action.len(), 6);
                assert_eq!(joint_action[0], None);
                assert!(joint_action[1..].iter().all(Option::is_some));
            }
            TreeDecision::Traverse { .. } => panic!("expected Expand"),
        }
    }
}
