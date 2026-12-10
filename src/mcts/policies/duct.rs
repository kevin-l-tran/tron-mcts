use rand::rngs::ChaCha8Rng;

use crate::{
    engine::state::GameState,
    mcts::{
        node::{JointAction, NodeId, SearchTree},
        policies::interface::{TreeDecision, TreePolicy},
        selection::{DecoupledUcb, SelectionPolicy},
    },
};

#[derive(Clone, Copy, Debug)]
pub struct DuctTreePolicy {
    pub selection: DecoupledUcb,
}

impl TreePolicy for DuctTreePolicy {
    fn initialize(&mut self, _root_state: &GameState, _player_id: usize) {
        // ordinary proposal is stateless so this does nothing
        return;
    }

    fn choose(
        &mut self,
        tree: &SearchTree,
        node_id: NodeId,
        _current_state: &GameState,
        rng: &mut ChaCha8Rng,
    ) -> TreeDecision {
        let node = &&tree.nodes[node_id as usize];
        let action_stats = &node.action_stats;
        let outgoing_edges = &node.outgoing_edges;
        let preferences = self.selection.get_preferences(action_stats, node.visits);

        let joint_action = self.selection.select_joint_action(&preferences, rng);

        let existing_edge_id = outgoing_edges
            .iter()
            .copied()
            .find(|&edge_id| tree.edges[edge_id as usize].action == *joint_action);

        match existing_edge_id {
            Some(edge_id) => TreeDecision::Traverse { edge_id },
            None => TreeDecision::Expand { joint_action },
        }
    }

    fn observe_root(&mut self, _joint_action: &JointAction, _reward_vector: &[f64]) {
        // ordinary proposal is stateless so this does nothing
        return;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        action::{Action, Direction},
        grid::Grid,
        state::{GameState, Spawn},
    };
    use crate::mcts::node::{ActionStats, EdgeId, SearchEdge, SearchNode};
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

    fn policy() -> DuctTreePolicy {
        DuctTreePolicy {
            selection: DecoupledUcb::default(),
        }
    }

    #[test]
    fn expands_independently_preferred_joint_action() {
        let state = state(3);
        let mut tree = tree(&state);
        let expected = vec![
            Some(Action::Left),
            Some(Action::Straight),
            Some(Action::Right),
        ];
        prefer(&mut tree.nodes[0], &expected);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        assert_expand(policy().choose(&tree, 0, &state, &mut rng), &expected);
        assert!(tree.edges.is_empty());
    }

    #[test]
    fn traverses_matching_edge_not_first_edge() {
        let state = state(3);
        let mut tree = tree(&state);
        let expected = vec![
            Some(Action::Left),
            Some(Action::Straight),
            Some(Action::Right),
        ];
        prefer(&mut tree.nodes[0], &expected);
        add_edge(&mut tree, 0, &state, vec![Some(Action::Straight); 3]);
        let edge = add_edge(&mut tree, 0, &state, expected);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        assert_traverse(policy().choose(&tree, 0, &state, &mut rng), edge);
    }

    #[test]
    fn expands_missing_action_even_when_other_children_exist() {
        let state = state(5);
        let mut tree = tree(&state);
        let expected = vec![Some(Action::Right); 5];
        prefer(&mut tree.nodes[0], &expected);
        for action in [Action::Straight, Action::Left] {
            add_edge(&mut tree, 0, &state, vec![Some(action); 5]);
        }
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        assert_expand(policy().choose(&tree, 0, &state, &mut rng), &expected);
    }

    #[test]
    fn selects_from_current_node_and_preserves_eliminated_players() {
        let root_state = state(4);
        let mut tree = tree(&root_state);
        let action = vec![Some(Action::Straight); 4];
        let edge = add_edge(&mut tree, 0, &root_state, action.clone());
        let child = tree.edges[edge as usize].child;
        let mut state = root_state.clone();
        state.step(&action).unwrap();
        assert_eq!(state.alive_count, 3);
        let expected = vec![
            None,
            Some(Action::Left),
            Some(Action::Right),
            Some(Action::Straight),
        ];
        prefer(&mut tree.nodes[child as usize], &expected);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        assert_expand(policy().choose(&tree, child, &state, &mut rng), &expected);
    }

    #[test]
    fn prioritizes_unvisited_actions() {
        let state = state(2);
        let mut tree = tree(&state);
        let expected = vec![Some(Action::Right), Some(Action::Left)];
        tree.nodes[0].visits = 21;
        for (stats, action) in tree.nodes[0].action_stats.iter_mut().zip(&expected) {
            let stats = stats.as_mut().unwrap();
            for (i, stat) in stats.iter_mut().enumerate() {
                *stat = if i == action.unwrap().value_index() {
                    ActionStats::new(0, 0.0, 0.0)
                } else {
                    ActionStats::new(10, 10.0, 10.0)
                };
            }
        }
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        assert_expand(policy().choose(&tree, 0, &state, &mut rng), &expected);
    }
}
