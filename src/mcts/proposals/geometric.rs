use std::collections::HashSet;

use rand::{RngExt, rngs::ChaCha8Rng};

use crate::{
    algorithms::bfs::bfs_nearest_opponents,
    engine::{action::Action, state::GameState},
    mcts::{
        node::{JointAction, NodeId, SearchTree},
        proposals::{interface::JointActionProposal, ordinary::OrdinaryJointActionProposal},
        selection::Preferences,
    },
};

#[derive(Clone, Copy, Debug)]
pub struct GeometricJointActionProposal {
    pub ordinary: OrdinaryJointActionProposal,
    pub neighbor_count: usize,
    pub guidance_probability: f64,
    player_id: usize,
}

impl Default for GeometricJointActionProposal {
    fn default() -> Self {
        Self {
            ordinary: OrdinaryJointActionProposal::default(),
            neighbor_count: 2,
            guidance_probability: 0.5,
            player_id: 0,
        }
    }
}

impl JointActionProposal for GeometricJointActionProposal {
    fn initialize(&mut self, root_state: &GameState, player_id: usize) {
        self.player_id = player_id;
        self.ordinary.initialize(root_state, player_id);
    }

    fn propose(
        &mut self,
        tree: &SearchTree,
        node_id: NodeId,
        current_state: &GameState,
        preferences: &Preferences,
        rng: &mut ChaCha8Rng,
    ) -> JointAction {
        let mut joint = self
            .ordinary
            .propose(tree, node_id, current_state, preferences, rng);

        if rng.random_range(0.0..=1.0) < self.guidance_probability {
            self.prioritize_unexplored(tree, node_id, current_state, preferences, &mut joint, rng);
        }

        joint
    }

    fn observe(&mut self, _joint_action: &JointAction, _reward_vector: &[f64]) {
        return;
    }
}

/// Encode the actions of the selected opponents as a base-3 signature.
fn signature(joint_action: &JointAction, player_ids: &[usize]) -> usize {
    player_ids.iter().fold(0, |code, &id| {
        code * 3
            + joint_action[id]
                .expect("expected a living player's action")
                .value_index()
    })
}

impl GeometricJointActionProposal {
    /// Prioritize unexplored opponent combinations for the sampled own action.
    fn prioritize_unexplored(
        &self,
        tree: &SearchTree,
        node_id: NodeId,
        state: &GameState,
        preferences: &Preferences,
        joint: &mut JointAction,
        rng: &mut ChaCha8Rng,
    ) {
        let Some(own_action) = joint[self.player_id] else {
            return;
        };

        let opponents = bfs_nearest_opponents(state, self.player_id, self.neighbor_count);
        if opponents.is_empty() {
            return;
        }

        // each opponent has 3 actions; encode each joint action as a base 3 integer,
        // where each digit represents the corresponding opponent's action index
        let Some(total) = 3usize.checked_pow(opponents.len() as u32) else {
            return;
        };

        // get all previously expanded combos based on the player's sampled action
        let explored: HashSet<_> = tree.nodes[node_id as usize]
            .outgoing_edges
            .iter()
            .map(|&id| &tree.edges[id as usize].action)
            .filter(|action| action[self.player_id] == Some(own_action))
            .map(|action| signature(action, &opponents))
            .collect();

        // if every combo has been explored, don't change anything and return
        if explored.len() == total {
            return;
        }

        // build cumulative probability distribution over unexplored opponent actions
        // using UCB preferences
        let mut candidates = Vec::new();
        let mut total_weight = 0.0;

        for code in 0..total {
            if explored.contains(&code) {
                continue;
            }

            let mut weight = 1.0;
            let mut remaining = code;

            // decode the base-3 encoded joint action;
            // the probability of selecting a given joint action is the product of
            // each action's probability
            for &id in opponents.iter().rev() {
                let preference = preferences[id]
                    .as_ref()
                    .expect("expected a living opponent's preferences");

                weight *= preference.probabilities[remaining % 3];
                remaining /= 3;
            }

            total_weight += weight;
            candidates.push((code, total_weight));
        }

        // sample an unexplored joint action
        let mut code = if total_weight > 0.0 {
            let sample = rng.random_range(0.0..total_weight);
            candidates
                .iter()
                .find(|&&(_, cumulative)| sample < cumulative)
                .expect("expected positive-weight candidate")
                .0
        } else {
            // sample uniformly if every unexplored combo has 0 weight
            candidates[rng.random_range(0..candidates.len())].0
        };

        // update opponent joint actions
        for &id in opponents.iter().rev() {
            joint[id] = Some(Action::VALUES[code % 3]);
            code /= 3;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::{action::Direction, grid::Grid, state::Spawn},
        mcts::selection::PlayerPreferences,
    };
    use rand::SeedableRng;
    use std::sync::Arc;

    fn state() -> GameState {
        GameState::new(
            Arc::new(Grid::filled(10, 8, false)),
            vec![
                Spawn {
                    x: 2,
                    y: 2,
                    direction: Direction::East,
                },
                Spawn {
                    x: 4,
                    y: 2,
                    direction: Direction::West,
                },
                Spawn {
                    x: 2,
                    y: 4,
                    direction: Direction::North,
                },
                Spawn {
                    x: 8,
                    y: 5,
                    direction: Direction::South,
                },
            ],
        )
        .unwrap()
    }

    fn preferences(probabilities: [[f64; 3]; 4]) -> Preferences {
        probabilities
            .into_iter()
            .map(|probabilities| {
                Some(PlayerPreferences {
                    ucb_scores: [0.0; 3],
                    probabilities,
                })
            })
            .collect()
    }

    fn add_child(tree: &mut SearchTree, node: NodeId, state: &GameState, joint: &JointAction) {
        let mut next = state.clone();
        next.step(joint).unwrap();
        tree.add_child(node, joint, &next);
    }

    #[test]
    fn covers_every_opponent_combination_for_each_own_action_then_falls_back() {
        let state = state();
        let mut tree = SearchTree::new(&state);
        let root = tree.root;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let proposal = GeometricJointActionProposal::default();
        let preferences = preferences([[1.0 / 3.0; 3]; 4]);

        for own_action in Action::VALUES {
            let mut ordinary = vec![Some(Action::Left); 4];
            ordinary[0] = Some(own_action);
            let mut seen = HashSet::new();

            for _ in 0..9 {
                let mut joint = ordinary.clone();
                proposal.prioritize_unexplored(
                    &tree,
                    root,
                    &state,
                    &preferences,
                    &mut joint,
                    &mut rng,
                );
                assert_eq!(joint[0], ordinary[0]);
                assert_eq!(joint[3], ordinary[3]);
                assert!(seen.insert(signature(&joint, &[1, 2])));
                add_child(&mut tree, root, &state, &joint);
            }

            let mut joint = ordinary.clone();
            proposal.prioritize_unexplored(&tree, root, &state, &preferences, &mut joint, &mut rng);
            assert_eq!(joint, ordinary);
        }
    }

    #[test]
    fn remote_variations_do_not_create_new_local_combinations() {
        let state = state();
        let mut tree = SearchTree::new(&state);
        let root = tree.root;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let proposal = GeometricJointActionProposal::default();
        let preferences = preferences([[1.0 / 3.0; 3]; 4]);

        for remote in Action::VALUES {
            let mut joint = vec![Some(Action::Straight); 4];
            joint[3] = Some(remote);
            add_child(&mut tree, root, &state, &joint);
        }

        let ordinary = vec![Some(Action::Straight); 4];
        let explored = signature(&ordinary, &[1, 2]);
        for _ in 0..100 {
            let mut joint = ordinary.clone();
            proposal.prioritize_unexplored(&tree, root, &state, &preferences, &mut joint, &mut rng);
            assert_eq!(joint[0], ordinary[0]);
            assert_eq!(joint[3], ordinary[3]);
            assert_ne!(signature(&joint, &[1, 2]), explored);
        }
    }

    #[test]
    fn samples_unexplored_combinations_by_product_of_opponent_preferences() {
        let state = state();
        let mut tree = SearchTree::new(&state);
        let root = tree.root;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let proposal = GeometricJointActionProposal::default();
        let preferences = preferences([
            [1.0 / 3.0; 3],
            [0.75, 0.25, 0.0],
            [0.80, 0.20, 0.0],
            [1.0 / 3.0; 3],
        ]);
        let ordinary = vec![Some(Action::VALUES[0]); 4];
        add_child(&mut tree, root, &state, &ordinary);

        let mut counts = [0usize; 9];
        let samples = 4_000;

        for _ in 0..samples {
            let mut joint = ordinary.clone();
            proposal.prioritize_unexplored(&tree, root, &state, &preferences, &mut joint, &mut rng);
            assert_eq!(joint[0], ordinary[0]);
            assert_eq!(joint[3], ordinary[3]);
            counts[signature(&joint, &[1, 2])] += 1;
        }

        // The (0, 0) combination is explored. Remaining positive weights
        // are 0.15, 0.20, and 0.05, respectively.
        let expected = [0.0, 0.375, 0.0, 0.5, 0.125, 0.0, 0.0, 0.0, 0.0];
        for (count, expected) in counts.into_iter().zip(expected) {
            if expected == 0.0 {
                assert_eq!(count, 0);
            } else {
                let observed = count as f64 / samples as f64;
                assert!((observed - expected).abs() < 0.035);
            }
        }
    }

    #[test]
    fn falls_back_to_uniform_when_all_unexplored_weights_are_zero() {
        let state = state();
        let mut tree = SearchTree::new(&state);
        let root = tree.root;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let proposal = GeometricJointActionProposal::default();
        let preferences = preferences([[1.0, 0.0, 0.0]; 4]);
        let ordinary = vec![Some(Action::VALUES[0]); 4];
        add_child(&mut tree, root, &state, &ordinary);

        let mut counts = [0usize; 9];
        let samples = 4_000;
        for _ in 0..samples {
            let mut joint = ordinary.clone();
            proposal.prioritize_unexplored(&tree, root, &state, &preferences, &mut joint, &mut rng);
            counts[signature(&joint, &[1, 2])] += 1;
        }

        assert_eq!(counts[0], 0);
        for count in &counts[1..] {
            assert!((*count as f64 / samples as f64 - 1.0 / 8.0).abs() < 0.025);
        }
    }

    #[test]
    fn guidance_probability_controls_when_local_actions_are_overridden() {
        let state = state();
        let mut tree = SearchTree::new(&state);
        let root = tree.root;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let preferences = preferences([[1.0, 0.0, 0.0]; 4]);
        let ordinary = vec![Some(Action::VALUES[0]); 4];
        add_child(&mut tree, root, &state, &ordinary);

        for probability in [0.0, 0.5, 1.0] {
            let mut proposal = GeometricJointActionProposal {
                ordinary: OrdinaryJointActionProposal {
                    uniform_exploration_prob: 0.0,
                },
                guidance_probability: probability,
                ..GeometricJointActionProposal::default()
            };
            let samples = 2_000;
            let mut guided = 0;

            for _ in 0..samples {
                let joint = proposal.propose(&tree, root, &state, &preferences, &mut rng);
                assert_eq!(joint[0], ordinary[0]);
                assert_eq!(joint[3], ordinary[3]);
                if joint != ordinary {
                    guided += 1;
                }
            }

            if probability == 0.0 {
                assert_eq!(guided, 0);
            } else if probability == 1.0 {
                assert_eq!(guided, samples);
            } else {
                assert!((guided as f64 / samples as f64 - probability).abs() < 0.05);
            }
        }
    }

    #[test]
    fn guides_descendant_nodes() {
        let state = GameState::new(
            Arc::new(Grid::filled(10, 8, false)),
            vec![
                Spawn {
                    x: 1,
                    y: 2,
                    direction: Direction::East,
                },
                Spawn {
                    x: 5,
                    y: 2,
                    direction: Direction::West,
                },
                Spawn {
                    x: 8,
                    y: 4,
                    direction: Direction::South,
                },
                Spawn {
                    x: 8,
                    y: 6,
                    direction: Direction::West,
                },
            ],
        )
        .unwrap();
        let mut tree = SearchTree::new(&state);
        let root = tree.root;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut joint = vec![Some(Action::Straight); 4];
        let ordinary = joint.clone();
        let mut next = state.clone();
        next.step(&joint).unwrap();
        let (child, _) = tree.add_child(root, &joint, &next);
        assert_eq!(bfs_nearest_opponents(&next, 0, 1), vec![1]);
        let mut successor = next.clone();
        successor.step(&joint).unwrap();
        tree.add_child(child, &joint, &successor);
        let proposal = GeometricJointActionProposal {
            neighbor_count: 1,
            ..GeometricJointActionProposal::default()
        };
        let preferences = preferences([[1.0 / 3.0; 3]; 4]);
        proposal.prioritize_unexplored(&tree, child, &next, &preferences, &mut joint, &mut rng);
        assert_eq!(joint[0], ordinary[0]);
        assert_ne!(joint[1], ordinary[1]);
        assert_eq!(joint[2..], ordinary[2..]);
    }
}
