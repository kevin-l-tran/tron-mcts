use rand::{RngExt, rngs::ChaCha8Rng, seq::IndexedRandom};

use crate::{
    engine::{action::Action, state::GameState},
    mcts::{
        node::{JointAction, NodeId, SearchTree},
        proposals::interface::JointActionProposal,
        selection::Preferences,
    },
};

#[derive(Clone, Copy, Debug)]
pub struct OrdinaryJointActionProposal {
    pub uniform_exploration_prob: f64,
}

impl OrdinaryJointActionProposal {
    pub fn default() -> OrdinaryJointActionProposal {
        OrdinaryJointActionProposal {
            uniform_exploration_prob: 0.1,
        }
    }
}

impl JointActionProposal for OrdinaryJointActionProposal {
    fn initialize(&mut self, _root_state: &GameState, _player_idd: usize) {
        return;
    }

    fn propose(
        &mut self,
        _tree: &SearchTree,
        _node_id: NodeId,
        _current_state: &GameState,
        preferences: &Preferences,
        rng: &mut ChaCha8Rng,
    ) -> JointAction {
        let mut select_uniformly = false;

        // use uniform selection to rarely select unlikely joint actions
        if rng.random_range(0.0..=1.0) < self.uniform_exploration_prob {
            select_uniformly = true;
        }

        let mut joint_actions = Vec::with_capacity(preferences.len());

        for preference in preferences {
            // push None for dead players
            let Some(preference) = preference else {
                joint_actions.push(None);
                continue;
            };

            let mut action = None;

            // randomly choose a joint action if selecting uniformly
            if select_uniformly {
                action = Some(Action::VALUES.choose(rng).unwrap().clone());
            // else sample from the player's action probability distribution
            } else {
                let mut probabilities = preference.probabilities.clone();

                // process probabilities to make it suitable for random selection
                probabilities[1] += probabilities[0];
                probabilities[2] += probabilities[1];

                let random_value = rng.random_range(0.0..=1.0);

                for (id, threshold) in probabilities.iter().enumerate() {
                    if random_value <= *threshold {
                        action = Some(Action::VALUES[id]);
                        break;
                    }
                }
            }

            // probabilities[2] should be 1.0, so an action should always be selected
            assert!(action.is_some(), "an action should have been selected");

            joint_actions.push(action);
        }

        joint_actions
    }

    fn observe(&mut self, _joint_action: &JointAction, _reward_vectorr: &[f64]) {
        return;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{action::Direction, grid::Grid, state::Spawn};
    use crate::mcts::selection::PlayerPreferences;
    use rand::SeedableRng;
    use std::sync::Arc;

    fn fixture(n: usize) -> (GameState, SearchTree) {
        let spawns = (0..n)
            .map(|i| Spawn {
                x: 2 * i + 1,
                y: 1,
                direction: Direction::East,
            })
            .collect();
        let state = GameState::new(Arc::new(Grid::filled(2 * n + 2, 4, false)), spawns).unwrap();
        let tree = SearchTree::new(&state);
        (state, tree)
    }

    fn prefs(probabilities: [f64; 3]) -> Option<PlayerPreferences> {
        Some(PlayerPreferences {
            ucb_scores: [0.0; 3],
            probabilities,
        })
    }

    mod propose {
        use super::*;

        #[test]
        fn preserves_eliminated_players() {
            let mut proposal = OrdinaryJointActionProposal {
                uniform_exploration_prob: 0.0,
            };

            let mut rng = ChaCha8Rng::seed_from_u64(42);

            let preferences = vec![prefs([1.0, 0.0, 0.0]), None, prefs([0.0, 1.0, 0.0]), None];
            let (state, tree) = fixture(preferences.len());

            let result = proposal.propose(&tree, tree.root, &state, &preferences, &mut rng);

            assert_eq!(
                result,
                vec![Some(Action::VALUES[0]), None, Some(Action::VALUES[1]), None,]
            );
        }

        #[test]
        fn selects_actions_with_probability_one() {
            let mut proposal = OrdinaryJointActionProposal {
                uniform_exploration_prob: 0.0,
            };

            let mut rng = ChaCha8Rng::seed_from_u64(42);

            let preferences = vec![
                prefs([1.0, 0.0, 0.0]),
                prefs([0.0, 1.0, 0.0]),
                prefs([0.0, 0.0, 1.0]),
            ];
            let (state, tree) = fixture(preferences.len());

            for _ in 0..100 {
                assert_eq!(
                    proposal.propose(&tree, tree.root, &state, &preferences, &mut rng),
                    vec![
                        Some(Action::VALUES[0]),
                        Some(Action::VALUES[1]),
                        Some(Action::VALUES[2]),
                    ]
                );
            }
        }

        #[test]
        fn samples_according_to_preferences() {
            let mut proposal = OrdinaryJointActionProposal {
                uniform_exploration_prob: 0.0,
            };

            let mut rng = ChaCha8Rng::seed_from_u64(42);

            let expected = [0.6, 0.3, 0.1];
            let preferences = vec![prefs(expected)];
            let (state, tree) = fixture(preferences.len());

            let mut counts = [0usize; 3];
            let samples = 10_000;

            for _ in 0..samples {
                let result = proposal.propose(&tree, tree.root, &state, &preferences, &mut rng);
                let index = result[0].unwrap().value_index();

                counts[index] += 1;
            }

            for i in 0..3 {
                let observed = counts[i] as f64 / samples as f64;

                assert!(
                    (observed - expected[i]).abs() < 0.03,
                    "index {i}: expected {}, got {observed}",
                    expected[i]
                );
            }
        }

        #[test]
        fn uniform_exploration_ignores_preferences() {
            let mut proposal = OrdinaryJointActionProposal {
                uniform_exploration_prob: 1.0,
            };

            let mut rng = ChaCha8Rng::seed_from_u64(42);

            let preferences = vec![prefs([1.0, 0.0, 0.0])];
            let (state, tree) = fixture(preferences.len());

            let mut counts = [0usize; 3];
            let samples = 10_000;

            for _ in 0..samples {
                let result = proposal.propose(&tree, tree.root, &state, &preferences, &mut rng);
                let index = result[0].unwrap().value_index();

                counts[index] += 1;
            }

            for count in counts {
                let observed = count as f64 / samples as f64;

                assert!((observed - 1.0 / 3.0).abs() < 0.03);
            }
        }

        #[test]
        fn mixes_uniform_and_preference_sampling() {
            let mut proposal = OrdinaryJointActionProposal {
                uniform_exploration_prob: 0.3,
            };

            let mut rng = ChaCha8Rng::seed_from_u64(42);

            let preferences = vec![prefs([1.0, 0.0, 0.0])];
            let (state, tree) = fixture(preferences.len());

            let expected = [0.8, 0.1, 0.1];
            let mut counts = [0usize; 3];
            let samples = 10_000;

            for _ in 0..samples {
                let result = proposal.propose(&tree, tree.root, &state, &preferences, &mut rng);
                let index = result[0].unwrap().value_index();

                counts[index] += 1;
            }

            for i in 0..3 {
                let observed = counts[i] as f64 / samples as f64;

                assert!(
                    (observed - expected[i]).abs() < 0.03,
                    "index {i}: expected {}, got {observed}",
                    expected[i]
                );
            }
        }

        #[test]
        fn uniform_exploration_is_decided_per_joint_action() {
            let mut proposal = OrdinaryJointActionProposal {
                uniform_exploration_prob: 0.3,
            };

            let mut rng = ChaCha8Rng::seed_from_u64(42);

            let preferences = vec![prefs([1.0, 0.0, 0.0]), prefs([1.0, 0.0, 0.0])];
            let (state, tree) = fixture(preferences.len());

            let mut count = 0;
            let samples = 10_000;

            for _ in 0..samples {
                let result = proposal.propose(&tree, tree.root, &state, &preferences, &mut rng);

                if result[0] == Some(Action::VALUES[0]) && result[1] == Some(Action::VALUES[0]) {
                    count += 1;
                }
            }

            let observed = count as f64 / samples as f64;
            let expected = 0.7 + 0.3 / 9.0;

            assert!((observed - expected).abs() < 0.03);
        }

        #[test]
        fn proposal_is_reproducible() {
            let mut proposal1 = OrdinaryJointActionProposal {
                uniform_exploration_prob: 0.1,
            };

            let mut proposal2 = OrdinaryJointActionProposal {
                uniform_exploration_prob: 0.1,
            };

            let preferences = vec![prefs([0.6, 0.3, 0.1]), None, prefs([0.2, 0.3, 0.5])];
            let (state, tree) = fixture(preferences.len());

            let mut rng1 = ChaCha8Rng::seed_from_u64(42);
            let mut rng2 = ChaCha8Rng::seed_from_u64(42);

            for _ in 0..100 {
                assert_eq!(
                    proposal1.propose(&tree, tree.root, &state, &preferences, &mut rng1),
                    proposal2.propose(&tree, tree.root, &state, &preferences, &mut rng2)
                );
            }
        }
    }
}
