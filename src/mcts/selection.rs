use rand::{RngExt, rngs::ChaCha8Rng};

use crate::{
    engine::action::Action,
    mcts::node::{ActionStats, JointAction},
};

pub struct PlayerPreferences {
    pub ucb_scores: [f64; 3],
    pub probabilities: [f64; 3],
}

pub type Preferences = Vec<Option<PlayerPreferences>>;

pub trait SelectionPolicy {
    fn get_preferences(
        &self,
        action_stats: &[Option<[ActionStats; 3]>],
        node_visits: u32,
    ) -> Preferences;

    fn select_joint_action(&self, preferences: &Preferences, rng: &mut ChaCha8Rng) -> JointAction;

    fn select_existing_child(
        &self,
        preferences: &Preferences,
        expanded_actions: &[&JointAction],
        rng: &mut ChaCha8Rng,
    ) -> usize; // index of chosen action from expanded_actions
}

#[derive(Clone, Copy, Debug)]
pub struct DecoupledUcb {
    pub epsilon: f64,
}

impl Default for DecoupledUcb {
    fn default() -> Self {
        Self { epsilon: 0.1 }
    }
}

impl SelectionPolicy for DecoupledUcb {
    fn get_preferences(
        &self,
        action_stats: &[Option<[ActionStats; 3]>],
        node_visits: u32,
    ) -> Preferences {
        let mut preferences = Vec::with_capacity(action_stats.len());

        for action_stat in action_stats {
            let Some(action_stat) = action_stat else {
                // dead players have no action stat
                preferences.push(None);
                continue;
            };

            // UCB-1 tuned
            // https://resolver.tudelft.nl/uuid:814a4ba7-9508-410e-ba12-79de980cb67b
            let ucb_scores = action_stat.each_ref().map(|stat| {
                if stat.visits == 0 {
                    f64::INFINITY
                } else {
                    let empirical_variance = (stat.reward_squared_sum / stat.visits as f64
                        - f64::powi(stat.mean_reward(), 2))
                    .max(0.0);

                    let variance_uncertainty =
                        f64::sqrt(2.0 * f64::ln(node_visits as f64) / stat.visits as f64);

                    stat.mean_reward()
                        + f64::sqrt(
                            f64::ln(node_visits as f64)
                                * f64::min(empirical_variance + variance_uncertainty, 0.25)
                                / stat.visits as f64,
                        )
                }
            });

            let max_ucb_score = ucb_scores.into_iter().reduce(f64::max).unwrap_or(0.);
            let num_max_scores = ucb_scores.iter().filter(|s| **s >= max_ucb_score).count();

            // epsilon-greedy method
            // https://en.wikipedia.org/wiki/Multi-armed_bandit#Semi-uniform_strategies
            let mut probabilities = [self.epsilon / 3.0; 3];
            for (id, score) in ucb_scores.iter().enumerate() {
                if *score >= max_ucb_score {
                    probabilities[id] += (1.0 - self.epsilon) / num_max_scores as f64;
                }
            }

            preferences.push(Some(PlayerPreferences {
                ucb_scores,
                probabilities,
            }));
        }

        preferences
    }

    fn select_joint_action(&self, preferences: &Preferences, rng: &mut ChaCha8Rng) -> JointAction {
        let mut joint_action = Vec::with_capacity(preferences.len());

        for preference in preferences {
            let Some(preference) = preference else {
                // dead players have no preference
                joint_action.push(None);
                continue;
            };

            // 1. calculate max UCB score
            let max_ucb_score = preference
                .ucb_scores
                .into_iter()
                .reduce(f64::max)
                .unwrap_or(0.);

            let mut selected_idx = None;
            let mut tie_count = 0.0;

            // 2. use reservoir sampling to select a random index with the largest UCB score
            for (idx, score) in preference.ucb_scores.iter().enumerate() {
                if *score < max_ucb_score {
                    continue;
                } else {
                    tie_count += 1.0;

                    if selected_idx.is_none() {
                        selected_idx = Some(idx);
                    } else if rng.random_range(0.0..=1.0) < 1.0 / tie_count {
                        selected_idx = Some(idx);
                    }
                }
            }

            // 3. push the action with the corresponding selected index
            joint_action.push(Some(Action::VALUES[selected_idx.unwrap()]));
        }

        joint_action
    }

    fn select_existing_child(
        &self,
        preferences: &Preferences,
        expanded_actions: &[&JointAction],
        rng: &mut ChaCha8Rng,
    ) -> usize {
        // returns an index of expanded_actions, not the global NodeId
        // contains the product of the probabilities of each joint action in expanded actions
        let mut action_weights = Vec::with_capacity(expanded_actions.len());
        // contains the sum of all action weights
        let mut total_weight = 0.0;

        for expanded_action in expanded_actions.iter() {
            let mut action_weight = 1.0;

            for (id, action) in expanded_action.iter().enumerate() {
                let Some(action) = action else {
                    continue;
                };

                let action_idx = action.value_index();
                let probability = preferences[id]
                    .as_ref()
                    .expect("expected preference to exist")
                    .probabilities[action_idx];

                action_weight *= probability;
            }

            total_weight += action_weight;
            action_weights.push(action_weight);
        }

        // process weights to make it suitable for random selection
        for i in 1..action_weights.len() {
            action_weights[i] += action_weights[i - 1];
        }

        let random_value = rng.random_range(0.0..=total_weight);

        for (id, action_weight) in action_weights.iter().enumerate() {
            if random_value <= *action_weight {
                return id;
            }
        }

        // the last action weight should equal the total weight so an id should always be found
        panic!("no valid id found");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-10,
            "expected {expected}, got {actual}"
        );
    }

    mod decoupled_ucb {
        use super::*;

        mod get_preferences {
            use super::*;

            fn preferences(stats: [ActionStats; 3], node_visits: u32) -> PlayerPreferences {
                DecoupledUcb { epsilon: 0.1 }
                    .get_preferences(&[Some(stats)], node_visits)
                    .remove(0)
                    .unwrap()
            }

            #[test]
            fn unvisited_actions_have_infinite_scores_and_uniform_probabilities() {
                let p = preferences(
                    [
                        ActionStats::new(0, 0.0, 0.0),
                        ActionStats::new(0, 0.0, 0.0),
                        ActionStats::new(0, 0.0, 0.0),
                    ],
                    0,
                );
                assert!(p.ucb_scores.iter().all(|score| score.is_infinite()));
                for probability in p.probabilities {
                    assert_close(probability, 1.0 / 3.0);
                }
            }

            #[test]
            fn epsilon_greedy_distribution_has_a_single_winner() {
                let p = preferences(
                    [
                        ActionStats::new(10, 10.0, 10.0),
                        ActionStats::new(10, 0.0, 0.0),
                        ActionStats::new(10, 0.0, 0.0),
                    ],
                    30,
                );
                assert!(p.ucb_scores[0] > p.ucb_scores[1]);
                assert_close(p.probabilities[0], 0.9 + 0.1 / 3.0);
                assert_close(p.probabilities[1], 0.1 / 3.0);
                assert_close(p.probabilities[2], 0.1 / 3.0);
                assert_close(p.probabilities.iter().sum::<f64>(), 1.0);
            }

            #[test]
            fn epsilon_greedy_splits_exploitation_among_tied_winners() {
                let p = preferences(
                    [
                        ActionStats::new(10, 8.0, 6.4),
                        ActionStats::new(10, 8.0, 6.4),
                        ActionStats::new(10, 1.0, 0.1),
                    ],
                    30,
                );
                assert_close(p.probabilities[0], 0.9 / 2.0 + 0.1 / 3.0);
                assert_close(p.probabilities[1], 0.9 / 2.0 + 0.1 / 3.0);
                assert_close(p.probabilities[2], 0.1 / 3.0);
            }

            #[test]
            fn tuned_score_matches_variance_formula() {
                let p = preferences(
                    [
                        ActionStats::new(1000, 600.0, 400.0),
                        ActionStats::new(1000, 500.0, 250.0),
                        ActionStats::new(1000, 500.0, 250.0),
                    ],
                    3000,
                );
                let log_n = 3000.0_f64.ln();
                let variance = 0.4 - 0.6_f64.powi(2);
                let uncertainty = (2.0 * log_n / 1000.0).sqrt();
                let expected = 0.6 + (log_n / 1000.0 * (variance + uncertainty).min(0.25)).sqrt();
                assert_close(p.ucb_scores[0], expected);
            }

            #[test]
            fn tuned_bonus_is_larger_for_higher_variance_at_large_sample_counts() {
                let p = preferences(
                    [
                        ActionStats::new(1000, 500.0, 250.0),
                        ActionStats::new(1000, 500.0, 500.0),
                        ActionStats::new(1000, 500.0, 250.0),
                    ],
                    3000,
                );
                assert!(p.ucb_scores[1] > p.ucb_scores[0]);
            }

            #[test]
            fn eliminated_players_have_no_preferences() {
                let policy = DecoupledUcb::default();
                let stats = [
                    None,
                    Some([
                        ActionStats::new(0, 0.0, 0.0),
                        ActionStats::new(0, 0.0, 0.0),
                        ActionStats::new(0, 0.0, 0.0),
                    ]),
                    None,
                ];
                let p = policy.get_preferences(&stats, 0);
                assert!(p[0].is_none());
                assert!(p[1].is_some());
                assert!(p[2].is_none());
            }
        }

        mod select_joint_action {
            use rand::SeedableRng;

            use super::*;

            fn preferences(scores: [f64; 3]) -> Option<PlayerPreferences> {
                Some(PlayerPreferences {
                    ucb_scores: scores,
                    probabilities: [1.0 / 3.0; 3],
                })
            }

            #[test]
            fn selects_highest_ucb_action() {
                let selector = DecoupledUcb::default();
                let mut rng = ChaCha8Rng::seed_from_u64(42);

                let prefs = vec![preferences([0.5, 0.9, 0.7])];

                let result = selector.select_joint_action(&prefs, &mut rng);

                assert_eq!(result, vec![Some(Action::VALUES[1])]);
            }

            #[test]
            fn selects_actions_independently() {
                let selector = DecoupledUcb::default();
                let mut rng = ChaCha8Rng::seed_from_u64(42);

                let prefs = vec![
                    preferences([0.9, 0.5, 0.2]),
                    preferences([0.1, 0.8, 0.3]),
                    preferences([0.4, 0.5, 0.9]),
                ];

                let result = selector.select_joint_action(&prefs, &mut rng);

                assert_eq!(
                    result,
                    vec![
                        Some(Action::VALUES[0]),
                        Some(Action::VALUES[1]),
                        Some(Action::VALUES[2]),
                    ]
                );
            }

            #[test]
            fn preserves_dead_players() {
                let selector = DecoupledUcb::default();
                let mut rng = ChaCha8Rng::seed_from_u64(42);

                let prefs = vec![
                    preferences([0.9, 0.5, 0.2]),
                    None,
                    preferences([0.1, 0.8, 0.3]),
                ];

                let result = selector.select_joint_action(&prefs, &mut rng);

                assert_eq!(
                    result,
                    vec![Some(Action::VALUES[0]), None, Some(Action::VALUES[1]),]
                );
            }

            #[test]
            fn prioritizes_unvisited_actions() {
                let selector = DecoupledUcb::default();
                let mut rng = ChaCha8Rng::seed_from_u64(42);

                let prefs = vec![preferences([0.9, f64::INFINITY, 0.5])];

                for _ in 0..100 {
                    let result = selector.select_joint_action(&prefs, &mut rng);
                    assert_eq!(result, vec![Some(Action::VALUES[1])]);
                }
            }

            #[test]
            fn randomly_breaks_ties() {
                let selector = DecoupledUcb::default();
                let mut rng = ChaCha8Rng::seed_from_u64(42);

                let prefs = vec![preferences([1.0, 1.0, 0.5])];

                let mut counts = [0; 3];

                for _ in 0..1000 {
                    let result = selector.select_joint_action(&prefs, &mut rng);

                    let index = Action::VALUES
                        .iter()
                        .position(|action| Some(*action) == result[0])
                        .unwrap();

                    counts[index] += 1;
                }

                assert!(counts[0] > 0);
                assert!(counts[1] > 0);
                assert_eq!(counts[2], 0);
            }

            #[test]
            fn all_tied_actions_are_sampled_uniformly() {
                let selector = DecoupledUcb::default();
                let mut rng = ChaCha8Rng::seed_from_u64(42);

                let prefs = vec![preferences([f64::INFINITY, f64::INFINITY, f64::INFINITY])];

                let mut counts = [0i32; 3];

                for _ in 0..3000 {
                    let result = selector.select_joint_action(&prefs, &mut rng);

                    let index = Action::VALUES
                        .iter()
                        .position(|action| Some(*action) == result[0])
                        .unwrap();

                    counts[index] += 1;
                }

                for count in counts {
                    assert!((count - 1000).abs() < 150);
                }
            }

            #[test]
            fn selection_is_reproducible_with_same_seed() {
                let selector = DecoupledUcb::default();

                let prefs = vec![preferences([1.0, 1.0, 1.0]), preferences([0.5, 0.5, 0.1])];

                let mut rng1 = ChaCha8Rng::seed_from_u64(42);
                let mut rng2 = ChaCha8Rng::seed_from_u64(42);

                for _ in 0..100 {
                    let a = selector.select_joint_action(&prefs, &mut rng1);
                    let b = selector.select_joint_action(&prefs, &mut rng2);

                    assert_eq!(a, b);
                }
            }
        }

        pub mod select_existing_child {
            use super::*;
            use crate::engine::action::Action;
            use rand::SeedableRng;

            fn prefs(probabilities: [f64; 3]) -> Option<PlayerPreferences> {
                Some(PlayerPreferences {
                    ucb_scores: [0.0; 3],
                    probabilities,
                })
            }

            #[test]
            fn selects_only_expanded_child() {
                let selector = DecoupledUcb::default();
                let mut rng = ChaCha8Rng::seed_from_u64(42);

                let preferences = vec![prefs([1.0, 0.0, 0.0])];
                let action = vec![Some(Action::VALUES[0])];
                let expanded = vec![&action];

                for _ in 0..100 {
                    assert_eq!(
                        selector.select_existing_child(&preferences, &expanded, &mut rng),
                        0
                    );
                }
            }

            #[test]
            fn never_selects_zero_weight_child() {
                let selector = DecoupledUcb::default();
                let mut rng = ChaCha8Rng::seed_from_u64(42);

                let preferences = vec![prefs([1.0, 0.0, 0.0])];

                let actions = [vec![Some(Action::VALUES[1])], vec![Some(Action::VALUES[0])]];
                let expanded: Vec<&JointAction> = actions.iter().collect();

                for _ in 0..100 {
                    assert_eq!(
                        selector.select_existing_child(&preferences, &expanded, &mut rng),
                        1
                    );
                }
            }

            #[test]
            fn samples_according_to_product_weights() {
                let selector = DecoupledUcb::default();
                let mut rng = ChaCha8Rng::seed_from_u64(42);

                let preferences = vec![prefs([0.8, 0.2, 0.0]), prefs([0.75, 0.25, 0.0])];

                let actions = [
                    vec![Some(Action::VALUES[0]), Some(Action::VALUES[0])],
                    vec![Some(Action::VALUES[1]), Some(Action::VALUES[0])],
                    vec![Some(Action::VALUES[0]), Some(Action::VALUES[1])],
                ];
                let expanded: Vec<&JointAction> = actions.iter().collect();

                // Raw weights: 0.60, 0.15, 0.20
                let expected = [0.60 / 0.95, 0.15 / 0.95, 0.20 / 0.95];

                let mut counts = [0usize; 3];
                let samples = 10_000;

                for _ in 0..samples {
                    let index = selector.select_existing_child(&preferences, &expanded, &mut rng);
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
            fn ignores_eliminated_players() {
                let selector = DecoupledUcb::default();
                let mut rng = ChaCha8Rng::seed_from_u64(42);

                let preferences = vec![prefs([1.0, 0.0, 0.0]), None, prefs([0.0, 1.0, 0.0])];

                let action = vec![Some(Action::VALUES[0]), None, Some(Action::VALUES[1])];
                let expanded = vec![&action];

                for _ in 0..100 {
                    assert_eq!(
                        selector.select_existing_child(&preferences, &expanded, &mut rng),
                        0
                    );
                }
            }

            #[test]
            fn selection_is_reproducible() {
                let selector = DecoupledUcb::default();

                let preferences = vec![prefs([0.5, 0.3, 0.2])];

                let actions = [
                    vec![Some(Action::VALUES[0])],
                    vec![Some(Action::VALUES[1])],
                    vec![Some(Action::VALUES[2])],
                ];
                let expanded: Vec<&JointAction> = actions.iter().collect();

                let mut rng1 = ChaCha8Rng::seed_from_u64(42);
                let mut rng2 = ChaCha8Rng::seed_from_u64(42);

                for _ in 0..100 {
                    let a = selector.select_existing_child(&preferences, &expanded, &mut rng1);
                    let b = selector.select_existing_child(&preferences, &expanded, &mut rng2);

                    assert_eq!(a, b);
                }
            }
        }
    }
}
