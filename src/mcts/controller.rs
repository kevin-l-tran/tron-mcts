use std::time::{Duration, Instant};

use rand::{rngs::ChaCha8Rng, seq::IndexedRandom};

use crate::{
    agents::interface::SearchBudget,
    engine::{action::Action, state::GameState},
    mcts::{
        node::SearchTree,
        policies::interface::{TreeDecision, TreePolicy},
        rollout::RolloutEvaluator,
    },
};

const EXPECTED_MAX_SEARCH_DEPTH: usize = 100;

pub struct SearchController<T, R>
where
    T: TreePolicy,
    R: RolloutEvaluator,
{
    pub tree: SearchTree,
    pub tree_policy: T,
    pub rollout_evaluator: R,
    pub root_state: GameState,
    pub player_id: usize,
    pub simulation_count: usize,
}

impl<T: TreePolicy, R: RolloutEvaluator> SearchController<T, R> {
    pub fn initialize(
        game_state: &GameState,
        player_id: usize,
        mut tree_policy: T,
        rollout_evaluator: R,
    ) -> SearchController<T, R> {
        let tree = SearchTree::new(game_state);
        let root_state = game_state.clone();

        tree_policy.initialize(&root_state, player_id);

        SearchController {
            tree,
            tree_policy,
            rollout_evaluator,
            root_state,
            player_id,
            simulation_count: 0,
        }
    }

    pub fn search(&mut self, budget: &SearchBudget, rng: &mut ChaCha8Rng) {
        match budget {
            SearchBudget::Simulations(max_simulations) => {
                let mut simulations = 0;

                while simulations < *max_simulations {
                    self.iterate(rng);
                    simulations += 1;
                    self.simulation_count += 1;
                }
            }

            SearchBudget::Time(max_time) => {
                let start = Instant::now();

                // subtract 1 ms from max time to account for best_action delay
                while start.elapsed() < max_time.saturating_sub(Duration::from_millis(1)) {
                    self.iterate(rng);
                    self.simulation_count += 1;
                }
            }
        }
    }

    pub fn best_action(&mut self, rng: &mut ChaCha8Rng) -> Option<Action> {
        let root_node = &self.tree.nodes[self.tree.root as usize];
        let stats = root_node.action_stats[self.player_id];

        // if player is dead return None
        let Some(stats) = stats else {
            return None;
        };

        // out of each action with visits, select the action with the highest mean reward
        let mut greatest_mean_reward = 0.0;
        let mut best_action = None;

        for (action_idx, stat) in stats
            .iter()
            .enumerate()
            .filter(|(_, stat)| stat.visits != 0)
        {
            let mean = stat.mean_reward();
            if mean >= greatest_mean_reward {
                greatest_mean_reward = mean;
                best_action = Some(Action::VALUES[action_idx]);
            }
        }

        if best_action.is_some() {
            return best_action;
        }

        // if no action was visited, select a random safe action
        let safe_actions = self
            .root_state
            .safe_actions(self.player_id)
            .expect("player id should be valid");

        return safe_actions.choose(rng).copied();
    }

    fn iterate(&mut self, rng: &mut ChaCha8Rng) {
        let mut working_state = self.root_state.clone();
        let mut current_node_id = self.tree.root;

        // predefine vector capacity to avoid unnecessary reallocations
        let mut path = Vec::with_capacity(EXPECTED_MAX_SEARCH_DEPTH);

        // 1. search tree until a leaf node is reached, or a new node has been expanded
        while !working_state.is_terminal() {
            let decision =
                self.tree_policy
                    .choose(&self.tree, current_node_id, &working_state, rng);

            match decision {
                TreeDecision::Traverse { edge_id } => {
                    let edge = &self.tree.edges[edge_id as usize];

                    // 1. apply joint action from edge
                    working_state
                        .step(&edge.action)
                        .expect("action application should succeed");

                    // 2. record edge traversal
                    path.push((current_node_id, edge_id));

                    // 3. move to existing child
                    current_node_id = edge.child;
                }
                TreeDecision::Expand { joint_action } => {
                    // 1. apply joint action
                    working_state
                        .step(&joint_action)
                        .expect("action application should succeed");

                    // 2. create new edge and node
                    let (node_id, edge_id) =
                        self.tree
                            .add_child(current_node_id, &joint_action, &working_state);

                    // 3. record edge traversal
                    path.push((current_node_id, edge_id));

                    // 4. move to new child node
                    current_node_id = node_id;

                    // 5. end tree traversal
                    break;
                }
            }
        }

        // 2. use rollout evaluator to compute rewards
        let rewards = self.rollout_evaluator.evaluate(&working_state, rng);

        // 3. increment leaf node visit count
        self.tree.nodes[current_node_id as usize].visit();

        // 3. backpropagate rewards
        for (parent_node_id, edge_id) in path.iter() {
            let node = &mut self.tree.nodes[*parent_node_id as usize];
            let joint_action = &self.tree.edges[*edge_id as usize].action;

            // increment parent node visits
            node.visit();

            // update statistics
            node.update_stats(joint_action, &rewards);
        }

        // 4. update policy if path isn't empty
        if !path.is_empty() {
            let joint_action = &self.tree.edges[path[0].1 as usize].action;
            self.tree_policy.observe_root(joint_action, &rewards);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, collections::VecDeque, sync::Arc};

    use rand::SeedableRng;

    use crate::{
        engine::{action::Direction, grid::Grid, state::Spawn},
        mcts::node::{JointAction, NodeId, SearchNode},
    };

    use super::*;

    #[derive(Default)]
    struct ScriptedPolicy {
        decisions: VecDeque<(NodeId, GameState, TreeDecision)>,
        observations: Vec<(JointAction, Vec<f64>)>,
        initializations: Vec<(GameState, usize)>,
    }

    impl TreePolicy for ScriptedPolicy {
        fn initialize(&mut self, root_state: &GameState, player_id: usize) {
            self.initializations.push((root_state.clone(), player_id));
        }

        fn choose(
            &mut self,
            _tree: &SearchTree,
            node_id: NodeId,
            current_state: &GameState,
            _rng: &mut ChaCha8Rng,
        ) -> TreeDecision {
            let (expected_node, expected_state, decision) =
                self.decisions.pop_front().expect("unexpected policy call");

            assert_eq!(node_id, expected_node);
            assert_eq!(current_state, &expected_state);
            decision
        }

        fn observe_root(&mut self, joint_action: &JointAction, reward_vector: &[f64]) {
            self.observations
                .push((joint_action.clone(), reward_vector.to_vec()));
        }
    }

    #[derive(Default)]
    struct MockRollout {
        evaluations: RefCell<VecDeque<(GameState, Vec<f64>)>>,
    }

    impl RolloutEvaluator for MockRollout {
        fn evaluate(&self, state: &GameState, _rng: &mut ChaCha8Rng) -> Vec<f64> {
            let (expected_state, rewards) = self
                .evaluations
                .borrow_mut()
                .pop_front()
                .expect("unexpected rollout evaluation");

            assert_eq!(state, &expected_state);
            rewards
        }
    }

    fn three_player_state() -> GameState {
        let mut arena = Grid::filled(9, 9, false);
        arena[(4, 5)] = true;

        GameState::new(
            Arc::new(arena),
            vec![
                Spawn {
                    x: 1,
                    y: 6,
                    direction: Direction::North,
                },
                Spawn {
                    x: 4,
                    y: 6,
                    direction: Direction::North,
                },
                Spawn {
                    x: 7,
                    y: 6,
                    direction: Direction::North,
                },
            ],
        )
        .unwrap()
    }

    // Same board as the existing rollout tests.
    fn forced_turn_state() -> GameState {
        let mut arena = Grid::filled(7, 5, true);
        for (x, y) in [(1, 3), (1, 2), (2, 2), (3, 2), (5, 3), (5, 2)] {
            arena[(x, y)] = false;
        }

        GameState::new(
            Arc::new(arena),
            vec![
                Spawn {
                    x: 1,
                    y: 3,
                    direction: Direction::North,
                },
                Spawn {
                    x: 5,
                    y: 3,
                    direction: Direction::North,
                },
            ],
        )
        .unwrap()
    }

    fn successor(state: &GameState, action: &JointAction) -> GameState {
        let mut next = state.clone();
        next.step(action).unwrap();
        next
    }

    fn controller(state: &GameState) -> SearchController<ScriptedPolicy, MockRollout> {
        SearchController::initialize(state, 0, ScriptedPolicy::default(), MockRollout::default())
    }

    // Assert both the selected action and all unselected actions.
    fn assert_player_stats(
        node: &SearchNode,
        player_id: usize,
        action: Action,
        visits: u32,
        reward_sum: f64,
        reward_squared_sum: f64,
    ) {
        let stats = node.action_stats[player_id].as_ref().unwrap();

        for (index, stat) in stats.iter().enumerate() {
            if index == action.value_index() {
                assert_eq!(stat.visits, visits);
                assert_eq!(stat.reward_sum, reward_sum);
                assert_eq!(stat.reward_squared_sum, reward_squared_sum);
            } else {
                assert_eq!(stat.visits, 0);
                assert_eq!(stat.reward_sum, 0.0);
                assert_eq!(stat.reward_squared_sum, 0.0);
            }
        }
    }

    fn assert_empty_action_stats(node: &SearchNode) {
        for stat in node.action_stats.iter().flatten().flatten() {
            assert_eq!(stat.visits, 0);
            assert_eq!(stat.reward_sum, 0.0);
            assert_eq!(stat.reward_squared_sum, 0.0);
        }
    }

    mod iterate {
        use super::*;

        #[test]
        fn iterate_expands_one_child_and_backs_up_rewards() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let state = three_player_state();
            let action = vec![
                Some(Action::Right),
                Some(Action::Straight),
                Some(Action::Left),
            ];
            let leaf = successor(&state, &action);
            assert!(!leaf.is_terminal());
            assert_eq!(
                leaf.dead_players().map(|(id, _)| id).collect::<Vec<_>>(),
                vec![1]
            );

            let rewards = vec![1.0, 0.0, 0.5];
            let mut search = controller(&state);
            search.tree_policy.decisions.push_back((
                0,
                state.clone(),
                TreeDecision::Expand {
                    joint_action: action.clone(),
                },
            ));
            search
                .rollout_evaluator
                .evaluations
                .borrow_mut()
                .push_back((leaf, rewards.clone()));

            search.iterate(&mut rng);

            assert_eq!(search.tree.nodes.len(), 2);
            assert_eq!(search.tree.edges.len(), 1);
            assert_eq!(search.tree.nodes[0].outgoing_edges, vec![0]);
            assert_eq!(search.tree.edges[0].action, action);
            assert_eq!(search.tree.edges[0].child, 1);

            let root = &search.tree.nodes[0];
            assert_eq!(root.visits, 1);
            assert_player_stats(root, 0, Action::Right, 1, 1.0, 1.0);
            assert_player_stats(root, 1, Action::Straight, 1, 0.0, 0.0);
            assert_player_stats(root, 2, Action::Left, 1, 0.5, 0.25);

            let child = &search.tree.nodes[1];
            assert_eq!(child.visits, 1);
            assert!(child.outgoing_edges.is_empty());
            assert!(child.action_stats[1].is_none());
            assert!(child.action_stats[0].is_some());
            assert!(child.action_stats[2].is_some());
            assert_empty_action_stats(child);

            assert_eq!(search.tree_policy.observations, vec![(action, rewards)]);
            assert_eq!(search.root_state, state);
            assert!(search.tree_policy.decisions.is_empty());
            assert!(search.rollout_evaluator.evaluations.borrow().is_empty());
        }

        #[test]
        fn iterate_reuses_existing_edge_and_updates_all_ancestors() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let state = three_player_state();
            let first = vec![
                Some(Action::Right),
                Some(Action::Straight),
                Some(Action::Left),
            ];
            let second = vec![Some(Action::Left), None, Some(Action::Right)];
            let intermediate = successor(&state, &first);
            let leaf = successor(&intermediate, &second);
            assert!(!intermediate.is_terminal());
            assert!(!leaf.is_terminal());

            let first_rewards = vec![1.0, 0.0, 0.5];
            let second_rewards = vec![0.5, 0.0, 1.0];

            let mut search = controller(&state);
            search.tree_policy.decisions.extend([
                (
                    0,
                    state.clone(),
                    TreeDecision::Expand {
                        joint_action: first.clone(),
                    },
                ),
                (0, state.clone(), TreeDecision::Traverse { edge_id: 0 }),
                (
                    1,
                    intermediate.clone(),
                    TreeDecision::Expand {
                        joint_action: second.clone(),
                    },
                ),
            ]);
            search.rollout_evaluator.evaluations.borrow_mut().extend([
                (intermediate, first_rewards.clone()),
                (leaf, second_rewards.clone()),
            ]);

            search.iterate(&mut rng);
            search.iterate(&mut rng);

            assert_eq!(search.tree.nodes.len(), 3);
            assert_eq!(search.tree.edges.len(), 2);
            assert_eq!(search.tree.nodes[0].outgoing_edges, vec![0]);
            assert_eq!(search.tree.nodes[1].outgoing_edges, vec![1]);
            assert_eq!(search.tree.edges[0].child, 1);
            assert_eq!(search.tree.edges[1].child, 2);
            assert_eq!(search.tree.edges[1].action, second);

            let root = &search.tree.nodes[0];
            assert_eq!(root.visits, 2);
            assert_player_stats(root, 0, Action::Right, 2, 1.5, 1.25);
            assert_player_stats(root, 1, Action::Straight, 2, 0.0, 0.0);
            assert_player_stats(root, 2, Action::Left, 2, 1.5, 1.25);

            let child = &search.tree.nodes[1];
            assert_eq!(child.visits, 2);
            assert_player_stats(child, 0, Action::Left, 1, 0.5, 0.25);
            assert!(child.action_stats[1].is_none());
            assert_player_stats(child, 2, Action::Right, 1, 1.0, 1.0);

            assert_eq!(search.tree.nodes[2].visits, 1);
            assert_empty_action_stats(&search.tree.nodes[2]);

            assert_eq!(
                search.tree_policy.observations,
                vec![(first.clone(), first_rewards), (first, second_rewards)],
            );
            assert_eq!(search.root_state, state);
            assert!(search.tree_policy.decisions.is_empty());
            assert!(search.rollout_evaluator.evaluations.borrow().is_empty());
        }

        #[test]
        fn iterate_stops_when_traversing_to_terminal_child() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let initial = forced_turn_state();
            let straight = vec![Some(Action::Straight), Some(Action::Straight)];
            let state = successor(&initial, &straight);
            let action = vec![Some(Action::Right), Some(Action::Straight)];
            let terminal = successor(&state, &action);
            assert!(!state.is_terminal());
            assert!(terminal.is_terminal());

            let rewards = vec![1.0, 0.0];
            let mut search = controller(&state);
            search.tree_policy.decisions.extend([
                (
                    0,
                    state.clone(),
                    TreeDecision::Expand {
                        joint_action: action.clone(),
                    },
                ),
                (0, state.clone(), TreeDecision::Traverse { edge_id: 0 }),
            ]);
            search.rollout_evaluator.evaluations.borrow_mut().extend([
                (terminal.clone(), rewards.clone()),
                (terminal, rewards.clone()),
            ]);

            search.iterate(&mut rng);
            search.iterate(&mut rng);

            assert_eq!(search.tree.nodes.len(), 2);
            assert_eq!(search.tree.edges.len(), 1);
            assert_eq!(search.tree.nodes[0].visits, 2);
            assert_eq!(search.tree.nodes[1].visits, 2);
            assert_player_stats(&search.tree.nodes[0], 0, Action::Right, 2, 2.0, 2.0);
            assert_player_stats(&search.tree.nodes[0], 1, Action::Straight, 2, 0.0, 0.0);
            assert_empty_action_stats(&search.tree.nodes[1]);
            assert_eq!(
                search.tree_policy.observations,
                vec![(action.clone(), rewards.clone()), (action, rewards)],
            );
            assert!(search.tree_policy.decisions.is_empty());
            assert!(search.rollout_evaluator.evaluations.borrow().is_empty());
        }

        #[test]
        fn iterate_terminal_root_does_not_choose_or_observe() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let initial = forced_turn_state();
            let state = successor(
                &initial,
                &vec![Some(Action::Straight), Some(Action::Straight)],
            );
            let terminal = successor(&state, &vec![Some(Action::Right), None]);
            assert!(terminal.is_terminal());

            let mut search = controller(&terminal);
            search
                .rollout_evaluator
                .evaluations
                .borrow_mut()
                .push_back((terminal.clone(), vec![1.0, 0.0]));

            // No scripted decisions: any choose() call would panic.
            search.iterate(&mut rng);

            assert_eq!(search.tree.nodes.len(), 1);
            assert!(search.tree.edges.is_empty());
            assert_eq!(search.tree.nodes[0].visits, 1);
            assert_empty_action_stats(&search.tree.nodes[0]);
            assert!(search.tree_policy.observations.is_empty());
            assert_eq!(search.root_state, terminal);
            assert!(search.rollout_evaluator.evaluations.borrow().is_empty());
        }

        #[test]
        fn iterate_records_default_straight_for_living_player() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let initial = forced_turn_state();
            let state = successor(
                &initial,
                &vec![Some(Action::Straight), Some(Action::Straight)],
            );
            let action = vec![Some(Action::Right), None];
            assert!(!state.is_terminal());
            assert!(state.dead_players().next().is_none());
            let terminal = successor(&state, &action);
            assert!(terminal.is_terminal());

            let mut search = controller(&state);
            search.tree_policy.decisions.push_back((
                0,
                state.clone(),
                TreeDecision::Expand {
                    joint_action: action,
                },
            ));
            search
                .rollout_evaluator
                .evaluations
                .borrow_mut()
                .push_back((terminal, vec![1.0, 0.0]));

            search.iterate(&mut rng);

            assert_player_stats(&search.tree.nodes[0], 1, Action::Straight, 1, 0.0, 0.0);
        }

        #[test]
        fn iterate_sets_correct_incoming_edge_for_second_root_child() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let state = three_player_state();
            let first = vec![
                Some(Action::Right),
                Some(Action::Straight),
                Some(Action::Left),
            ];
            let second = vec![
                Some(Action::Straight),
                Some(Action::Straight),
                Some(Action::Straight),
            ];
            let first_leaf = successor(&state, &first);
            let second_leaf = successor(&state, &second);

            let mut search = controller(&state);
            search.tree_policy.decisions.extend([
                (
                    0,
                    state.clone(),
                    TreeDecision::Expand {
                        joint_action: first,
                    },
                ),
                (
                    0,
                    state.clone(),
                    TreeDecision::Expand {
                        joint_action: second,
                    },
                ),
            ]);
            search.rollout_evaluator.evaluations.borrow_mut().extend([
                (first_leaf, vec![1.0, 0.0, 0.5]),
                (second_leaf, vec![0.5, 0.0, 1.0]),
            ]);

            search.iterate(&mut rng);
            search.iterate(&mut rng);

            assert_eq!(search.tree.nodes[0].outgoing_edges, vec![0, 1]);
            assert_eq!(search.tree.nodes[1].parent_edge, Some(0));
            assert_eq!(search.tree.nodes[2].parent_edge, Some(1));
        }
    }

    mod initialize {
        use super::*;

        #[test]
        fn initialize_calls_tree_policy_initialize() {
            let state = three_player_state();
            let search = SearchController::initialize(
                &state,
                2,
                ScriptedPolicy::default(),
                MockRollout::default(),
            );

            assert_eq!(search.tree_policy.initializations, vec![(state, 2)]);
        }

        #[test]
        fn creates_fresh_tree_and_stores_root_state() {
            let state = three_player_state();
            let search = controller(&state);

            assert_eq!(search.root_state, state);
            assert_eq!(search.player_id, 0);
            assert_eq!(search.tree.root, 0);
            assert_eq!(search.tree.nodes.len(), 1);
            assert!(search.tree.edges.is_empty());

            let root = &search.tree.nodes[0];
            assert_eq!(root.visits, 0);
            assert!(root.parent_edge.is_none());
            assert!(root.outgoing_edges.is_empty());
            assert_eq!(root.action_stats.len(), state.players.len());
            assert!(root.action_stats.iter().all(|stats| stats.is_some()));
            assert_empty_action_stats(root);
            assert!(search.tree_policy.observations.is_empty());
        }

        #[test]
        fn initializes_statistics_only_for_living_players() {
            let initial = three_player_state();
            let state = successor(
                &initial,
                &vec![
                    Some(Action::Right),
                    Some(Action::Straight),
                    Some(Action::Left),
                ],
            );
            assert!(!state.is_terminal());
            assert_eq!(
                state.dead_players().map(|(id, _)| id).collect::<Vec<_>>(),
                vec![1]
            );

            let search = controller(&state);
            let root = &search.tree.nodes[0];

            assert_eq!(search.root_state, state);
            assert_eq!(root.action_stats.len(), 3);
            assert!(root.action_stats[0].is_some());
            assert!(root.action_stats[1].is_none());
            assert!(root.action_stats[2].is_some());
            assert_empty_action_stats(root);
        }
    }

    mod search {
        use std::time::Duration;

        use super::*;

        #[test]
        fn zero_simulation_budget_does_not_iterate() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let state = three_player_state();
            let mut search = controller(&state);

            // Empty mock queues panic if a policy or evaluator is called.
            search.search(&SearchBudget::Simulations(0), &mut rng);

            assert_eq!(search.tree.nodes.len(), 1);
            assert!(search.tree.edges.is_empty());
            assert_eq!(search.tree.nodes[0].visits, 0);
            assert_empty_action_stats(&search.tree.nodes[0]);
            assert!(search.tree_policy.observations.is_empty());
            assert_eq!(search.root_state, state);
        }

        #[test]
        fn zero_time_budget_does_not_iterate() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let state = three_player_state();
            let mut search = controller(&state);

            search.search(&SearchBudget::Time(Duration::ZERO), &mut rng);

            assert_eq!(search.tree.nodes.len(), 1);
            assert!(search.tree.edges.is_empty());
            assert_eq!(search.tree.nodes[0].visits, 0);
            assert_empty_action_stats(&search.tree.nodes[0]);
            assert!(search.tree_policy.observations.is_empty());
            assert_eq!(search.root_state, state);
        }

        #[test]
        fn runs_exact_simulation_budget_and_preserves_tree_between_calls() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let initial = forced_turn_state();
            let state = successor(
                &initial,
                &vec![Some(Action::Straight), Some(Action::Straight)],
            );
            let action = vec![Some(Action::Right), Some(Action::Straight)];
            let terminal = successor(&state, &action);
            assert!(!state.is_terminal());
            assert!(terminal.is_terminal());

            let rewards = vec![1.0, 0.0];
            let mut search = controller(&state);
            search.tree_policy.decisions.push_back((
                0,
                state.clone(),
                TreeDecision::Expand {
                    joint_action: action.clone(),
                },
            ));
            for _ in 0..2 {
                search.tree_policy.decisions.push_back((
                    0,
                    state.clone(),
                    TreeDecision::Traverse { edge_id: 0 },
                ));
            }
            for _ in 0..3 {
                search
                    .rollout_evaluator
                    .evaluations
                    .borrow_mut()
                    .push_back((terminal.clone(), rewards.clone()));
            }

            search.search(&SearchBudget::Simulations(2), &mut rng);

            assert_eq!(search.tree.nodes.len(), 2);
            assert_eq!(search.tree.edges.len(), 1);
            assert_eq!(search.tree.nodes[0].visits, 2);
            assert_eq!(search.tree.nodes[1].visits, 2);
            assert_eq!(search.tree_policy.observations.len(), 2);
            assert_eq!(search.tree_policy.decisions.len(), 1);
            assert_eq!(search.rollout_evaluator.evaluations.borrow().len(), 1);

            search.search(&SearchBudget::Simulations(1), &mut rng);

            assert_eq!(search.tree.nodes.len(), 2);
            assert_eq!(search.tree.edges.len(), 1);
            assert_eq!(search.tree.nodes[0].visits, 3);
            assert_eq!(search.tree.nodes[1].visits, 3);
            assert_player_stats(&search.tree.nodes[0], 0, Action::Right, 3, 3.0, 3.0);
            assert_player_stats(&search.tree.nodes[0], 1, Action::Straight, 3, 0.0, 0.0);
            assert_empty_action_stats(&search.tree.nodes[1]);
            assert_eq!(search.tree_policy.observations, vec![(action, rewards); 3]);
            assert_eq!(search.tree_policy.initializations, vec![(state.clone(), 0)]);
            assert!(search.tree_policy.decisions.is_empty());
            assert!(search.rollout_evaluator.evaluations.borrow().is_empty());
            assert_eq!(search.root_state, state);
        }
    }

    mod best_action {
        use super::*;

        #[test]
        fn selects_highest_mean_not_highest_visit_count_or_reward_sum() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let mut search = controller(&three_player_state());
            let stats = search.tree.nodes[0].action_stats[0].as_mut().unwrap();

            for _ in 0..4 {
                stats[0].observe(0.5);
            }
            stats[1].observe(1.0);
            stats[2].observe(0.75);

            assert_eq!(search.best_action(&mut rng), Some(Action::VALUES[1]));
        }

        #[test]
        fn preserves_original_action_index_when_only_one_action_is_visited() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let mut search = controller(&three_player_state());
            let stats = search.tree.nodes[0].action_stats[0].as_mut().unwrap();
            stats[2].observe(0.5);

            assert_eq!(search.best_action(&mut rng), Some(Action::VALUES[2]));
        }

        #[test]
        fn preserves_action_indices_when_middle_action_is_unvisited() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let mut search = controller(&three_player_state());
            let stats = search.tree.nodes[0].action_stats[0].as_mut().unwrap();
            stats[0].observe(0.5);
            stats[2].observe(1.0);

            assert_eq!(search.best_action(&mut rng), Some(Action::VALUES[2]));
        }

        #[test]
        fn selects_visited_zero_reward_action_instead_of_fallback() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let state = forced_turn_state();
            let mut search = controller(&state);
            let safe_actions = state.safe_actions(0).unwrap();
            assert_eq!(safe_actions.len(), 1);
            assert_eq!(safe_actions[0], Action::Straight);

            let stats = search.tree.nodes[0].action_stats[0].as_mut().unwrap();
            // Ensure the sampled action is not the only safe fallback action.
            stats[Action::Left.value_index()].observe(0.0);

            assert_eq!(search.best_action(&mut rng), Some(Action::Left));
        }

        #[test]
        fn uses_controlled_players_statistics() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let state = three_player_state();
            let mut search = SearchController::initialize(
                &state,
                2,
                ScriptedPolicy::default(),
                MockRollout::default(),
            );
            let root = &mut search.tree.nodes[0];
            for stat in root.action_stats[0].as_mut().unwrap() {
                stat.observe(0.0);
            }
            root.action_stats[0].as_mut().unwrap()[0].observe(1.0);
            for stat in root.action_stats[2].as_mut().unwrap() {
                stat.observe(0.0);
            }
            root.action_stats[2].as_mut().unwrap()[2].observe(1.0);

            assert_eq!(search.best_action(&mut rng), Some(Action::VALUES[2]));
        }

        #[test]
        fn returns_last_maximum_when_visited_means_are_tied() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let mut search = controller(&three_player_state());
            let stats = search.tree.nodes[0].action_stats[0].as_mut().unwrap();
            stats[0].observe(1.0);
            stats[1].observe(1.0);
            stats[2].observe(0.5);

            assert_eq!(search.best_action(&mut rng), Some(Action::VALUES[1]));
        }

        #[test]
        fn falls_back_to_only_safe_action_when_no_actions_are_visited() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let state = forced_turn_state();
            let mut search = controller(&state);
            let safe_actions = state.safe_actions(0).unwrap();
            assert_eq!(safe_actions.len(), 1);
            assert_eq!(safe_actions[0], Action::Straight);

            assert_eq!(search.best_action(&mut rng), Some(Action::Straight));
        }

        #[test]
        fn fallback_is_safe_and_reproducible_with_same_seed() {
            let state = three_player_state();
            let safe_actions = state.safe_actions(0).unwrap();
            assert!(safe_actions.len() > 1);
            let mut first = controller(&state);
            let mut second = controller(&state);

            let mut first_rng = ChaCha8Rng::seed_from_u64(1234);
            let mut second_rng = ChaCha8Rng::seed_from_u64(1234);

            for _ in 0..10 {
                let action = first.best_action(&mut first_rng).unwrap();
                assert!(safe_actions.contains(&action));
                assert_eq!(second.best_action(&mut second_rng), Some(action));
            }
        }

        #[test]
        fn returns_none_for_eliminated_player() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let initial = three_player_state();
            let state = successor(
                &initial,
                &vec![
                    Some(Action::Right),
                    Some(Action::Straight),
                    Some(Action::Left),
                ],
            );
            let mut search = SearchController::initialize(
                &state,
                1,
                ScriptedPolicy::default(),
                MockRollout::default(),
            );
            assert!(search.tree.nodes[0].action_stats[1].is_none());

            assert_eq!(search.best_action(&mut rng), None);
        }

        #[test]
        fn returns_none_when_unvisited_living_player_has_no_safe_action() {
            let mut rng = ChaCha8Rng::seed_from_u64(1234);
            let initial = forced_turn_state();
            let state = successor(
                &initial,
                &vec![Some(Action::Straight), Some(Action::Straight)],
            );
            assert!(!state.is_terminal());
            assert!(state.dead_players().next().is_none());
            assert!(state.safe_actions(1).unwrap().is_empty());
            let mut search = SearchController::initialize(
                &state,
                1,
                ScriptedPolicy::default(),
                MockRollout::default(),
            );

            assert_eq!(search.best_action(&mut rng), None);
        }
    }
}
