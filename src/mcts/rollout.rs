use rand::rngs::ChaCha8Rng;

use crate::{
    engine::state::GameState,
    mcts::{
        evaluation::{StateEvaluator, terminal_rewards},
        rollout_policies::{
            MobilityRolloutPolicy, RolloutPolicy, SimpleRolloutPolicy, WallFollowingRolloutPolicy,
        },
    },
};

pub trait RolloutEvaluator {
    fn evaluate(&self, state: &GameState, rng: &mut ChaCha8Rng) -> Vec<f64>;
}

// simulate at most max_depth ticks from the supplied leaf;
// if the game ends first, use exact terminal ranks, otherwise use the evaluator
#[derive(Clone, Copy)]
pub struct CutoffRollout<E, P = SimpleRolloutPolicy> {
    pub policy: P,
    pub evaluator: E,
    pub max_depth: usize,
}

impl<E: StateEvaluator, P: RolloutPolicy> CutoffRollout<E, P> {
    pub fn new(policy: P, evaluator: E, max_depth: usize) -> Self {
        Self {
            policy,
            evaluator,
            max_depth,
        }
    }
}

impl<E: StateEvaluator, P: RolloutPolicy> RolloutEvaluator for CutoffRollout<E, P> {
    fn evaluate(&self, state: &GameState, rng: &mut ChaCha8Rng) -> Vec<f64> {
        if state.is_terminal() {
            return terminal_rewards(state);
        }
        if self.max_depth == 0 {
            return self.evaluator.evaluate(state);
        }

        let mut temp_state = state.clone();
        simulate(&mut temp_state, rng, &self.policy, Some(self.max_depth));

        if temp_state.is_terminal() {
            terminal_rewards(&temp_state)
        } else {
            self.evaluator.evaluate(&temp_state)
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SimpleRollout;

impl RolloutEvaluator for SimpleRollout {
    fn evaluate(&self, state: &GameState, rng: &mut ChaCha8Rng) -> Vec<f64> {
        evaluate_with_policy(state, rng, &SimpleRolloutPolicy)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct WallFollowingRollout;

impl RolloutEvaluator for WallFollowingRollout {
    fn evaluate(&self, state: &GameState, rng: &mut ChaCha8Rng) -> Vec<f64> {
        evaluate_with_policy(state, rng, &WallFollowingRolloutPolicy)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct MobilityRollout;

impl RolloutEvaluator for MobilityRollout {
    fn evaluate(&self, state: &GameState, rng: &mut ChaCha8Rng) -> Vec<f64> {
        evaluate_with_policy(state, rng, &MobilityRolloutPolicy)
    }
}

fn evaluate_with_policy(
    state: &GameState,
    rng: &mut ChaCha8Rng,
    policy: &impl RolloutPolicy,
) -> Vec<f64> {
    if state.is_terminal() {
        return terminal_rewards(state);
    }
    let mut temp_state = state.clone();
    simulate(&mut temp_state, rng, policy, None);
    terminal_rewards(&temp_state)
}

fn simulate(
    state: &mut GameState,
    rng: &mut ChaCha8Rng,
    policy: &impl RolloutPolicy,
    max_depth: Option<usize>,
) {
    let mut actions = Vec::with_capacity(state.players.len());
    let mut depth = 0;

    while !state.is_terminal() && max_depth.map_or(true, |limit| depth < limit) {
        actions.clear();
        for player_id in 0..state.players.len() {
            actions.push(policy.select_action(state, player_id, rng));
        }
        state
            .step(&actions)
            .expect("rollout simulation shouldn't fail");
        depth += 1;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rand::SeedableRng;

    use crate::{
        algorithms::{
            mobility_selection::mobility_select_action, simple_selection::simple_select_action,
            wall_following_selection::wall_following_select_action,
        },
        engine::{
            action::{Action, Direction},
            grid::Grid,
            state::Spawn,
        },
        mcts::evaluation::calculate_rewards,
    };

    use super::*;

    fn rng() -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(1234)
    }

    fn forced_turn_state() -> GameState {
        let mut arena = Grid::filled(7, 5, true);

        // Player 0 must go straight, then turn right.
        // Player 1 can go straight once before becoming trapped.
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

    fn finish_forced_turn_game(mut state: GameState) -> GameState {
        assert!(!state.is_terminal());

        state
            .step(&[Some(Action::Straight), Some(Action::Straight)])
            .unwrap();
        assert!(!state.is_terminal());

        state.step(&[Some(Action::Right), None]).unwrap();
        assert!(state.is_terminal());

        state
    }

    #[test]
    fn selects_actions_using_current_simulated_state() {
        let state = forced_turn_state();
        let expected =
            calculate_rewards(&finish_forced_turn_game(state.clone()).outcome().unwrap());

        let rewards = SimpleRollout.evaluate(&state, &mut rng());

        // Reusing the initial straight actions would eliminate both players.
        assert_eq!(rewards, expected);
        assert!(rewards[0] > rewards[1]);
    }

    #[test]
    fn does_not_modify_original_game_state() {
        let state = forced_turn_state();
        let original = state.clone();

        let _ = SimpleRollout.evaluate(&state, &mut rng());

        assert_eq!(state, original);
    }

    #[test]
    fn returns_rewards_for_all_original_players() {
        let state = forced_turn_state();

        let rewards = SimpleRollout.evaluate(&state, &mut rng());

        assert_eq!(rewards.len(), state.players.len());
        assert!(rewards.iter().all(|reward| reward.is_finite()));
    }

    #[test]
    fn returns_existing_outcome_for_terminal_state() {
        let state = finish_forced_turn_game(forced_turn_state());
        let expected = calculate_rewards(&state.outcome().unwrap());

        let rewards = SimpleRollout.evaluate(&state, &mut rng());

        assert_eq!(rewards, expected);
    }

    #[test]
    fn is_reproducible_with_same_seed() {
        let mut arena = Grid::filled(7, 5, false);
        for (x, y) in [(2, 1), (0, 2), (4, 2)] {
            arena[(x, y)] = true;
        }
        let state = GameState::new(
            Arc::new(arena),
            vec![
                Spawn {
                    x: 2,
                    y: 2,
                    direction: Direction::North,
                },
                Spawn {
                    x: 5,
                    y: 2,
                    direction: Direction::North,
                },
            ],
        )
        .unwrap();

        let mut first_rng = rng();
        let mut second_rng = rng();

        assert_eq!(
            SimpleRollout.evaluate(&state, &mut first_rng),
            SimpleRollout.evaluate(&state, &mut second_rng),
        );
    }

    fn assert_terminal_rollout(evaluator: &impl RolloutEvaluator) {
        let state = forced_turn_state();
        let original = state.clone();
        let terminal = finish_forced_turn_game(state.clone());
        let expected = calculate_rewards(&terminal.outcome().unwrap());

        let rewards = evaluator.evaluate(&state, &mut rng());
        assert_eq!(rewards, expected);
        assert_eq!(rewards.len(), state.players.len());
        assert!(rewards.iter().all(|reward| reward.is_finite()));
        assert_eq!(state, original);
        assert_eq!(evaluator.evaluate(&terminal, &mut rng()), expected);
    }

    #[test]
    fn wall_following_rollout_returns_terminal_rewards() {
        assert_terminal_rollout(&WallFollowingRollout);
    }

    #[test]
    fn mobility_rollout_returns_terminal_rewards() {
        assert_terminal_rollout(&MobilityRollout);
    }

    struct ExpectedStateEvaluator<'a>(&'a GameState);

    impl StateEvaluator for ExpectedStateEvaluator<'_> {
        fn evaluate(&self, state: &GameState) -> Vec<f64> {
            assert_eq!(state, self.0);
            vec![0.25, 0.75]
        }
    }

    struct NeverEvaluate;

    impl StateEvaluator for NeverEvaluate {
        fn evaluate(&self, _: &GameState) -> Vec<f64> {
            panic!("terminal states must bypass heuristic evaluation");
        }
    }

    fn never_select(_: &GameState, _: usize, _: &mut ChaCha8Rng) -> Option<Action> {
        panic!("no moves should be simulated");
    }

    #[test]
    fn zero_depth_evaluates_original_state_without_simulating() {
        let state = forced_turn_state();
        let rollout = CutoffRollout::new(never_select, ExpectedStateEvaluator(&state), 0);
        assert_eq!(rollout.evaluate(&state, &mut rng()), vec![0.25, 0.75]);
    }

    #[test]
    fn cutoff_evaluates_exact_successor_and_preserves_input() {
        let state = forced_turn_state();
        let original = state.clone();
        let mut expected = state.clone();
        expected.step(&[Some(Action::Straight); 2]).unwrap();
        assert!(!expected.is_terminal());

        let rollout =
            CutoffRollout::new(simple_select_action, ExpectedStateEvaluator(&expected), 1);
        assert_eq!(rollout.evaluate(&state, &mut rng()), vec![0.25, 0.75]);
        assert_eq!(state, original);
    }

    #[test]
    fn cutoff_depth_is_relative_to_the_leaf_tick() {
        let mut state = GameState::new(
            Arc::new(Grid::filled(7, 7, false)),
            vec![
                Spawn {
                    x: 1,
                    y: 5,
                    direction: Direction::North,
                },
                Spawn {
                    x: 5,
                    y: 5,
                    direction: Direction::North,
                },
            ],
        )
        .unwrap();
        state.step(&[Some(Action::Straight); 2]).unwrap();
        let mut expected = state.clone();
        expected.step(&[Some(Action::Straight); 2]).unwrap();
        assert!(!expected.is_terminal());
        let rollout =
            CutoffRollout::new(simple_select_action, ExpectedStateEvaluator(&expected), 1);
        assert_eq!(rollout.evaluate(&state, &mut rng()), vec![0.25, 0.75]);
    }

    #[test]
    fn terminal_state_bypasses_policy_and_heuristic_even_at_zero_depth() {
        let state = finish_forced_turn_game(forced_turn_state());
        let expected = calculate_rewards(&state.outcome().unwrap());
        for depth in [0, 10] {
            let rollout = CutoffRollout::new(never_select, NeverEvaluate, depth);
            assert_eq!(rollout.evaluate(&state, &mut rng()), expected);
        }
    }

    #[test]
    fn returns_exact_rewards_if_terminal_at_or_before_cutoff() {
        let state = forced_turn_state();
        let terminal = finish_forced_turn_game(state.clone());
        let expected = calculate_rewards(&terminal.outcome().unwrap());
        for depth in [2, 10] {
            for policy in [
                simple_select_action as fn(&GameState, usize, &mut ChaCha8Rng) -> Option<Action>,
                wall_following_select_action,
                mobility_select_action,
            ] {
                let rollout = CutoffRollout::new(policy, NeverEvaluate, depth);
                assert_eq!(rollout.evaluate(&state, &mut rng()), expected);
            }
        }
    }

    #[test]
    fn voronoi_cutoff_works_with_all_three_policies() {
        use crate::mcts::evaluation::VoronoiEvaluator;

        let state = forced_turn_state();
        let mut expected = state.clone();
        expected.step(&[Some(Action::Straight); 2]).unwrap();
        let expected_rewards = VoronoiEvaluator.evaluate(&expected);
        for policy in [
            simple_select_action as fn(&GameState, usize, &mut ChaCha8Rng) -> Option<Action>,
            wall_following_select_action,
            mobility_select_action,
        ] {
            let rollout = CutoffRollout::new(policy, VoronoiEvaluator, 1);
            assert_eq!(rollout.evaluate(&state, &mut rng()), expected_rewards);
        }
    }

    #[test]
    fn cutoff_is_reproducible_with_same_seed() {
        use crate::mcts::evaluation::VoronoiEvaluator;

        let state = GameState::new(
            Arc::new(Grid::filled(9, 9, false)),
            vec![
                Spawn {
                    x: 2,
                    y: 5,
                    direction: Direction::North,
                },
                Spawn {
                    x: 6,
                    y: 5,
                    direction: Direction::North,
                },
            ],
        )
        .unwrap();
        let rollout = CutoffRollout::new(MobilityRolloutPolicy, VoronoiEvaluator, 3);
        let mut first_rng = rng();
        let mut second_rng = rng();
        for _ in 0..8 {
            assert_eq!(
                rollout.evaluate(&state, &mut first_rng),
                rollout.evaluate(&state, &mut second_rng),
            );
        }
    }

    #[test]
    fn named_policies_work_with_cutoff_rollouts() {
        use crate::mcts::evaluation::VoronoiEvaluator;

        let state = forced_turn_state();
        let mut expected = state.clone();
        expected.step(&[Some(Action::Straight); 2]).unwrap();
        let rewards = VoronoiEvaluator.evaluate(&expected);

        let simple: CutoffRollout<VoronoiEvaluator> =
            CutoffRollout::new(SimpleRolloutPolicy, VoronoiEvaluator, 1);
        let wall = CutoffRollout::new(WallFollowingRolloutPolicy, VoronoiEvaluator, 1);
        let mobility = CutoffRollout::new(MobilityRolloutPolicy, VoronoiEvaluator, 1);
        assert_eq!(simple.evaluate(&state, &mut rng()), rewards);
        assert_eq!(wall.evaluate(&state, &mut rng()), rewards);
        assert_eq!(mobility.evaluate(&state, &mut rng()), rewards);
    }

    struct PerPlayerPolicy {
        actions: [Option<Action>; 2],
    }

    impl RolloutPolicy for PerPlayerPolicy {
        fn select_action(
            &self,
            _: &GameState,
            player_id: usize,
            _: &mut ChaCha8Rng,
        ) -> Option<Action> {
            self.actions[player_id]
        }
    }

    #[test]
    fn cutoff_accepts_configured_custom_policy() {
        let state = GameState::new(
            Arc::new(Grid::filled(7, 7, false)),
            vec![
                Spawn {
                    x: 1,
                    y: 5,
                    direction: Direction::North,
                },
                Spawn {
                    x: 5,
                    y: 5,
                    direction: Direction::North,
                },
            ],
        )
        .unwrap();
        let actions = [Some(Action::Right), Some(Action::Left)];
        let mut expected = state.clone();
        expected.step(&actions).unwrap();
        assert!(!expected.is_terminal());

        let rollout = CutoffRollout::new(
            PerPlayerPolicy { actions },
            ExpectedStateEvaluator(&expected),
            1,
        );
        assert_eq!(rollout.evaluate(&state, &mut rng()), vec![0.25, 0.75]);
    }

    #[test]
    fn cutoff_accepts_capturing_closure() {
        let state = forced_turn_state();
        let mut expected = state.clone();
        let actions = [Some(Action::Straight); 2];
        expected.step(&actions).unwrap();
        let policy = move |_: &GameState, player_id: usize, _: &mut ChaCha8Rng| actions[player_id];
        let rollout = CutoffRollout::new(policy, ExpectedStateEvaluator(&expected), 1);
        assert_eq!(rollout.evaluate(&state, &mut rng()), vec![0.25, 0.75]);
    }
}
