use std::time::{Duration, Instant};

use rand::seq::{IndexedRandom};

use crate::{
    agents::interface::{Agent, AgentContext, AgentDecision, SearchBudget},
    engine::{action::Action, state::GameState},
    mcts::{
        evaluation::ChamberCapacityEvaluator,
        rollout::{CutoffRollout, RolloutEvaluator},
        rollout_policies::{RolloutPolicy, SafeRandomRolloutPolicy},
    },
};

pub struct FlatMonteCarloAgent<R = CutoffRollout<ChamberCapacityEvaluator, SafeRandomRolloutPolicy>>
{
    pub rollout_evaluator: R,
}

impl FlatMonteCarloAgent {
    pub fn new() -> Self {
        Self {
            rollout_evaluator: CutoffRollout {
                evaluator: ChamberCapacityEvaluator,
                policy: SafeRandomRolloutPolicy,
                max_depth: 10,
            },
        }
    }
}

impl<R: RolloutEvaluator> Agent for FlatMonteCarloAgent<R> {
    fn select_action(
        &mut self,
        state: &GameState,
        player_id: usize,
        context: &mut AgentContext,
    ) -> AgentDecision {
        let start = Instant::now();
        if state.players[player_id].eliminated_at.is_some() || state.is_terminal() {
            return AgentDecision {
                action: None,
                simulation_count: 0,
            };
        }

        let mut visits = [0usize; 3];
        let mut rewards = [0.0; 3];
        let mut simulation_count = 0;
        let mut joint_action = vec![None; state.players.len()];

        loop {
            let available = match context.budget {
                SearchBudget::Simulations(max) => simulation_count < max,
                SearchBudget::Time(max) => {
                    start.elapsed() < max.saturating_sub(Duration::from_millis(1))
                }
            };
            
            if !available {
                break;
            }

            // round-robin select player action
            let action = Action::VALUES[simulation_count % 3];
            
            for (id, slot) in joint_action.iter_mut().enumerate() {
                *slot = if id == player_id {
                    Some(action)
                
                // every opponent selects a safe random action
                } else if state.players[id].eliminated_at.is_some() {
                    None
                } else {
                    SafeRandomRolloutPolicy.select_action(state, id, &mut context.rng)
                };
            }

            let mut successor = state.clone();
            successor
                .step(&joint_action)
                .expect("action application should succeed");

            let reward = self
                .rollout_evaluator
                .evaluate(&successor, &mut context.rng)[player_id];

            let index = action.value_index();
            visits[index] += 1;
            rewards[index] += reward;
            simulation_count += 1;
        }

        // select root action with best mean reward; otherwise select random safe action
        let action = Action::VALUES
            .into_iter()
            .filter(|action| visits[action.value_index()] > 0)
            .max_by(|a, b| {
                let a = a.value_index();
                let b = b.value_index();
                (rewards[a] / visits[a] as f64).total_cmp(&(rewards[b] / visits[b] as f64))
            })
            .or_else(|| {
                state
                    .safe_actions(player_id)
                    .expect("player id should be valid")
                    .choose(&mut context.rng)
                    .copied()
            });

        AgentDecision {
            action,
            simulation_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, sync::Arc};

    use rand::{SeedableRng, rngs::ChaCha8Rng};

    use crate::engine::{action::Direction, grid::Grid, state::Spawn};

    use super::*;

    fn state() -> GameState {
        GameState::new(
            Arc::new(Grid::filled(10, 8, false)),
            vec![
                Spawn {
                    x: 2,
                    y: 3,
                    direction: Direction::East,
                },
                Spawn {
                    x: 7,
                    y: 3,
                    direction: Direction::West,
                },
            ],
        )
        .unwrap()
    }

    fn context(budget: SearchBudget) -> AgentContext {
        AgentContext {
            rng: ChaCha8Rng::seed_from_u64(42),
            budget,
        }
    }

    #[derive(Default)]
    struct RecordingEvaluator {
        positions: RefCell<Vec<(usize, usize)>>,
    }

    impl RolloutEvaluator for RecordingEvaluator {
        fn evaluate(&self, state: &GameState, _rng: &mut ChaCha8Rng) -> Vec<f64> {
            // The evaluator receives exactly one simultaneous step from the root.
            assert_eq!(state.tick, 1);
            let p = &state.players[0];
            self.positions.borrow_mut().push((p.x, p.y));
            vec![if p.y == 2 { 1.0 } else { 0.0 }, 0.0]
        }
    }

    #[test]
    fn balances_samples_and_selects_highest_mean_reward() {
        let state = state();
        let original = state.clone();
        let mut agent = FlatMonteCarloAgent {
            rollout_evaluator: RecordingEvaluator::default(),
        };
        let mut ctx = context(SearchBudget::Simulations(12));
        let decision = agent.select_action(&state, 0, &mut ctx);
        assert_eq!(decision.simulation_count, 12);
        assert_eq!(decision.action, Some(Action::Left));
        let positions = agent.rollout_evaluator.positions.borrow();
        for expected in [(2, 2), (3, 3), (2, 4)] {
            assert_eq!(positions.iter().filter(|&&p| p == expected).count(), 4);
        }
        assert_eq!(state, original);
    }

    #[test]
    fn partial_round_respects_simulation_budget() {
        let state = state();
        let mut agent = FlatMonteCarloAgent {
            rollout_evaluator: RecordingEvaluator::default(),
        };
        let mut ctx = context(SearchBudget::Simulations(2));
        let decision = agent.select_action(&state, 0, &mut ctx);
        assert_eq!(decision.simulation_count, 2);
        let positions = agent.rollout_evaluator.positions.borrow();
        assert_eq!(positions.len(), 2);
        assert_ne!(positions[0], positions[1]);
        assert!(decision.action.is_some());
    }

    #[test]
    fn zero_budget_uses_safe_fallback() {
        let state = state();
        for budget in [
            SearchBudget::Simulations(0),
            SearchBudget::Time(Duration::ZERO),
        ] {
            let mut agent = FlatMonteCarloAgent {
                rollout_evaluator: RecordingEvaluator::default(),
            };
            let mut ctx = context(budget);
            let decision = agent.select_action(&state, 0, &mut ctx);
            assert_eq!(decision.simulation_count, 0);
            assert!(
                state
                    .safe_actions(0)
                    .unwrap()
                    .contains(&decision.action.unwrap())
            );
            assert!(agent.rollout_evaluator.positions.borrow().is_empty());
        }
    }

    #[test]
    fn eliminated_player_does_not_search() {
        let mut state = state();
        state.players[0].eliminated_at = Some(0);
        let mut agent = FlatMonteCarloAgent {
            rollout_evaluator: RecordingEvaluator::default(),
        };
        let mut ctx = context(SearchBudget::Simulations(10));
        let decision = agent.select_action(&state, 0, &mut ctx);
        assert_eq!(decision.action, None);
        assert_eq!(decision.simulation_count, 0);
    }
}
