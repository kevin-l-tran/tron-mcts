use crate::{
    agents::interface::{Agent, AgentContext, AgentDecision},
    algorithms::simple_selection::simple_select_action,
    engine::state::GameState,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SimpleAgent;

impl Agent for SimpleAgent {
    fn select_action(
        &mut self,
        state: &GameState,
        player_id: usize,
        context: &mut AgentContext,
    ) -> AgentDecision {
        let action = simple_select_action(state, player_id, &mut context.rng);

        AgentDecision {
            action,
            simulation_count: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rand::{SeedableRng, rngs::ChaCha8Rng};

    use crate::{
        agents::interface::SearchBudget,
        engine::{
            action::{Action, Direction},
            grid::Grid,
            state::Spawn,
        },
    };

    use super::*;

    fn context() -> AgentContext {
        AgentContext {
            rng: ChaCha8Rng::seed_from_u64(1234),
            budget: SearchBudget::Simulations(0),
        }
    }

    #[test]
    fn delegates_action_selection_to_shared_policy() {
        let mut arena = Grid::filled(5, 5, false);
        for (x, y) in [(2, 1), (0, 2), (4, 2)] {
            arena[(x, y)] = true;
        }
        let state = GameState::new(
            Arc::new(arena),
            vec![Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            }],
        )
        .unwrap();

        let expected = simple_select_action(&state, 0, &mut context().rng);
        let decision = SimpleAgent.select_action(&state, 0, &mut context());

        assert_eq!(decision.action, expected);
        assert_eq!(decision.simulation_count, 0);
    }

    #[test]
    fn selects_action_for_requested_player() {
        let mut arena = Grid::filled(7, 5, false);
        arena[(4, 1)] = true;
        arena[(3, 2)] = true;

        let state = GameState::new(
            Arc::new(arena),
            vec![
                Spawn {
                    x: 1,
                    y: 2,
                    direction: Direction::North,
                },
                Spawn {
                    x: 4,
                    y: 2,
                    direction: Direction::North,
                },
            ],
        )
        .unwrap();

        let decision = SimpleAgent.select_action(&state, 1, &mut context());

        assert_eq!(decision.action, Some(Action::Right));
        assert_eq!(decision.simulation_count, 0);
    }

    #[test]
    fn returns_none_and_zero_simulations_when_trapped() {
        let mut arena = Grid::filled(3, 3, false);
        for (x, y) in [(1, 0), (0, 1), (2, 1)] {
            arena[(x, y)] = true;
        }
        let state = GameState::new(
            Arc::new(arena),
            vec![Spawn {
                x: 1,
                y: 1,
                direction: Direction::North,
            }],
        )
        .unwrap();

        let decision = SimpleAgent.select_action(&state, 0, &mut context());

        assert_eq!(decision.action, None);
        assert_eq!(decision.simulation_count, 0);
    }
}
