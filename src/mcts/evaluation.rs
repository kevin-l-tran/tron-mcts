use crate::{algorithms::voronoi::voronoi_territory, engine::state::GameState};

// evaluate a state using one normalized rank reward (reward is in [0, 1]) per player
pub trait StateEvaluator {
    fn evaluate(&self, state: &GameState) -> Vec<f64>;
}

pub fn calculate_rewards(placements: &[f64]) -> Vec<f64> {
    let n = placements.len();
    if n <= 1 {
        return vec![1.0; n];
    }
    placements
        .iter()
        .map(|&rank| (n as f64 - rank) / (n - 1) as f64)
        .collect()
}

pub fn terminal_rewards(state: &GameState) -> Vec<f64> {
    calculate_rewards(&state.outcome().expect("game state should be terminal"))
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct VoronoiEvaluator;

impl StateEvaluator for VoronoiEvaluator {
    fn evaluate(&self, state: &GameState) -> Vec<f64> {
        if state.is_terminal() {
            return terminal_rewards(state);
        }

        let n = state.players.len();
        if n <= 1 {
            return vec![1.0; n];
        }

        let territory = voronoi_territory(state);
        let mut rewards = vec![0.0; n];

        for i in 0..n {
            for j in i + 1..n {
                let score = match (
                    state.players[i].eliminated_at,
                    state.players[j].eliminated_at,
                ) {
                    (None, None) => {
                        // if both are not eliminated,
                        let total = territory[i] + territory[j];

                        if total == 0.0 {
                            // score_i = 0.5 if total territory is 0
                            0.5
                        } else {
                            // score_i = t_i / (t_i + t_j)
                            territory[i] / total
                        }
                    }
                    (None, Some(_)) => 1.0,
                    (Some(_), None) => 0.0,
                    (Some(a), Some(b)) if a > b => 1.0,
                    (Some(a), Some(b)) if a < b => 0.0,
                    (Some(_), Some(_)) => 0.5,
                };
                rewards[i] += score;
                rewards[j] += 1.0 - score;
            }
        }

        for reward in &mut rewards {
            *reward /= (n - 1) as f64;
        }
        rewards
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::engine::{
        action::{Action, Direction},
        grid::Grid,
        state::Spawn,
    };

    use super::*;

    fn state(arena: Grid<bool>, spawns: Vec<Spawn>) -> GameState {
        GameState::new(Arc::new(arena), spawns).unwrap()
    }

    fn spawn(x: usize, y: usize, direction: Direction) -> Spawn {
        Spawn { x, y, direction }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn normalizes_rank_rewards_including_single_player() {
        assert_eq!(calculate_rewards(&[1.0, 2.0, 3.0]), vec![1.0, 0.5, 0.0]);
        assert_eq!(calculate_rewards(&[1.5, 1.5]), vec![0.5, 0.5]);
        assert_eq!(calculate_rewards(&[1.0]), vec![1.0]);
        assert!(calculate_rewards(&[]).is_empty());
    }

    #[test]
    fn equal_territories_receive_equal_rewards() {
        let s = state(
            Grid::filled(3, 3, false),
            vec![spawn(0, 1, Direction::East), spawn(2, 1, Direction::West)],
        );
        assert!(!s.is_terminal());
        assert_eq!(VoronoiEvaluator.evaluate(&s), vec![0.5, 0.5]);
    }

    #[test]
    fn rewards_are_proportional_to_pairwise_territory() {
        let mut arena = Grid::filled(7, 3, false);
        for y in 0..3 {
            arena[(2, y)] = true;
        }
        let s = state(
            arena,
            vec![spawn(1, 1, Direction::North), spawn(4, 1, Direction::North)],
        );
        let original = s.clone();
        assert!(!s.is_terminal());
        assert_eq!(voronoi_territory(&s), vec![5.0, 11.0]);
        assert_eq!(VoronoiEvaluator.evaluate(&s), vec![5.0 / 16.0, 11.0 / 16.0]);
        assert_eq!(s, original);
    }

    #[test]
    fn handles_zero_territories_without_nan() {
        let mut arena = Grid::filled(3, 3, true);
        arena[(0, 0)] = false;
        arena[(2, 2)] = false;
        let s = state(
            arena,
            vec![spawn(0, 0, Direction::East), spawn(2, 2, Direction::West)],
        );
        assert!(!s.is_terminal());
        assert_eq!(voronoi_territory(&s), vec![0.0, 0.0]);
        assert_eq!(VoronoiEvaluator.evaluate(&s), vec![0.5, 0.5]);
    }

    #[test]
    fn uses_exact_elimination_order_and_ties_in_nonterminal_states() {
        let mut arena = Grid::filled(11, 7, false);
        for (x, y) in [(1, 4), (3, 4), (5, 3)] {
            arena[(x, y)] = true;
        }
        let mut s = state(
            arena,
            [1, 3, 5, 7, 9]
                .into_iter()
                .map(|x| spawn(x, 5, Direction::North))
                .collect(),
        );
        s.step(&[Some(Action::Straight); 5]).unwrap();
        s.step(&[
            None,
            None,
            Some(Action::Straight),
            Some(Action::Straight),
            Some(Action::Straight),
        ])
        .unwrap();
        assert!(!s.is_terminal());
        assert_eq!(s.alive_count, 2);
        assert_eq!(s.players[0].eliminated_at, s.players[1].eliminated_at);
        assert!(s.players[0].eliminated_at < s.players[2].eliminated_at);
        assert!(s.players[2].eliminated_at.is_some());
        assert!(s.players[3].eliminated_at.is_none());
        assert!(s.players[4].eliminated_at.is_none());

        let rewards = VoronoiEvaluator.evaluate(&s);
        assert_eq!(rewards.len(), 5);
        assert_eq!(&rewards[..3], &[0.125, 0.125, 0.5]);
        assert!(rewards[3] >= 0.75 && rewards[4] >= 0.75);
        assert!(
            rewards
                .iter()
                .all(|&r| r.is_finite() && (0.0..=1.0).contains(&r))
        );
        assert_close(rewards.iter().sum(), 2.5);
    }

    #[test]
    fn returns_exact_terminal_tie_rewards() {
        let mut s = state(
            Grid::filled(3, 3, false),
            vec![spawn(0, 1, Direction::East), spawn(2, 1, Direction::West)],
        );
        s.step(&[Some(Action::Straight); 2]).unwrap();
        assert!(s.is_terminal());
        assert_eq!(
            VoronoiEvaluator.evaluate(&s),
            calculate_rewards(&s.outcome().unwrap())
        );
        assert_eq!(VoronoiEvaluator.evaluate(&s), vec![0.5, 0.5]);
    }

    #[test]
    fn preserves_normalized_rank_reward_sum_for_three_living_players() {
        let s = state(
            Grid::filled(7, 7, false),
            vec![
                spawn(1, 3, Direction::North),
                spawn(3, 3, Direction::North),
                spawn(5, 3, Direction::North),
            ],
        );
        assert!(!s.is_terminal());
        let rewards = VoronoiEvaluator.evaluate(&s);
        assert_eq!(rewards.len(), 3);
        assert!(
            rewards
                .iter()
                .all(|&r| r.is_finite() && (0.0..=1.0).contains(&r))
        );
        assert_close(rewards.iter().sum(), 1.5);
    }
}
