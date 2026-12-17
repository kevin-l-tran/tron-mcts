use crate::{
    algorithms::{
        block_cut_capacity::BlockCutCapacity,
        graph::GridGraph,
        voronoi::{voronoi_ownership, voronoi_territory},
    },
    engine::state::GameState,
};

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
pub struct ChamberCapacityEvaluator;

impl StateEvaluator for ChamberCapacityEvaluator {
    fn evaluate(&self, state: &GameState) -> Vec<f64> {
        if state.is_terminal() {
            return terminal_rewards(state);
        }

        let n = state.players.len();
        if n <= 1 {
            return vec![1.0; n];
        }

        let ownership = voronoi_ownership(state);
        let mut capacities = vec![0.0; n];
        let mut rewards = vec![0.0; n];

        let mut evaluator = BlockCutCapacity::new(state.arena.width * state.arena.height);
        let graph = GridGraph::new(state.arena.width, state.arena.height);

        for id in 0..n {
            let owns_cell = |cell| ownership[cell] == (1u64 << id);
            let position = graph.cell(state.players[id].x, state.players[id].y);
            let capacity = evaluator.capacity(&graph, position, owns_cell);

            capacities[id] = capacity as f64;
        }

        for i in 0..n {
            for j in i + 1..n {
                let score = match (
                    state.players[i].eliminated_at,
                    state.players[j].eliminated_at,
                ) {
                    (None, None) => {
                        // if both are not eliminated,
                        let total = capacities[i] + capacities[j];

                        if total == 0.0 {
                            // score_i = 0.5 if total capacity is 0
                            0.5
                        } else {
                            // score_i = t_i / (t_i + t_j)
                            capacities[i] / total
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

    mod chamber_capacity {
        use super::*;

        #[test]
        fn equal_capacities_receive_equal_rewards() {
            let s = state(
                Grid::filled(3, 3, false),
                vec![spawn(0, 1, Direction::East), spawn(2, 1, Direction::West)],
            );
            assert!(!s.is_terminal());
            assert_eq!(ChamberCapacityEvaluator.evaluate(&s), vec![0.5, 0.5]);
        }

        #[test]
        fn rewards_are_proportional_to_unequal_capacities() {
            let mut arena = Grid::filled(9, 3, true);
            for x in 1..=3 {
                arena[(x, 1)] = false;
            }
            for x in 5..=8 {
                arena[(x, 1)] = false;
            }
            let s = state(
                arena,
                vec![spawn(1, 1, Direction::East), spawn(5, 1, Direction::East)],
            );
            let original = s.clone();
            assert!(!s.is_terminal());

            // The two disjoint corridors have capacities 2 and 3.
            let rewards = ChamberCapacityEvaluator.evaluate(&s);
            assert_eq!(rewards.len(), 2);
            assert_close(rewards[0], 2.0 / 5.0);
            assert_close(rewards[1], 3.0 / 5.0);
            assert_eq!(s, original);
        }

        #[test]
        fn handles_zero_capacities_without_nan() {
            let mut arena = Grid::filled(3, 3, true);
            arena[(0, 0)] = false;
            arena[(2, 2)] = false;
            let s = state(
                arena,
                vec![spawn(0, 0, Direction::East), spawn(2, 2, Direction::West)],
            );
            assert!(!s.is_terminal());
            assert_eq!(ChamberCapacityEvaluator.evaluate(&s), vec![0.5, 0.5]);
        }

        #[test]
        fn handles_one_zero_capacity() {
            let mut arena = Grid::filled(5, 3, true);
            for cell in [(0, 1), (2, 1), (3, 1), (4, 1)] {
                arena[cell] = false;
            }
            let s = state(
                arena,
                vec![spawn(0, 1, Direction::East), spawn(2, 1, Direction::East)],
            );
            assert!(!s.is_terminal());
            assert_eq!(ChamberCapacityEvaluator.evaluate(&s), vec![0.0, 1.0]);
        }

        #[test]
        fn excludes_contested_cells_from_capacity() {
            let mut arena = Grid::filled(8, 3, true);
            for x in 0..8 {
                arena[(x, 1)] = false;
            }
            let s = state(
                arena,
                vec![spawn(0, 1, Direction::East), spawn(4, 1, Direction::East)],
            );
            assert!(!s.is_terminal());

            // x = 2 is contested. Player 0 can only visit x = 1.
            // Player 1 can visit x = 3 or the longer branch x = 5, 6, 7.
            assert_eq!(voronoi_territory(&s), vec![1.5, 4.5]);
            let rewards = ChamberCapacityEvaluator.evaluate(&s);
            assert_eq!(rewards.len(), 2);
            assert_close(rewards[0], 1.0 / 4.0);
            assert_close(rewards[1], 3.0 / 4.0);
        }

        #[test]
        fn chooses_one_exit_per_block_instead_of_counting_all_territory() {
            let mut arena = Grid::filled(10, 7, true);
            // Player 0: a 2x2 block with exits of lengths 3 and 2.
            for cell in [
                (1, 1),
                (2, 1),
                (1, 2),
                (2, 2),
                (3, 1),
                (4, 1),
                (5, 1),
                (1, 3),
                (1, 4),
            ] {
                arena[cell] = false;
            }
            // Player 1: an independent corridor of length 8 (excluding head).
            for x in 1..=9 {
                arena[(x, 6)] = false;
            }
            let s = state(
                arena,
                vec![spawn(1, 1, Direction::East), spawn(1, 6, Direction::East)],
            );
            assert!(!s.is_terminal());
            assert_eq!(voronoi_territory(&s), vec![8.0, 8.0]);
            assert_eq!(VoronoiEvaluator.evaluate(&s), vec![0.5, 0.5]);

            // Player 0: 3 + max(3, 2) = 6; player 1: 8.
            let rewards = ChamberCapacityEvaluator.evaluate(&s);
            assert_eq!(rewards.len(), 2);
            assert_close(rewards[0], 6.0 / 14.0);
            assert_close(rewards[1], 8.0 / 14.0);
        }

        #[test]
        fn three_equal_players_each_receive_half() {
            let mut arena = Grid::filled(5, 5, true);
            for y in [0, 2, 4] {
                for x in 1..=3 {
                    arena[(x, y)] = false;
                }
            }
            let s = state(
                arena,
                vec![
                    spawn(1, 0, Direction::East),
                    spawn(1, 2, Direction::East),
                    spawn(1, 4, Direction::East),
                ],
            );
            assert!(!s.is_terminal());
            assert_eq!(ChamberCapacityEvaluator.evaluate(&s), vec![0.5; 3]);
        }

        #[test]
        fn uses_pairwise_normalization_for_three_unequal_players() {
            let mut arena = Grid::filled(5, 5, true);
            for (y, end) in [(0, 2), (2, 3), (4, 4)] {
                for x in 1..=end {
                    arena[(x, y)] = false;
                }
            }
            let s = state(
                arena,
                vec![
                    spawn(1, 0, Direction::East),
                    spawn(1, 2, Direction::East),
                    spawn(1, 4, Direction::East),
                ],
            );
            assert!(!s.is_terminal());

            // Capacities 1, 2, 3: average each player's two pairwise scores.
            let rewards = ChamberCapacityEvaluator.evaluate(&s);
            assert_eq!(rewards.len(), 3);
            assert_close(rewards[0], (1.0 / 3.0 + 1.0 / 4.0) / 2.0);
            assert_close(rewards[1], (2.0 / 3.0 + 2.0 / 5.0) / 2.0);
            assert_close(rewards[2], (3.0 / 4.0 + 3.0 / 5.0) / 2.0);
            assert_close(rewards.iter().sum(), 1.5);
            assert!(
                rewards
                    .iter()
                    .all(|&r| r.is_finite() && (0.0..=1.0).contains(&r))
            );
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

            let rewards = ChamberCapacityEvaluator.evaluate(&s);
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
            assert_eq!(ChamberCapacityEvaluator.evaluate(&s), vec![0.5, 0.5]);
        }

        #[test]
        fn returns_exact_terminal_winner_rewards() {
            let mut s = state(
                Grid::filled(3, 3, false),
                vec![spawn(0, 0, Direction::West), spawn(2, 2, Direction::West)],
            );
            s.step(&[Some(Action::Straight); 2]).unwrap();
            assert!(s.is_terminal());
            assert_eq!(ChamberCapacityEvaluator.evaluate(&s), vec![0.0, 1.0]);
        }

        #[test]
        fn returns_one_for_single_player() {
            let s = state(
                Grid::filled(3, 3, false),
                vec![spawn(1, 1, Direction::East)],
            );
            assert_eq!(ChamberCapacityEvaluator.evaluate(&s), vec![1.0]);
        }
    }
}
