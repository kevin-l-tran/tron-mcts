use super::tournament_runner::{TournamentConfig, TournamentResult};
use std::{collections::BTreeMap, time::Duration};

#[derive(Clone, Debug, Default)]
pub struct BotStatistics {
    pub appearances: usize,
    pub ranked_games: usize,
    pub timeouts: usize,
    pub win_credit: f64,
    pub rank_sum: f64,
    pub score_sum: f64,
    pub survival_ticks: usize,
    pub decisions: usize,
    pub decision_time: Duration,
    pub max_decision_time: Duration,
    pub work: usize,
    pub timed_decisions: usize,
    pub budget_overruns: usize,
}

fn mean(sum: f64, count: usize) -> Option<f64> {
    (count > 0).then(|| sum / count as f64)
}

impl BotStatistics {
    pub fn win_rate(&self) -> Option<f64> {
        mean(self.win_credit, self.ranked_games)
    }
    pub fn mean_rank(&self) -> Option<f64> {
        mean(self.rank_sum, self.ranked_games)
    }
    pub fn mean_score(&self) -> Option<f64> {
        mean(self.score_sum, self.ranked_games)
    }
    pub fn mean_survival_ticks(&self) -> Option<f64> {
        mean(self.survival_ticks as f64, self.appearances)
    }
    pub fn mean_decision_ms(&self) -> Option<f64> {
        mean(self.decision_time.as_secs_f64() * 1000.0, self.decisions)
    }
    pub fn work_per_decision(&self) -> Option<f64> {
        mean(self.work as f64, self.decisions)
    }
    pub fn work_per_second(&self) -> Option<f64> {
        (!self.decision_time.is_zero()).then(|| self.work as f64 / self.decision_time.as_secs_f64())
    }
    pub fn overrun_rate(&self) -> Option<f64> {
        mean(self.budget_overruns as f64, self.timed_decisions)
    }
}

pub fn aggregate(config: &TournamentConfig, result: &TournamentResult) -> Vec<BotStatistics> {
    let mut summaries = vec![BotStatistics::default(); config.roster.len()];
    for game in &result.matches {
        let n = game.participants.len() as f64;
        for player in &game.participants {
            let s = &mut summaries[player.spec_id];
            s.appearances += 1;
            if let Some(rank) = player.rank {
                s.ranked_games += 1;
                s.rank_sum += rank;
                s.score_sum += (n - rank) / (n - 1.0);
                s.win_credit += player.win_credit.expect("ranked players have win credit");
            } else {
                s.timeouts += 1;
            }
            s.survival_ticks += player.survival_ticks;
            s.decisions += player.stats.decision_count;
            s.decision_time += player.stats.total_decision_time;
            s.max_decision_time = s.max_decision_time.max(player.stats.max_decision_time);
            s.work += player.stats.total_simulation_counts;
            if player.timed_budget {
                s.timed_decisions += player.stats.decision_count;
                s.budget_overruns += player.stats.budget_overrun_count;
            }
        }
    }
    summaries
}

/// Aggregate by bot, number of living players and actual root policy.
#[derive(Clone, Debug, Default)]
pub struct MctsStatistics {
    pub decisions: usize,
    pub simulations: usize,
    pub decision_time: Duration,
    pub total_depth: usize,
    pub max_depth: usize,
    pub nodes_created: usize,
    pub root_children: usize,
    pub single_visit_children: usize,
    pub effective_children_sum: f64,
    pub effective_children_count: usize,
    pub pair_coverage_sum: f64,
    pub pair_cv_sum: f64,
    pub pair_fragmentation_sum: f64,
    pub pair_samples: usize,
}

impl MctsStatistics {
    pub fn mean_depth(&self) -> Option<f64> {
        mean(self.total_depth as f64, self.simulations)
    }
    pub fn sims_per_second(&self) -> Option<f64> {
        (!self.decision_time.is_zero())
            .then(|| self.simulations as f64 / self.decision_time.as_secs_f64())
    }
    pub fn mean_root_children(&self) -> Option<f64> {
        mean(self.root_children as f64, self.decisions)
    }
    pub fn mean_effective_children(&self) -> Option<f64> {
        mean(self.effective_children_sum, self.effective_children_count)
    }
    pub fn single_visit_rate(&self) -> Option<f64> {
        mean(self.single_visit_children as f64, self.root_children)
    }
    pub fn mean_pair_coverage(&self) -> Option<f64> {
        mean(self.pair_coverage_sum, self.pair_samples)
    }
    pub fn mean_pair_cv(&self) -> Option<f64> {
        mean(self.pair_cv_sum, self.pair_samples)
    }
    pub fn mean_pair_fragmentation(&self) -> Option<f64> {
        mean(self.pair_fragmentation_sum, self.pair_samples)
    }
}

pub fn aggregate_mcts(result: &TournamentResult) -> BTreeMap<(usize, usize, bool), MctsStatistics> {
    let mut summaries = BTreeMap::<_, MctsStatistics>::new();
    for game in &result.matches {
        for record in &game.mcts_decisions {
            let stats = &record.stats;
            let key = (
                game.participants[record.seat].spec_id,
                stats.active_players,
                stats.root_uses_pw,
            );
            let s = summaries.entry(key).or_default();
            s.decisions += 1;
            s.simulations += stats.simulations;
            s.decision_time += record.elapsed;
            s.total_depth += stats.total_depth();
            s.max_depth = s.max_depth.max(stats.max_depth());
            s.nodes_created += stats.nodes_created;
            s.root_children += stats.root_child_visits.len();
            s.single_visit_children += stats.single_visit_children();
            if let Some(n) = stats.effective_children() {
                s.effective_children_sum += n;
                s.effective_children_count += 1;
            }
            if let (Some(coverage), Some(cv), Some(fragmentation)) = (
                stats.pair_cell_coverage,
                stats.pair_count_cv,
                stats.pair_fragmentation,
            ) {
                s.pair_coverage_sum += coverage;
                s.pair_cv_sum += cv;
                s.pair_fragmentation_sum += fragmentation;
                s.pair_samples += 1;
            }
        }
    }
    summaries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{
        match_runner::{AgentStats, TerminationReason},
        tournament_runner::{ParticipantResult, TournamentMatchResult},
    };

    #[test]
    fn aggregates_appearances_and_excludes_unranked_matches_from_scores() {
        let config: TournamentConfig =
            toml::from_str(include_str!("../../tournament.toml")).unwrap();
        let participant = |spec_id, rank, win_credit| ParticipantResult {
            spec_id,
            participant_id: spec_id,
            seat: spec_id,
            seed: 0,
            rank,
            win_credit,
            survival_ticks: 10,
            timed_budget: true,
            stats: AgentStats {
                total_decision_time: Duration::from_millis(40),
                total_simulation_counts: 100,
                decision_count: 10,
                max_decision_time: Duration::from_millis(8),
                budget_overrun_count: 2,
            },
        };
        let game = |match_id, termination, participants| TournamentMatchResult {
            match_id,
            scenario_id: 0,
            arena_seed: 0,
            spawn_seed: 0,
            rotation: match_id,
            ticks: 10,
            termination,
            elapsed: Duration::ZERO,
            participants,
            mcts_decisions: Vec::new(),
        };
        let result = TournamentResult {
            matches: vec![
                game(
                    0,
                    TerminationReason::GameOver,
                    vec![
                        participant(0, Some(1.0), Some(1.0)),
                        participant(1, Some(2.0), Some(0.0)),
                    ],
                ),
                game(
                    1,
                    TerminationReason::MaxTickTimeout,
                    vec![participant(0, None, None), participant(1, None, None)],
                ),
            ],
        };
        let s = &aggregate(&config, &result)[0];
        assert_eq!(s.appearances, 2);
        assert_eq!(s.ranked_games, 1);
        assert_eq!(s.timeouts, 1);
        assert_eq!(s.win_rate(), Some(1.0));
        assert_eq!(s.mean_score(), Some(1.0));
        assert_eq!(s.mean_decision_ms(), Some(4.0));
        assert_eq!(s.work_per_decision(), Some(10.0));
        assert_eq!(s.overrun_rate(), Some(0.2));
    }
}
