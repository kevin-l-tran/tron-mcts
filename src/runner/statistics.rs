use super::tournament_runner::{TournamentConfig, TournamentResult};
use std::time::Duration;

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
