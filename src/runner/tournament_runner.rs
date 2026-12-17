use super::{
    match_runner::{AgentStats, MatchRunner, MctsDecisionRecord, RunConfig, TerminationReason},
    scenario::{ArenaSettings, Scenario, SpawnSettings},
};
use crate::agents::{
    interface::{AgentContext, SearchBudget},
    registry::BotKind,
};
use rand::{RngExt, SeedableRng, rngs::ChaCha8Rng, seq::SliceRandom};
use serde::Deserialize;
use std::{
    collections::HashSet,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub time_ms: Option<u64>,
    pub simulations: Option<usize>,
}

impl Budget {
    fn search_budget(self) -> Result<SearchBudget, String> {
        match (self.time_ms, self.simulations) {
            (Some(ms), None) if ms > 0 => Ok(SearchBudget::Time(Duration::from_millis(ms))),
            (None, Some(n)) if n > 0 => Ok(SearchBudget::Simulations(n)),
            _ => Err("budget must contain exactly one positive time_ms or simulations".into()),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentSpec {
    pub name: String,
    pub kind: BotKind,
    pub count: usize,
    pub budget: Option<Budget>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TournamentConfig {
    pub seed: u64,
    pub scenario_count: usize,
    pub rotate_seats: bool,
    pub max_ticks: usize,
    pub budget: Budget,
    pub arena: ArenaSettings,
    pub spawn: SpawnSettings,
    pub roster: Vec<AgentSpec>,
}

impl TournamentConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.scenario_count == 0 || self.max_ticks == 0 {
            return Err("scenario_count and max_ticks must be positive".into());
        }
        self.budget.search_budget()?;
        let mut names = HashSet::new();
        let mut count = 0usize;
        for spec in &self.roster {
            if spec.name.trim().is_empty()
                || spec.name.chars().any(char::is_control)
                || !names.insert(spec.name.as_str())
                || spec.count == 0
            {
                return Err(
                    "roster names must be unique, nonempty, and printable; counts must be positive"
                        .into(),
                );
            }
            spec.budget.unwrap_or(self.budget).search_budget()?;
            count = count
                .checked_add(spec.count)
                .ok_or("player count overflow")?;
        }
        if !(2..=254).contains(&count) {
            return Err("a tournament requires 2 to 254 players".into());
        }
        let a = &self.arena;
        let s = &self.spawn;
        let cells = a.width.checked_mul(a.height).ok_or("arena size overflow")?;
        if a.width < 2 || a.height < 2 || cells > isize::MAX as usize || cells < count {
            return Err("invalid arena dimensions for roster".into());
        }
        if !(0.0..1.0).contains(&a.obstacle_density)
            || !(0.0..=1.0).contains(&s.min_reachable_region_proportion)
            || s.max_attempts == Some(0)
        {
            return Err("invalid obstacle density, reachable proportion, or attempt limit".into());
        }
        let margin = s.min_boundary_distance;
        if margin > (a.width - 1) / 2 || margin > (a.height - 1) / 2 {
            return Err("spawn boundary leaves no cells".into());
        }
        let w = a.width - 2 * margin;
        let h = a.height - 2 * margin;
        if w * h < count || s.min_spawn_distance > (w - 1).saturating_add(h - 1) {
            return Err("spawn constraints cannot accommodate the roster".into());
        }
        self.scenario_count
            .checked_mul(if self.rotate_seats { count } else { 1 })
            .ok_or("match count overflow")?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Progress {
    Generating {
        completed: usize,
        total: usize,
        scenario: usize,
    },
    MatchStarted {
        completed: usize,
        total: usize,
    },
    Tick {
        completed: usize,
        total: usize,
        tick: usize,
    },
    MatchFinished {
        completed: usize,
        total: usize,
    },
}

#[derive(Clone, Debug)]
pub struct ParticipantResult {
    pub spec_id: usize,
    pub participant_id: usize,
    pub seat: usize,
    pub seed: u64,
    pub rank: Option<f64>,
    pub win_credit: Option<f64>,
    pub survival_ticks: usize,
    pub timed_budget: bool,
    pub stats: AgentStats,
}

#[derive(Clone, Debug)]
pub struct TournamentMatchResult {
    pub match_id: usize,
    pub scenario_id: usize,
    pub arena_seed: u64,
    pub spawn_seed: u64,
    pub rotation: usize,
    pub ticks: usize,
    pub termination: TerminationReason,
    pub elapsed: Duration,
    pub participants: Vec<ParticipantResult>,
    pub mcts_decisions: Vec<MctsDecisionRecord>,
}

pub struct TournamentResult {
    pub matches: Vec<TournamentMatchResult>,
}

// Participant identities, unlike seats, stay fixed across a scenario's rotations.
fn seat_order(order: &[usize], rotation: usize) -> impl Iterator<Item = usize> + '_ {
    (0..order.len()).map(move |seat| order[(seat + rotation) % order.len()])
}

fn win_credit(ranks: &[f64], seat: usize) -> f64 {
    let best = ranks.iter().copied().fold(f64::INFINITY, f64::min);
    if ranks[seat] == best {
        1.0 / ranks.iter().filter(|&&rank| rank == best).count() as f64
    } else {
        0.0
    }
}

pub struct TournamentRunner {
    config: TournamentConfig,
    collect_mcts_stats: bool,
}

impl TournamentRunner {
    pub fn new(config: TournamentConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            config,
            collect_mcts_stats: false,
        })
    }

    pub fn with_mcts_statistics(mut self, enabled: bool) -> Self {
        self.collect_mcts_stats = enabled;
        self
    }

    pub fn run(&self, mut progress: impl FnMut(Progress)) -> Result<TournamentResult, String> {
        let config = &self.config;
        let participants: Vec<usize> = config
            .roster
            .iter()
            .enumerate()
            .flat_map(|(id, spec)| std::iter::repeat(id).take(spec.count))
            .collect();
        let budgets = config
            .roster
            .iter()
            .map(|spec| spec.budget.unwrap_or(config.budget).search_budget())
            .collect::<Result<Vec<_>, _>>()?;
        let n = participants.len();
        let rotations = if config.rotate_seats { n } else { 1 };
        let total = config.scenario_count * rotations;
        let mut master = ChaCha8Rng::seed_from_u64(config.seed);
        let mut matches = Vec::new();

        for scenario_id in 0..config.scenario_count {
            progress(Progress::Generating {
                completed: matches.len(),
                total,
                scenario: scenario_id + 1,
            });
            let arena_seed = master.random();
            let spawn_seed = master.random();
            let roster_seed = master.random();
            let agent_seed = master.random();
            let scenario =
                Scenario::generate(&config.arena, &config.spawn, n, arena_seed, spawn_seed)
                    .map_err(|err| {
                        format!(
                            "scenario {} (arena seed {arena_seed}, spawn seed {spawn_seed}): {err}",
                            scenario_id + 1
                        )
                    })?;
            let mut order: Vec<usize> = (0..n).collect();
            order.shuffle(&mut ChaCha8Rng::seed_from_u64(roster_seed));
            let mut agent_rng = ChaCha8Rng::seed_from_u64(agent_seed);
            let seeds: Vec<u64> = (0..n).map(|_| agent_rng.random()).collect();

            for rotation in 0..rotations {
                let ids: Vec<_> = seat_order(&order, rotation).collect();
                let agents = ids
                    .iter()
                    .map(|&id| config.roster[participants[id]].kind.create())
                    .collect();
                let contexts = ids
                    .iter()
                    .map(|&id| AgentContext {
                        rng: ChaCha8Rng::seed_from_u64(seeds[id]),
                        budget: budgets[participants[id]],
                    })
                    .collect();
                let completed = matches.len();
                let mut runner = MatchRunner::new(
                    Arc::clone(&scenario.arena),
                    scenario.spawns.clone(),
                    agents,
                    contexts,
                    RunConfig {
                        max_ticks: config.max_ticks,
                        record_replay: false,
                    },
                )
                .map_err(|err| format!("match {} initialization failed: {err:?}", completed + 1))?
                .with_mcts_statistics(self.collect_mcts_stats);
                progress(Progress::MatchStarted { completed, total });
                let start = Instant::now();
                let mut tick = 0;
                let result = runner
                    .run_with_callback(|_| {
                        tick += 1;
                        progress(Progress::Tick {
                            completed,
                            total,
                            tick,
                        });
                    })
                    .map_err(|err| format!("match {} failed: {err:?}", completed + 1))?;
                let elapsed = start.elapsed();
                let rows = ids
                    .iter()
                    .enumerate()
                    .map(|(seat, &id)| ParticipantResult {
                        spec_id: participants[id],
                        participant_id: id,
                        seat,
                        seed: seeds[id],
                        rank: result.ranks.as_ref().map(|ranks| ranks[seat]),
                        win_credit: result.ranks.as_ref().map(|ranks| win_credit(ranks, seat)),
                        survival_ticks: result.final_state.players[seat]
                            .eliminated_at
                            .unwrap_or(result.ticks),
                        timed_budget: matches!(budgets[participants[id]], SearchBudget::Time(_)),
                        stats: result.agent_stats[seat],
                    })
                    .collect();
                matches.push(TournamentMatchResult {
                    match_id: completed,
                    scenario_id,
                    arena_seed,
                    spawn_seed,
                    rotation,
                    ticks: result.ticks,
                    termination: result.termination,
                    elapsed,
                    participants: rows,
                    mcts_decisions: result.mcts_decisions,
                });
                progress(Progress::MatchFinished {
                    completed: matches.len(),
                    total,
                });
            }
        }
        Ok(TournamentResult { matches })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotations_balance_every_seat() {
        let order = [2, 0, 3, 1];
        for seat in 0..order.len() {
            let seen: HashSet<_> = (0..order.len())
                .map(|r| seat_order(&order, r).nth(seat).unwrap())
                .collect();
            assert_eq!(seen.len(), order.len());
        }
    }

    #[test]
    fn tied_first_place_splits_credit() {
        let ranks = [1.5, 3.0, 1.5, 4.0];
        assert_eq!(win_credit(&ranks, 0), 0.5);
        assert_eq!(win_credit(&ranks, 1), 0.0);
        assert_eq!(win_credit(&ranks, 2), 0.5);
        assert_eq!(
            (0..ranks.len()).map(|s| win_credit(&ranks, s)).sum::<f64>(),
            1.0
        );
    }

    #[test]
    fn small_seeded_tournament_rotates_rosters_and_recreates_agents() {
        let mut config: TournamentConfig =
            toml::from_str(include_str!("./example_tournament.toml")).unwrap();
        config.scenario_count = 2;
        config.max_ticks = 100;
        config.arena.width = 10;
        config.arena.height = 10;
        config.arena.obstacle_density = 0.0;
        config.spawn.min_spawn_distance = 3;
        config.spawn.min_boundary_distance = 1;
        config.spawn.min_reachable_region_proportion = 0.5;
        config.roster.truncate(2);
        config.roster[0].kind = BotKind::Random;
        config.roster[1].kind = BotKind::SafeRandom;
        config.budget = Budget {
            time_ms: None,
            simulations: Some(10),
        };
        let runner = TournamentRunner::new(config).unwrap();
        let mut finished = 0;
        let first = runner
            .run(|p| {
                if let Progress::MatchFinished { completed, .. } = p {
                    finished = completed;
                }
            })
            .unwrap();
        let second = runner.run(|_| {}).unwrap();
        assert_eq!(finished, 4);
        assert_eq!(first.matches.len(), 4);
        for (a, b) in first.matches.iter().zip(&second.matches) {
            assert_eq!(a.ticks, b.ticks);
            assert_eq!(a.termination, b.termination);
            assert_eq!(a.arena_seed, b.arena_seed);
            assert_eq!(a.spawn_seed, b.spawn_seed);
            for (x, y) in a.participants.iter().zip(&b.participants) {
                assert_eq!(x.participant_id, y.participant_id);
                assert_eq!(x.seed, y.seed);
                assert_eq!(x.rank, y.rank);
                assert_eq!(x.stats.decision_count, y.stats.decision_count);
            }
        }
        for pair in first.matches.chunks_exact(2) {
            assert_eq!(pair[0].arena_seed, pair[1].arena_seed);
            assert_eq!(pair[0].spawn_seed, pair[1].spawn_seed);
            assert_eq!(
                pair[0].participants[0].participant_id,
                pair[1].participants[1].participant_id
            );
            assert_eq!(pair[0].participants[0].seed, pair[1].participants[1].seed);
        }
    }

    #[test]
    fn invalid_budgets_rejected() {
        assert!(
            Budget {
                time_ms: Some(10),
                simulations: Some(10)
            }
            .search_budget()
            .is_err()
        );
        assert!(
            Budget {
                time_ms: None,
                simulations: None
            }
            .search_budget()
            .is_err()
        );
    }
}
