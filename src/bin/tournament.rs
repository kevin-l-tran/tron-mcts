use std::{
    env,
    fs::{self, File},
    io::{self, IsTerminal, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    time::{Duration, Instant},
};
use tron_mcts::runner::{
    statistics::aggregate,
    tournament_runner::{Progress, TournamentConfig, TournamentResult, TournamentRunner},
};

struct ProgressBar {
    terminal: bool,
    last_update: Instant,
    start: Instant,
    line_width: usize,
}

impl ProgressBar {
    fn new() -> Self {
        Self {
            terminal: io::stderr().is_terminal(),
            last_update: Instant::now(),
            start: Instant::now(),
            line_width: 0,
        }
    }

    fn update(&mut self, event: Progress) {
        let (completed, total, status) = match event {
            Progress::Generating {
                completed,
                total,
                scenario,
            } => (completed, total, format!("generating scenario {scenario}")),
            Progress::MatchStarted { completed, total } => {
                (completed, total, format!("match {} running", completed + 1))
            }
            Progress::Tick {
                completed,
                total,
                tick,
            } => {
                if self.last_update.elapsed()
                    < Duration::from_millis(if self.terminal { 200 } else { 5000 })
                {
                    return;
                }
                (
                    completed,
                    total,
                    format!("match {} tick {tick}", completed + 1),
                )
            }
            Progress::MatchFinished { completed, total } => (
                completed,
                total,
                if completed == total {
                    "finished".to_owned()
                } else {
                    "match finished".to_owned()
                },
            ),
        };
        self.last_update = Instant::now();
        let filled = ((completed as u128 * 28) / total as u128) as usize;
        let line = format!(
            "[{}{}] {completed}/{total} | {status} | {:.1}s",
            "#".repeat(filled),
            "-".repeat(28 - filled),
            self.start.elapsed().as_secs_f64()
        );
        if self.terminal {
            let _ = write!(
                io::stderr(),
                "\r{line:<width$}",
                width = self.line_width.max(line.len())
            );
            self.line_width = line.len();
            let _ = io::stderr().flush();
        } else {
            eprintln!("{line}");
        }
    }

    fn finish(&self) {
        if self.terminal {
            eprintln!();
        }
    }
}

fn value(v: Option<f64>, decimals: usize) -> String {
    v.map(|v| format!("{v:.decimals$}"))
        .unwrap_or_else(|| "--".to_owned())
}
fn percent(v: Option<f64>) -> String {
    value(v.map(|x| x * 100.0), 1)
}

fn print_report(config: &TournamentConfig, result: &TournamentResult, elapsed: Duration) {
    let stats = aggregate(config, result);
    let mut ids: Vec<_> = (0..stats.len()).collect();
    ids.sort_by(|&a, &b| {
        stats[b]
            .mean_score()
            .unwrap_or(-1.0)
            .total_cmp(&stats[a].mean_score().unwrap_or(-1.0))
            .then_with(|| config.roster[a].name.cmp(&config.roster[b].name))
    });
    let width = config
        .roster
        .iter()
        .map(|s| s.name.chars().count())
        .max()
        .unwrap_or(3)
        .max(3);
    let completed = result
        .matches
        .iter()
        .filter(|m| {
            matches!(
                m.termination,
                tron_mcts::runner::match_runner::TerminationReason::GameOver
            )
        })
        .count();
    println!(
        "\n{} matches | {} finished | {} tick-limit timeouts | {:.1}s\n",
        result.matches.len(),
        completed,
        result.matches.len() - completed,
        elapsed.as_secs_f64()
    );
    println!(
        "{:<width$} {:>6} {:>6} {:>7} {:>7} {:>7} {:>9}",
        "Bot", "Games", "Ranked", "Win %", "Rank", "Score", "Surv/tick"
    );
    for &id in &ids {
        let s = &stats[id];
        println!(
            "{:<width$} {:>6} {:>6} {:>7} {:>7} {:>7} {:>9}",
            config.roster[id].name,
            s.appearances,
            s.ranked_games,
            percent(s.win_rate()),
            value(s.mean_rank(), 2),
            value(s.mean_score(), 3),
            value(s.mean_survival_ticks(), 1)
        );
    }
    println!(
        "\n{:<width$} {:>9} {:>9} {:>9} {:>10} {:>10} {:>9}",
        "Bot", "Decisions", "Mean ms", "Max ms", "Work/move", "Work/sec", "Overrun %"
    );
    for &id in &ids {
        let s = &stats[id];
        println!(
            "{:<width$} {:>9} {:>9} {:>9} {:>10} {:>10} {:>9}",
            config.roster[id].name,
            s.decisions,
            value(s.mean_decision_ms(), 3),
            value(
                (s.decisions > 0).then(|| s.max_decision_time.as_secs_f64() * 1000.0),
                3
            ),
            value(s.work_per_decision(), 1),
            value(s.work_per_second(), 1),
            percent(s.overrun_rate())
        );
    }
    println!(
        "\nWin %, rank and score use ranked appearances only; tied wins split credit.\nSurvival is observed until elimination or match end. Work units differ by bot.\nOverrun % applies only to time budgets; -- means unavailable."
    );
}

fn csv_text(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}
fn csv_option(v: Option<f64>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

fn export_csv(dir: &Path, config: &TournamentConfig, result: &TournamentResult) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let mut matches = io::BufWriter::new(File::create(dir.join("matches.csv"))?);
    let mut players = io::BufWriter::new(File::create(dir.join("participants.csv"))?);
    writeln!(
        matches,
        "match_id,scenario_id,arena_seed,spawn_seed,rotation,ticks,termination,elapsed_ms"
    )?;
    writeln!(
        players,
        "match_id,scenario_id,spec_id,bot,participant_id,seat,agent_seed,rank,win_credit,survival_ticks,decisions,decision_ms,max_decision_ms,work,timed_budget,budget_overruns"
    )?;
    for game in &result.matches {
        writeln!(
            matches,
            "{},{},{},{},{},{},{:?},{}",
            game.match_id,
            game.scenario_id,
            game.arena_seed,
            game.spawn_seed,
            game.rotation,
            game.ticks,
            game.termination,
            game.elapsed.as_secs_f64() * 1000.0
        )?;
        for p in &game.participants {
            writeln!(
                players,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                game.match_id,
                game.scenario_id,
                p.spec_id,
                csv_text(&config.roster[p.spec_id].name),
                p.participant_id,
                p.seat,
                p.seed,
                csv_option(p.rank),
                csv_option(p.win_credit),
                p.survival_ticks,
                p.stats.decision_count,
                p.stats.total_decision_time.as_secs_f64() * 1000.0,
                p.stats.max_decision_time.as_secs_f64() * 1000.0,
                p.stats.total_simulation_counts,
                p.timed_budget,
                p.stats.budget_overrun_count
            )?;
        }
    }
    matches.flush()?;
    players.flush()?;
    Ok(())
}

const USAGE: &str = "Usage: tournament [--config tournament.toml] [--output-dir results]";

fn run() -> Result<(), String> {
    let mut config_path = PathBuf::from("tournament.toml");
    let mut output = None;
    let mut args = env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--help" | "-h") => {
                println!("{USAGE}");
                return Ok(());
            }
            Some("--config") => {
                config_path = PathBuf::from(args.next().ok_or("--config requires a path")?)
            }
            Some("--output-dir") => {
                output = Some(PathBuf::from(
                    args.next().ok_or("--output-dir requires a path")?,
                ))
            }
            _ => return Err(format!("unknown argument {:?}\n{USAGE}", arg)),
        }
    }
    let content =
        fs::read_to_string(&config_path).map_err(|e| format!("{}: {e}", config_path.display()))?;
    let config: TournamentConfig =
        toml::from_str(&content).map_err(|e| format!("{}: {e}", config_path.display()))?;
    let runner = TournamentRunner::new(config.clone())?;
    let start = Instant::now();
    let mut progress = ProgressBar::new();
    let result = runner.run(|event| progress.update(event));
    progress.finish();
    let result = result?;
    print_report(&config, &result, start.elapsed());
    if let Some(dir) = output {
        export_csv(&dir, &config, &result).map_err(|e| format!("CSV export failed: {e}"))?;
        println!("CSV results: {}", dir.display());
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Tournament failed: {err}");
            ExitCode::FAILURE
        }
    }
}
