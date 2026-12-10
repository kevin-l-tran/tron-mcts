use std::{
    sync::{
        Arc,
        mpsc::{Receiver, channel},
    },
    thread,
    time::Duration,
};

use rand::{SeedableRng, rngs::ChaCha8Rng};
use tron_mcts::{
    agents::{
        chatgpt_bot::ChatGPTAgent,
        duct_mcts::DuctMctsAgent,
        interface::{Agent, AgentContext, SearchBudget},
        mobility::MobilityAgent,
        random::{RandomAgent, SafeRandomAgent},
        registry::BotKind,
        simple::SimpleAgent,
        voronoi::VoronoiAgent,
    },
    engine::generate::{ArenaConfig, SpawnConfig, generate_arena, generate_spawns},
    runner::{
        match_runner::{MatchRunner, MatchRunnerError, RunConfig},
        replay::Replay,
    },
    visualizer::{app::MatchEvent, config::GameConfig, run},
};

fn create_agent(bot: BotKind) -> Box<dyn Agent> {
    match bot {
        BotKind::Random => Box::new(RandomAgent),
        BotKind::SafeRandom => Box::new(SafeRandomAgent),
        BotKind::Simple => Box::new(SimpleAgent),
        BotKind::Mobility => Box::new(MobilityAgent),
        BotKind::Voronoi => Box::new(VoronoiAgent),
        BotKind::DuctMcts => Box::new(DuctMctsAgent::new()),
        BotKind::ChatGPT => Box::new(ChatGPTAgent::new()),
    }
}

fn start_match(config: &GameConfig) -> Result<(Replay, Receiver<MatchEvent>), String> {
    config.validate()?;
    let roster = config.roster();
    let mut rng = ChaCha8Rng::from_rng(&mut rand::rng());
    let arena = generate_arena(
        &ArenaConfig {
            width: config.width,
            height: config.height,
            obstacle_density: config.obstacle_density,
        },
        &mut rng,
    )
    .map_err(|error| format!("Arena generation failed: {error:?}"))?;

    let spawns = generate_spawns(
        &arena,
        &SpawnConfig {
            player_count: roster.len() as u8,
            min_spawn_distance: config.min_spawn_distance,
            min_boundary_distance: config.min_boundary_distance,
            min_reachable_region_proportion: config.min_reachable_region_proportion,
            max_attempts: config.max_spawn_attempts,
        },
        &mut rng,
    )
    .map_err(|error| {
        format!("Spawn generation failed: {error:?}. Try again or relax the spawn settings.")
    })?;

    let contexts = (0..roster.len())
        .map(|id| AgentContext {
            rng: ChaCha8Rng::seed_from_u64(1234 + id as u64),
            budget: SearchBudget::Time(Duration::from_millis(config.decision_budget_ms)),
        })
        .collect();

    let arena = Arc::new(arena);
    let t_arena = Arc::clone(&arena);
    let t_spawns = spawns.clone();
    let run_config = RunConfig {
        max_ticks: config.max_ticks,
        record_replay: true,
    };
    let (tx, rx) = channel();

    thread::spawn(move || {
        let agents = roster.into_iter().map(create_agent).collect();
        let mut runner = match MatchRunner::new(t_arena, t_spawns, agents, contexts, run_config) {
            Ok(runner) => runner,
            Err(error) => {
                let _ = tx.send(MatchEvent::Error(error));
                return;
            }
        };
        // Stream individual ticks so dropping an old receiver stops its worker.
        loop {
            let event = match runner.step() {
                Ok(frame) => MatchEvent::Frame(frame),
                Err(MatchRunnerError::GameTerminated) => MatchEvent::Finished,
                Err(error) => MatchEvent::Error(error),
            };
            let finished = !matches!(&event, MatchEvent::Frame(_));
            if tx.send(event).is_err() || finished {
                break;
            }
        }
    });

    Ok((
        Replay {
            arena,
            spawns,
            frames: vec![],
        },
        rx,
    ))
}

fn main() -> eframe::Result {
    run(start_match)
}
