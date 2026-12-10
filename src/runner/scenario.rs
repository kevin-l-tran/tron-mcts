use crate::engine::{
    generate::{ArenaConfig, SpawnConfig, generate_arena, generate_spawns},
    state::{Arena, Spawn},
};
use rand::{SeedableRng, rngs::ChaCha8Rng};
use serde::Deserialize;
use std::sync::Arc;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArenaSettings {
    pub width: usize,
    pub height: usize,
    pub obstacle_density: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpawnSettings {
    pub min_spawn_distance: usize,
    pub min_boundary_distance: usize,
    pub min_reachable_region_proportion: f64,
    pub max_attempts: Option<usize>,
}

pub struct Scenario {
    pub arena: Arc<Arena>,
    pub spawns: Vec<Spawn>,
}

impl Scenario {
    pub fn generate(
        arena: &ArenaSettings,
        spawn: &SpawnSettings,
        player_count: usize,
        arena_seed: u64,
        spawn_seed: u64,
    ) -> Result<Self, String> {
        let arena = generate_arena(
            &ArenaConfig {
                width: arena.width,
                height: arena.height,
                obstacle_density: arena.obstacle_density,
            },
            &mut ChaCha8Rng::seed_from_u64(arena_seed),
        )
        .map_err(|err| format!("arena generation failed: {err:?}"))?;
        let spawns = generate_spawns(
            &arena,
            &SpawnConfig {
                player_count: player_count.try_into().map_err(|_| "too many players")?,
                min_spawn_distance: spawn.min_spawn_distance,
                min_boundary_distance: spawn.min_boundary_distance,
                min_reachable_region_proportion: spawn.min_reachable_region_proportion,
                max_attempts: spawn.max_attempts.or(Some(2000)),
            },
            &mut ChaCha8Rng::seed_from_u64(spawn_seed),
        )
        .map_err(|err| format!("spawn generation failed: {err:?}"))?;
        Ok(Self {
            arena: Arc::new(arena),
            spawns,
        })
    }
}
