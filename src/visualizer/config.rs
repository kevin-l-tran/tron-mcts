use eframe::egui;

pub const MAX_PLAYERS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BotKind {
    Random,
    SafeRandom,
    Simple,
    Mobility,
    Voronoi,
    DuctMcts,
    ChatGPT,
}

impl BotKind {
    pub const ALL: [Self; 7] = [
        Self::Random,
        Self::SafeRandom,
        Self::Simple,
        Self::Mobility,
        Self::Voronoi,
        Self::DuctMcts,
        Self::ChatGPT,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Random => "Random",
            Self::SafeRandom => "Safe Random",
            Self::Simple => "Simple",
            Self::Mobility => "Mobility",
            Self::Voronoi => "Voronoi",
            Self::DuctMcts => "DUCT MCTS",
            Self::ChatGPT => "ChatGPT",
        }
    }
}

#[derive(Clone, Debug)]
pub struct GameConfig {
    pub width: usize,
    pub height: usize,
    pub obstacle_density: f64,
    pub min_spawn_distance: usize,
    pub min_boundary_distance: usize,
    pub min_reachable_region_proportion: f64,
    pub max_spawn_attempts: Option<usize>,
    pub max_ticks: usize,
    pub decision_budget_ms: u64,
    // Counts follow BotKind::ALL; zero excludes that bot type.
    pub bot_counts: [usize; BotKind::ALL.len()],
}

impl Default for GameConfig {
    fn default() -> Self {
        Self {
            width: 20,
            height: 20,
            obstacle_density: 0.01,
            min_spawn_distance: 10,
            min_boundary_distance: 0,
            min_reachable_region_proportion: 0.8,
            max_spawn_attempts: None,
            max_ticks: 1500,
            decision_budget_ms: 100,
            bot_counts: [0, 0, 0, 2, 0, 0, 0],
        }
    }
}

impl GameConfig {
    pub fn player_count(&self) -> usize {
        self.bot_counts
            .iter()
            .copied()
            .fold(0, usize::saturating_add)
    }

    pub fn roster(&self) -> Vec<BotKind> {
        BotKind::ALL
            .into_iter()
            .zip(self.bot_counts)
            .flat_map(|(bot, count)| std::iter::repeat(bot).take(count))
            .collect()
    }

    pub fn validate(&self) -> Result<(), String> {
        let count = self.player_count();
        if !(2..=MAX_PLAYERS).contains(&count) {
            return Err(format!("Select between 2 and {MAX_PLAYERS} bots."));
        }
        if self.width < 2 || self.height < 2 {
            return Err("Arena dimensions must be at least 2 x 2.".into());
        }
        let cells = self
            .width
            .checked_mul(self.height)
            .ok_or_else(|| "Arena dimensions are too large.".to_owned())?;
        if cells < count {
            return Err("Arena has fewer cells than players.".into());
        }
        if !(0.0..1.0).contains(&self.obstacle_density) {
            return Err("Obstacle density must be in [0, 1).".into());
        }
        if !(0.0..=1.0).contains(&self.min_reachable_region_proportion) {
            return Err("Reachable region proportion must be in [0, 1].".into());
        }
        let margin = self.min_boundary_distance;
        if margin > (self.width - 1) / 2 || margin > (self.height - 1) / 2 {
            return Err("Boundary distance leaves no valid spawn cells.".into());
        }
        let inner_width = self.width - 2 * margin;
        let inner_height = self.height - 2 * margin;
        if inner_width * inner_height < count {
            return Err("Not enough cells inside the spawn boundary.".into());
        }
        if self.min_spawn_distance > (inner_width - 1).saturating_add(inner_height - 1) {
            return Err("Spawn distance exceeds the maximum possible distance.".into());
        }
        if self.max_ticks == 0 || self.decision_budget_ms == 0 || self.max_spawn_attempts == Some(0)
        {
            return Err(
                "Tick limit, decision budget and custom attempt limit must be positive.".into(),
            );
        }
        Ok(())
    }
}

pub(super) enum ConfigAction {
    Apply,
    Cancel,
}

pub(super) fn draw(
    ui: &mut egui::Ui,
    config: &mut GameConfig,
    can_cancel: bool,
    error: Option<&str>,
) -> Option<ConfigAction> {
    ui.heading("TRON / CONFIG");
    ui.separator();
    let mut action = None;
    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.heading("Arena");
        egui::Grid::new("arena_config")
            .num_columns(2)
            .spacing([20.0, 8.0])
            .show(ui, |ui| {
                ui.label("Width");
                ui.add(egui::DragValue::new(&mut config.width).range(2..=256));
                ui.end_row();
                ui.label("Height");
                ui.add(egui::DragValue::new(&mut config.height).range(2..=256));
                ui.end_row();
                ui.label("Obstacle density");
                ui.add(
                    egui::Slider::new(&mut config.obstacle_density, 0.0..=0.99).fixed_decimals(2),
                );
                ui.end_row();
                ui.label("Minimum spawn distance");
                ui.add(egui::DragValue::new(&mut config.min_spawn_distance).range(0..=510));
                ui.end_row();
                ui.label("Minimum boundary distance");
                ui.add(egui::DragValue::new(&mut config.min_boundary_distance).range(0..=127));
                ui.end_row();
                ui.label("Minimum reachable region proportion");
                ui.add(
                    egui::Slider::new(&mut config.min_reachable_region_proportion, 0.0..=1.0)
                        .fixed_decimals(2),
                );
                ui.end_row();
                ui.label("Spawn attempt limit");
                ui.horizontal(|ui| {
                    let mut automatic = config.max_spawn_attempts.is_none();
                    if ui.checkbox(&mut automatic, "Automatic").changed() {
                        config.max_spawn_attempts = if automatic { None } else { Some(1000) };
                    }
                    if let Some(attempts) = &mut config.max_spawn_attempts {
                        ui.add(egui::DragValue::new(attempts).range(1..=100_000));
                    }
                });
                ui.end_row();
            });
        ui.add_space(12.0);
        ui.heading("Bots");
        egui::Grid::new("bot_counts")
            .num_columns(2)
            .spacing([20.0, 8.0])
            .show(ui, |ui| {
                for (bot, count) in BotKind::ALL.into_iter().zip(config.bot_counts.iter_mut()) {
                    ui.label(bot.label());
                    ui.add(egui::DragValue::new(count).range(0..=MAX_PLAYERS));
                    ui.end_row();
                }
            });
        ui.label(format!(
            "Total players: {} / {MAX_PLAYERS}",
            config.player_count()
        ));
        ui.add_space(12.0);
        ui.heading("Match");
        egui::Grid::new("match_config")
            .num_columns(2)
            .spacing([20.0, 8.0])
            .show(ui, |ui| {
                ui.label("Maximum ticks");
                ui.add(egui::DragValue::new(&mut config.max_ticks).range(1..=100_000));
                ui.end_row();
                ui.label("Decision budget per bot");
                ui.add(
                    egui::DragValue::new(&mut config.decision_budget_ms)
                        .range(1..=10_000)
                        .suffix(" ms"),
                );
                ui.end_row();
            });
        ui.separator();
        let validation = config.validate();
        if let Err(message) = &validation {
            ui.colored_label(egui::Color32::LIGHT_RED, message);
        }
        if let Some(message) = error {
            ui.colored_label(egui::Color32::LIGHT_RED, message);
        }
        ui.horizontal(|ui| {
            let label = if can_cancel {
                "Apply & New Game"
            } else {
                "Start Game"
            };
            if ui
                .add_enabled(validation.is_ok(), egui::Button::new(label))
                .clicked()
            {
                action = Some(ConfigAction::Apply);
            }
            if can_cancel && ui.button("Cancel").clicked() {
                action = Some(ConfigAction::Cancel);
            }
            if ui.button("Reset Defaults").clicked() {
                *config = GameConfig::default();
            }
        });
    });
    action
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        let config = GameConfig::default();
        assert!(config.validate().is_ok());
        assert_eq!(config.roster(), vec![BotKind::Mobility; 2]);
    }

    #[test]
    fn roster_matches_counts_and_order() {
        let config = GameConfig {
            bot_counts: [1, 0, 0, 2, 0, 1, 0],
            ..Default::default()
        };
        assert_eq!(config.player_count(), 4);
        assert_eq!(
            config.roster(),
            vec![
                BotKind::Random,
                BotKind::Mobility,
                BotKind::Mobility,
                BotKind::DuctMcts
            ]
        );
    }

    #[test]
    fn invalid_player_count_is_rejected() {
        for count in [0, 1, MAX_PLAYERS + 1] {
            let config = GameConfig {
                bot_counts: [count, 0, 0, 0, 0, 0, 0],
                ..Default::default()
            };
            assert!(config.validate().is_err());
        }
    }

    #[test]
    fn impossible_spawn_settings_are_rejected() {
        let config = GameConfig {
            min_boundary_distance: 10,
            ..Default::default()
        };
        assert!(config.validate().is_err());
        let config = GameConfig {
            min_spawn_distance: 100,
            ..Default::default()
        };
        assert!(config.validate().is_err());
    }
}
