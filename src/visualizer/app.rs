use std::{
    sync::mpsc::{Receiver, TryRecvError},
    time::{Duration, Instant},
};

use eframe::egui::{self, Key};

use crate::runner::{
    match_runner::{MatchRunnerError, ReplayFrame},
    replay::ReplayPlayer,
};

use super::{
    ReplayFactory, board,
    config::{self, GameConfig},
    controls::{self, Command, SPEEDS},
};

pub enum MatchEvent {
    Frame(ReplayFrame),
    Error(MatchRunnerError),
    Finished,
}

struct MatchView {
    receiver: Option<Receiver<MatchEvent>>,
    player: ReplayPlayer,
    live: bool,
    playing: bool,
    speed_index: usize,
    elapsed: f32,
    last_update: Instant,
    error: Option<String>,
}

impl MatchView {
    fn new(player: ReplayPlayer, receiver: Receiver<MatchEvent>, speed_index: usize) -> Self {
        Self {
            player,
            receiver: Some(receiver),
            live: true,
            playing: false,
            speed_index,
            elapsed: 0.0,
            last_update: Instant::now(),
            error: None,
        }
    }

    fn seek(&mut self, tick: usize) -> bool {
        match self.player.seek(tick) {
            Ok(()) => {
                self.error = None;
                true
            }
            Err(error) => {
                self.error = Some(format!("Could not seek replay: {error:?}"));
                false
            }
        }
    }

    fn advance(&mut self) -> bool {
        match self.player.step_forward() {
            Ok(moved) => {
                self.error = None;
                moved
            }
            Err(error) => {
                self.error = Some(format!("Could not advance replay: {error:?}"));
                false
            }
        }
    }

    fn command(&mut self, command: Command) {
        if self.live {
            return;
        }

        self.elapsed = 0.0;
        self.last_update = Instant::now();

        match command {
            Command::PlayPause => {
                if !self.playing
                    && (self.player.tick() == self.player.total_ticks()
                        || self.player.state().is_terminal())
                    && !self.seek(0)
                {
                    return;
                }
                self.playing = !self.playing;
            }
            Command::First => {
                self.playing = false;
                self.seek(0);
            }
            Command::Restart => {
                self.playing = true;
                self.seek(0);
            }
            Command::Previous => {
                self.playing = false;
                if let Err(error) = self.player.step_backward() {
                    self.error = Some(format!("Could not rewind replay: {error:?}"));
                } else {
                    self.error = None;
                }
            }
            Command::Next => {
                self.playing = false;
                self.advance();
            }
            Command::Last => {
                self.playing = false;
                self.seek(self.player.total_ticks());
            }
            Command::Seek(tick) => {
                self.playing = false;
                self.seek(tick);
            }
        }
    }

    fn handle_keyboard(&mut self, ctx: &egui::Context) {
        if self.live {
            return;
        }

        let command = ctx.input(|input| {
            if input.key_pressed(Key::Space) {
                Some(Command::PlayPause)
            } else if input.key_pressed(Key::ArrowRight) || input.key_pressed(Key::D) {
                Some(Command::Next)
            } else if input.key_pressed(Key::ArrowLeft) || input.key_pressed(Key::A) {
                Some(Command::Previous)
            } else if input.key_pressed(Key::R) {
                Some(Command::Restart)
            } else {
                None
            }
        });

        if let Some(command) = command {
            self.command(command);
        }

        ctx.input(|input| {
            if input.key_pressed(Key::ArrowUp) || input.key_pressed(Key::W) {
                self.speed_index = (self.speed_index + 1).min(SPEEDS.len() - 1);
            }
            if input.key_pressed(Key::ArrowDown) || input.key_pressed(Key::S) {
                self.speed_index = self.speed_index.saturating_sub(1);
            }
        });
    }

    fn update_playback(&mut self, ctx: &egui::Context) {
        if self.live {
            self.live_playback(ctx);
        } else {
            self.recorded_playback(ctx);
        }
    }

    fn live_playback(&mut self, ctx: &egui::Context) {
        let mut finished = false;

        if let Some(receiver) = &self.receiver {
            loop {
                match receiver.try_recv() {
                    Ok(MatchEvent::Frame(frame)) => self.player.append_frame(frame),
                    Ok(MatchEvent::Finished) => {
                        finished = true;
                        break;
                    }
                    Ok(MatchEvent::Error(error)) => {
                        self.error = Some(format!("Match runner failed: {error:?}"));
                        finished = true;
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.error = Some("Match runner disconnected unexpectedly".to_owned());
                        finished = true;
                        break;
                    }
                }
            }
        } else {
            self.error = Some("Live match receiver is missing".to_owned());
            finished = true;
        }

        if let Err(error) = self.player.seek(self.player.total_ticks()) {
            self.error = Some(format!("Could not advance live replay: {error:?}"));
            finished = true;
        }

        if finished {
            self.live = false;
            self.receiver = None;
            self.playing = false;
            self.elapsed = 0.0;
            self.last_update = Instant::now();
        } else {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }

    fn recorded_playback(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        let delta = now.duration_since(self.last_update).as_secs_f32().min(0.25);
        self.last_update = now;

        if !self.playing {
            return;
        }

        self.elapsed += delta;
        let seconds_per_tick = 1.0 / SPEEDS[self.speed_index];
        while self.elapsed >= seconds_per_tick {
            self.elapsed -= seconds_per_tick;
            if !self.advance()
                || self.player.tick() == self.player.total_ticks()
                || self.player.state().is_terminal()
            {
                self.playing = false;
                self.elapsed = 0.0;
                break;
            }
        }

        if self.playing {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }
}

pub(super) struct VisualizerApp {
    replay_factory: ReplayFactory,
    active_config: GameConfig,
    draft: Option<GameConfig>,
    game: Option<MatchView>,
    config_error: Option<String>,
}

impl VisualizerApp {
    pub(super) fn new(replay_factory: ReplayFactory) -> Self {
        let active_config = GameConfig::default();
        Self {
            replay_factory,
            draft: Some(active_config.clone()),
            active_config,
            game: None,
            config_error: None,
        }
    }

    fn start_game(&mut self, config: GameConfig) -> Result<(), String> {
        config.validate()?;
        let (replay, receiver) = (self.replay_factory)(&config)?;
        let player = ReplayPlayer::new(replay)
            .map_err(|error| format!("Invalid initial replay: {error:?}"))?;
        let speed_index = self.game.as_ref().map_or(4, |game| game.speed_index);
        // Replacing the old view drops its receiver and stops its worker at a tick boundary.
        self.game = Some(MatchView::new(player, receiver, speed_index));
        self.active_config = config;
        self.draft = None;
        self.config_error = None;
        Ok(())
    }

    fn open_config(&mut self) {
        self.draft = Some(self.active_config.clone());
        self.config_error = None;
        if let Some(game) = &mut self.game {
            game.playing = false;
        }
    }
}

impl eframe::App for VisualizerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        if let Some(draft) = &mut self.draft {
            // Keep collecting frames from the running match while editing its replacement.
            if let Some(game) = &mut self.game {
                game.update_playback(&ctx);
            }
            let action = egui::CentralPanel::default()
                .show(ui, |ui| {
                    config::draw(ui, draft, self.game.is_some(), self.config_error.as_deref())
                })
                .inner;
            match action {
                Some(config::ConfigAction::Apply) => {
                    let next = self.draft.as_ref().unwrap().clone();
                    if let Err(error) = self.start_game(next) {
                        self.config_error = Some(error);
                    }
                    ctx.request_repaint();
                }
                Some(config::ConfigAction::Cancel) => {
                    self.draft = None;
                    self.config_error = None;
                    ctx.request_repaint();
                }
                None => {}
            }
            return;
        }

        let Some(game) = &mut self.game else {
            return;
        };
        game.handle_keyboard(&ctx);
        game.update_playback(&ctx);
        let mut new_game = ctx.input(|input| input.key_pressed(Key::N));
        let mut open_config = false;

        egui::Panel::top("header").resizable(false).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading(if game.live {
                    "TRON / LIVE"
                } else {
                    "TRON / REPLAY"
                });
                ui.separator();
                new_game |= ui.button("New Game").clicked();
                open_config = ui.button("Config").clicked();
            });
            ui.label(format!(
                "Tick {} / {}   |   {} alive",
                game.player.tick(),
                game.player.total_ticks(),
                game.player.state().alive_count,
            ));
            if let Some(error) = &self.config_error {
                ui.colored_label(egui::Color32::LIGHT_RED, error);
            }
        });

        let command = egui::Panel::bottom("playback")
            .resizable(false)
            .show(ui, |ui| {
                let command = if game.live {
                    ui.label("Match running — displaying latest available tick");
                    None
                } else {
                    controls::draw_playback(ui, &game.player, game.playing, &mut game.speed_index)
                };
                if let Some(error) = &game.error {
                    ui.colored_label(egui::Color32::LIGHT_RED, error);
                }
                command
            })
            .inner;

        if let Some(command) = command {
            game.command(command);
        }

        let roster = self.active_config.roster();
        egui::Panel::right("players")
            .default_size(230.0)
            .show(ui, |ui| {
                controls::draw_players(ui, game.player.state(), &roster)
            });

        egui::CentralPanel::default().show(ui, |ui| {
            board::draw(ui, game.player.state());
        });

        if open_config {
            self.open_config();
            ctx.request_repaint();
        } else if new_game {
            if let Err(error) = self.start_game(self.active_config.clone()) {
                self.config_error = Some(error);
            }
            ctx.request_repaint();
        }
    }
}
