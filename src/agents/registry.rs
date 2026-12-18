use serde::Deserialize;

use crate::agents::{
    chatgpt_bot::ChatGPTAgent,
    duct_mcts::DuctMctsAgent,
    flat_monte_carlo::FlatMonteCarlo,
    geometric_duct_mcts::GeometricDuctMctsAgent,
    interface::Agent,
    mobility::MobilityAgent,
    random::{RandomAgent, SafeRandomAgent},
    simple::SimpleAgent,
    voronoi::VoronoiAgent,
    wall_following::WallFollowingAgent,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BotKind {
    Random,
    SafeRandom,
    Simple,
    Mobility,
    Voronoi,
    WallFollowing,
    FlatMonteCarlo,
    DuctMcts,
    GeometricDuctMcts,
    #[serde(rename = "chat_gpt", alias = "chatgpt")]
    ChatGPT,
}

impl BotKind {
    pub const ALL: [Self; 10] = [
        Self::Random,
        Self::SafeRandom,
        Self::Simple,
        Self::Mobility,
        Self::Voronoi,
        Self::WallFollowing,
        Self::FlatMonteCarlo,
        Self::DuctMcts,
        Self::GeometricDuctMcts,
        Self::ChatGPT,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Random => "Random",
            Self::SafeRandom => "Safe Random",
            Self::Simple => "Simple",
            Self::Mobility => "Mobility",
            Self::Voronoi => "Voronoi",
            Self::WallFollowing => "Wall Following",
            Self::FlatMonteCarlo => "Flat Monte Carlo Search",
            Self::DuctMcts => "DUCT MCTS",
            Self::GeometricDuctMcts => "Geometric DUCT MCTS",
            Self::ChatGPT => "ChatGPT",
        }
    }

    pub fn create(self) -> Box<dyn Agent> {
        match self {
            Self::Random => Box::new(RandomAgent),
            Self::SafeRandom => Box::new(SafeRandomAgent),
            Self::Simple => Box::new(SimpleAgent),
            Self::Mobility => Box::new(MobilityAgent),
            Self::Voronoi => Box::new(VoronoiAgent),
            Self::WallFollowing => Box::new(WallFollowingAgent),
            Self::FlatMonteCarlo => Box::new(FlatMonteCarlo::new()),
            Self::DuctMcts => Box::new(DuctMctsAgent::new()),
            Self::GeometricDuctMcts => Box::new(GeometricDuctMctsAgent::new()),
            Self::ChatGPT => Box::new(ChatGPTAgent::new()),
        }
    }
}
