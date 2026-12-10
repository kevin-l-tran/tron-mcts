use serde::Deserialize;

use crate::agents::wall_following::WallFollowingAgent;

use super::{
    chatgpt_bot::ChatGPTAgent,
    duct_mcts::DuctMctsAgent,
    interface::Agent,
    mobility::MobilityAgent,
    random::{RandomAgent, SafeRandomAgent},
    simple::SimpleAgent,
    voronoi::VoronoiAgent,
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
    DuctMcts,
    #[serde(rename = "chat_gpt", alias = "chatgpt")]
    ChatGPT,
}

impl BotKind {
    pub const ALL: [Self; 8] = [
        Self::Random,
        Self::SafeRandom,
        Self::Simple,
        Self::Mobility,
        Self::Voronoi,
        Self::WallFollowing,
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
            Self::WallFollowing => "Wall Following",
            Self::DuctMcts => "DUCT MCTS",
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
            Self::DuctMcts => Box::new(DuctMctsAgent::new()),
            Self::ChatGPT => Box::new(ChatGPTAgent::new()),
        }
    }
}
