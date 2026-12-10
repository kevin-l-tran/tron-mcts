use crate::{
    agents::interface::{Agent, AgentContext, AgentDecision},
    engine::state::GameState,
    mcts::{
        controller::SearchController,
        evaluation::VoronoiEvaluator,
        policies::{
            adaptive::AdaptiveTreePolicy, duct::DuctTreePolicy,
            prog_duct::ProgressiveDuctTreePolicy,
        },
        proposals::ordinary::OrdinaryJointActionProposal,
        rollout::CutoffRollout,
        rollout_policies::WallFollowingRolloutPolicy,
        selection::DecoupledUcb,
        widening::ProgressiveWidening,
    },
};

pub struct DuctMctsAgent {
    tree_policy: AdaptiveTreePolicy<DuctTreePolicy, ProgressiveDuctTreePolicy>,
    rollout_evaluator: CutoffRollout<VoronoiEvaluator, WallFollowingRolloutPolicy>,
}

impl DuctMctsAgent {
    pub fn new() -> DuctMctsAgent {
        let tree_policy = AdaptiveTreePolicy {
            widening_threshold: 3usize.pow(3), // 2 living players; 9 joint actions
            unrestricted_policy: DuctTreePolicy {
                selection: DecoupledUcb::default(),
            },
            restricted_policy: ProgressiveDuctTreePolicy {
                selection: DecoupledUcb::default(),
                widening: ProgressiveWidening::default(),
                proposal: OrdinaryJointActionProposal::default(),
            },
        };

        let rollout_evaluator = CutoffRollout {
            policy: WallFollowingRolloutPolicy,
            evaluator: VoronoiEvaluator,
            max_depth: 10,
        };

        DuctMctsAgent {
            tree_policy,
            rollout_evaluator,
        }
    }
}

impl Agent for DuctMctsAgent {
    fn select_action(
        &mut self,
        state: &GameState,
        player_id: usize,
        context: &mut AgentContext,
    ) -> AgentDecision {
        let mut controller = SearchController::initialize(
            state,
            player_id,
            self.tree_policy,
            self.rollout_evaluator,
        );

        controller.search(&context.budget, &mut context.rng);

        AgentDecision {
            action: controller.best_action(&mut context.rng),
            simulation_count: controller.simulation_count,
        }
    }
}
