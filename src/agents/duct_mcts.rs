use crate::{
    agents::interface::{Agent, AgentContext, AgentDecision},
    engine::state::GameState,
    mcts::{
        analytics::MctsSearchStats,
        controller::SearchController,
        evaluation::ChamberCapacityEvaluator,
        policies::{
            adaptive::AdaptiveTreePolicy, duct::DuctTreePolicy,
            prog_duct::ProgressiveDuctTreePolicy,
        },
        proposals::ordinary::OrdinaryJointActionProposal,
        rollout::CutoffRollout,
        rollout_policies::SafeRandomRolloutPolicy,
        selection::DecoupledUcb,
        widening::ProgressiveWidening,
    },
};

pub struct DuctMctsAgent {
    tree_policy: AdaptiveTreePolicy<DuctTreePolicy, ProgressiveDuctTreePolicy>,
    rollout_evaluator: CutoffRollout<ChamberCapacityEvaluator, SafeRandomRolloutPolicy>,
}

impl DuctMctsAgent {
    pub fn new() -> DuctMctsAgent {
        let tree_policy = AdaptiveTreePolicy {
            widening_threshold: 3usize.pow(3), // 3 living players; 27 joint actions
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
            evaluator: ChamberCapacityEvaluator,
            // random rollout does best in general
            // see: N.G.P. Den Teuling and M.H.M. Winands. Monte-Carlo Tree Search for the simultaneous move game
            //      Tron. In Proceedings of Computer Games Workshop (ECAI), pages 126–141, 2012.
            policy: SafeRandomRolloutPolicy,
            max_depth: 10,
        };

        DuctMctsAgent {
            tree_policy,
            rollout_evaluator,
        }
    }

    fn decide(
        &mut self,
        state: &GameState,
        player_id: usize,
        context: &mut AgentContext,
        collect_stats: bool,
    ) -> (AgentDecision, Option<MctsSearchStats>) {
        let mut controller = SearchController::initialize(
            state,
            player_id,
            self.tree_policy,
            self.rollout_evaluator,
        );

        controller.search(&context.budget, &mut context.rng);

        let decision = AgentDecision {
            action: controller.best_action(&mut context.rng),
            simulation_count: controller.simulation_count,
        };

        let stats = collect_stats.then(|| {
            let uses_pw = 3usize.saturating_pow(state.alive_count as u32)
                > self.tree_policy.widening_threshold;

            MctsSearchStats::from_tree(&controller.tree, player_id, uses_pw)
        });

        (decision, stats)
    }
}

impl Agent for DuctMctsAgent {
    fn select_action(
        &mut self,
        state: &GameState,
        player_id: usize,
        context: &mut AgentContext,
    ) -> AgentDecision {
        self.decide(state, player_id, context, false).0
    }

    fn select_action_with_stats(
        &mut self,
        state: &GameState,
        player_id: usize,
        context: &mut AgentContext,
    ) -> (AgentDecision, Option<MctsSearchStats>) {
        self.decide(state, player_id, context, true)
    }
}
