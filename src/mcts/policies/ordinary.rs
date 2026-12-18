use crate::mcts::{
    policies::prog_duct::ProgressiveDuctTreePolicy,
    proposals::ordinary::OrdinaryJointActionProposal, selection::DecoupledUcb,
    widening::ProgressiveWidening,
};

pub type OrdinaryDuctTreePolicy = ProgressiveDuctTreePolicy<OrdinaryJointActionProposal>;

impl Default for ProgressiveDuctTreePolicy<OrdinaryJointActionProposal> {
    fn default() -> Self {
        Self {
            selection: DecoupledUcb::default(),
            widening: ProgressiveWidening::default(),
            proposal: OrdinaryJointActionProposal::default(),
        }
    }
}
