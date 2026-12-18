use crate::mcts::{
    policies::prog_duct::ProgressiveDuctTreePolicy,
    proposals::geometric::GeometricJointActionProposal, selection::DecoupledUcb,
    widening::ProgressiveWidening,
};

pub type GeometricDuctTreePolicy = ProgressiveDuctTreePolicy<GeometricJointActionProposal>;

impl Default for ProgressiveDuctTreePolicy<GeometricJointActionProposal> {
    fn default() -> Self {
        Self {
            selection: DecoupledUcb::default(),
            widening: ProgressiveWidening::default(),
            proposal: GeometricJointActionProposal::default(),
        }
    }
}
