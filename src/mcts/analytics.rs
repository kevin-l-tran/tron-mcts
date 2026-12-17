use crate::{engine::action::Action, mcts::node::SearchTree};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MctsSearchStats {
    pub active_players: usize,
    pub root_uses_pw: bool,
    pub simulations: usize,
    pub nodes_created: usize,
    // index = tree depth; value = evaluations at that depth
    pub depth_histogram: Vec<usize>,
    // 1 visit count per expanded exact root child
    pub root_child_visits: Vec<u32>,
    pub pair_cell_coverage: Option<f64>,
    pub pair_count_cv: Option<f64>,
    // mean # of children per self-vs-opponent action pair cell
    pub pair_fragmentation: Option<f64>,
}

impl MctsSearchStats {
    pub fn from_tree(tree: &SearchTree, player_id: usize, root_uses_pw: bool) -> Self {
        let root = &tree.nodes[tree.root as usize];
        let mut stats = Self {
            active_players: root.action_stats.iter().filter(|s| s.is_some()).count(),
            root_uses_pw,
            simulations: root.visits as usize,
            nodes_created: tree.nodes.len() - 1,
            root_child_visits: root
                .outgoing_edges
                .iter()
                .map(|&id| tree.nodes[tree.edges[id as usize].child as usize].visits)
                .collect(),
            ..Self::default()
        };

        let mut depths = vec![0; tree.nodes.len()];
        for (id, node) in tree.nodes.iter().enumerate() {
            let depth = depths[id];
            let mut child_visits = 0;

            for &edge_id in &node.outgoing_edges {
                let child = tree.edges[edge_id as usize].child as usize;
                depths[child] = depth + 1;
                child_visits += tree.nodes[child].visits as usize;
            }

            let evaluations = node.visits as usize - child_visits;

            if evaluations > 0 {
                if stats.depth_histogram.len() <= depth {
                    stats.depth_histogram.resize(depth + 1, 0);
                }

                stats.depth_histogram[depth] += evaluations;
            }
        }

        let mut coverage_sum = 0.0;
        let mut cv_sum = 0.0;
        let mut fragmentation_sum = 0.0;
        let mut measured_edges = 0;

        for (opponent, opponent_stats) in root.action_stats.iter().enumerate() {
            if opponent == player_id || opponent_stats.is_none() {
                continue;
            }

            let mut counts = [0usize; 9];
            let mut children = [0usize; 9];

            for (&edge_id, &visits) in root.outgoing_edges.iter().zip(&stats.root_child_visits) {
                let action = &tree.edges[edge_id as usize].action;
                // Same None-as-Straight convention as SearchNode::update_stats.
                let a = action[player_id].unwrap_or(Action::Straight).value_index();
                let b = action[opponent].unwrap_or(Action::Straight).value_index();
                counts[a * 3 + b] += visits as usize;
                children[a * 3 + b] += 1;
            }

            let total = counts.iter().sum::<usize>();
            if total == 0 {
                continue;
            }
            let covered = counts.iter().filter(|&&n| n > 0).count();
            let mean = total as f64 / 9.0;
            let variance = counts
                .iter()
                .map(|&n| (n as f64 - mean).powi(2))
                .sum::<f64>()
                / 9.0;

            coverage_sum += covered as f64 / 9.0;
            cv_sum += variance.sqrt() / mean;
            fragmentation_sum += children
                .iter()
                .zip(counts.iter())
                .filter_map(|(&n, &v)| (v > 0).then_some(n))
                .sum::<usize>() as f64
                / covered as f64;
            measured_edges += 1;
        }

        if measured_edges > 0 {
            let n = measured_edges as f64;
            stats.pair_cell_coverage = Some(coverage_sum / n);
            stats.pair_count_cv = Some(cv_sum / n);
            stats.pair_fragmentation = Some(fragmentation_sum / n);
        }

        stats
    }

    pub fn total_depth(&self) -> usize {
        self.depth_histogram
            .iter()
            .enumerate()
            .map(|(d, &n)| d * n)
            .sum()
    }

    pub fn max_depth(&self) -> usize {
        self.depth_histogram.len().saturating_sub(1)
    }

    pub fn single_visit_children(&self) -> usize {
        self.root_child_visits.iter().filter(|&&n| n == 1).count()
    }

    pub fn effective_children(&self) -> Option<f64> {
        let sum = self
            .root_child_visits
            .iter()
            .map(|&n| n as f64)
            .sum::<f64>();
        let squares = self
            .root_child_visits
            .iter()
            .map(|&n| (n as f64).powi(2))
            .sum::<f64>();
        (squares > 0.0).then(|| sum * sum / squares)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcts::node::{SearchEdge, SearchNode};

    #[test]
    fn reconstructs_depth_and_revisits_without_instrumenting_iterations() {
        let mut root = SearchNode::new(3, &[], None);
        let mut a = SearchNode::new(3, &[], Some(0));
        let mut b = SearchNode::new(3, &[], Some(1));
        let mut c = SearchNode::new(3, &[], Some(2));
        root.visits = 4;
        root.outgoing_edges = vec![0, 1];
        a.visits = 3;
        a.outgoing_edges = vec![2];
        b.visits = 1;
        c.visits = 2;
        let straight = vec![Some(Action::Straight); 3];
        let mut other = straight.clone();
        other[2] = Some(Action::Left);
        let tree = SearchTree {
            root: 0,
            nodes: vec![root, a, b, c],
            edges: vec![
                SearchEdge {
                    action: straight.clone(),
                    child: 1,
                },
                SearchEdge {
                    action: other,
                    child: 2,
                },
                SearchEdge {
                    action: straight,
                    child: 3,
                },
            ],
        };
        let stats = MctsSearchStats::from_tree(&tree, 0, false);
        assert_eq!(stats.simulations, 4);
        assert_eq!(stats.nodes_created, 3);
        assert_eq!(stats.depth_histogram, vec![0, 2, 2]);
        assert_eq!(stats.total_depth(), 6);
        assert_eq!(stats.max_depth(), 2);
        assert_eq!(stats.root_child_visits, vec![3, 1]);
        assert_eq!(stats.single_visit_children(), 1);
        assert_eq!(stats.effective_children(), Some(1.6));
        assert!((stats.pair_cell_coverage.unwrap() - 1.0 / 6.0).abs() < 1e-12);
        assert_eq!(stats.pair_fragmentation, Some(1.5));
    }

    #[test]
    fn empty_search_has_no_pair_or_branching_measurement() {
        let tree = SearchTree {
            root: 0,
            nodes: vec![SearchNode::new(2, &[], None)],
            edges: vec![],
        };
        let stats = MctsSearchStats::from_tree(&tree, 0, false);
        assert_eq!(stats.simulations, 0);
        assert!(stats.depth_histogram.is_empty());
        assert_eq!(stats.effective_children(), None);
        assert_eq!(stats.pair_count_cv, None);
    }
}
