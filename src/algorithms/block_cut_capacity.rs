use crate::algorithms::graph::GridGraph;

pub struct BlockCutCapacity {
    disc: Vec<usize>,
    low: Vec<usize>,
    best_capacity: Vec<usize>,
    node_stack: Vec<usize>,
    call_stack: Vec<(usize, usize)>,
}

impl BlockCutCapacity {
    pub fn new(n: usize) -> BlockCutCapacity {
        BlockCutCapacity {
            disc: vec![0; n],
            low: vec![0; n],
            best_capacity: vec![0; n],
            node_stack: Vec::with_capacity(n),
            call_stack: Vec::with_capacity(n),
        }
    }

    pub fn capacity(
        &mut self,
        graph: &GridGraph,
        root: usize,
        allowed: impl Fn(usize) -> bool,
    ) -> usize {
        let mut clock = 1usize;

        // reset values (low gets overwritten later; no need to reset it)
        self.disc.fill(0);
        self.best_capacity.fill(0);
        self.node_stack.clear();
        self.call_stack.clear();

        // initialize tarjan's algorithm on the root
        self.disc[root] = clock;
        self.low[root] = clock;
        self.best_capacity[root] = 0;
        self.node_stack.push(root);
        self.call_stack.push((root, 0));

        // begin dfs
        while !self.call_stack.is_empty() {
            let index = self.call_stack.len() - 1;
            let (node, edge) = self.call_stack[index];

            // if node has neighbors remaining...
            // (there are always 4 edges)
            if edge < 4 {
                // increment selected edge for next iteration
                self.call_stack[index].1 += 1;

                let neighbor = graph.adj[node][edge];

                // skip parent
                if index > 0 && neighbor == self.call_stack[index - 1].0 {
                    continue;
                }

                // skip invalid neighbors
                if neighbor == graph.null || !allowed(neighbor) {
                    continue;
                }

                // if neighbor was not discovered...
                if self.disc[neighbor] == 0 {
                    clock += 1;

                    // discover neighbor
                    self.disc[neighbor] = clock;
                    self.low[neighbor] = clock;
                    self.best_capacity[neighbor] = 0;
                    self.node_stack.push(neighbor);
                    self.call_stack.push((neighbor, 0));

                // else if node was discovered and neighbor is not parent of node...
                // (e.g., edge is a back edge)
                // (short circuit on index == 0 to prevent invalid access on self.stack[index - 1])
                } else if index == 0 || neighbor != self.call_stack[index - 1].0 {
                    self.low[node] = usize::min(self.low[node], self.disc[neighbor]);
                }

            // else if all neighbors were explored...
            } else {
                // remove exhausted node
                self.call_stack.pop();

                // stop if stack is empty
                if self.call_stack.is_empty() {
                    break;
                }

                // get parent node
                let &(parent, _edge) = self.call_stack.last().unwrap();

                // update the parent's lowest explored value
                self.low[parent] = usize::min(self.low[parent], self.low[node]);

                // if parent was discovered before the lowest discovery value of node...
                if self.low[node] >= self.disc[parent] {
                    let mut block_count = 0usize;
                    let mut max_exit_capacity = 0usize;

                    // the block consists of nodes on top of the node stack
                    loop {
                        let Some(block_node) = self.node_stack.pop() else {
                            break;
                        };

                        // increment block size by 1
                        block_count += 1;
                        // compute max exit capacity
                        max_exit_capacity =
                            usize::max(max_exit_capacity, self.best_capacity[block_node]);

                        // stop iterating when block node is the current node
                        if block_node == node {
                            break;
                        }
                    }

                    // overall block capacity is the sum of the size of the block and the max size of downstream blocks
                    let capacity = block_count + max_exit_capacity;

                    // the best capacity of parent is the max of the current block capacity and previous block capacities
                    self.best_capacity[parent] = usize::max(self.best_capacity[parent], capacity);
                }
            }
        }

        return self.best_capacity[root];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capacity_for_cells(width: usize, height: usize, root: usize, cells: &[usize]) -> usize {
        let graph = GridGraph::new(width, height);
        let mut allowed = vec![false; width * height];
        for &cell in cells {
            allowed[cell] = true;
        }

        let mut evaluator = BlockCutCapacity::new(width * height);
        evaluator.capacity(&graph, root, |cell| allowed[cell])
    }

    #[test]
    fn isolated_root_has_zero_capacity() {
        assert_eq!(capacity_for_cells(1, 1, 0, &[0]), 0);
    }

    #[test]
    fn two_connected_cells_have_one_additional_move() {
        assert_eq!(capacity_for_cells(2, 1, 0, &[0, 1]), 1);
        assert_eq!(capacity_for_cells(2, 1, 1, &[0, 1]), 1);
    }

    #[test]
    fn corridor_from_endpoint_counts_all_remaining_cells() {
        assert_eq!(capacity_for_cells(5, 1, 0, &[0, 1, 2, 3, 4]), 4);
    }

    #[test]
    fn corridor_from_interior_chooses_longer_branch() {
        assert_eq!(capacity_for_cells(5, 1, 1, &[0, 1, 2, 3, 4]), 3);
    }

    #[test]
    fn cycle_is_treated_as_one_block() {
        assert_eq!(capacity_for_cells(2, 2, 0, &[0, 1, 2, 3]), 3);
    }

    #[test]
    fn open_grid_counts_entire_block_without_applying_parity() {
        let graph = GridGraph::new(3, 3);
        let mut evaluator = BlockCutCapacity::new(9);

        // Starting at the middle of an edge makes the area bound loose:
        // parity limits the actual path to seven moves, but this method
        // computes the area-based block-cut bound only.
        assert_eq!(evaluator.capacity(&graph, 1, |_| true), 8);
    }

    #[test]
    fn t_junction_from_center_chooses_one_branch() {
        // ...
        // #.#
        // ###
        let cells = [0, 1, 2, 4];
        assert_eq!(capacity_for_cells(3, 3, 1, &cells), 1);
    }

    #[test]
    fn t_junction_from_tip_cannot_visit_both_other_branches() {
        // ...
        // #.#
        // ###
        assert_eq!(capacity_for_cells(3, 3, 4, &[0, 1, 2, 4]), 2);
    }

    #[test]
    fn two_cycles_sharing_a_cut_vertex_can_be_traversed_in_sequence() {
        // ..#
        // ...
        // #..
        let cells = [0, 1, 3, 4, 5, 7, 8];

        assert_eq!(capacity_for_cells(3, 3, 0, &cells), 6);
    }

    #[test]
    fn starting_at_shared_cut_vertex_chooses_only_one_cycle() {
        // ..#
        // ...
        // #..
        let cells = [0, 1, 3, 4, 5, 7, 8];

        assert_eq!(capacity_for_cells(3, 3, 4, &cells), 3);
    }

    #[test]
    fn block_with_multiple_exits_chooses_largest_downstream_capacity() {
        // ######
        // #.....
        // #..###
        // #.####
        // #.####
        //
        // The central 2x2 block has two exits with corridor lengths
        // three and two. Its capacity is 3 + max(3, 2) = 6.
        let cells = [7, 8, 9, 10, 11, 13, 14, 19, 25];

        assert_eq!(capacity_for_cells(6, 5, 7, &cells), 6);
    }

    #[test]
    fn ignores_blocked_and_unreachable_cells() {
        // ...#.
        // ####.
        assert_eq!(capacity_for_cells(5, 2, 0, &[0, 1, 2, 4, 9]), 2);
    }

    #[test]
    fn allowed_predicate_never_receives_null_sentinel() {
        let graph = GridGraph::new(2, 2);
        let allowed = [true; 4];
        let mut evaluator = BlockCutCapacity::new(4);

        assert_eq!(evaluator.capacity(&graph, 0, |cell| allowed[cell]), 3);
    }

    #[test]
    fn repeated_calls_do_not_reuse_stale_capacity() {
        let graph = GridGraph::new(3, 3);
        let mut evaluator = BlockCutCapacity::new(9);

        assert_eq!(evaluator.capacity(&graph, 0, |_| true), 8);
        assert_eq!(evaluator.capacity(&graph, 0, |cell| cell < 3), 2);
        assert_eq!(evaluator.capacity(&graph, 8, |cell| cell == 8), 0);
        assert_eq!(evaluator.capacity(&graph, 4, |_| true), 8);
    }
}
