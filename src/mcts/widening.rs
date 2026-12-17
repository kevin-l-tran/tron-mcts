pub trait WideningPolicy {
    fn can_expand(
        &self,
        node_visits: u32,
        child_count: usize,
        possible_joint_actions: usize,
    ) -> bool;
}

#[derive(Clone, Copy, Debug)]
pub struct ProgressiveWidening {
    pub widening_coeff: f64,
    pub widening_exp: f64,
}

impl ProgressiveWidening {
    pub fn default() -> ProgressiveWidening {
        ProgressiveWidening {
            widening_coeff: 2.0,
            widening_exp: 0.5,
        }
    }
}

impl WideningPolicy for ProgressiveWidening {
    fn can_expand(
        &self,
        node_visits: u32,
        child_count: usize,
        possible_joint_actions: usize,
    ) -> bool {
        let bound = f64::min(
            possible_joint_actions as f64,
            self.widening_coeff * f64::powf((node_visits + 1) as f64, self.widening_exp),
        )
        .max(f64::min(possible_joint_actions as f64, 1.0))
        .ceil();

        return child_count < bound as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod progressive_widening {
        use super::*;

        fn widening() -> ProgressiveWidening {
            ProgressiveWidening {
                widening_coeff: 2.0,
                widening_exp: 0.5,
            }
        }

        #[test]
        fn allows_expansion_below_bound() {
            let policy = widening();

            // At 0 visits, bound = ceil(2 * sqrt(1)) = 2
            assert!(policy.can_expand(0, 0, 100));
            assert!(policy.can_expand(0, 1, 100));
        }

        #[test]
        fn rejects_expansion_at_or_above_bound() {
            let policy = widening();

            // At 0 visits, bound = 2
            assert!(!policy.can_expand(0, 2, 100));
            assert!(!policy.can_expand(0, 3, 100));
        }

        #[test]
        fn expansion_bound_increases_with_visits() {
            let policy = widening();

            // (node_visits, expected_bound)
            let cases = [(0, 2), (24, 10), (99, 20), (499, 45)];

            for (visits, bound) in cases {
                assert!(policy.can_expand(visits, bound - 1, 1000));
                assert!(!policy.can_expand(visits, bound, 1000));
            }
        }

        #[test]
        fn expansion_bound_cannot_exceed_possible_actions() {
            let policy = widening();

            // At 99 visits, computed bound = 20,
            // but only 9 joint actions exist.
            assert!(policy.can_expand(99, 8, 9));
            assert!(!policy.can_expand(99, 9, 9));
        }

        #[test]
        fn cannot_expand_when_no_actions_exist() {
            let policy = widening();

            assert!(!policy.can_expand(0, 0, 0));
            assert!(!policy.can_expand(100, 0, 0));
        }

        #[test]
        fn expansion_bound_is_at_least_one() {
            let policy = ProgressiveWidening {
                widening_coeff: 0.1,
                widening_exp: 0.5,
            };

            assert!(policy.can_expand(0, 0, 100));
            assert!(!policy.can_expand(0, 1, 100));
        }
    }
}
