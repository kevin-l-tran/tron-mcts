//! A deterministic, competitive Tron agent that combines adversarial search,
//! graph-based territory evaluation, and longest-path optimization without
//! using Monte Carlo Tree Search or stochastic rollouts.
//!
//! The agent operates in two modes depending on whether opponents can still
//! access its reachable region of the arena:
//!
//! ## Contested Mode
//!
//! When competing for shared territory, the agent performs depth-limited
//! simultaneous-move adversarial search with iterative deepening.
//!
//! - Opponent Modeling: Constructs plausible joint opponent actions using
//!   mobility, collision risk, wall-following behavior, and proximity.
//!   Enumerates all safe opponent action combinations when sufficiently small;
//!   otherwise, selectively evaluates strategically relevant combinations.
//!
//! - Voronoi Partitioning: Uses multi-source breadth-first search to assign
//!   unoccupied cells to the player that can reach them first. This encourages
//!   territorial expansion, cutting off opponents, and securing larger regions.
//!
//! - Articulation Point Analysis: Identifies structural bottlenecks in the
//!   arena to account for regions that cannot all be traversed without
//!   revisiting cells. Provides a tighter survival estimate than flood fill.
//!
//! - Checkerboard Parity: Exploits the bipartite structure of the grid to
//!   bound the maximum length of a non-repeating path.
//!
//! - State Evaluation: Estimates normalized finishing rank by comparing
//!   each player's territory, estimated path capacity, mobility, and access
//!   to contested cells. Uses exact rank rewards when a player's finishing
//!   position has already been determined.
//!
//! - Risk-Aware Search: Combines the mean and worst-case evaluation across
//!   opponent action profiles. This balances expected performance against
//!   vulnerability to unfavorable opponent decisions.
//!
//! - Iterative Deepening: Progressively increases search depth until the
//!   computational budget is exhausted. Uses optimistic evaluation bounds
//!   to prune branches that cannot improve the current best action.
//!
//! ## Isolated Mode
//!
//! When no opponent can access the agent's reachable region, competitive
//! interactions are no longer possible. The objective becomes maximizing
//! survival duration by finding the longest feasible non-repeating path.
//!
//! - Greedy Path Construction: Uses Warnsdorff-inspired mobility heuristics
//!   and connected-region analysis to construct long survival paths while
//!   avoiding premature enclosure.
//!
//! - Path Optimization: Improves constructed paths through detour insertion
//!   and suffix rotation to incorporate previously unused cells.
//!
//! - Branch-and-Bound Search: Searches sufficiently small connected regions
//!   for optimal survival paths, using articulation and checkerboard parity
//!   bounds to prune branches that cannot improve the longest known path.
//!
//! - Persistent Planning: Retains the best feasible route between successive
//!   game ticks, validates its remaining suffix, and attempts to improve it
//!   using the newly available computational budget.
//!
//! ## Computational Budget
//!
//! Supports both time-based and work-count-based search budgets. Maintains
//! a feasible fallback action or route so that search can terminate early.
//! Time-based budget enforcement is best-effort, while work-count budgets
//! limit the number of counted search operations.
//!
//! All competitive state transitions use the official game engine's step
//! and undo_step methods to preserve simultaneous collision, elimination,
//! and finishing-rank semantics without modifying the original game state.
//!
//! The simulation_count field represents search work units rather than
//! complete game simulations. Consequently, wall-clock decision time
//! should be used when comparing computational efficiency against MCTS.
//!
//! ## Purpose
//!
//! Serves as a strong, independent, non-MCTS baseline for evaluating
//! competitive multiplayer Tron agents. It tests whether stochastic tree
//! search provides an advantage over domain-specific geometric heuristics,
//! deterministic adversarial planning, and explicit survival optimization.
//!
//! The agent uses no learned parameters, external dependencies, random
//! rollouts, or assumptions about the actual algorithms used by opponents.
//! Its opponent models and evaluation weights are heuristic and require
//! empirical validation through competitive benchmarking.

use std::time::Instant;

use crate::{
    agents::interface::{Agent, AgentContext, AgentDecision, SearchBudget},
    engine::{action::Action, state::GameState},
};

const UNOWNED: usize = usize::MAX;
const CONTESTED: usize = usize::MAX - 1;
const ROOT_PROFILES: usize = 12;
const INNER_PROFILES: usize = 6;
const MAX_DEPTH: usize = 10;
const EXACT_ENDGAME_SIZE: usize = 96;
const GREEDY_VARIANTS: usize = 32;

#[derive(Clone, Debug, Default)]
pub struct ChatGPTAgent {
    // A feasible isolated route from the previous decision, not a search tree.
    plan: Vec<usize>,
    plan_key: Option<(usize, usize, usize, usize)>, // player, tick, width, height
}

impl ChatGPTAgent {
    pub fn new() -> Self {
        Self::default()
    }
}

struct Budget {
    limit: SearchBudget,
    start: Instant,
    used: usize,
}

impl Budget {
    fn new(limit: SearchBudget) -> Self {
        Self {
            limit,
            start: Instant::now(),
            used: 0,
        }
    }

    fn time_left(&self) -> bool {
        match self.limit {
            SearchBudget::Time(duration) => self.start.elapsed() < duration,
            SearchBudget::Simulations(_) => true,
        }
    }

    fn available(&self) -> bool {
        self.time_left()
            && match self.limit {
                SearchBudget::Simulations(n) => self.used < n,
                SearchBudget::Time(_) => true,
            }
    }

    fn take(&mut self) -> bool {
        if !self.available() {
            return false;
        }
        self.used += 1;
        true
    }
}

// Fixed grid topology. The final index is an always-blocked sentinel.
struct Graph {
    width: usize,
    height: usize,
    adj: Vec<[usize; 4]>,
}

impl Graph {
    fn new(width: usize, height: usize) -> Self {
        let end = width * height;
        let mut adj = vec![[end; 4]; end + 1];
        for y in 0..height {
            for x in 0..width {
                let i = y * width + x;
                adj[i] = [
                    if y > 0 { i - width } else { end },
                    if x + 1 < width { i + 1 } else { end },
                    if y + 1 < height { i + width } else { end },
                    if x > 0 { i - 1 } else { end },
                ];
            }
        }
        Self { width, height, adj }
    }

    fn cell(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }
    fn color(&self, i: usize) -> usize {
        (i % self.width + i / self.width) & 1
    }

    fn open(&self, state: &GameState) -> Vec<bool> {
        let mut open = vec![false; self.adj.len()];
        for y in 0..self.height {
            for x in 0..self.width {
                open[self.cell(x, y)] = !state.is_occupied(x, y);
            }
        }
        open
    }

    fn destination(&self, state: &GameState, id: usize, action: Action) -> Option<usize> {
        let p = &state.players[id];
        let (dx, dy) = action.apply_to_direction(p.direction).delta();
        let x = p.x.checked_add_signed(dx)?;
        let y = p.y.checked_add_signed(dy)?;
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.cell(x, y))
    }

    fn degree(&self, open: &[bool], cell: usize) -> usize {
        self.adj[cell].iter().filter(|&&n| open[n]).count()
    }
}

#[derive(Clone, Copy, Debug)]
struct Move {
    action: Action,
    cell: usize,
    degree: usize,
    danger: usize,
    priority: i32,
}

// Cheap, pre-action opponent model. All profiles are generated before any
// controlled-player action is applied, so there is no hidden-action leakage.
fn ranked_moves(graph: &Graph, state: &GameState, open: &[bool]) -> Vec<Vec<Move>> {
    let mut moves = vec![Vec::new(); state.players.len()];
    let mut targets = vec![0usize; open.len()];
    for (id, _) in state.alive_players() {
        for action in Action::VALUES {
            if let Some(cell) = graph.destination(state, id, action) {
                if !open[cell] {
                    continue;
                }
                targets[cell] += 1;
                let degree = graph.degree(open, cell);
                let onward: usize = graph.adj[cell]
                    .iter()
                    .filter(|&&n| open[n])
                    .map(|&n| graph.degree(open, n).saturating_sub(1))
                    .sum();
                moves[id].push(Move {
                    action,
                    cell,
                    degree,
                    danger: 0,
                    priority: if degree == 0 {
                        -100
                    } else {
                        6 * degree as i32
                            + onward as i32
                            + (if action == Action::Straight { 1 } else { 0 })
                    },
                });
            }
        }
    }
    for options in &mut moves {
        for m in options.iter_mut() {
            m.danger = targets[m.cell] - 1;
            m.priority -= 24 * m.danger as i32;
        }
        options.sort_by(|a, b| b.priority.cmp(&a.priority));
    }
    moves
}

// Exact profiles when small; otherwise a deterministic collection of plausible
// policies, direct collision threats, and nearby opponents' alternate moves.
fn profiles(
    state: &GameState,
    id: usize,
    moves: &[Vec<Move>],
    cap: usize,
) -> Vec<Vec<Option<Action>>> {
    let mut opponents: Vec<usize> = state
        .alive_players()
        .map(|(i, _)| i)
        .filter(|&i| i != id && !moves[i].is_empty())
        .collect();
    let own = &state.players[id];
    opponents.sort_by_key(|&i| {
        let p = &state.players[i];
        let threat = moves[i]
            .iter()
            .any(|m| moves[id].iter().any(|a| a.cell == m.cell));
        (!threat, own.x.abs_diff(p.x) + own.y.abs_diff(p.y), i)
    });
    let mut base = vec![None; state.players.len()];
    for &i in &opponents {
        base[i] = Some(moves[i][0].action);
    }
    let combinations = opponents
        .iter()
        .fold(1usize, |n, &i| n.saturating_mul(moves[i].len()));
    if combinations <= cap {
        let mut result = vec![base];
        for &i in &opponents {
            let mut next = Vec::with_capacity(result.len() * moves[i].len());
            for profile in &result {
                for m in &moves[i] {
                    let mut p = profile.clone();
                    p[i] = Some(m.action);
                    next.push(p);
                }
            }
            result = next;
        }
        return result;
    }
    let mut result = vec![base.clone()];
    let mut add = |p: Vec<Option<Action>>| {
        if result.len() < cap && !result.contains(&p) {
            result.push(p);
        }
    };
    // Represent direct head-on threats before spending slots on remote moves.
    for &i in &opponents {
        for m in &moves[i] {
            if moves[id].iter().any(|a| a.cell == m.cell) {
                let mut p = base.clone();
                p[i] = Some(m.action);
                add(p);
            }
        }
    }
    let mut straight = base.clone();
    let mut wall = base.clone();
    for &i in &opponents {
        if moves[i].iter().any(|m| m.action == Action::Straight) {
            straight[i] = Some(Action::Straight);
        }
        if let Some(m) = moves[i]
            .iter()
            .filter(|m| m.degree > 0)
            .min_by_key(|m| (m.danger, m.degree))
        {
            wall[i] = Some(m.action);
        }
    }
    add(straight);
    add(wall);
    // A coordinated two-opponent alternative is useful in multiway corridors.
    if opponents.len() >= 2 {
        let (i, j) = (opponents[0], opponents[1]);
        if moves[i].len() > 1 && moves[j].len() > 1 {
            let mut p = base.clone();
            p[i] = Some(moves[i][1].action);
            p[j] = Some(moves[j][1].action);
            add(p);
        }
    }
    for alt in 1..3 {
        for &i in &opponents {
            if let Some(m) = moves[i].get(alt) {
                let mut p = base.clone();
                p[i] = Some(m.action);
                add(p);
            }
        }
    }
    result
}

// Multi-source BFS. Equal arrival times propagate as contested ownership;
// all predecessors in one BFS layer are processed before its successors.
fn voronoi(graph: &Graph, state: &GameState, open: &[bool]) -> Vec<usize> {
    let mut owner = vec![UNOWNED; open.len()];
    let mut dist = vec![usize::MAX; open.len()];
    let mut queue = Vec::with_capacity(open.len());
    for (id, p) in state.alive_players() {
        let c = graph.cell(p.x, p.y);
        owner[c] = id;
        dist[c] = 0;
        queue.push(c);
    }
    let mut read = 0;
    while read < queue.len() {
        let v = queue[read];
        read += 1;
        for &n in &graph.adj[v] {
            if !open[n] {
                continue;
            }
            let d = dist[v] + 1;
            if dist[n] == usize::MAX {
                dist[n] = d;
                owner[n] = owner[v];
                queue.push(n);
            } else if dist[n] == d && owner[n] != owner[v] {
                owner[n] = CONTESTED;
            }
        }
    }
    owner
}

// A linear-time upper bound on the number of remaining path steps. In a DFS
// rooted at the head, a path can enter at most one child component separated
// by an articulation vertex. Non-separated subtrees are counted optimistically.
// The grid's bipartite coloring supplies a second independent upper bound.
struct Scratch {
    disc: Vec<usize>,
    low: Vec<usize>,
    sum: Vec<usize>,
    best: Vec<usize>,
    stack: Vec<(usize, usize)>,
}

impl Scratch {
    fn new(n: usize) -> Self {
        Self {
            disc: vec![0; n],
            low: vec![0; n],
            sum: vec![0; n],
            best: vec![0; n],
            stack: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.disc.fill(0);
    }

    fn capacity(
        &mut self,
        graph: &Graph,
        root: usize,
        allowed: impl Fn(usize) -> bool,
    ) -> (usize, usize) {
        let mut clock = 1usize;
        let mut colors = [0usize; 2];
        self.disc[root] = clock;
        self.low[root] = clock;
        self.sum[root] = 0;
        self.best[root] = 0;
        self.stack.clear();
        self.stack.push((root, 0));
        colors[graph.color(root)] += 1;
        while !self.stack.is_empty() {
            let index = self.stack.len() - 1;
            let (v, edge) = self.stack[index];
            if edge < 4 {
                self.stack[index].1 += 1;
                let n = graph.adj[v][edge];
                if !allowed(n) {
                    continue;
                }
                if self.disc[n] == 0 {
                    clock += 1;
                    self.disc[n] = clock;
                    self.low[n] = clock;
                    self.sum[n] = 0;
                    self.best[n] = 0;
                    colors[graph.color(n)] += 1;
                    self.stack.push((n, 0));
                } else if index == 0 || n != self.stack[index - 1].0 {
                    self.low[v] = self.low[v].min(self.disc[n]);
                }
            } else {
                self.stack.pop();
                if let Some(&(parent, _)) = self.stack.last() {
                    self.low[parent] = self.low[parent].min(self.low[v]);
                    let cap = 1 + self.sum[v] + self.best[v];
                    if self.low[v] >= self.disc[parent] {
                        self.best[parent] = self.best[parent].max(cap);
                    } else {
                        self.sum[parent] += cap;
                    }
                }
            }
        }
        let color = graph.color(root);
        let same = colors[color] - 1;
        let opposite = colors[1 - color];
        let parity = (2 * opposite).min(2 * same + 1);
        ((self.sum[root] + self.best[root]).min(parity), clock - 1)
    }
}

fn solo_capacity(graph: &Graph, open: &[bool], root: usize, scratch: &mut Scratch) -> usize {
    scratch.reset();
    scratch.capacity(graph, root, |n| open[n] || n == root).0
}

// Rank is already final for an eliminated player, even when the game continues.
fn fixed_reward(state: &GameState, id: usize) -> Option<f64> {
    let n = state.players.len();
    if n <= 1 {
        return Some(1.0);
    }
    let own = state.players[id].eliminated_at;
    if own.is_none() && !state.is_terminal() {
        return None;
    }
    let own = own.unwrap_or(usize::MAX);
    let total: f64 = state
        .players
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != id)
        .map(|(_, p)| {
            let t = p.eliminated_at.unwrap_or(usize::MAX);
            if own > t {
                1.0
            } else if own == t {
                0.5
            } else {
                0.0
            }
        })
        .sum();
    Some(total / (n - 1) as f64)
}

fn evaluate(graph: &Graph, state: &GameState, id: usize) -> f64 {
    if let Some(reward) = fixed_reward(state, id) {
        return reward;
    }
    let open = graph.open(state);
    let owner = voronoi(graph, state, &open);
    let mut scratch = Scratch::new(open.len());
    let mut space = vec![0.0; state.players.len()];
    let mut frontier = vec![0usize; state.players.len()];
    for v in 0..open.len() {
        let i = owner[v];
        if i < space.len() {
            frontier[i] += graph.adj[v]
                .iter()
                .filter(|&&n| owner[n] == CONTESTED)
                .count();
        }
    }
    // Strict territories are disjoint, so DFS storage can be shared across players.
    for (i, p) in state.alive_players() {
        let root = graph.cell(p.x, p.y);
        let (cap, area) = scratch.capacity(graph, root, |n| owner[n] == i);
        let degree = graph.degree(&open, root);
        if degree > 0 {
            space[i] = 0.85 * cap as f64
                + 0.15 * area as f64
                + 0.20 * frontier[i].min(cap + 2) as f64
                + 0.25 * degree.min(2) as f64;
        }
    }
    let a = space[id];
    let mut value = 0.0;
    for (i, p) in state.players.iter().enumerate() {
        if i == id {
            continue;
        }
        if p.eliminated_at.is_some() {
            value += 1.0;
            continue;
        }
        let b = space[i];
        let delta = a - b;
        // Smooth estimate of the chance of outlasting each living rival.
        value += 0.5 + 0.5 * delta / (delta.abs() + 3.0 + 0.18 * (a + b));
    }
    value / (state.players.len() - 1) as f64
}

fn isolated(graph: &Graph, state: &GameState, id: usize, open: &[bool]) -> bool {
    let p = &state.players[id];
    let root = graph.cell(p.x, p.y);
    let mut seen = vec![false; open.len()];
    let mut queue = vec![root];
    seen[root] = true;
    let mut read = 0;
    while read < queue.len() {
        let v = queue[read];
        read += 1;
        for &n in &graph.adj[v] {
            if open[n] && !seen[n] {
                seen[n] = true;
                queue.push(n);
            }
        }
    }
    !state.alive_players().any(|(i, p)| {
        i != id
            && graph.adj[graph.cell(p.x, p.y)]
                .iter()
                .any(|&n| open[n] && seen[n])
    })
}

fn risk_weight(state: &GameState) -> f64 {
    if state.alive_count == 2 { 0.60 } else { 0.35 }
}

fn aggregate(sum: f64, worst: f64, count: usize, risk: f64) -> f64 {
    risk * worst + (1.0 - risk) * sum / count as f64
}

// Exactly apply and undo the official simultaneous transition, including all
// collision and rank semantics. Even a timed-out recursive call is undone.
fn successor(
    graph: &Graph,
    state: &mut GameState,
    id: usize,
    m: Move,
    profile: &[Option<Action>],
    depth: usize,
    budget: &mut Budget,
) -> Option<f64> {
    if !budget.take() {
        return None;
    }
    let mut joint = profile.to_vec();
    joint[id] = Some(m.action);
    let undo = state.step(&joint).expect("valid joint action length");
    let value = search(graph, state, id, depth, budget);
    state
        .undo_step(undo)
        .expect("undo must restore the searched state");
    value
}

fn search(
    graph: &Graph,
    state: &mut GameState,
    id: usize,
    depth: usize,
    budget: &mut Budget,
) -> Option<f64> {
    if let Some(reward) = fixed_reward(state, id) {
        return Some(reward);
    }
    if !budget.time_left() {
        return None;
    }
    if depth == 0 {
        return Some(evaluate(graph, state, id));
    }
    let open = graph.open(state);
    let moves = ranked_moves(graph, state, &open);
    if moves[id].is_empty() {
        // None means straight in the engine. With no safe move every command
        // eliminates us on the next tick, and cannot hit an empty rival target.
        // Evaluate that actual next tick to preserve simultaneous rank ties.
        let options = profiles(state, id, &moves, INNER_PROFILES);
        let risk = risk_weight(state);
        let m = Move {
            action: Action::Straight,
            cell: 0,
            degree: 0,
            danger: 0,
            priority: 0,
        };
        let mut sum = 0.0;
        let mut worst: f64 = 1.0;
        for p in &options {
            let v = successor(graph, state, id, m, p, 0, budget)?;
            sum += v;
            worst = worst.min(v);
        }
        return Some(aggregate(sum, worst, options.len(), risk));
    }
    let options = profiles(state, id, &moves, INNER_PROFILES);
    let risk = risk_weight(state);
    let mut best: f64 = 0.0;
    for &m in &moves[id] {
        let mut sum = 0.0;
        let mut worst: f64 = 1.0;
        for (k, p) in options.iter().enumerate() {
            let v = successor(graph, state, id, m, p, depth - 1, budget)?;
            sum += v;
            worst = worst.min(v);
            // Optimistic upper bound: unvisited responses all score 1.
            let upper = aggregate(
                sum + (options.len() - k - 1) as f64,
                worst,
                options.len(),
                risk,
            );
            if upper <= best {
                break;
            }
            if k + 1 == options.len() {
                best = best.max(upper);
            }
        }
    }
    Some(best)
}

fn root_best(moves: &[Move], sum: &[f64], worst: &[f64], n: usize, risk: f64) -> Action {
    let mut best = 0;
    let score = |i: usize| {
        aggregate(sum[i], worst[i], n, risk) - if moves[i].danger > 0 { 0.06 } else { 0.0 }
    };
    for i in 1..moves.len() {
        if score(i) > score(best) + 1e-10 {
            best = i;
        }
    }
    moves[best].action
}

fn contested_action(
    graph: &Graph,
    state: &GameState,
    id: usize,
    moves: &[Vec<Move>],
    budget: &mut Budget,
) -> Action {
    let own = &moves[id];
    let mut action = own[0].action;
    let options = profiles(state, id, moves, ROOT_PROFILES);
    let risk = risk_weight(state);
    let mut work = state.clone();
    for depth in 1..=MAX_DEPTH {
        let mut sum = vec![0.0; own.len()];
        let mut worst = vec![1.0f64; own.len()];
        for (k, p) in options.iter().enumerate() {
            // All root actions see the same profiles in the same order.
            for (i, &m) in own.iter().enumerate() {
                let Some(v) = successor(graph, &mut work, id, m, p, depth - 1, budget) else {
                    return action;
                };
                sum[i] += v;
                worst[i] = worst[i].min(v);
            }
            // At depth one, even a partially completed profile set is useful,
            // provided every action was evaluated against that same set.
            if depth == 1 || k + 1 == options.len() {
                action = root_best(own, &sum, &worst, k + 1, risk);
            }
        }
        if !budget.available() {
            break;
        }
    }
    action
}

// If every exit is linked through nearby free diagonal cells, they are in the
// same remaining connected component. Otherwise inspect the chamber bounds.
fn locally_connected(graph: &Graph, open: &[bool], exits: &[usize]) -> bool {
    let mut reached = [false; 4];
    reached[0] = true;
    for _ in 0..exits.len() {
        for i in 0..exits.len() {
            if !reached[i] {
                continue;
            }
            for j in 0..exits.len() {
                if reached[j] {
                    continue;
                }
                if graph.adj[exits[i]]
                    .iter()
                    .any(|&n| open[n] && graph.adj[exits[j]].contains(&n))
                {
                    reached[j] = true;
                }
            }
        }
    }
    reached[..exits.len()].iter().all(|&v| v)
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

// Improve a feasible route without changing its first action. Insert unused
// two-cell detours along existing edges, or rotate a suffix when that exposes
// a new endpoint that can immediately extend into unvisited space.
fn improve_path(graph: &Graph, open: &mut [bool], path: &mut Vec<usize>, budget: &Budget) {
    loop {
        if !budget.time_left() {
            return;
        }
        let mut changed = false;
        let mut i = 0;
        while i + 1 < path.len() {
            let (a, b) = (path[i], path[i + 1]);
            let mut detour = None;
            for d in 0..4 {
                let u = graph.adj[a][d];
                let v = graph.adj[b][d];
                if open[u] && open[v] && graph.adj[u].contains(&v) {
                    detour = Some((u, v));
                    break;
                }
            }
            if let Some((u, v)) = detour {
                open[u] = false;
                open[v] = false;
                path.insert(i + 1, u);
                path.insert(i + 2, v);
                changed = true;
                // Reconsider the new edges for further possible detours.
            } else {
                i += 1;
            }
        }
        // A Posa-style endpoint rotation preserves all visited cells. Accept
        // only rotations that allow growth, so the improvement cannot cycle.
        let end = *path.last().unwrap();
        let rotation = (0..path.len().saturating_sub(2))
            .find(|&j| graph.adj[end].contains(&path[j]) && graph.degree(open, path[j + 1]) > 0);
        if let Some(j) = rotation {
            path[j + 1..].reverse();
            changed = true;
        }
        while budget.time_left() {
            let end = *path.last().unwrap();
            let next = graph.adj[end]
                .iter()
                .copied()
                .filter(|&n| open[n])
                .min_by_key(|&n| graph.degree(open, n));
            let Some(n) = next else {
                break;
            };
            open[n] = false;
            path.push(n);
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

// A deterministic full-path construction. Warnsdorff-like low-degree ordering
// packs the boundary, while component bounds prevent prematurely entering small
// dead-end chambers. Variants diversify tie-breaking, not random simulations.
fn greedy_path(
    graph: &Graph,
    original: &[bool],
    first: usize,
    variant: usize,
    scratch: &mut Scratch,
    budget: &Budget,
) -> Vec<usize> {
    let mut open = original.to_vec();
    let mut path = vec![first];
    open[first] = false;
    loop {
        if !budget.time_left() {
            break;
        }
        let v = *path.last().unwrap();
        let exits: Vec<usize> = graph.adj[v].iter().copied().filter(|&n| open[n]).collect();
        if exits.is_empty() {
            break;
        }
        let inspect =
            exits.len() > 1 && (!locally_connected(graph, &open, &exits) || path.len() % 12 == 0);
        let mut chosen = exits[0];
        let mut best = (i64::MIN, 0u64);
        for &n in &exits {
            let degree = graph.degree(&open, n);
            let cap = if inspect {
                solo_capacity(graph, &open, n, scratch)
            } else {
                0
            };
            let onward: usize = graph.adj[n]
                .iter()
                .filter(|&&c| open[c])
                .map(|&c| graph.degree(&open, c).saturating_sub(1))
                .sum();
            let packing = match variant % 4 {
                0 => -8 * degree as i64 - onward as i64,
                1 => -5 * degree as i64 + onward as i64,
                2 => -12 * degree as i64,
                _ => -4 * degree as i64 - 2 * onward as i64,
            };
            let score = if degree == 0 && exits.len() > 1 {
                -100_000_000
            } else {
                32 * cap as i64 + packing
            };
            let tie = mix((n as u64) ^ (variant as u64).wrapping_mul(0x9e3779b97f4a7c15));
            if (score, tie) > best {
                best = (score, tie);
                chosen = n;
            }
        }
        open[chosen] = false;
        path.push(chosen);
    }
    improve_path(graph, &mut open, &mut path, budget);
    path
}

// Exact branch-and-bound when the reachable component is small. The upper
// bound is admissible; if the budget is exhausted, retain the longest actual
// path already found. This recursion is limited to EXACT_ENDGAME_SIZE cells.
fn exact_path(
    graph: &Graph,
    open: &mut [bool],
    path: &mut Vec<usize>,
    best: &mut Vec<usize>,
    scratch: &mut Scratch,
    budget: &mut Budget,
) {
    if !budget.take() {
        return;
    }
    if path.len() > best.len() {
        best.clone_from(path);
    }
    let v = *path.last().unwrap();
    if path.len() + solo_capacity(graph, open, v, scratch) <= best.len() {
        return;
    }
    let mut exits: Vec<usize> = graph.adj[v].iter().copied().filter(|&n| open[n]).collect();
    exits.sort_by_key(|&n| graph.degree(open, n));
    for n in exits {
        if !budget.available() {
            break;
        }
        open[n] = false;
        path.push(n);
        exact_path(graph, open, path, best, scratch, budget);
        path.pop();
        open[n] = true;
    }
}

impl ChatGPTAgent {
    fn isolated_action(
        &mut self,
        graph: &Graph,
        state: &GameState,
        id: usize,
        open: &[bool],
        moves: &[Move],
        budget: &mut Budget,
    ) -> Action {
        let mut scratch = Scratch::new(open.len());
        let mut upper = vec![0usize; moves.len()];
        let mut paths: Vec<Vec<usize>> = moves.iter().map(|m| vec![m.cell]).collect();
        for (i, m) in moves.iter().enumerate() {
            upper[i] = 1 + solo_capacity(graph, open, m.cell, &mut scratch);
        }
        // Reuse only a still-legal suffix on the immediately following tick.
        let player = &state.players[id];
        let root = graph.cell(player.x, player.y);
        if let Some((pid, tick, width, height)) = self.plan_key {
            if pid == id
                && tick.checked_add(1) == Some(state.tick)
                && width == graph.width
                && height == graph.height
                && self.plan.first() == Some(&root)
            {
                let mut free = open.to_vec();
                let mut tail = Vec::new();
                let mut v = root;
                for &n in self.plan.iter().skip(1) {
                    if n >= free.len() || !free[n] || !graph.adj[v].contains(&n) {
                        break;
                    }
                    free[n] = false;
                    tail.push(n);
                    v = n;
                }
                if let Some(i) = moves.iter().position(|m| tail.first() == Some(&m.cell)) {
                    if tail.len() > paths[i].len() {
                        paths[i] = tail;
                    }
                }
            }
        }
        let mut order: Vec<usize> = (0..moves.len()).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(upper[i]), moves[i].degree));
        // Seed every viable first action before refining individual routes.
        for variant in 0..GREEDY_VARIANTS {
            for &i in &order {
                let longest = paths.iter().map(Vec::len).max().unwrap_or(0);
                if upper[i] <= longest {
                    continue;
                }
                if !budget.take() {
                    break;
                }
                let p = greedy_path(graph, open, moves[i].cell, variant, &mut scratch, budget);
                if p.len() > paths[i].len() {
                    paths[i] = p;
                }
            }
            if !budget.available()
                || upper.iter().copied().max().unwrap_or(0)
                    <= paths.iter().map(Vec::len).max().unwrap_or(0)
            {
                break;
            }
            // Save most of the budget for proof/search on small regions.
            if variant >= 3 && upper.iter().copied().max().unwrap_or(0) <= EXACT_ENDGAME_SIZE {
                break;
            }
        }
        // Limit recursion by actual connected component size, not the bound
        // (a huge branching component may have a small longest-path bound).
        for &i in &order {
            if !budget.available() {
                break;
            }
            let longest = paths.iter().map(Vec::len).max().unwrap_or(0);
            if upper[i] <= longest {
                continue;
            }
            scratch.reset();
            let (_, area) = scratch.capacity(graph, moves[i].cell, |n| open[n]);
            if area + 1 > EXACT_ENDGAME_SIZE {
                continue;
            }
            let mut free = open.to_vec();
            free[moves[i].cell] = false;
            let mut path = vec![moves[i].cell];
            // A global incumbent permits pruning branches that cannot beat an
            // already feasible path from any root action.
            let mut best = paths.iter().max_by_key(|p| p.len()).unwrap().clone();
            exact_path(graph, &mut free, &mut path, &mut best, &mut scratch, budget);
            if best.first() == Some(&moves[i].cell) && best.len() > paths[i].len() {
                paths[i] = best;
            }
        }
        // With no completed planning work, fall back to the strongest bound.
        // Otherwise trust feasible path lengths, not optimistic area alone.
        let longest = paths.iter().map(Vec::len).max().unwrap_or(0);
        let chosen = if longest <= 1 {
            order[0]
        } else {
            *order
                .iter()
                .max_by_key(|&&i| (paths[i].len(), upper[i], std::cmp::Reverse(i)))
                .unwrap()
        };
        self.plan = std::mem::take(&mut paths[chosen]);
        self.plan_key = Some((id, state.tick, graph.width, graph.height));
        moves[chosen].action
    }
}

impl Agent for ChatGPTAgent {
    fn select_action(
        &mut self,
        state: &GameState,
        player_id: usize,
        context: &mut AgentContext,
    ) -> AgentDecision {
        let mut budget = Budget::new(context.budget);
        let Some(player) = state.players.get(player_id) else {
            return AgentDecision {
                action: None,
                simulation_count: 0,
            };
        };
        if player.eliminated_at.is_some() {
            return AgentDecision {
                action: None,
                simulation_count: 0,
            };
        }
        let graph = Graph::new(state.arena.width, state.arena.height);
        let open = graph.open(state);
        let moves = ranked_moves(&graph, state, &open);
        if moves[player_id].is_empty() {
            self.plan.clear();
            self.plan_key = None;
            return AgentDecision {
                action: None,
                simulation_count: 0,
            };
        }
        let action = if !budget.available() {
            moves[player_id][0].action
        } else if isolated(&graph, state, player_id, &open) {
            self.isolated_action(
                &graph,
                state,
                player_id,
                &open,
                &moves[player_id],
                &mut budget,
            )
        } else if moves[player_id].len() == 1 {
            self.plan.clear();
            self.plan_key = None;
            moves[player_id][0].action
        } else {
            self.plan.clear();
            self.plan_key = None;
            contested_action(&graph, state, player_id, &moves, &mut budget)
        };
        AgentDecision {
            action: Some(action),
            simulation_count: budget.used,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{action::Direction, grid::Grid, state::Spawn};
    use rand::{SeedableRng, rngs::ChaCha8Rng};
    use std::{sync::Arc, time::Duration};

    fn context(budget: SearchBudget) -> AgentContext {
        AgentContext {
            rng: ChaCha8Rng::seed_from_u64(1234),
            budget,
        }
    }

    fn state(arena: Grid<bool>, spawns: Vec<Spawn>) -> GameState {
        GameState::new(Arc::new(arena), spawns).unwrap()
    }

    fn duel() -> GameState {
        state(
            Grid::filled(7, 7, false),
            vec![
                Spawn {
                    x: 1,
                    y: 3,
                    direction: Direction::East,
                },
                Spawn {
                    x: 5,
                    y: 3,
                    direction: Direction::West,
                },
            ],
        )
    }

    #[test]
    fn returns_none_for_trapped_or_eliminated_player() {
        let mut arena = Grid::filled(3, 3, true);
        arena[(1, 1)] = false;
        let mut s = state(
            arena,
            vec![Spawn {
                x: 1,
                y: 1,
                direction: Direction::North,
            }],
        );
        let mut agent = ChatGPTAgent::new();
        let mut ctx = context(SearchBudget::Simulations(100));
        assert_eq!(agent.select_action(&s, 0, &mut ctx).action, None);
        s.step(&[None]).unwrap();
        assert_eq!(agent.select_action(&s, 0, &mut ctx).action, None);
    }

    #[test]
    fn avoids_a_guaranteed_head_on_collision() {
        let mut arena = Grid::filled(5, 5, false);
        for (x, y) in [(2, 1), (2, 3), (3, 1), (3, 3)] {
            arena[(x, y)] = true;
        }
        let s = state(
            arena,
            vec![
                Spawn {
                    x: 1,
                    y: 2,
                    direction: Direction::East,
                },
                Spawn {
                    x: 3,
                    y: 2,
                    direction: Direction::West,
                },
            ],
        );
        let mut agent = ChatGPTAgent::new();
        let mut ctx = context(SearchBudget::Simulations(200));
        let decision = agent.select_action(&s, 0, &mut ctx);
        assert!(matches!(
            decision.action,
            Some(Action::Left | Action::Right)
        ));
    }

    #[test]
    fn isolated_player_prefers_longer_route() {
        let mut arena = Grid::filled(5, 5, true);
        for (x, y) in [(2, 2), (2, 1), (1, 2), (0, 2), (0, 1), (0, 0)] {
            arena[(x, y)] = false;
        }
        let s = state(
            arena,
            vec![Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            }],
        );
        let mut agent = ChatGPTAgent::new();
        let mut ctx = context(SearchBudget::Simulations(100));
        assert_eq!(
            agent.select_action(&s, 0, &mut ctx).action,
            Some(Action::Left)
        );
        assert_eq!(agent.plan.len(), 4);
    }

    #[test]
    fn cached_route_remains_legal_after_next_tick() {
        let mut s = state(
            Grid::filled(5, 5, false),
            vec![Spawn {
                x: 2,
                y: 2,
                direction: Direction::North,
            }],
        );
        let mut agent = ChatGPTAgent::new();
        let mut ctx = context(SearchBudget::Simulations(100));
        let first = agent.select_action(&s, 0, &mut ctx).action;
        let previous_length = agent.plan.len();
        s.step(&[first]).unwrap();
        let second = agent.select_action(&s, 0, &mut ctx).action.unwrap();
        assert!(s.safe_actions(0).unwrap().contains(&second));
        assert!(agent.plan.len() >= previous_length.saturating_sub(1));
    }

    #[test]
    fn honors_work_budget_and_does_not_modify_input() {
        let s = duel();
        let original = s.clone();
        for limit in [0, 1, 5, 20, 100] {
            let mut agent = ChatGPTAgent::new();
            let mut ctx = context(SearchBudget::Simulations(limit));
            let decision = agent.select_action(&s, 0, &mut ctx);
            assert!(decision.simulation_count <= limit);
            assert!(
                s.safe_actions(0)
                    .unwrap()
                    .contains(&decision.action.unwrap())
            );
            assert_eq!(s, original);
        }
    }

    #[test]
    fn zero_time_budget_has_safe_fallback() {
        let s = duel();
        let mut ctx = context(SearchBudget::Time(Duration::ZERO));
        let decision = ChatGPTAgent::new().select_action(&s, 0, &mut ctx);
        assert_eq!(decision.simulation_count, 0);
        assert!(
            s.safe_actions(0)
                .unwrap()
                .contains(&decision.action.unwrap())
        );
    }

    #[test]
    fn deterministic_for_fixed_work_budget() {
        let s = duel();
        let mut ctx_a = context(SearchBudget::Simulations(200));
        let mut ctx_b = context(SearchBudget::Simulations(200));
        assert_eq!(
            ChatGPTAgent::new().select_action(&s, 0, &mut ctx_a),
            ChatGPTAgent::new().select_action(&s, 0, &mut ctx_b)
        );
    }

    #[test]
    fn equal_distance_cells_remain_contested() {
        let s = duel();
        let graph = Graph::new(7, 7);
        let owners = voronoi(&graph, &s, &graph.open(&s));
        for y in 0..7 {
            assert_eq!(owners[graph.cell(3, y)], CONTESTED);
        }
        assert_eq!(owners[graph.cell(2, 3)], 0);
        assert_eq!(owners[graph.cell(4, 3)], 1);
    }

    #[test]
    fn detects_permanent_separation() {
        let mut arena = Grid::filled(7, 5, false);
        for y in 0..5 {
            arena[(3, y)] = true;
        }
        let s = state(
            arena,
            vec![
                Spawn {
                    x: 1,
                    y: 2,
                    direction: Direction::North,
                },
                Spawn {
                    x: 5,
                    y: 2,
                    direction: Direction::South,
                },
            ],
        );
        let graph = Graph::new(7, 5);
        assert!(isolated(&graph, &s, 0, &graph.open(&s)));
    }

    #[test]
    fn fixed_reward_matches_engine_rank_and_ties() {
        let mut s = state(
            Grid::filled(3, 3, false),
            vec![
                Spawn {
                    x: 0,
                    y: 1,
                    direction: Direction::East,
                },
                Spawn {
                    x: 2,
                    y: 1,
                    direction: Direction::West,
                },
            ],
        );
        s.step(&[None, None]).unwrap();
        let ranks = s.outcome().unwrap();
        assert_eq!(fixed_reward(&s, 0), Some(2.0 - ranks[0]));
        assert_eq!(fixed_reward(&s, 1), Some(2.0 - ranks[1]));
    }

    fn brute_longest(graph: &Graph, open: &mut [bool], root: usize) -> usize {
        let mut best = 0;
        for n in graph.adj[root] {
            if !open[n] {
                continue;
            }
            open[n] = false;
            best = best.max(1 + brute_longest(graph, open, n));
            open[n] = true;
        }
        best
    }

    #[test]
    fn chamber_bound_never_underestimates_all_three_by_three_boards() {
        let graph = Graph::new(3, 3);
        let mut scratch = Scratch::new(10);
        for mask in 0usize..(1 << 9) {
            for root in 0..9 {
                let mut open = vec![false; 10];
                for i in 0..9 {
                    open[i] = i != root && mask & (1 << i) != 0;
                }
                let bound = solo_capacity(&graph, &open, root, &mut scratch);
                let longest = brute_longest(&graph, &mut open, root);
                assert!(
                    bound >= longest,
                    "mask={mask}, root={root}, {bound} < {longest}"
                );
            }
        }
    }

    #[test]
    fn route_improvement_inserts_unused_detours_without_changing_first_cell() {
        let graph = Graph::new(3, 2);
        let mut open = vec![true; 7];
        open[6] = false;
        let mut path = vec![0, 1, 2];
        for &v in &path {
            open[v] = false;
        }
        let budget = Budget::new(SearchBudget::Simulations(1));
        improve_path(&graph, &mut open, &mut path, &budget);
        assert_eq!(path[0], 0);
        assert!(path.len() >= 5);
        for edge in path.windows(2) {
            assert!(graph.adj[edge[0]].contains(&edge[1]));
        }
        let mut unique = path.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), path.len());
    }

    #[test]
    fn exact_isolated_search_finds_optimal_small_path() {
        let graph = Graph::new(4, 4);
        let root = graph.cell(1, 1);
        let mut open = vec![true; 17];
        open[16] = false;
        open[root] = false;
        let expected = 1 + brute_longest(&graph, &mut open, root);
        let mut path = vec![root];
        let mut best = Vec::new();
        let mut scratch = Scratch::new(17);
        let mut budget = Budget::new(SearchBudget::Simulations(1_000_000));
        exact_path(
            &graph,
            &mut open,
            &mut path,
            &mut best,
            &mut scratch,
            &mut budget,
        );
        assert_eq!(best.len(), expected);
    }

    #[test]
    fn twelve_player_search_stays_within_budget() {
        let spawns = (0..12)
            .map(|i| Spawn {
                x: 2 + (i % 4) * 4,
                y: 2 + (i / 4) * 4,
                direction: Direction::East,
            })
            .collect();
        let s = state(Grid::filled(18, 14, false), spawns);
        let mut ctx = context(SearchBudget::Simulations(100));
        let decision = ChatGPTAgent::new().select_action(&s, 0, &mut ctx);
        assert!(
            s.safe_actions(0)
                .unwrap()
                .contains(&decision.action.unwrap())
        );
        assert!(decision.simulation_count <= 100);
    }
}
