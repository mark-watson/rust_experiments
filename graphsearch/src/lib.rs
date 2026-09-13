//! # graphsearch
//!
//! Weighted directed-graph search: breadth-first search, depth-first
//! search, and A* over a generic edge-list [`Graph`].

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::hash::Hash;

/// A directed edge in the graph.
#[derive(Debug, Clone)]
pub struct Edge<T> {
    pub from: T,
    pub to: T,
    pub cost: f64,
}

impl<T: Eq + Hash + Clone> Edge<T> {
    pub fn new(from: T, to: T, cost: f64) -> Self {
        Edge { from, to, cost }
    }
}

/// A graph of nodes connected by weighted, directed edges.
#[derive(Debug, Clone)]
pub struct Graph<T> {
    edges: Vec<Edge<T>>,
}

impl<T: Eq + Hash + Clone> Graph<T> {
    pub fn new() -> Self {
        Graph { edges: Vec::new() }
    }

    pub fn add_edge(&mut self, from: T, to: T, cost: f64) {
        self.edges.push(Edge::new(from, to, cost));
    }

    pub fn add_edge_undirected(&mut self, a: T, b: T, cost: f64) {
        self.edges.push(Edge::new(a.clone(), b.clone(), cost));
        self.edges.push(Edge::new(b, a, cost));
    }

    /// Returns neighbors reachable from `node`, as (neighbor, edge_cost) pairs.
    pub fn neighbors(&self, node: &T) -> Vec<(T, f64)> {
        self.edges
            .iter()
            .filter(|e| &e.from == node)
            .map(|e| (e.to.clone(), e.cost))
            .collect()
    }

    /// All distinct nodes in the graph (derived from edges).
    pub fn nodes(&self) -> Vec<T> {
        let mut set = std::collections::HashSet::new();
        for e in &self.edges {
            set.insert(e.from.clone());
            set.insert(e.to.clone());
        }
        set.into_iter().collect()
    }
}

impl<T: Eq + Hash + Clone> Default for Graph<T> {
    fn default() -> Self {
        Graph::new()
    }
}

// ── Search result ──────────────────────────────────────────────────────────

/// Result of a graph search.
#[derive(Debug, Clone)]
pub struct SearchResult<T> {
    /// The path from start to goal (inclusive), if found.
    pub path: Option<Vec<T>>,
    /// Total cost of the path.
    pub cost: f64,
    /// Number of nodes visited during search.
    pub visited_count: usize,
}

// ── Breadth-First Search ───────────────────────────────────────────────────

/// Breadth-first search: finds the shortest path (by number of edges) from
/// `start` to `goal`. The reported `cost` is the sum of edge costs along
/// the path found.
pub fn bfs<T>(graph: &Graph<T>, start: &T, goal: &T) -> SearchResult<T>
where
    T: Eq + Hash + Clone,
{
    let mut queue = VecDeque::new();
    let mut visited = HashMap::new(); // node -> predecessor
    let mut visited_count = 0;

    queue.push_back(start.clone());
    visited.insert(start.clone(), None);

    while let Some(current) = queue.pop_front() {
        visited_count += 1;
        if &current == goal {
            let path = reconstruct_path(&visited, start, goal);
            let cost = path_cost(graph, &path);
            return SearchResult {
                path: Some(path),
                cost,
                visited_count,
            };
        }
        for (neighbor, _cost) in graph.neighbors(&current) {
            if !visited.contains_key(&neighbor) {
                visited.insert(neighbor.clone(), Some(current.clone()));
                queue.push_back(neighbor);
            }
        }
    }

    SearchResult {
        path: None,
        cost: 0.0,
        visited_count,
    }
}

// ── Depth-First Search ─────────────────────────────────────────────────────

/// Depth-first search: finds a path (not necessarily shortest) from `start`
/// to `goal`. The reported `cost` is the sum of edge costs along the path.
pub fn dfs<T>(graph: &Graph<T>, start: &T, goal: &T) -> SearchResult<T>
where
    T: Eq + Hash + Clone,
{
    let mut visited = HashMap::new(); // node -> predecessor
    let mut visited_count = 0;

    fn dfs_recursive<T: Eq + Hash + Clone>(
        graph: &Graph<T>,
        current: &T,
        goal: &T,
        visited: &mut HashMap<T, Option<T>>,
        visited_count: &mut usize,
    ) -> bool {
        *visited_count += 1;
        if current == goal {
            return true;
        }
        for (neighbor, _cost) in graph.neighbors(current) {
            if !visited.contains_key(&neighbor) {
                visited.insert(neighbor.clone(), Some(current.clone()));
                if dfs_recursive(graph, &neighbor, goal, visited, visited_count) {
                    return true;
                }
            }
        }
        false
    }

    visited.insert(start.clone(), None);
    let found = dfs_recursive(graph, start, goal, &mut visited, &mut visited_count);

    let (path, cost) = if found {
        let path = reconstruct_path(&visited, start, goal);
        let cost = path_cost(graph, &path);
        (Some(path), cost)
    } else {
        (None, 0.0)
    };
    SearchResult {
        path,
        cost,
        visited_count,
    }
}

// ── A* Search ──────────────────────────────────────────────────────────────

/// A* search: finds the lowest-cost path from `start` to `goal`.
///
/// `heuristic` is a function `fn(&T) -> f64` that estimates the remaining
/// cost from a node to the goal. It must be admissible (never overestimate)
/// for the result to be optimal.
pub fn a_star<T, H>(graph: &Graph<T>, start: &T, goal: &T, heuristic: H) -> SearchResult<T>
where
    T: Eq + Hash + Clone,
    H: Fn(&T) -> f64,
{
    #[derive(Clone)]
    struct State<T> {
        node: T,
        cost: f64,      // g(n): actual cost from start
        estimated: f64, // f(n) = g(n) + h(n)
    }

    impl<T: Eq> PartialEq for State<T> {
        fn eq(&self, other: &Self) -> bool {
            self.estimated == other.estimated
        }
    }
    impl<T: Eq> Eq for State<T> {}
    impl<T: Eq> Ord for State<T> {
        fn cmp(&self, other: &Self) -> Ordering {
            other.estimated.total_cmp(&self.estimated)
        }
    }
    impl<T: Eq> PartialOrd for State<T> {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut open = BinaryHeap::new();
    let mut best_cost: HashMap<T, f64> = HashMap::new();
    let mut came_from: HashMap<T, Option<T>> = HashMap::new();
    let mut visited_count = 0;

    let h_start = heuristic(start);
    open.push(State {
        node: start.clone(),
        cost: 0.0,
        estimated: h_start,
    });
    best_cost.insert(start.clone(), 0.0);

    while let Some(state) = open.pop() {
        visited_count += 1;

        if &state.node == goal {
            return SearchResult {
                path: Some(reconstruct_path(&came_from, start, goal)),
                cost: state.cost,
                visited_count,
            };
        }

        // Skip if we've already found a better path to this node
        if let Some(&best) = best_cost.get(&state.node) {
            if state.cost > best {
                continue;
            }
        }

        for (neighbor, edge_cost) in graph.neighbors(&state.node) {
            let new_cost = state.cost + edge_cost;
            let is_better = match best_cost.get(&neighbor) {
                Some(&current_best) => new_cost < current_best,
                None => true,
            };

            if is_better {
                best_cost.insert(neighbor.clone(), new_cost);
                came_from.insert(neighbor.clone(), Some(state.node.clone()));
                let estimated = new_cost + heuristic(&neighbor);
                open.push(State {
                    node: neighbor,
                    cost: new_cost,
                    estimated,
                });
            }
        }
    }

    SearchResult {
        path: None,
        cost: 0.0,
        visited_count,
    }
}

// ── Helpers ────────────────────────────────────────────────────────────────

fn reconstruct_path<T: Eq + Hash + Clone>(
    came_from: &HashMap<T, Option<T>>,
    start: &T,
    goal: &T,
) -> Vec<T> {
    let mut path = vec![goal.clone()];
    let mut current = goal.clone();
    while current != *start {
        match came_from.get(&current) {
            Some(Some(prev)) => {
                path.push(prev.clone());
                current = prev.clone();
            }
            _ => break,
        }
    }
    path.reverse();
    path
}

/// Sum of edge costs along `path` (cheapest edge per hop).
fn path_cost<T: Eq + Hash + Clone>(graph: &Graph<T>, path: &[T]) -> f64 {
    path.windows(2)
        .map(|w| {
            graph
                .edges
                .iter()
                .filter(|e| e.from == w[0] && e.to == w[1])
                .map(|e| e.cost)
                .reduce(f64::min)
                .unwrap_or(0.0)
        })
        .sum()
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_graph() -> Graph<&'static str> {
        //     A
        //    / \
        //   B   C
        //    \ / \
        //     D   E
        let mut g = Graph::new();
        g.add_edge("A", "B", 1.0);
        g.add_edge("A", "C", 2.0);
        g.add_edge("B", "D", 3.0);
        g.add_edge("C", "D", 1.0);
        g.add_edge("C", "E", 4.0);
        g
    }

    #[test]
    fn test_bfs_finds_shortest_edge_path() {
        let g = build_test_graph();
        let result = bfs(&g, &"A", &"D");
        assert!(result.path.is_some());
        let path = result.path.unwrap();
        // BFS should find the 2-edge path A->B->D, not A->C->D
        assert_eq!(path.len(), 3); // A, B, D
        assert_eq!(path[0], "A");
        assert_eq!(path[2], "D");
    }

    #[test]
    fn test_bfs_no_path() {
        let g = build_test_graph();
        let result = bfs(&g, &"E", &"A"); // E has no outgoing edges
        assert!(result.path.is_none());
    }

    #[test]
    fn test_dfs_finds_path() {
        let g = build_test_graph();
        let result = dfs(&g, &"A", &"D");
        assert!(result.path.is_some());
        let path = result.path.unwrap();
        assert_eq!(path[0], "A");
        assert_eq!(path[path.len() - 1], "D");
    }

    #[test]
    fn test_a_star_finds_lowest_cost_path() {
        let g = build_test_graph();
        // Use a zero heuristic (makes A* equivalent to Dijkstra)
        let result = a_star(&g, &"A", &"D", |_| 0.0);
        assert!(result.path.is_some());
        let path = result.path.unwrap();
        // Cheapest path: A->C->D with cost 3.0 (not A->B->D with cost 4.0)
        assert_eq!(path, vec!["A", "C", "D"]);
        assert_eq!(result.cost, 3.0);
    }

    #[test]
    fn test_a_star_with_heuristic() {
        let g = build_test_graph();
        // admissible heuristic: straight-line estimates
        let heuristic = |node: &&str| match *node {
            "A" => 2.0,
            "B" => 2.0,
            "C" => 1.0,
            "D" => 0.0,
            "E" => 5.0,
            _ => 10.0,
        };
        let result = a_star(&g, &"A", &"D", heuristic);
        assert!(result.path.is_some());
        let path = result.path.unwrap();
        assert_eq!(path, vec!["A", "C", "D"]);
    }

    #[test]
    fn test_a_star_no_path() {
        let g = build_test_graph();
        let result = a_star(&g, &"E", &"A", |_| 0.0);
        assert!(result.path.is_none());
    }

    #[test]
    fn test_start_equals_goal() {
        let g = build_test_graph();
        for result in [bfs(&g, &"A", &"A"), dfs(&g, &"A", &"A")] {
            assert_eq!(result.path, Some(vec!["A"]));
            assert_eq!(result.cost, 0.0);
        }
        let result = a_star(&g, &"A", &"A", |_| 0.0);
        assert_eq!(result.path, Some(vec!["A"]));
        assert_eq!(result.cost, 0.0);
    }

    #[test]
    fn test_bfs_reports_path_cost() {
        let g = build_test_graph();
        // BFS takes A->B->D (2 edges): 1.0 + 3.0 = 4.0
        let result = bfs(&g, &"A", &"D");
        assert_eq!(result.path, Some(vec!["A", "B", "D"]));
        assert_eq!(result.cost, 4.0);
    }

    #[test]
    fn test_dfs_cost_matches_path() {
        let g = build_test_graph();
        let result = dfs(&g, &"A", &"D");
        let path = result.path.unwrap();
        let mut expected = 0.0;
        for w in path.windows(2) {
            expected += g
                .neighbors(&w[0])
                .iter()
                .filter(|(n, _)| n == &w[1])
                .map(|(_, c)| *c)
                .reduce(f64::min)
                .unwrap();
        }
        assert_eq!(result.cost, expected);
    }

    #[test]
    fn test_add_edge_undirected() {
        let mut g = Graph::new();
        g.add_edge_undirected("X", "Y", 5.0);
        let nx = g.neighbors(&"X");
        let ny = g.neighbors(&"Y");
        assert!(nx.iter().any(|(n, _)| n == &"Y"));
        assert!(ny.iter().any(|(n, _)| n == &"X"));
    }
}
