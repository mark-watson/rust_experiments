//! # mazesearch
//!
//! Graph search algorithms (BFS and DFS), ported from Java `search/graph`.
//!
//! ## Rust Concepts Covered
//!
//! - **Traits**: `GraphSearch` trait defining the search interface
//! - **`VecDeque`**: Used as a queue for BFS
//! - **`impl` blocks**: Separate implementation blocks for struct methods
//! - **Generics via trait objects**: Different search strategies via `Box<dyn GraphSearch>`
//! - **`Vec<Vec<usize>>`**: Adjacency list representation
//! - **Ownership**: Graph owns its data, searches borrow it
//!
//! ## Example
//!
//! ```rust
//! use mazesearch::{Graph, bfs, dfs};
//!
//! let mut g = Graph::new(5);
//! g.add_edge(0, 1);
//! g.add_edge(1, 2);
//! g.add_edge(2, 3);
//! g.add_edge(3, 4);
//!
//! let path = bfs(&g, 0, 4);
//! assert_eq!(path, Some(vec![0, 1, 2, 3, 4]));
//! ```

use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// Graph representation
// ---------------------------------------------------------------------------

/// An undirected graph using adjacency lists.
///
/// # Rust Concept: Struct with methods
///
/// Rust structs hold data; methods are defined in separate `impl` blocks.
/// This separates data layout from behavior.
#[derive(Debug, Clone)]
pub struct Graph {
    /// Number of nodes in the graph.
    pub num_nodes: usize,
    /// Adjacency list: for each node, a list of connected node indices.
    adjacency: Vec<Vec<usize>>,
    /// Node labels (optional, for display).
    pub labels: Vec<String>,
}

impl Graph {
    /// Create a new graph with `n` nodes and no edges.
    pub fn new(n: usize) -> Self {
        let labels: Vec<String> = (0..n).map(|i| format!("node_{i}")).collect();
        Self {
            num_nodes: n,
            adjacency: vec![Vec::new(); n],
            labels,
        }
    }

    /// Create a graph with named nodes.
    pub fn with_labels(labels: Vec<String>) -> Self {
        let n = labels.len();
        Self {
            num_nodes: n,
            adjacency: vec![Vec::new(); n],
            labels,
        }
    }

    /// Add an undirected edge between nodes `a` and `b`.
    ///
    /// # Panics
    ///
    /// Panics if either index is out of bounds. Use [`Graph::try_add_edge`]
    /// for a checked version.
    pub fn add_edge(&mut self, a: usize, b: usize) {
        self.try_add_edge(a, b).expect("Node index out of bounds");
    }

    /// Add an undirected edge, returning an error message on bad indices.
    pub fn try_add_edge(&mut self, a: usize, b: usize) -> Result<(), String> {
        if a >= self.num_nodes || b >= self.num_nodes {
            return Err(format!(
                "node index out of bounds: graph has {} nodes, got {a} and {b}",
                self.num_nodes
            ));
        }
        if !self.adjacency[a].contains(&b) {
            self.adjacency[a].push(b);
        }
        if a != b && !self.adjacency[b].contains(&a) {
            self.adjacency[b].push(a);
        }
        Ok(())
    }

    /// Get the neighbors of a node.
    pub fn neighbors(&self, node: usize) -> &[usize] {
        &self.adjacency[node]
    }
}

// ---------------------------------------------------------------------------
// Search trait
// ---------------------------------------------------------------------------

/// Trait defining a graph search algorithm.
///
/// # Rust Concept: Traits
///
/// Traits are Rust's primary abstraction mechanism (similar to Java interfaces).
/// They define a set of methods that types must implement.
/// Different search strategies implement the same trait.
pub trait GraphSearch {
    /// Find a path from `start` to `goal` in the given graph.
    ///
    /// Returns `Some(path)` with node indices if found, or `None` if no path exists.
    fn find_path(&self, graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>>;

    /// Name of the search algorithm (for display).
    fn name(&self) -> &str;
}

// ---------------------------------------------------------------------------
// Breadth-First Search
// ---------------------------------------------------------------------------

/// BFS search strategy.
///
/// # Rust Concept: `VecDeque`
///
/// `VecDeque` is a double-ended queue from the standard library.
/// It supports O(1) push_back and pop_front, making it ideal for BFS.
pub struct BreadthFirst;

impl GraphSearch for BreadthFirst {
    fn find_path(&self, graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>> {
        let n = graph.num_nodes;
        if start >= n || goal >= n {
            return None;
        }
        if start == goal {
            return Some(vec![start]);
        }

        let mut visited = vec![false; n];
        let mut predecessor: Vec<Option<usize>> = vec![None; n];
        let mut queue = VecDeque::new();

        visited[start] = true;
        queue.push_back(start);

        while let Some(current) = queue.pop_front() {
            for &neighbor in graph.neighbors(current) {
                if !visited[neighbor] {
                    visited[neighbor] = true;
                    predecessor[neighbor] = Some(current);
                    queue.push_back(neighbor);

                    if neighbor == goal {
                        // Reconstruct path by following predecessors
                        return Some(reconstruct_path(&predecessor, start, goal));
                    }
                }
            }
        }

        None // No path found
    }

    fn name(&self) -> &str {
        "BFS"
    }
}

// ---------------------------------------------------------------------------
// Depth-First Search
// ---------------------------------------------------------------------------

/// DFS search strategy.
///
/// Uses recursive backtracking to explore the graph depth-first.
pub struct DepthFirst;

impl GraphSearch for DepthFirst {
    fn find_path(&self, graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>> {
        if start >= graph.num_nodes || goal >= graph.num_nodes {
            return None;
        }
        let mut visited = vec![false; graph.num_nodes];
        let mut path = Vec::new();
        if dfs_helper(graph, start, goal, &mut visited, &mut path) {
            Some(path)
        } else {
            None
        }
    }

    fn name(&self) -> &str {
        "DFS"
    }
}

/// Recursive DFS helper.
fn dfs_helper(
    graph: &Graph,
    current: usize,
    goal: usize,
    visited: &mut Vec<bool>,
    path: &mut Vec<usize>,
) -> bool {
    visited[current] = true;
    path.push(current);

    if current == goal {
        return true;
    }

    for &neighbor in graph.neighbors(current) {
        if !visited[neighbor] && dfs_helper(graph, neighbor, goal, visited, path) {
            return true;
        }
    }

    path.pop(); // Backtrack
    false
}

// ---------------------------------------------------------------------------
// Utility functions
// ---------------------------------------------------------------------------

/// Reconstruct a path from the predecessor array.
fn reconstruct_path(predecessor: &[Option<usize>], start: usize, goal: usize) -> Vec<usize> {
    let mut path = Vec::new();
    let mut current = goal;
    while current != start {
        path.push(current);
        current = predecessor[current].expect("Broken predecessor chain");
    }
    path.push(start);
    path.reverse();
    path
}

/// Convenience function: BFS search.
///
/// # Examples
///
/// ```
/// use mazesearch::{Graph, bfs};
///
/// let mut g = Graph::new(4);
/// g.add_edge(0, 1);
/// g.add_edge(1, 2);
/// g.add_edge(2, 3);
/// assert_eq!(bfs(&g, 0, 3), Some(vec![0, 1, 2, 3]));
/// ```
pub fn bfs(graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>> {
    BreadthFirst.find_path(graph, start, goal)
}

/// Convenience function: DFS search.
///
/// # Examples
///
/// ```
/// use mazesearch::{Graph, dfs};
///
/// let mut g = Graph::new(4);
/// g.add_edge(0, 1);
/// g.add_edge(1, 2);
/// g.add_edge(2, 3);
/// let path = dfs(&g, 0, 3);
/// assert!(path.is_some());
/// assert_eq!(*path.as_ref().unwrap().first().unwrap(), 0);
/// assert_eq!(*path.as_ref().unwrap().last().unwrap(), 3);
/// ```
pub fn dfs(graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>> {
    DepthFirst.find_path(graph, start, goal)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a simple test graph:
    /// ```text
    ///   0 -- 1 -- 2
    ///   |         |
    ///   3 -- 4 -- 5
    /// ```
    fn sample_graph() -> Graph {
        let mut g = Graph::new(6);
        g.add_edge(0, 1);
        g.add_edge(1, 2);
        g.add_edge(0, 3);
        g.add_edge(3, 4);
        g.add_edge(4, 5);
        g.add_edge(2, 5);
        g
    }

    #[test]
    fn test_bfs_finds_shortest_path() {
        let g = sample_graph();
        let path = bfs(&g, 0, 5).unwrap();
        // BFS should find the shortest path (3 edges)
        assert_eq!(path.len(), 4, "BFS path should be length 4: {:?}", path);
        assert_eq!(path[0], 0);
        assert_eq!(*path.last().unwrap(), 5);
    }

    #[test]
    fn test_dfs_finds_a_path() {
        let g = sample_graph();
        let path = dfs(&g, 0, 5).unwrap();
        assert_eq!(path[0], 0);
        assert_eq!(*path.last().unwrap(), 5);
    }

    #[test]
    fn test_same_start_and_goal() {
        let g = sample_graph();
        let path = bfs(&g, 2, 2).unwrap();
        assert_eq!(path, vec![2]);
    }

    #[test]
    fn test_no_path() {
        let mut g = Graph::new(4);
        g.add_edge(0, 1);
        g.add_edge(2, 3);
        // 0-1 is disconnected from 2-3
        assert_eq!(bfs(&g, 0, 3), None);
        assert_eq!(dfs(&g, 0, 3), None);
    }

    #[test]
    fn test_linear_graph() {
        let mut g = Graph::new(5);
        for i in 0..4 {
            g.add_edge(i, i + 1);
        }
        let path = bfs(&g, 0, 4).unwrap();
        assert_eq!(path, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn test_graph_with_labels() {
        let g = Graph::with_labels(vec!["A".into(), "B".into(), "C".into()]);
        assert_eq!(g.labels[0], "A");
        assert_eq!(g.num_nodes, 3);
    }

    #[test]
    fn test_trait_polymorphism() {
        // Demonstrate using the trait object pattern
        let g = sample_graph();
        let strategies: Vec<Box<dyn GraphSearch>> =
            vec![Box::new(BreadthFirst), Box::new(DepthFirst)];
        for strategy in &strategies {
            let path = strategy.find_path(&g, 0, 5);
            assert!(path.is_some(), "{} should find a path", strategy.name());
        }
    }

    #[test]
    fn test_neighbors() {
        let g = sample_graph();
        let neighbors = g.neighbors(0);
        assert!(neighbors.contains(&1));
        assert!(neighbors.contains(&3));
    }

    #[test]
    fn test_out_of_bounds_returns_none() {
        let g = sample_graph();
        assert_eq!(bfs(&g, 0, 99), None);
        assert_eq!(bfs(&g, 99, 0), None);
        assert_eq!(dfs(&g, 0, 99), None);
        assert_eq!(dfs(&g, 99, 0), None);
        let empty = Graph::new(0);
        assert_eq!(bfs(&empty, 0, 0), None);
        assert_eq!(dfs(&empty, 0, 0), None);
    }

    #[test]
    fn test_duplicate_edge_not_duplicated() {
        let mut g = Graph::new(2);
        g.add_edge(0, 1);
        g.add_edge(0, 1);
        g.add_edge(1, 0);
        assert_eq!(g.neighbors(0), &[1]);
        assert_eq!(g.neighbors(1), &[0]);
    }

    #[test]
    fn test_try_add_edge_error() {
        let mut g = Graph::new(2);
        assert!(g.try_add_edge(0, 1).is_ok());
        assert!(g.try_add_edge(0, 5).is_err());
    }
}
