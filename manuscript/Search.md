# Classic AI: Graph Search Algorithms

Graph search is foundational to artificial intelligence. Whether finding the shortest path through a maze, planning a route on a map, or navigating a game tree, the ability to systematically explore connected states underpins many AI techniques. In this chapter we implement four search algorithms across two Rust crates:

- **Breadth-First Search (BFS)** — explores level by level, guaranteeing the shortest path by edge count
- **Depth-First Search (DFS)** — plunges deep first, memory-efficient for deep graphs
- **A\*** — guided by a heuristic to find the lowest-cost path with fewer node expansions
- **Dijkstra's algorithm** — A\* with a zero heuristic, finding the globally cheapest path

The source code for this chapter lives in two crates: the **mazesearch** crate (BFS and DFS on an integer-indexed undirected graph) and the **graphsearch** crate (BFS, DFS, and A\* on a generic weighted directed graph).


## Crate Dependencies

Both crates use only the Rust standard library — no external dependencies are needed.

**mazesearch/Cargo.toml:**
```toml
[package]
name = "mazesearch"
version = "0.1.0"
edition = "2021"
description = "Graph search algorithms: BFS and DFS"
license = "Apache-2.0"
```

**graphsearch/Cargo.toml:**
```toml
[package]
name = "graphsearch"
version = "0.1.0"
edition = "2021"
description = "Graph search library: DFS, BFS, and A* search"
license = "Apache-2.0"
```


## Part 1 — mazesearch: Integer-Indexed Graphs

The `mazesearch` crate represents a graph using adjacency lists with integer node indices. This is the simplest representation and a direct port of the Java `search/graph` package.

### Graph Representation

Nodes are identified by `usize` indices (0 to `n-1`). Edges are stored as adjacency lists — a `Vec<Vec<usize>>` where `adjacency[i]` contains all nodes connected to node `i`. Node labels are optional strings for display purposes.

```rust
#[derive(Debug, Clone)]
pub struct Graph {
    pub num_nodes: usize,
    adjacency: Vec<Vec<usize>>,
    pub labels: Vec<String>,
}

impl Graph {
    pub fn new(n: usize) -> Self {
        let labels: Vec<String> = (0..n).map(|i| format!("node_{i}")).collect();
        Self {
            num_nodes: n,
            adjacency: vec![Vec::new(); n],
            labels,
        }
    }

    pub fn with_labels(labels: Vec<String>) -> Self {
        let n = labels.len();
        Self {
            num_nodes: n,
            adjacency: vec![Vec::new(); n],
            labels,
        }
    }

    pub fn add_edge(&mut self, a: usize, b: usize) {
        assert!(a < self.num_nodes && b < self.num_nodes);
        if !self.adjacency[a].contains(&b) {
            self.adjacency[a].push(b);
        }
        if !self.adjacency[b].contains(&a) {
            self.adjacency[b].push(a);
        }
    }

    pub fn neighbors(&self, node: usize) -> &[usize] {
        &self.adjacency[node]
    }
}
```

Edges are undirected: `add_edge(a, b)` adds `b` to `a`'s adjacency list and `a` to `b`'s list. Duplicate edges are silently ignored.

### Rust Concept: `VecDeque` for BFS Queues

Rust's `VecDeque` (double-ended queue) provides O(1) push to the back and O(1) pop from the front. This is exactly the FIFO behavior BFS requires. A plain `Vec` would give O(n) for pop from the front, which would degrade BFS performance on large graphs.

### The GraphSearch Trait

We define a trait that both BFS and DFS implement, enabling polymorphic dispatch over search strategies:

```rust
pub trait GraphSearch {
    fn find_path(&self, graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>>;
    fn name(&self) -> &str;
}
```

### Rust Concept: Traits as Interfaces

Traits are Rust's primary abstraction mechanism, analogous to Java interfaces. Any type that implements `GraphSearch` must provide `find_path` and `name`. We can then store different search strategies in a `Vec<Box<dyn GraphSearch>>` and dispatch to them polymorphically at runtime:

```rust
let strategies: Vec<Box<dyn GraphSearch>> = vec![
    Box::new(BreadthFirst),
    Box::new(DepthFirst),
];
for strategy in &strategies {
    let path = strategy.find_path(&g, 0, 5);
    println!("{}: {:?}", strategy.name(), path);
}
```

The `dyn` keyword signals dynamic dispatch through a vtable. `Box` heap-allocates the trait object so its size is known at compile time.

### Breadth-First Search (BFS)

BFS explores nodes in order of increasing distance from the start. It uses a `VecDeque` as a FIFO queue, a `visited` boolean array to avoid revisiting nodes, and a `predecessor` array to reconstruct the path once the goal is found:

```rust
pub struct BreadthFirst;

impl GraphSearch for BreadthFirst {
    fn find_path(&self, graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>> {
        if start == goal {
            return Some(vec![start]);
        }

        let n = graph.num_nodes;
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
```

BFS guarantees the shortest path in terms of edge count. When the goal is first encountered, no shorter path can exist because nodes are discovered in non-decreasing order of distance.

### Depth-First Search (DFS)

DFS plunges as deep as possible along each branch before backtracking. We implement it with a recursive helper that maintains a `visited` set and a mutable `path`:

```rust
pub struct DepthFirst;

impl GraphSearch for DepthFirst {
    fn find_path(&self, graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>> {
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
        if !visited[neighbor] {
            if dfs_helper(graph, neighbor, goal, visited, path) {
                return true;
            }
        }
    }

    path.pop(); // Backtrack
    false
}
```

The key detail is `path.pop()` — when a branch is exhausted without finding the goal, we unwind by removing the current node from the path. DFS does not guarantee the shortest path; it returns the first path discovered by the search order.

### Path Reconstruction

Both BFS and DFS share a path reconstruction helper that walks the `predecessor` array backwards from the goal:

```rust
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
```

### Convenience Functions

For ergonomic use, we expose free functions that delegate to the trait implementations:

```rust
pub fn bfs(graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>> {
    BreadthFirst.find_path(graph, start, goal)
}

pub fn dfs(graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>> {
    DepthFirst.find_path(graph, start, goal)
}
```

### Example: Finding Paths in a Labeled Graph

The `mazesearch` example constructs a 6-node graph with named nodes and runs both BFS and DFS:

```
Graph: A--B--C
       |     |
       D--E--F

=== Breadth-First Search (A → F) ===
Path: A → D → E → F (length 3)

=== Depth-First Search (A → F) ===
Path: A → B → C → F (length 3)
```

BFS found the southern route (A-D-E-F), DFS found the northern route (A-B-C-F). Both are valid paths; BFS happened to visit D before B due to edge insertion order. DFS plunged east from A through B and C before exploring the southern branch.

### Build and Test

```bash
cargo test -p mazesearch
cargo run -p mazesearch --example example
```


## Part 2 — graphsearch: Generic Weighted Graphs

The `graphsearch` crate generalizes the search algorithms over any node type `T` that satisfies `Eq + Hash + Clone + Debug`. Instead of integer indices, nodes can be strings, tuples, or custom structs. Edges carry a `f64` cost, enabling weighted search — essential for A\*.

### Generic Graph Representation

```rust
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

#[derive(Debug, Clone)]
pub struct Graph<T> {
    edges: Vec<Edge<T>>,
}
```

The graph is an edge list. We use `Eq + Hash` bounds so nodes can serve as keys in `HashMap`, and `Clone` so we can duplicate nodes when building paths. The `neighbors` method filters edges on the fly:

```rust
impl<T: Eq + Hash + Clone> Graph<T> {
    pub fn add_edge(&mut self, from: T, to: T, cost: f64) {
        self.edges.push(Edge::new(from, to, cost));
    }

    pub fn add_edge_undirected(&mut self, a: T, b: T, cost: f64) {
        self.edges.push(Edge::new(a.clone(), b.clone(), cost));
        self.edges.push(Edge::new(b, a, cost));
    }

    pub fn neighbors(&self, node: &T) -> Vec<(T, f64)> {
        self.edges
            .iter()
            .filter(|e| &e.from == node)
            .map(|e| (e.to.clone(), e.cost))
            .collect()
    }
}
```

### Rust Concept: Generics with Trait Bounds

The type parameter `<T: Eq + Hash + Clone>` constrains what types can be used as nodes. Each bound enables a specific capability:

- `Eq` — nodes can be compared for equality (required by `HashMap` keys)
- `Hash` — nodes can be hashed (required by `HashMap`)
- `Clone` — nodes can be duplicated when building result paths

Unlike the `mazesearch` crate which hardcodes `usize` indices, the generic approach lets us use any type that satisfies these bounds — strings, enums, tuple structs, or custom types — without modifying the graph library.

### The SearchResult Type

Both BFS and DFS in `graphsearch` return a richer `SearchResult<T>` instead of a bare `Option<Vec<T>>`:

```rust
#[derive(Debug, Clone)]
pub struct SearchResult<T> {
    pub path: Option<Vec<T>>,
    pub cost: f64,
    pub visited_count: usize,
}
```

The `visited_count` field lets us compare algorithm efficiency. BFS and DFS always report `cost: 0.0` since they ignore edge weights.

### BFS and DFS on Generic Graphs

The generic BFS implementation uses `HashMap<T, Option<T>>` for the visited/predecessor map instead of fixed-size `Vec` arrays. The algorithm is structurally identical to the `mazesearch` BFS — `VecDeque` FIFO queue, expand frontier, reconstruct path.

DFS uses a recursive inner function (allowed in Rust via nested function definitions). The inner `dfs_recursive` function captures the graph and goal by reference from the outer scope:

```rust
pub fn dfs<T>(graph: &Graph<T>, start: &T, goal: &T) -> SearchResult<T>
where
    T: Eq + Hash + Clone + fmt::Debug,
{
    let mut visited = HashMap::new();
    let mut visited_count = 0;

    fn dfs_recursive<T: Eq + Hash + Clone + fmt::Debug>(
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

    SearchResult {
        path: if found { Some(reconstruct_path(&visited, start, goal)) } else { None },
        cost: 0.0,
        visited_count,
    }
}
```

### A\* Search

A\* combines the actual cost from the start (`g(n)`) with a heuristic estimate to the goal (`h(n)`) to prioritize which node to expand next. The evaluation function is `f(n) = g(n) + h(n)`. A\* guarantees the optimal (lowest-cost) path when the heuristic is *admissible* — it must never overestimate the true remaining cost.

#### Rust Concept: BinaryHeap as a Min-Priority Queue

Rust's `BinaryHeap` is a max-heap by default — `pop()` returns the *largest* element. For A\* we need a min-heap (smallest `f(n)` first). We invert the ordering by implementing `Ord` on our `State` struct so that lower `estimated` values compare as *greater*:

```rust
#[derive(Clone)]
struct State<T> {
    node: T,
    cost: f64,       // g(n): actual cost from start
    estimated: f64,  // f(n) = g(n) + h(n)
}

impl<T: Eq> Ord for State<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        other.estimated
            .partial_cmp(&self.estimated)
            .unwrap_or(Ordering::Equal)
    }
}
```

By comparing `other.estimated` against `self.estimated` (note the reversal), the `BinaryHeap` pops the state with the smallest `f(n)` first.

#### Rust Concept: Closures for Heuristics

The heuristic is passed as a generic closure `H: Fn(&T) -> f64`. This lets callers supply any function, lambda, or capturing closure as the heuristic without boxing or dynamic dispatch — the compiler monomorphizes `a_star` for each concrete heuristic type.

```rust
pub fn a_star<T, H>(graph: &Graph<T>, start: &T, goal: &T, heuristic: H) -> SearchResult<T>
where
    T: Eq + Hash + Clone + fmt::Debug,
    H: Fn(&T) -> f64,
{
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

        // Skip stale entries — a better path to this node was already found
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
```

The `best_cost` map tracks the cheapest known cost to each node. When we pop a state from the heap whose cost exceeds the recorded best, we skip it — a cheaper route to that node was found via a different path while this entry sat in the queue.

#### Dijkstra's Algorithm as a Special Case

When the heuristic is the constant-zero function `|_| 0.0`, A\* reduces to Dijkstra's algorithm — the evaluation function becomes `f(n) = g(n)`, expanding nodes purely by actual cost from the start. This is useful when no domain-specific heuristic is available but optimal paths are still required.

```rust
// A* with zero heuristic is equivalent to Dijkstra's algorithm
let result = a_star(&graph, &"A", &"D", |_| 0.0);
```

### Example: Weighted Shortest Path

The `graphsearch` demo constructs a weighted undirected graph and compares all three algorithms:

```
Graph nodes: ["D", "B", "A", "E", "C"]

BFS from A to D:
  path:  Some(["A", "B", "D"])       // shortest by edge count (2 edges)
  visited 4 nodes

DFS from A to D:
  path:  Some(["A", "B", "D"])       // first path found
  visited 3 nodes

A* from A to D:
  path:  Some(["A", "B", "E", "D"])  // lowest cost (1 + 1 + 1 = 3)
  cost:  3
  visited 4 nodes
```

BFS finds the 2-edge path A→B→D but ignores that its total cost is 4 (1 + 3). A\* finds the 3-edge path A→B→E→D with total cost 3 (1 + 1 + 1), which is cheaper despite having more edges. This illustrates the fundamental difference: BFS minimizes edge count, A\* minimizes cost.

### Build and Test

```bash
cargo test -p graphsearch
cargo run -p graphsearch --example demo
```


## Algorithm Comparison

| Property | BFS | DFS | A\* |
|----------|-----|-----|-----|
| **Data structure** | `VecDeque` (FIFO) | Recursion (LIFO) | `BinaryHeap` (priority) |
| **Guarantees shortest path?** | Yes (by edge count) | No | Yes (by cost, with admissible heuristic) |
| **Uses edge weights?** | No | No | Yes |
| **Space complexity** | O(b^d) — keeps frontier | O(d) — recursion depth | O(b^d) — keeps frontier + costs |
| **Requires heuristic?** | No | No | Yes (zero heuristic → Dijkstra) |
| **Best for** | Unweighted graphs, shortest hop count | Deep graphs, memory-constrained | Weighted graphs, route planning |

Where `b` is branching factor and `d` is solution depth.


## Rust Concepts Summary

| Concept | Where Used |
|---------|------------|
| **Traits** | `GraphSearch` trait in `mazesearch`; polymorphic dispatch over BFS/DFS |
| **Trait objects** (`Box<dyn>`) | `Vec<Box<dyn GraphSearch>>` for runtime strategy selection |
| **Generics with bounds** | `Graph<T: Eq + Hash + Clone>` in `graphsearch` |
| **`VecDeque`** | BFS FIFO queue in both crates |
| **`BinaryHeap`** | A\* priority queue with reversed `Ord` for min-heap behavior |
| **`HashMap`** | Predecessor tracking, visited sets, best-cost bookkeeping |
| **Closures** | A\* heuristic `H: Fn(&T) -> f64` |
| **Nested functions** | `dfs_recursive` inside `dfs` in `graphsearch` |
| **`Option<Vec<T>>`** | Idiomatic "found or not" return in `mazesearch` |
| **`SearchResult<T>`** | Richer return type with path, cost, and visited count in `graphsearch` |
| **Recursive backtracking** | DFS implementation in both crates |
| **Derive macros** | `Debug`, `Clone` on graph data structures |
| **Ownership & borrowing** | Graph is owned; searches borrow `&Graph` |

The two crates demonstrate complementary design philosophies: `mazesearch` uses trait objects and concrete integer indices (closer to the Java original), while `graphsearch` uses generics to abstract over node type and weighted edges, enabling A\* and Dijkstra's algorithm.


## Source

- **mazesearch**: Ported from the Java `search/graph` package in [Java-AI-Book](https://github.com/mark-watson/Java-AI-Book).
- **graphsearch**: Original Rust implementation extending BFS/DFS with generic types and A\* search.

## License

Copyright Mark Watson. Apache 2 License.
