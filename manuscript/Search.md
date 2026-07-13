# Classic AI: Graph Search Algorithms

Graph search is one of the oldest and most versatile ideas in artificial intelligence. The insight is simple: many hard problems can be modeled as a graph — nodes represent states, edges represent transitions — and then solved by systematically exploring the graph to find a path from an initial state to a goal state.

The problems that fit this model span an enormous range. **Route planning** — GPS navigation systems model road networks as weighted directed graphs and run Dijkstra's algorithm millions of times per second. **Game playing** — chess engines explore game trees where nodes are board positions and edges are legal moves; DeepBlue searched up to 200 million positions per second. **Robotics** — path planners represent a robot's configuration space as a graph and find collision-free paths using A\* variants. **Puzzles** — the 8-puzzle, Rubik's Cube, and sokoban all yield to graph search. **AI planning** — scheduling algorithms, logistics optimizers, and constraint solvers model planning problems as state-space graphs.

Graph search was a core topic in AI research from the 1950s through the 1980s and is still taught in every AI course today, because it reveals something fundamental: the tension between **completeness** (guaranteed to find a solution if one exists), **optimality** (guaranteed to find the best solution), and **efficiency** (not wasting time exploring hopeless states). Different algorithms navigate this three-way tradeoff differently, and the right choice depends entirely on the problem.

In this chapter we implement four search algorithms across two Rust crates:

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

The `mazesearch` crate uses adjacency lists with integer node indices. This is the simplest representation, efficient for sparse graphs where most pairs of nodes have no direct edge, and a direct port of the Java `search/graph` package.

### Graph Representation

Nodes are `usize` indices (0 to `n-1`). Edges are stored as adjacency lists — a `Vec<Vec<usize>>` where `adjacency[i]` contains all nodes connected to node `i`. Optional string labels give nodes human-readable names for display:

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

`add_edge` is symmetric — every edge is recorded in both directions, making this an undirected graph. Duplicate edges are silently ignored. The `neighbors` method returns a `&[usize]` slice — a borrowed view into the adjacency list — which allows callers to iterate over neighbors without copying.

### Rust Concept: `VecDeque` for BFS Queues

BFS requires a FIFO (first-in, first-out) queue: nodes should be dequeued in the order they were enqueued, ensuring that all nodes at distance `d` from the start are processed before any node at distance `d+1`. Rust's `VecDeque` (double-ended queue) provides O(1) `push_back` and O(1) `pop_front`. A plain `Vec` would give O(n) for `pop_front` because every remaining element would need to shift left — acceptable for small graphs, but a performance cliff for large ones.

### The GraphSearch Trait

We define a trait that both BFS and DFS implement, enabling polymorphic dispatch over search strategies:

```rust
pub trait GraphSearch {
    fn find_path(&self, graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>>;
    fn name(&self) -> &str;
}
```

### Rust Concept: Traits as Interfaces

Traits are Rust's primary abstraction mechanism, analogous to Java interfaces or Go interfaces. Any type that implements `GraphSearch` must provide `find_path` and `name`. Different search strategies can be stored in a `Vec<Box<dyn GraphSearch>>` and used interchangeably at runtime:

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

The `dyn` keyword enables *dynamic dispatch* — the method to call is resolved at runtime through a vtable, just like a virtual method in Java. `Box<dyn GraphSearch>` heap-allocates the trait object so the compiler knows its size. This costs one pointer indirection per call, which is negligible for anything as slow as graph search, but would matter in a tight numerical inner loop.

### Breadth-First Search (BFS)

BFS is the algorithm of choice whenever you need the shortest path in terms of edge count, or when all edges have equal cost. It works by expanding nodes in waves: all nodes at distance 1 from the start, then all nodes at distance 2, and so on. The first time the goal is reached, no shorter path can exist.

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

        None
    }

    fn name(&self) -> &str { "BFS" }
}
```

Three arrays drive the algorithm. `visited[i]` prevents cycles by marking nodes that have already been enqueued. `predecessor[i]` records which node led to node `i`, enabling path reconstruction when the goal is found. The `queue` holds the frontier — nodes discovered but not yet expanded. When the goal is found, we immediately reconstruct and return the path rather than continuing to explore.

### Depth-First Search (DFS)

DFS explores as deep as possible along each branch before backtracking. It uses far less memory than BFS on deep graphs — the call stack replaces the queue — but it does not guarantee the shortest path. It finds the first path it encounters, which depends on the order of neighbors in the adjacency list.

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

    fn name(&self) -> &str { "DFS" }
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

    path.pop(); // Backtrack — remove current from path on failure
    false
}
```

The critical line is `path.pop()`. When DFS has explored all neighbors of `current` without finding the goal, it removes `current` from the path before returning `false`. This backtracking unwinds the path to the last branch point, ready to try a different direction. The path vector always contains exactly the nodes on the current depth-first search branch.

### Path Reconstruction

BFS stores paths implicitly in the `predecessor` array. The path reconstruction helper walks it backwards:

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

Walking backwards from goal to start produces the path in reverse, so we reverse it before returning. The `expect` is safe here because BFS only calls `reconstruct_path` after successfully reaching the goal, guaranteeing that every node on the path has a valid predecessor.

### Convenience Functions

```rust
pub fn bfs(graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>> {
    BreadthFirst.find_path(graph, start, goal)
}

pub fn dfs(graph: &Graph, start: usize, goal: usize) -> Option<Vec<usize>> {
    DepthFirst.find_path(graph, start, goal)
}
```

### Example: Finding Paths in a Labeled Graph

```
Graph: A--B--C
       |     |
       D--E--F

=== Breadth-First Search (A → F) ===
Path: A → D → E → F (length 3)

=== Depth-First Search (A → F) ===
Path: A → B → C → F (length 3)
```

BFS and DFS found paths of the same length here because the graph is small and symmetric. In a larger, denser graph, BFS would find the genuinely shortest path while DFS might find a much longer one.

### Build and Test

```bash
cargo test -p mazesearch
cargo run -p mazesearch --example example
```


## Part 2 — graphsearch: Generic Weighted Graphs

The `graphsearch` crate generalizes the search algorithms over any node type `T` satisfying `Eq + Hash + Clone + Debug`. Edges carry `f64` cost values, enabling weighted search and the A\* algorithm.

### Generic Graph Representation

```rust
#[derive(Debug, Clone)]
pub struct Edge<T> {
    pub from: T,
    pub to: T,
    pub cost: f64,
}

#[derive(Debug, Clone)]
pub struct Graph<T> {
    edges: Vec<Edge<T>>,
}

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

The type parameter `<T: Eq + Hash + Clone>` constrains the node type. Each bound unlocks a capability:

- `Eq` — nodes can be compared for equality, required for `HashMap` keys and the `neighbor == goal` check
- `Hash` — nodes can be hashed, required for `HashMap` keys
- `Clone` — nodes can be duplicated when building result paths and inserting into maps

Because we use generics rather than trait objects, Rust *monomorphizes* the code: it generates a separate, fully specialized implementation for each concrete `T` used in the program. When `T = String`, `Graph<String>` is its own compiled type with no dynamic dispatch overhead.

### The SearchResult Type

Both BFS and DFS in `graphsearch` return a richer result type:

```rust
#[derive(Debug, Clone)]
pub struct SearchResult<T> {
    pub path: Option<Vec<T>>,
    pub cost: f64,
    pub visited_count: usize,
}
```

`visited_count` lets us compare algorithm efficiency across strategies — a concrete measurement of how much of the graph each algorithm had to explore.

### A\* Search

A\* is one of the most important algorithms in all of computer science. Peter Hart, Nils Nilsson, and Bertram Raphael introduced it at Stanford in 1968. It combines BFS's guarantee of optimality with a **heuristic function** `h(n)` that estimates how far each node is from the goal. Nodes that appear close to the goal (low `h(n)`) are expanded first, dramatically reducing the number of nodes examined compared to Dijkstra's blind expansion.

The key requirement is that `h(n)` must be **admissible**: it must never overestimate the true remaining cost. If `h(n)` guarantees this, A\* is guaranteed to find the optimal path. Common admissible heuristics include Euclidean distance for geographic graphs (the straight-line distance is never longer than the actual road distance) and Manhattan distance for grid mazes.

#### Rust Concept: BinaryHeap as a Min-Priority Queue

A\* needs to expand the node with the lowest `f(n) = g(n) + h(n)` at each step — a min-priority queue. Rust's `BinaryHeap` is a max-heap by default. To make it behave as a min-heap, we implement `Ord` on our `State` struct with reversed comparison:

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

By comparing `other.estimated` against `self.estimated` (reversed), the `BinaryHeap` pops the state with the **smallest** `f(n)` first — exactly what A\* requires.

#### Closures for Heuristics

The heuristic is passed as a generic closure `H: Fn(&T) -> f64`. This lets callers supply any function — a lambda, a capturing closure, or a function pointer — without boxing or dynamic dispatch:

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
    open.push(State { node: start.clone(), cost: 0.0, estimated: h_start });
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
            if state.cost > best { continue; }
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
                open.push(State { node: neighbor, cost: new_cost, estimated });
            }
        }
    }

    SearchResult { path: None, cost: 0.0, visited_count }
}
```

The `best_cost` map stores the cheapest known path cost to each node. When we pop a state whose cost exceeds the recorded best, we skip it — a shorter route to that node was found via a different path while this entry sat in the queue. This *lazy deletion* pattern avoids the complexity of updating the priority queue when a better path is found.

#### Dijkstra's Algorithm as a Special Case

When the heuristic is the zero function `|_| 0.0`, A\* reduces to Dijkstra's algorithm. No heuristic guidance means the algorithm expands purely by accumulated cost, guaranteeing the globally optimal path even when no domain knowledge about the graph's geometry is available:

```rust
let result = a_star(&graph, &"A", &"D", |_| 0.0);
```

### Example: Weighted Shortest Path

```
Graph nodes: ["D", "B", "A", "E", "C"]

BFS from A to D:
  path:  Some(["A", "B", "D"])       // shortest by edge count (2 edges)
  visited 4 nodes

A* from A to D:
  path:  Some(["A", "B", "E", "D"])  // lowest cost (1 + 1 + 1 = 3)
  cost:  3
  visited 4 nodes
```

BFS finds the 2-edge path A→B→D with total cost 4 (1+3). A\* finds the 3-edge path A→B→E→D with total cost 3 (1+1+1). BFS minimizes edge count; A\* minimizes total cost. In real route planning, the A\* result is almost always what the user wants.


## Algorithm Comparison

| Property | BFS | DFS | A\* |
|----------|-----|-----|-----|
| **Data structure** | `VecDeque` (FIFO) | Recursion (LIFO) | `BinaryHeap` (priority) |
| **Guarantees shortest path?** | Yes (by edge count) | No | Yes (by cost, admissible heuristic) |
| **Uses edge weights?** | No | No | Yes |
| **Space complexity** | O(b^d) — keeps frontier | O(d) — recursion depth | O(b^d) + cost maps |
| **Requires heuristic?** | No | No | Yes (zero → Dijkstra) |
| **Best for** | Unweighted, shortest hops | Deep trees, memory-constrained | Weighted graphs, route planning |


## Wrap-up

Graph search algorithms are not relics from AI's past — they are running right now in your GPS app, in the game AI that controls enemy behavior in every major title, in the logistics systems that plan optimal shipping routes, and in the robotic path planners that navigate warehouse floors. The algorithms in this chapter are the exact algorithms (or close variants) used in those systems.

What this chapter illustrates about Rust is equally important: the trait system (`GraphSearch`) enables algorithm polymorphism without runtime overhead for generic code; `BinaryHeap` with an inverted `Ord` implementation is a clean idiom for min-priority queues; and generic type bounds (`T: Eq + Hash + Clone`) let us write a single A\* implementation that works on strings, integers, coordinates, or any custom type — with zero performance penalty compared to a hardcoded version.

In the next chapter we move from deterministic search to probabilistic optimization. Where graph search explores a structured space with clear transitions, genetic algorithms evolve solutions through random variation and selection — ideal for problems where the state space is too large to search exhaustively, and where the objective function is complex, non-differentiable, or difficult to describe as a graph.
