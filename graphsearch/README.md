# graphsearch

Graph search library: breadth-first, depth-first, and A* search over a generic weighted, directed graph.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| Generics | `Graph<T>`, `Edge<T>` parameterized over node type |
| `BinaryHeap` | A* priority queue (min-heap via reversed `Ord`) |
| `VecDeque` | BFS FIFO queue |
| `HashMap` | Predecessor tracking, best-cost bookkeeping |
| Closures | A* heuristic `fn(&T) -> f64` |
| Derive macros | `Debug`, `Clone` on data types |
| `Eq` / `Hash` bounds | Generic node types usable as map keys |

## Algorithms

### Breadth-First Search (`bfs`)
- Uses a `VecDeque` FIFO queue
- Finds shortest path by edge count (ignores edge costs)
- Tracks predecessors for path reconstruction

### Depth-First Search (`dfs`)
- Recursive backtracking
- Finds a path (not necessarily shortest)
- Keeps a visited map and uses recursion, so very deep graphs can overflow the stack

### A* Search (`a_star`)
- Uses a `BinaryHeap` min-priority-queue with `f(n) = g(n) + h(n)`
- Finds the lowest-cost path given finite, nonnegative edge costs and an admissible heuristic
- Discards stale queued entries that a cheaper cost has superseded

## API

| Item | Description |
|------|-------------|
| `Edge::new(from, to, cost)` | Create a weighted directed edge |
| `Graph::new()` | Create an empty graph |
| `Graph::add_edge(from, to, cost)` | Add a directed edge; panics if the cost is not finite and nonnegative |
| `Graph::add_edge_undirected(a, b, cost)` | Add edges in both directions; same cost validation |
| `Graph::neighbors(&node)` | Outgoing `(neighbor, cost)` pairs |
| `Graph::nodes()` | All distinct nodes |
| `bfs(graph, start, goal)` | BFS → `SearchResult<T>` |
| `dfs(graph, start, goal)` | DFS → `SearchResult<T>` |
| `a_star(graph, start, goal, heuristic)` | A* → `SearchResult<T>` |

`SearchResult<T>` has fields `.path: Option<Vec<T>>`, `.cost: f64`, and `.visited_count: usize`.

## Build & Test

```bash
cargo test -p graphsearch
```

## Example

```rust
use graphsearch::{bfs, dfs, a_star, Graph};

let mut g = Graph::new();
g.add_edge_undirected("A", "B", 1.0);
g.add_edge_undirected("A", "C", 2.0);
g.add_edge_undirected("B", "D", 3.0);
g.add_edge_undirected("B", "E", 1.0);
g.add_edge_undirected("C", "E", 4.0);
g.add_edge_undirected("E", "D", 1.0);

let result = bfs(&g, &"A", &"D");
println!("BFS: {:?}", result.path);

let result = dfs(&g, &"A", &"D");
println!("DFS: {:?}", result.path);

let heuristic = |n: &&str| match *n {
    "D" => 0.0, _ => 1.0,
};
let result = a_star(&g, &"A", &"D", heuristic);
println!("A*: {:?}, cost={}", result.path, result.cost);
```

Run the full example:

```bash
cargo run -p graphsearch --example demo
```

## License

Copyright Mark Watson. Apache 2 License.
