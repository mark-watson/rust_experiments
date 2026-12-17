# mazesearch

Graph search algorithms (BFS and DFS), ported from the Java `search/graph` package.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| Traits | `GraphSearch` trait with `find_path` and `name` methods |
| Trait objects (`Box<dyn>`) | Polymorphic dispatch over BFS/DFS strategies |
| `VecDeque` | BFS queue with O(1) push_back/pop_front |
| `impl` blocks | Separate data and behavior for `Graph` |
| Recursion | DFS uses recursive backtracking |
| `Option<Vec<usize>>` | Idiomatic "found or not" return type |

## Algorithm

### Breadth-First Search (BFS)
- Uses a `VecDeque` as a FIFO queue
- Guarantees shortest path
- Tracks predecessors for path reconstruction

### Depth-First Search (DFS)
- Uses recursive backtracking
- May not find shortest path
- Memory-efficient for deep graphs

## API

| Function | Description |
|----------|-------------|
| `Graph::new(n)` | Create graph with `n` nodes |
| `Graph::add_edge(a, b)` | Add undirected edge |
| `bfs(graph, start, goal)` | BFS search → `Option<Vec<usize>>` |
| `dfs(graph, start, goal)` | DFS search → `Option<Vec<usize>>` |

## Build & Test

```bash
cargo test -p mazesearch
```

## Example

```rust
use mazesearch::{Graph, bfs, dfs};

let mut g = Graph::new(6);
g.add_edge(0, 1);
g.add_edge(1, 2);
g.add_edge(0, 3);
g.add_edge(3, 4);
g.add_edge(4, 5);
g.add_edge(2, 5);

let path = bfs(&g, 0, 5).unwrap();
println!("BFS path: {:?}", path);  // [0, 1, 2, 5] or [0, 3, 4, 5]

let path = dfs(&g, 0, 5).unwrap();
println!("DFS path: {:?}", path);
```

Run the full example:

```bash
cargo run --example mazesearch-example
```

## Source

Ported from [Java-AI-Book/source-code/search](https://github.com/mark-watson/Java-AI-Book).

## License

Copyright Mark Watson. Apache 2 License.
