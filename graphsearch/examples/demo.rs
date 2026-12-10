use graphsearch::{a_star, bfs, dfs, Graph};

fn main() {
    // Build a sample graph:
    //
    //     A --1-- B --3-- D
    //     |       |      /
    //     2       1    1
    //     |       |  /
    //     C --4-- E
    //
    let mut graph = Graph::new();
    graph.add_edge_undirected("A", "B", 1.0);
    graph.add_edge_undirected("A", "C", 2.0);
    graph.add_edge_undirected("B", "D", 3.0);
    graph.add_edge_undirected("B", "E", 1.0);
    graph.add_edge_undirected("C", "E", 4.0);
    graph.add_edge_undirected("E", "D", 1.0);

    println!("Graph nodes: {:?}", graph.nodes());
    println!();

    // ── BFS: shortest edge-count path ──────────────────────────────────
    let result = bfs(&graph, &"A", &"D");
    println!("BFS from A to D:");
    println!("  path:  {:?}", result.path);
    println!("  cost:  {}", result.cost);
    println!("  visited {} nodes", result.visited_count);
    println!();

    // ── DFS: any path (first found) ────────────────────────────────────
    let result = dfs(&graph, &"A", &"D");
    println!("DFS from A to D:");
    println!("  path:  {:?}", result.path);
    println!("  cost:  {}", result.cost);
    println!("  visited {} nodes", result.visited_count);
    println!();

    // ── A*: lowest-cost path ───────────────────────────────────────────
    // Admissible heuristic: 0 for goal, modest estimates for others
    let heuristic = |node: &&str| match *node {
        "A" => 2.0,
        "B" => 1.5,
        "C" => 2.5,
        "D" => 0.0, // goal
        "E" => 0.5,
        _ => 5.0,
    };
    let result = a_star(&graph, &"A", &"D", heuristic);
    println!("A* from A to D:");
    println!("  path:  {:?}", result.path);
    println!("  cost:  {}", result.cost);
    println!("  visited {} nodes", result.visited_count);
    println!();

    // ── A* search where no path exists ─────────────────────────────────
    let mut isolated = Graph::new();
    isolated.add_edge("X", "Y", 1.0);
    isolated.add_edge("Y", "Z", 1.0);
    // No edges into X — can't reach X from Y
    let result = a_star(&isolated, &"Y", &"X", |_| 0.0);
    println!("A* from Y to X (unreachable):");
    println!("  path:  {:?}", result.path);
    println!("  visited {} nodes", result.visited_count);
}
