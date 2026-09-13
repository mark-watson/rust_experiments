use mazesearch::{bfs, dfs, Graph};

fn main() {
    // Build a sample graph:
    //
    //   A(0) -- B(1) -- C(2)
    //   |               |
    //   D(3) -- E(4) -- F(5)
    //
    let mut g = Graph::with_labels(vec![
        "A".into(),
        "B".into(),
        "C".into(),
        "D".into(),
        "E".into(),
        "F".into(),
    ]);
    g.add_edge(0, 1); // A -- B
    g.add_edge(1, 2); // B -- C
    g.add_edge(0, 3); // A -- D
    g.add_edge(3, 4); // D -- E
    g.add_edge(4, 5); // E -- F
    g.add_edge(2, 5); // C -- F

    println!("Graph: A--B--C");
    println!("       |     |");
    println!("       D--E--F\n");

    // === BFS ===
    println!("=== Breadth-First Search (A → F) ===");
    match bfs(&g, 0, 5) {
        Some(path) => {
            let labels: Vec<&str> = path.iter().map(|&i| g.labels[i].as_str()).collect();
            println!("Path: {} (length {})", labels.join(" → "), path.len() - 1);
        }
        None => println!("No path found"),
    }

    // === DFS ===
    println!("\n=== Depth-First Search (A → F) ===");
    match dfs(&g, 0, 5) {
        Some(path) => {
            let labels: Vec<&str> = path.iter().map(|&i| g.labels[i].as_str()).collect();
            println!("Path: {} (length {})", labels.join(" → "), path.len() - 1);
        }
        None => println!("No path found"),
    }

    // === Disconnected graph ===
    println!("\n=== Disconnected graph ===");
    let mut g2 = Graph::new(4);
    g2.add_edge(0, 1);
    g2.add_edge(2, 3);
    println!("Graph: 0--1  2--3 (disconnected)");
    match bfs(&g2, 0, 3) {
        Some(path) => println!("BFS path: {path:?}"),
        None => println!("BFS: No path from 0 to 3 (as expected)"),
    }

    println!("\nAll examples completed successfully!");
}
