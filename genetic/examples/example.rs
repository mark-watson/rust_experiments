use genetic::GeneticAlgorithm;

/// Format genes as a bit string such as "1011".
fn bits_to_string(genes: &[bool]) -> String {
    genes.iter().map(|&b| if b { '1' } else { '0' }).collect()
}

fn main() {
    // === OneMax problem ===
    // Goal: maximize the number of 'true' bits in a 20-bit chromosome
    println!("=== OneMax Problem (20 bits, population 30) ===\n");

    let mut ga = GeneticAlgorithm::new(20, 30, |genes: &[bool]| {
        genes.iter().filter(|&&b| b).count() as f64
    });

    println!("Generation  Best    Average");
    println!("---------  ------  --------");

    for gen in 0..=100 {
        if gen % 20 == 0 {
            println!(
                "{:>9}  {:>6.1}  {:>8.1}",
                gen,
                ga.best_fitness(),
                ga.average_fitness()
            );
        }
        if gen < 100 {
            ga.evolve();
        }
    }

    println!("\nFinal best fitness: {:.0} / 20", ga.best_fitness());
    println!("Best chromosome:    {}", bits_to_string(ga.best_genes()));

    // === Target pattern problem ===
    // Goal: evolve toward a specific bit pattern
    println!("\n=== Target Pattern Problem ===\n");

    let target = vec![
        true, false, true, true, false, true, false, false, true, true,
    ];
    println!("Target pattern: {}", bits_to_string(&target));

    // The closure needs its own copy of the target: `move` transfers
    // ownership of `target_copy` into the closure.
    let target_copy = target.clone();
    let mut ga = GeneticAlgorithm::new(10, 30, move |genes: &[bool]| {
        genes
            .iter()
            .zip(target_copy.iter())
            .filter(|(&a, &b)| a == b)
            .count() as f64
    });

    for _ in 0..200 {
        ga.evolve();
    }

    println!("Best result:    {}", bits_to_string(ga.best_genes()));
    println!("Fitness: {:.0} / {}", ga.best_fitness(), target.len());

    println!("\nAll examples completed successfully!");
}
