# genetic

A genetic algorithm framework ported from the Java `genetic-algorithms` package.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| Closures & `Fn` traits | Fitness function as `F: Fn(&[bool]) -> f64` |
| `rand` crate | Random initialization, mutation, crossover |
| `Vec<bool>` | Chromosome bit-string representation |
| `sort_by` + `total_cmp` | Sorting population by fitness |
| Generics | `GeneticAlgorithm<F>` parameterized by fitness function |
| `PartialEq` | Custom equality for duplicate detection |

## Algorithm

1. **Initialize** random population of bit-string chromosomes
2. **Evaluate** fitness using the provided closure
3. **Select** parents via roulette wheel (rank-based)
4. **Crossover** single-point crossover between selected parents
5. **Mutate** random bit flips at low probability
6. **Deduplicate** replace duplicate chromosomes with mutated versions
7. Repeat from step 2

## API

| Type/Function | Description |
|---------------|-------------|
| `GeneticAlgorithm::new(genes, pop, fitness_fn)` | Create a new GA |
| `ga.evolve()` | Run one generation |
| `ga.best_fitness()` | Get top fitness score |
| `ga.best_genes()` | Get best chromosome's genes |
| `ga.average_fitness()` | Population average fitness |

## Build & Test

```bash
cargo test -p genetic
```

## Example

```rust
use genetic::GeneticAlgorithm;

// OneMax: maximize number of 'true' bits
let mut ga = GeneticAlgorithm::new(20, 30, |genes: &[bool]| {
    genes.iter().filter(|&&b| b).count() as f64
});

for _ in 0..100 {
    ga.evolve();
}
println!("Best fitness: {}", ga.best_fitness());
```

Run the full example:

```bash
cargo run --example genetic-example
```

## Source

Ported from [Java-AI-Book/source-code/genetic-algorithms](https://github.com/mark-watson/Java-AI-Book).

## License

Copyright Mark Watson. Apache 2 License.
