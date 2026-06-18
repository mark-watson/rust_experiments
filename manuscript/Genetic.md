# Classic AI: Genetic Algorithms

Genetic algorithms (GAs) are search and optimization heuristics inspired by the process of natural selection. They maintain a population of candidate solutions (chromosomes) and evolve them over generations using selection, crossover, and mutation operators to find high-performing solutions.

In this chapter, we implement a flexible genetic algorithm framework in Rust. This project is ported from the Java `genetic-algorithms` package. We use closures to represent fitness functions and learn how to manage random selection and duplicate prevention.

The source code for this chapter is in the **genetic** crate.


## Crate Dependencies

The **genetic** crate depends on the `rand` crate to handle random generation, crossover splits, and mutation triggers:

```toml
[package]
name = "genetic"
version = "0.1.0"
edition = "2021"

[dependencies]
rand = "0.9"
```


## Structuring Chromosomes

We represent a chromosome as a bit string using a `Vec<bool>`, along with its associated fitness score:

```rust
#[derive(Debug, Clone)]
pub struct Chromosome {
    pub genes: Vec<bool>,
    pub fitness: f64,
}

impl Chromosome {
    /// Create a new random chromosome with `n` genes.
    fn random(n: usize) -> Self {
        let mut rng = rand::rng();
        let genes: Vec<bool> = (0..n).map(|_| rng.random_bool(0.5)).collect();
        Self {
            genes,
            fitness: f64::NEG_INFINITY,
        }
    }

    pub fn get(&self, index: usize) -> bool {
        self.genes[index]
    }

    pub fn set(&mut self, index: usize, value: bool) {
        self.genes[index] = value;
    }

    pub fn flip(&mut self, index: usize) {
        self.genes[index] = !self.genes[index];
    }
}

impl PartialEq for Chromosome {
    fn eq(&self, other: &Self) -> bool {
        self.genes == other.genes
    }
}
```

We derive the `Clone` and `Debug` traits, and implement `PartialEq` by comparing only the underlying genes, ignoring differences in computed fitness scores.


## Closures and `Fn` Traits for Fitness Evaluation

In Java, we would define a `FitnessFunction` interface and pass an implementing class to our optimizer. In Rust, we represent the fitness function as a generic closure matching the `Fn` trait.

```rust
pub struct GeneticAlgorithm<F: Fn(&[bool]) -> f64> {
    pub chromosomes: Vec<Chromosome>,
    num_genes: usize,
    crossover_fraction: f64,
    mutation_fraction: f64,
    fitness_fn: F,
    roulette_wheel: Vec<usize>,
}
```

### Rust Concept: Generic Closures and Lifetimes

The type parameter `F` has the constraint `Fn(&[bool]) -> f64`. This means:
- The fitness function receives a slice reference `&[bool]`, which avoids cloning the chromosome's genes vector during evaluation.
- The constraint allows us to pass any anonymous closure, function pointer, or struct implementing the callable trait.
- If the closure captures local environment variables (like a target pattern), we use the `move` keyword to transfer ownership of the variables to the closure.


## The Evolutionary Pipeline

We initialize a rank-based roulette wheel lookup table in the constructor to favor higher-ranking chromosomes for selection. The core `evolve` method runs one iteration of the genetic algorithm:

```rust
impl<F: Fn(&[bool]) -> f64> GeneticAlgorithm<F> {
    pub fn new(num_genes: usize, num_chromosomes: usize, fitness_fn: F) -> Self {
        Self::with_params(num_genes, num_chromosomes, 0.8, 0.01, fitness_fn)
    }

    pub fn with_params(
        num_genes: usize,
        num_chromosomes: usize,
        crossover_fraction: f64,
        mutation_fraction: f64,
        fitness_fn: F,
    ) -> Self {
        let chromosomes: Vec<Chromosome> = (0..num_chromosomes)
            .map(|_| Chromosome::random(num_genes))
            .collect();

        // Build roulette wheel (rank-based selection)
        let mut roulette_wheel = Vec::new();
        let mut slots = num_chromosomes;
        for i in 0..num_chromosomes {
            for _ in 0..slots {
                roulette_wheel.push(i);
            }
            slots = slots.saturating_sub(1);
        }

        let mut ga = Self {
            chromosomes,
            num_genes,
            crossover_fraction,
            mutation_fraction,
            fitness_fn,
            roulette_wheel,
        };

        ga.calc_fitness();
        ga.sort();
        ga
    }

    pub fn evolve(&mut self) {
        self.calc_fitness();
        self.sort();
        self.do_crossovers();
        self.do_mutations();
        self.remove_duplicates();
    }

    pub fn calc_fitness(&mut self) {
        for chromosome in &mut self.chromosomes {
            // Call the generic closure
            (self.fitness_fn)(&chromosome.genes);
            chromosome.fitness = (self.fitness_fn)(&chromosome.genes);
        }
    }

    pub fn sort(&mut self) {
        self.chromosomes
            .sort_by(|a, b| b.fitness.total_cmp(&a.fitness));
    }

    fn do_crossovers(&mut self) {
        let mut rng = rand::rng();
        let num = (self.chromosomes.len() as f64 * self.crossover_fraction) as usize;
        let wheel_size = self.roulette_wheel.len();

        for i in (0..num).rev() {
            // Elitism: protect the absolute best chromosome from being overwritten
            let idx = i.max(1);
            let c1_idx = self.roulette_wheel[rng.random_range(1..wheel_size)];
            let c2_idx = self.roulette_wheel[rng.random_range(1..wheel_size)];

            if c1_idx != c2_idx && c1_idx < self.chromosomes.len() && c2_idx < self.chromosomes.len() {
                let locus = rng.random_range(1..self.num_genes.max(2) - 1);

                let new_genes: Vec<bool> = (0..self.num_genes)
                    .map(|g| {
                        if g < locus {
                            self.chromosomes[c1_idx].genes[g]
                        } else {
                            self.chromosomes[c2_idx].genes[g]
                        }
                    })
                    .collect();

                if idx < self.chromosomes.len() {
                    self.chromosomes[idx].genes = new_genes;
                }
            }
        }
    }

    fn do_mutations(&mut self) {
        let mut rng = rand::rng();
        let num = (self.chromosomes.len() as f64 * self.mutation_fraction) as usize;
        let pop_size = self.chromosomes.len();

        for _ in 0..num.max(1) {
            // Elitism: don't mutate the best chromosome
            let c = rng.random_range(1..pop_size);
            let g = rng.random_range(0..self.num_genes);
            self.chromosomes[c].flip(g);
        }
    }

    fn remove_duplicates(&mut self) {
        let mut rng = rand::rng();
        let pop_size = self.chromosomes.len();

        for i in (4..pop_size).rev() {
            for j in 0..i {
                if self.chromosomes[i] == self.chromosomes[j] {
                    // Mutate a random gene to resolve redundancy
                    let g = rng.random_range(0..self.num_genes);
                    self.chromosomes[i].flip(g);
                    break;
                }
            }
        }
    }
}
```


## Running the Example

The example program (`examples/example.rs`) optimizes two problems:
1. **OneMax**: Maximize the count of `true` bits.
2. **Target Pattern**: Converge the population toward a specific target bit string.

```rust
use genetic::GeneticAlgorithm;

fn main() {
    // === OneMax problem ===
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
        ga.evolve();
    }

    let best = ga.best_genes();
    let bits: String = best.iter().map(|&b| if b { '1' } else { '0' }).collect();
    println!("\nBest chromosome: {bits}");

    // === Target pattern problem ===
    println!("\n=== Target Pattern Problem ===\n");
    let target = vec![
        true, false, true, true, false,
        true, false, false, true, true,
    ];
    let target_clone = target.clone();
    let mut ga = GeneticAlgorithm::new(10, 30, move |genes: &[bool]| {
        genes.iter()
            .zip(target_clone.iter())
            .filter(|(&a, &b)| a == b)
            .count() as f64
    });

    for _ in 0..200 {
        ga.evolve();
    }
    let best = ga.best_genes();
    let result: String = best.iter().map(|&b| if b { '1' } else { '0' }).collect();
    println!("Best result:     {result}");
}
```

Run it using Cargo:

```bash
$ cargo run --example example -p genetic
=== OneMax Problem (20 bits, population 30) ===

Generation  Best    Average
---------  ------  --------
        0    14.0      10.2
       20    19.0      16.5
       40    20.0      18.1
       60    20.0      19.0
       80    20.0      19.1
      100    20.0      19.3

Best chromosome: 11111111111111111111

=== Target Pattern Problem ===

Best result:     1011010011
```


## Wrap-up

The **genetic** crate illustrates:

- Storing evaluation algorithms dynamically using the generic `Fn` closures.
- Utilizing the `rand` crate to introduce crossover variations and mutations.
- Enforcing diversity in the population by using derived structure comparisons.

Next, we will implement a backpropagation neural network to look at classification learning using continuous values.
