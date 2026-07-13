# Classic AI: Genetic Algorithms

Evolution solved problems that no human engineer has ever matched: the aerodynamics of a bird's wing, the energy efficiency of cellular metabolism, the organizational complexity of the mammalian immune system. Genetic algorithms borrow evolution's search strategy to solve optimization problems that defeat conventional approaches.

The core idea, introduced by John Holland at the University of Michigan in 1975, is to maintain a **population** of candidate solutions and improve it over generations through three operators:

- **Selection** — candidates that perform better on the objective function are more likely to be chosen as parents, mimicking natural selection.
- **Crossover** — two parent candidates exchange portions of their encoded solutions to produce offspring, mixing successful sub-solutions in new combinations.
- **Mutation** — random changes are applied to offspring with low probability, exploring nearby regions of the search space and preventing the population from converging prematurely.

Genetic algorithms have been applied to an extraordinary range of real problems: designing antenna shapes for NASA satellites (the algorithm discovered a shape no human engineer would have considered), optimizing neural network architectures (Neural Architecture Search), scheduling airline crew rotations, routing optical fibers in telecommunications networks, evolving trading strategies in financial markets, and designing protein sequences with desired folding properties. What these problems share is a large, combinatorial search space and an objective function that is expensive to evaluate, non-differentiable, or poorly understood analytically. GAs do not require gradients; they only need to evaluate fitness.

In this chapter we implement a flexible genetic algorithm framework in Rust, ported from the Java `genetic-algorithms` package. We use closures to represent fitness functions and learn how Rust's type system makes callback-based frameworks elegant and efficient.

The source code for this chapter is in the **genetic** crate.


## Crate Dependencies

The **genetic** crate depends on the `rand` crate for random number generation:

```toml
[package]
name = "genetic"
version = "0.1.0"
edition = "2021"

[dependencies]
rand = "0.9"
```


## Structuring Chromosomes

We encode candidate solutions as binary strings — `Vec<bool>`, where each boolean represents one gene (bit). Binary encoding is the classical GA representation. For the problems in this chapter (maximizing bit counts and matching target patterns), binary encoding is natural. For continuous optimization, each gene could encode a few bits of a floating-point value; for permutation problems like the traveling salesman problem, specialized crossover operators work with integer sequences.

```rust
#[derive(Debug, Clone)]
pub struct Chromosome {
    pub genes: Vec<bool>,
    pub fitness: f64,
}

impl Chromosome {
    fn random(n: usize) -> Self {
        let mut rng = rand::rng();
        let genes: Vec<bool> = (0..n).map(|_| rng.random_bool(0.5)).collect();
        Self {
            genes,
            fitness: f64::NEG_INFINITY,
        }
    }

    pub fn get(&self, index: usize) -> bool { self.genes[index] }
    pub fn set(&mut self, index: usize, value: bool) { self.genes[index] = value; }
    pub fn flip(&mut self, index: usize) { self.genes[index] = !self.genes[index]; }
}

impl PartialEq for Chromosome {
    fn eq(&self, other: &Self) -> bool {
        self.genes == other.genes
    }
}
```

`fitness` is initialized to `f64::NEG_INFINITY` rather than zero. This distinguishes "not yet evaluated" from "evaluated and scored zero" — an important distinction for algorithms that may skip evaluation on chromosomes that haven't changed. We implement `PartialEq` manually, comparing only genes and ignoring the fitness field, so that two chromosomes with identical genes but different fitness scores are considered equal. This matters for duplicate detection: we want to find chromosomes that encode the same solution, regardless of when their fitness was computed.


## Closures and `Fn` Traits for Fitness Evaluation

In Java, a fitness function would be represented as an interface or abstract class. In Rust, it is a generic type parameter constrained to implement the `Fn` trait. This approach has a significant advantage: the compiler generates specialized, inlined code for each concrete fitness function — no virtual dispatch, no heap allocation for the closure itself.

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

The type parameter `F` has the constraint `Fn(&[bool]) -> f64`:

- `Fn` means the closure can be called multiple times and does not consume or mutate its captured environment. This is the right choice for a fitness function called once per chromosome per generation.
- `&[bool]` is a borrowed slice — we pass a reference to the chromosome's gene vector without copying it. The slice reference borrows for the duration of the function call and is released immediately after.
- `-> f64` means the function returns a single floating-point fitness score.

If the fitness function captures local variables (like a target pattern to match), we use the `move` keyword to transfer ownership of those variables into the closure:

```rust
let target = vec![true, false, true, true];
let target_clone = target.clone();
let mut ga = GeneticAlgorithm::new(4, 20, move |genes: &[bool]| {
    genes.iter()
        .zip(target_clone.iter())
        .filter(|(&a, &b)| a == b)
        .count() as f64
});
```

The `move` keyword moves `target_clone` into the closure's captured environment. After this, `target_clone` belongs to the closure and lives as long as the `GeneticAlgorithm` struct lives. No `Arc` or `Mutex` is needed — the borrow checker ensures no other code accesses `target_clone` while the closure owns it.


## The Evolutionary Pipeline

We use **rank-based roulette wheel selection**. Each chromosome is assigned slots proportional to its rank, not its raw fitness score. The best chromosome gets the most slots, the second best gets slightly fewer, and so on. This prevents a single extremely fit individual from dominating the selection process and crowding out genetic diversity:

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

        // Build rank-based roulette wheel
        let mut roulette_wheel = Vec::new();
        let mut slots = num_chromosomes;
        for i in 0..num_chromosomes {
            for _ in 0..slots {
                roulette_wheel.push(i);
            }
            slots = slots.saturating_sub(1);
        }

        let mut ga = Self {
            chromosomes, num_genes, crossover_fraction, mutation_fraction,
            fitness_fn, roulette_wheel,
        };

        ga.calc_fitness();
        ga.sort();
        ga
    }
```

The roulette wheel is a pre-built index array. Chromosome 0 (the best, after sorting) appears most often; chromosome `n-1` (the worst) appears only once. To select a parent, we pick a random index into this array, which returns a chromosome index weighted by rank. Building the wheel once at construction time makes selection O(1) per operation.

### The Main Evolution Loop

```rust
    pub fn evolve(&mut self) {
        self.calc_fitness();
        self.sort();
        self.do_crossovers();
        self.do_mutations();
        self.remove_duplicates();
    }

    pub fn calc_fitness(&mut self) {
        for chromosome in &mut self.chromosomes {
            chromosome.fitness = (self.fitness_fn)(&chromosome.genes);
        }
    }

    pub fn sort(&mut self) {
        self.chromosomes
            .sort_by(|a, b| b.fitness.total_cmp(&a.fitness));
    }
```

Each call to `evolve` advances the population by one generation. The sequence is: evaluate fitness → sort by fitness → apply crossover → apply mutation → remove duplicates. The sort ensures the roulette wheel indices remain valid: chromosome 0 is always the current best.

### Crossover

Crossover combines the genetic material of two parents at a randomly chosen *locus* (split point). Genes before the locus come from parent 1; genes from the locus onward come from parent 2:

```rust
    fn do_crossovers(&mut self) {
        let mut rng = rand::rng();
        let num = (self.chromosomes.len() as f64 * self.crossover_fraction) as usize;
        let wheel_size = self.roulette_wheel.len();

        for i in (0..num).rev() {
            let idx = i.max(1); // Elitism: don't overwrite the best chromosome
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
```

The `i.max(1)` line implements **elitism** — a technique that guarantees the best chromosome from each generation survives to the next. We never overwrite chromosome index 0 (the current best). Elitism prevents the algorithm from accidentally losing the best solution found so far due to unlucky crossover, and empirically speeds convergence. Selecting parents from index 1 onward on the roulette wheel (with `random_range(1..wheel_size)`) similarly protects the elite chromosome from being displaced by crossover offspring.

### Mutation and Duplicate Removal

```rust
    fn do_mutations(&mut self) {
        let mut rng = rand::rng();
        let num = (self.chromosomes.len() as f64 * self.mutation_fraction) as usize;
        let pop_size = self.chromosomes.len();

        for _ in 0..num.max(1) {
            let c = rng.random_range(1..pop_size); // Never mutate chromosome 0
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
                    let g = rng.random_range(0..self.num_genes);
                    self.chromosomes[i].flip(g);
                    break;
                }
            }
        }
    }
}
```

Mutation with probability `mutation_fraction = 0.01` (1%) introduces random variation that crossover alone cannot provide. Without mutation, the population can converge to a local optimum where all chromosomes carry the same alleles at every gene position — there is no way to escape without random perturbation.

`remove_duplicates` detects identical chromosomes (using the custom `PartialEq` that compares genes) and mutates a random gene in the duplicate. This maintains genetic diversity in the population. We skip the top four chromosomes (indices 0–3) to protect the elite individuals that are driving convergence.


## Running the Example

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

The OneMax problem (maximize the count of 1 bits in a 20-bit string) converges to the global optimum — all bits set — by generation 40. The population average keeps improving toward generation 100 as the entire population converges toward the optimum. The OneMax problem is a benchmark because the fitness landscape is smooth and unimodal — there are no local optima to get trapped in, making it easy for any GA to solve.


## Wrap-up

The genetic algorithm in this chapter is a complete, working optimization engine in fewer than 250 lines of Rust. But the patterns here are worth more than the algorithm itself.

The `Fn(&[bool]) -> f64` closure type is a direct embodiment of Rust's zero-cost abstraction philosophy: you get the expressiveness of a first-class function with no runtime overhead beyond a single function call. The roulette wheel lookup table shows how pre-computation transforms an O(n) selection step into O(1). The `PartialEq` implementation that compares only genes — not fitness — demonstrates how Rust's semantic traits let you define equivalence in terms of what matters for your domain, not what happens to be stored in the struct.

Real genetic algorithm practitioners know that the parameters matter enormously: population size, crossover fraction, mutation rate, and the choice of representation can make the difference between solving a problem in seconds and failing to find any good solution. This framework exposes `with_params` for exactly that kind of experimentation.

Genetic algorithms shine when you do not know how to compute a gradient, when the objective function has discontinuities, or when the search space is so large that exhaustive methods are hopeless. The next chapter turns to a related learning algorithm — one that *does* use gradients, and that learns by adjusting real-valued weights through millions of iterations of calculus. Backpropagation neural networks are the direct ancestor of every deep learning system in use today.
