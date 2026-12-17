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
let target_copy = target.clone();
let mut ga = GeneticAlgorithm::new(4, 20, move |genes: &[bool]| {
    genes.iter()
        .zip(target_copy.iter())
        .filter(|(&a, &b)| a == b)
        .count() as f64
});
```

The `move` keyword moves `target_copy` into the closure's captured environment. We clone first so that `target` itself is still available afterwards (for example, to print it). After the move, `target_copy` belongs to the closure and lives as long as the `GeneticAlgorithm` struct lives. No `Arc` or `Mutex` is needed — the borrow checker ensures no other code accesses `target_copy` while the closure owns it.


## The Evolutionary Pipeline

We use **rank-based roulette wheel selection**. Each chromosome is assigned slots proportional to its rank, not its raw fitness score. The best chromosome gets the most slots, the second best gets slightly fewer, and so on. This prevents a single extremely fit individual from dominating the selection process and crowding out genetic diversity:

```rust
impl<F: Fn(&[bool]) -> f64> GeneticAlgorithm<F> {
    /// Create a new genetic algorithm.
    ///
    /// # Arguments
    ///
    /// - `num_genes`: Number of genes (bits) per chromosome
    /// - `num_chromosomes`: Population size
    /// - `fitness_fn`: Closure that scores a chromosome's genes
    ///
    /// # Example
    ///
    /// ```
    /// use genetic::GeneticAlgorithm;
    ///
    /// let ga = GeneticAlgorithm::new(10, 20, |genes: &[bool]| {
    ///     genes.iter().filter(|&&b| b).count() as f64
    /// });
    /// ```
    pub fn new(num_genes: usize, num_chromosomes: usize, fitness_fn: F) -> Self {
        Self::with_params(num_genes, num_chromosomes, 0.8, 0.01, fitness_fn)
    }

    /// Create a GA with custom crossover and mutation rates.
    pub fn with_params(
        num_genes: usize,
        num_chromosomes: usize,
        crossover_fraction: f64,
        mutation_fraction: f64,
        fitness_fn: F,
    ) -> Self {
        assert!(num_genes >= 1, "need at least 1 gene, got {num_genes}");
        assert!(
            num_chromosomes >= 2,
            "need at least 2 chromosomes, got {num_chromosomes}"
        );
        let chromosomes: Vec<Chromosome> = (0..num_chromosomes)
            .map(|_| Chromosome::random(num_genes))
            .collect();

        // Build the rank-based roulette wheel. With 4 chromosomes it is
        // [0, 0, 0, 0, 1, 1, 1, 2, 2, 3]: the best (index 0) owns 4 slots,
        // the worst (index 3) owns 1.
        let mut roulette_wheel = Vec::new();
        for rank in 0..num_chromosomes {
            let slots = num_chromosomes - rank;
            for _ in 0..slots {
                roulette_wheel.push(rank);
            }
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
```

The `assert!` checks at the top reject configurations the algorithm cannot run with (a single chromosome has no partner for crossover), failing immediately with a clear message rather than panicking later with an index-out-of-bounds error.

The roulette wheel is a pre-built index array. Chromosome 0 (the best, after sorting) appears most often; chromosome `n-1` (the worst) appears only once. To select a parent, we pick a random index into this array, which returns a chromosome index weighted by rank. Building the wheel once at construction time makes selection O(1) per operation.

### The Main Evolution Loop

```rust
    /// Run one generation: fitness → sort → crossover → mutation →
    /// deduplicate → fitness → sort, so `best_fitness` and `best_genes`
    /// describe the current population when `evolve` returns.
    pub fn evolve(&mut self) {
        self.calc_fitness();
        self.sort();
        self.do_crossovers();
        self.do_mutations();
        self.remove_duplicates();
        self.calc_fitness();
        self.sort();
    }

    /// Calculate fitness for all chromosomes.
    pub fn calc_fitness(&mut self) {
        for chromosome in &mut self.chromosomes {
            chromosome.fitness = (self.fitness_fn)(&chromosome.genes);
        }
    }

    /// Sort chromosomes by fitness (highest first).
    pub fn sort(&mut self) {
        self.chromosomes
            .sort_by(|a, b| b.fitness.total_cmp(&a.fitness));
    }
```

Each call to `evolve` advances the population by one generation. The sequence is: evaluate fitness → sort by fitness → apply crossover → apply mutation → remove duplicates → evaluate and sort again. The first sort makes the roulette wheel valid: wheel slot owners are *ranks*, so chromosome 0 must be the current best. The final evaluation and sort mean that when `evolve` returns, `best_fitness()` and `best_genes()` describe the new population rather than stale scores.

### Crossover

Crossover combines the genetic material of two parents at a randomly chosen *locus* (split point). Genes before the locus come from parent 1; genes from the locus onward come from parent 2:

```rust
    /// Pick a parent index using the rank-based roulette wheel.
    ///
    /// Better-ranked chromosomes own more slots on the wheel, so they are
    /// chosen more often.
    fn pick_parent(&self, rng: &mut impl Rng) -> usize {
        let slot = rng.random_range(0..self.roulette_wheel.len());
        self.roulette_wheel[slot]
    }

    /// Crossover: breed children from pairs of parents and let the children
    /// replace the *worst* chromosomes in the (sorted) population.
    ///
    /// Each child takes the genes before a random split point ("locus") from
    /// parent 1 and the rest from parent 2:
    ///
    /// ```text
    /// parent 1: 1 1 1 1 | 1 1      child: 1 1 1 1 0 0
    /// parent 2: 0 0 0 0 | 0 0
    ///                   ^ locus = 4
    /// ```
    fn do_crossovers(&mut self) {
        if self.num_genes < 2 {
            return; // no place to split a 1-gene chromosome
        }
        let mut rng = rand::rng();
        let pop_size = self.chromosomes.len();
        // Never replace the best chromosome at index 0 ("elitism").
        let num_children = ((pop_size as f64 * self.crossover_fraction) as usize).min(pop_size - 1);

        // 1. Breed all children first, so every parent comes from the
        //    current generation.
        let mut children: Vec<Vec<bool>> = Vec::with_capacity(num_children);
        for _ in 0..num_children {
            let parent1 = &self.chromosomes[self.pick_parent(&mut rng)].genes;
            let parent2 = &self.chromosomes[self.pick_parent(&mut rng)].genes;
            let locus = rng.random_range(1..self.num_genes);
            let mut child = parent1[..locus].to_vec();
            child.extend_from_slice(&parent2[locus..]);
            children.push(child);
        }

        // 2. Children overwrite the worst chromosomes, at the end of the list.
        for (slot, child) in self.chromosomes.iter_mut().rev().zip(children) {
            slot.genes = child;
        }
    }
```

The crossover works in two phases, and the split is deliberate:

1. **Breed.** We create all the children first, choosing each parent with `pick_parent`. The child is built from two slices: `parent1[..locus]` (genes before the split point) followed by `parent2[locus..]` (genes from the split point on). `to_vec` copies the first slice into a new `Vec`, and `extend_from_slice` appends the second.
2. **Replace.** The children then overwrite the *worst* chromosomes. `self.chromosomes.iter_mut().rev()` walks the sorted population from the end (worst first), and `.zip(children)` pairs each child with one slot, stopping when the children run out.

Breeding everything before replacing anything means every parent comes from the current generation. If we wrote children into the population while still choosing parents, a later child could be bred from an earlier child of the same generation.

Because `num_children` is capped at `pop_size - 1`, chromosome 0 is never replaced. This is **elitism**: the best chromosome from each generation always survives to the next, so the best fitness can never go down. With the default crossover fraction of 0.8 and a population of 30, crossover keeps the top 6 chromosomes and replaces the bottom 24 with children of (mostly) good parents. Mutation and duplicate removal can still change ranks 1 through 29 before the next generation is sorted.

`pick_parent` takes `rng: &mut impl Rng`: "a mutable reference to any type that implements the `Rng` trait". Passing the random number generator in, rather than creating a new one inside, is a common Rust pattern that also makes code easier to test with a seeded generator.

### Mutation and Duplicate Removal

```rust
    /// Mutation: flip one random gene in a few random chromosomes.
    ///
    /// `mutation_fraction` is the fraction of the population to mutate each
    /// generation (at least one). The best chromosome is never mutated.
    fn do_mutations(&mut self) {
        let mut rng = rand::rng();
        let pop_size = self.chromosomes.len();
        let num = ((pop_size as f64 * self.mutation_fraction) as usize).max(1);

        for _ in 0..num {
            let c = rng.random_range(1..pop_size); // skip index 0, the best
            let g = rng.random_range(0..self.num_genes);
            self.chromosomes[c].flip(g);
        }
    }

    /// Try to keep the population diverse by flipping a gene whenever a
    /// chromosome duplicates an earlier one.
    ///
    /// A chromosome gets at most `num_genes` attempts. Very small gene spaces
    /// may not contain enough unique bit strings to remove every duplicate.
    fn remove_duplicates(&mut self) {
        let mut rng = rand::rng();
        self.remove_duplicates_with_rng(&mut rng);
    }

    fn remove_duplicates_with_rng(&mut self, rng: &mut impl Rng) {
        // Index 0 (the best) is always kept as-is; later copies are changed.
        for i in 1..self.chromosomes.len() {
            for _ in 0..self.num_genes {
                if !self.chromosomes[..i].contains(&self.chromosomes[i]) {
                    break;
                }
                let g = rng.random_range(0..self.num_genes);
                self.chromosomes[i].flip(g);
            }
        }
    }
}
```

`mutation_fraction = 0.01` means that 1% of the population (but at least one chromosome) gets one random gene flipped each generation. Mutation introduces random variation that crossover alone cannot provide. Without mutation, the population can converge to a local optimum where all chromosomes carry the same alleles at every gene position — there is no way to escape without random perturbation.

`remove_duplicates` detects identical chromosomes (using the custom `PartialEq` that compares genes) and flips a random gene in each later copy. It retries up to `num_genes` times per chromosome, because one flip can create a different duplicate. `self.chromosomes[..i].contains(&self.chromosomes[i])` reads as "does any chromosome before position `i` equal the one at `i`?" Starting the loop at 1 leaves the best chromosome untouched; only its duplicates are changed. This is a best-effort diversity measure: a gene space with fewer than `population` distinct chromosomes cannot be made unique.


## Running the Example

```rust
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
```

Run it using Cargo:

```bash
$ cargo run --example genetic-example -p genetic
=== OneMax Problem (20 bits, population 30) ===

Generation  Best    Average
---------  ------  --------
        0    16.0      10.3
       20    20.0      18.3
       40    20.0      18.5
       60    20.0      18.3
       80    20.0      18.3
      100    20.0      18.1

Final best fitness: 20 / 20
Best chromosome:    11111111111111111111

=== Target Pattern Problem ===

Target pattern: 1011010011
Best result:    1011010011
Fitness: 10 / 10

All examples completed successfully!
```

The OneMax problem (maximize the count of 1 bits in a 20-bit string) reaches the global optimum — all bits set — within the first 20 generations. (Your numbers will differ from run to run, because the GA is randomized.) The population average levels off around 18 rather than reaching 20: every generation, crossover and mutation deliberately inject new, slightly worse variations, which is what keeps the search exploring. The OneMax problem is a benchmark because the fitness landscape is smooth and unimodal — there are no local optima to get trapped in, making it easy for any GA to solve. The target-pattern run shows the same machinery with a closure that captures data: the best chromosome matches the target exactly.


## Wrap-up

The genetic algorithm in this chapter is a complete, working optimization engine in about 300 lines of Rust, including comments and not counting tests. But the patterns here are worth more than the algorithm itself.

The `Fn(&[bool]) -> f64` closure type is a direct embodiment of Rust's zero-cost abstraction philosophy: you get the expressiveness of a first-class function with no runtime overhead beyond a single function call. The roulette wheel lookup table shows how pre-computation transforms an O(n) selection step into O(1). The `PartialEq` implementation that compares only genes — not fitness — demonstrates how Rust's semantic traits let you define equivalence in terms of what matters for your domain, not what happens to be stored in the struct.

Real genetic algorithm practitioners know that the parameters matter enormously: population size, crossover fraction, mutation rate, and the choice of representation can make the difference between solving a problem in seconds and failing to find any good solution. This framework exposes `with_params` for exactly that kind of experimentation.

Genetic algorithms shine when you do not know how to compute a gradient, when the objective function has discontinuities, or when the search space is so large that exhaustive methods are hopeless. The next chapter turns to a related learning algorithm — one that *does* use gradients, and that learns by adjusting real-valued weights through millions of iterations of calculus. Backpropagation neural networks are the direct ancestor of every deep learning system in use today.
