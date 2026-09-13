//! # genetic
//!
//! A genetic algorithm framework ported from Java `genetic-algorithms`.
//!
//! ## Rust Concepts Covered
//!
//! - **Closures & `Fn` traits**: Fitness function passed as a closure
//! - **`rand` crate**: Random number generation for mutations/crossovers
//! - **`Vec<bool>`**: Bit-string chromosome representation
//! - **`sort_by`**: Sorting chromosomes by fitness
//! - **Trait objects**: Could be extended with `dyn Fn` fitness functions
//! - **Builder pattern**: `GeneticAlgorithm` configuration
//!
//! ## Example
//!
//! ```rust
//! use genetic::GeneticAlgorithm;
//!
//! // Maximize the number of 'true' bits (OneMax problem)
//! let mut ga = GeneticAlgorithm::new(20, 30, |chromosome: &[bool]| {
//!     chromosome.iter().filter(|&&b| b).count() as f64
//! });
//!
//! for _ in 0..100 {
//!     ga.evolve();
//! }
//!
//! let best = ga.best_fitness();
//! assert!(best > 15.0, "GA should find a good solution");
//! ```

use rand::Rng;

// ---------------------------------------------------------------------------
// Chromosome
// ---------------------------------------------------------------------------

/// A chromosome represented as a bit string with an associated fitness score.
///
/// # Rust Concept: `Vec<bool>`
///
/// Unlike Java's `BitSet`, Rust uses `Vec<bool>` for simple bit strings.
/// While not as space-efficient, it's much simpler and idiomatic for
/// learning purposes.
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

    /// Get the value of a gene.
    pub fn get(&self, index: usize) -> bool {
        self.genes[index]
    }

    /// Set the value of a gene.
    pub fn set(&mut self, index: usize, value: bool) {
        self.genes[index] = value;
    }

    /// Flip the value of a gene.
    pub fn flip(&mut self, index: usize) {
        self.genes[index] = !self.genes[index];
    }
}

impl PartialEq for Chromosome {
    fn eq(&self, other: &Self) -> bool {
        self.genes == other.genes
    }
}

// ---------------------------------------------------------------------------
// Genetic Algorithm
// ---------------------------------------------------------------------------

/// A genetic algorithm optimizer.
///
/// # Rust Concept: Closures as `Fn` traits
///
/// The fitness function is stored as a generic `F: Fn(&[bool]) -> f64`.
/// This allows passing any closure, function pointer, or callable that
/// takes a chromosome's genes and returns a fitness value.
///
/// # Type Parameters
///
/// - `F`: The fitness function type (implements `Fn(&[bool]) -> f64`)
pub struct GeneticAlgorithm<F: Fn(&[bool]) -> f64> {
    pub chromosomes: Vec<Chromosome>,
    num_genes: usize,
    crossover_fraction: f64,
    mutation_fraction: f64,
    fitness_fn: F,
    roulette_wheel: Vec<usize>,
}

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

    /// Perform crossover operations.
    fn do_crossovers(&mut self) {
        if self.num_genes < 2 || self.roulette_wheel.len() < 2 {
            return;
        }
        let mut rng = rand::rng();
        let num = (self.chromosomes.len() as f64 * self.crossover_fraction) as usize;
        let wheel_size = self.roulette_wheel.len();

        for i in (0..num).rev() {
            // Skip the best chromosome (index 0)
            let idx = i.max(1);
            let c1_idx = self.roulette_wheel[rng.random_range(1..wheel_size)];
            let c2_idx = self.roulette_wheel[rng.random_range(1..wheel_size)];

            if c1_idx != c2_idx
                && c1_idx < self.chromosomes.len()
                && c2_idx < self.chromosomes.len()
            {
                let locus = rng.random_range(1..self.num_genes);

                // Build new genes from crossover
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

    /// Perform random mutations.
    fn do_mutations(&mut self) {
        if self.chromosomes.len() < 2 || self.num_genes == 0 {
            return;
        }
        let mut rng = rand::rng();
        let num = (self.chromosomes.len() as f64 * self.mutation_fraction) as usize;
        let pop_size = self.chromosomes.len();

        for _ in 0..num.max(1) {
            // Don't mutate the best chromosome
            let c = rng.random_range(1..pop_size);
            let g = rng.random_range(0..self.num_genes);
            self.chromosomes[c].flip(g);
        }
    }

    /// Remove duplicate chromosomes by mutating duplicates.
    fn remove_duplicates(&mut self) {
        if self.num_genes == 0 {
            return;
        }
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

    /// Get the best (highest) fitness in the population.
    pub fn best_fitness(&self) -> f64 {
        self.chromosomes
            .first()
            .map(|c| c.fitness)
            .unwrap_or(f64::NEG_INFINITY)
    }

    /// Get the best chromosome's genes.
    pub fn best_genes(&self) -> &[bool] {
        &self.chromosomes[0].genes
    }

    /// Get the average fitness of the population.
    pub fn average_fitness(&self) -> f64 {
        let sum: f64 = self.chromosomes.iter().map(|c| c.fitness).sum();
        sum / self.chromosomes.len() as f64
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// OneMax problem: maximize the number of true bits.
    fn onemax_fitness(genes: &[bool]) -> f64 {
        genes.iter().filter(|&&b| b).count() as f64
    }

    #[test]
    fn test_chromosome_creation() {
        let c = Chromosome::random(10);
        assert_eq!(c.genes.len(), 10);
    }

    #[test]
    fn test_chromosome_flip() {
        let mut c = Chromosome::random(5);
        let original = c.get(0);
        c.flip(0);
        assert_ne!(c.get(0), original);
    }

    #[test]
    fn test_ga_creation() {
        let ga = GeneticAlgorithm::new(10, 20, onemax_fitness);
        assert_eq!(ga.chromosomes.len(), 20);
        assert_eq!(ga.num_genes, 10);
    }

    #[test]
    fn test_ga_evolve_improves() {
        let mut ga = GeneticAlgorithm::new(20, 30, onemax_fitness);
        let initial_best = ga.best_fitness();

        for _ in 0..200 {
            ga.evolve();
        }

        let final_best = ga.best_fitness();
        assert!(
            final_best >= initial_best,
            "GA should improve or maintain fitness: {initial_best} -> {final_best}"
        );
        assert!(
            final_best > 10.0,
            "GA should find a reasonably good solution for OneMax: {final_best}"
        );
    }

    #[test]
    fn test_ga_sorted_by_fitness() {
        let mut ga = GeneticAlgorithm::new(10, 20, onemax_fitness);
        ga.evolve();
        for window in ga.chromosomes.windows(2) {
            assert!(
                window[0].fitness >= window[1].fitness,
                "Population should be sorted by fitness"
            );
        }
    }

    #[test]
    fn test_ga_custom_fitness() {
        // Custom fitness: minimize distance from target bit pattern
        let target = [true, false, true, false, true];
        let ga = GeneticAlgorithm::new(5, 20, move |genes: &[bool]| {
            let matches = genes
                .iter()
                .zip(target.iter())
                .filter(|(&a, &b)| a == b)
                .count();
            matches as f64
        });
        assert!(ga.best_fitness() >= 0.0);
    }

    #[test]
    fn test_best_genes() {
        let ga = GeneticAlgorithm::new(10, 20, onemax_fitness);
        let genes = ga.best_genes();
        assert_eq!(genes.len(), 10);
    }

    #[test]
    fn test_fitness_fresh_after_evolve() {
        let mut ga = GeneticAlgorithm::new(10, 20, onemax_fitness);
        ga.evolve();
        let expected = onemax_fitness(ga.best_genes());
        assert_eq!(ga.best_fitness(), expected);
    }

    #[test]
    fn test_small_population_and_genes() {
        let mut ga = GeneticAlgorithm::new(2, 4, onemax_fitness);
        for _ in 0..10 {
            ga.evolve();
        }
        assert!(ga.best_fitness() >= 0.0);
    }

    #[test]
    #[should_panic]
    fn test_zero_population_rejected() {
        let _ = GeneticAlgorithm::new(10, 0, onemax_fitness);
    }

    #[test]
    fn test_average_fitness() {
        let ga = GeneticAlgorithm::new(10, 20, onemax_fitness);
        let avg = ga.average_fitness();
        // Average should be between 0 and num_genes
        assert!((0.0..=10.0).contains(&avg));
    }
}
