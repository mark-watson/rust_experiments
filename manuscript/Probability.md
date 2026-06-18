# Classic AI: Probability and Bayesian Inference

Statistical reasoning is core to modern AI. Whether analyzing signals, calculating uncertainties, or performing classification tasks, we need a mathematical toolset to manipulate probabilities.

In this chapter, we explore a probability and statistics toolkit. This project is ported from the Common Lisp `probability` codebase. It contains three complementary modules:

1. **`bayes`**: Bayesian inference models with sequential update capabilities.
2. **`correlation`**: Pearson $r$ and Spearman $\rho$ correlation calculations.
3. **`frequentist`**: Hypothesis testing (z-tests, chi-squared tests) and confidence intervals.

The source code for this chapter is in the **Probability** crate.


## Crate Dependencies

The **Probability** crate does not have any external dependencies in its `Cargo.toml`. It is written entirely in pure, idiomatic Rust.

```toml
[package]
name = "probability"
version = "0.1.0"
edition = "2021"
```


## Bayesian Inference with Updatable Priors

Bayes' Theorem describes the probability of an event based on prior knowledge of conditions related to the event:

$$P(H | E) = \frac{P(E | H) \cdot P(H)}{P(E)}$$

Where:
- $P(H | E)$ is the **posterior** probability (belief in hypothesis $H$ after seeing evidence $E$).
- $P(E | H)$ is the **likelihood** (probability of seeing evidence $E$ given hypothesis $H$).
- $P(H)$ is the **prior** probability (initial belief in $H$).
- $P(E)$ is the **marginal likelihood** (total probability of seeing evidence $E$ across all hypotheses).

We implement this in the `bayes` module using a `BayesModel` struct that holds a map of hypotheses to their probabilities:

```rust
use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone)]
pub struct BayesModel {
    /// Map of hypothesis label → probability
    pub priors: HashMap<String, f64>,
}

#[derive(Debug)]
pub enum BayesError {
    SumNotOne(f64),
    HypothesisNotFound(String),
}

impl std::error::Error for BayesError {}

impl fmt::Display for BayesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BayesError::SumNotOne(sum) => write!(f, "Hypothesis probabilities must sum to 1.0 (got {sum})"),
            BayesError::HypothesisNotFound(h) => write!(f, "Hypothesis not found: {h}"),
        }
    }
}
```

We validate that the initial probabilities sum to $1.0$ (within a tiny floating-point tolerance):

```rust
impl BayesModel {
    pub fn new(priors: Vec<(&str, f64)>) -> Result<Self, BayesError> {
        let mut map = HashMap::new();
        let mut sum = 0.0;
        for (h, p) in priors {
            map.insert(h.to_string(), p);
            sum += p;
        }
        if (sum - 1.0).abs() > 1e-5 {
            return Err(BayesError::SumNotOne(sum));
        }
        Ok(Self { priors: map })
    }
}
```


## Updating Beliefs with Closures

The strength of a Bayesian model lies in its ability to refine its predictions sequentially as new evidence arrives. To implement this, we define an `update` method that takes a generic closure representing the likelihood function:

```rust
impl BayesModel {
    /// Update prior probabilities based on new evidence.
    ///
    /// The `likelihood_fn` takes `(hypothesis, evidence)` and returns
    /// the probability of seeing that evidence under that hypothesis.
    pub fn update<L>(&mut self, evidence: &str, likelihood_fn: L) -> Result<(), BayesError>
    where
        L: Fn(&str, &str) -> f64,
    {
        let mut posteriors = HashMap::new();
        let mut total_probability_of_evidence = 0.0;

        // Calculate P(E | H) * P(H) for each hypothesis
        for (hyp, &prior) in &self.priors {
            let likelihood = likelihood_fn(hyp, evidence);
            let unnormalized = likelihood * prior;
            posteriors.insert(hyp.clone(), unnormalized);
            total_probability_of_evidence += unnormalized;
        }

        // Avoid division by zero if evidence is impossible
        if total_probability_of_evidence < 1e-15 {
            return Ok(());
        }

        // Normalize: P(H | E) = (P(E | H) * P(H)) / P(E)
        for val in posteriors.values_mut() {
            *val /= total_probability_of_evidence;
        }

        self.priors = posteriors;
        Ok(())
    }

    pub fn posterior(&self, hypothesis: &str) -> Result<f64, BayesError> {
        self.priors
            .get(hypothesis)
            .copied()
            .ok_or_else(|| BayesError::HypothesisNotFound(hypothesis.to_string()))
    }
}
```

This method iterates over all hypotheses, computes the unnormalized posterior values using the likelihood closure, sums them to find the marginal likelihood of the evidence, and then divides each posterior by the sum. The priors map is replaced with the newly computed posteriors, making the model ready for the next update.


## Correlation and Frequentist Modules

Our library also implements standard correlation algorithms:

- **Pearson $r$**: Measures the linear relationship between two continuous datasets.
- **Spearman $\rho$**: Measures monotonic relationships by converting raw values into ranks before calculating correlation.

The implementation details are located in `src/correlation.rs` and `src/frequentist.rs`. We represent hypothesis tests using clean return tuples, returning the z-score alongside the calculated $p$-value.


## Running the Demonstration Tests

Because this is a math library, instead of an executable example, we write detailed printout tests inside the `tests/demo_tests.rs` directory.

We can run these tests and observe their output by executing `cargo test` with the `--nocapture` flag:

```bash
cargo test -p probability -- --nocapture
```

Let's look at three interesting scenarios evaluated by these tests.

### 1. The Medical Screening Paradox

A classic Bayesian result: a rare disease affects $0.1\%$ of the population. A screening test has a $99\%$ true-positive rate (sensitivity) and a $5\%$ false-positive rate. If a patient tests positive, what is the probability they actually have the disease?

The test output shows:

```text
======================================================================
  BAYESIAN ANALYSIS: Medical Screening Test
======================================================================

Prior probabilities:
  healthy: 0.9990
  disease: 0.0010

After a POSITIVE test result:
  healthy: 0.9806
  disease: 0.0194
MAP hypothesis: healthy (98.06%)

Key insight: despite 99% sensitivity, a positive test
only yields about 1.9% probability of disease because the
disease is so rare (0.1% prevalence).
```

### 2. Sequential Bayesian Coin Tossing

We toss a coin that is either fair ($P(H)=0.5$) or biased ($P(H)=0.8$). We start with equal prior beliefs ($0.5$ each) and observe a series of flips: `H`, `H`, `T`, `H`, `H`, `H`, `H`, `T`, `H`, `H`.

The test output logs the belief update step-by-step:

```text
======================================================================
  SEQUENTIAL BAYESIAN UPDATES: Coin Fairness
======================================================================

Starting priors:
  biased: 0.5000
  fair: 0.5000

After flip 1 (H): P(fair) = 0.3846, P(biased) = 0.6154
After flip 2 (H): P(fair) = 0.2809, P(biased) = 0.7191
After flip 3 (T): P(fair) = 0.4938, P(biased) = 0.5062
After flip 4 (H): P(fair) = 0.3831, P(biased) = 0.6169
After flip 5 (H): P(fair) = 0.2797, P(biased) = 0.7203
After flip 6 (H): P(fair) = 0.1913, P(biased) = 0.8087
After flip 7 (H): P(fair) = 0.1246, P(biased) = 0.8754
After flip 8 (T): P(fair) = 0.2803, P(biased) = 0.7197
After flip 9 (H): P(fair) = 0.1908, P(biased) = 0.8092
After flip 10 (H): P(fair) = 0.1242, P(biased) = 0.8758

After 10 flips (8 heads, 2 tails):
P(biased) = 0.8758 (87.6%)
```

### 3. Frequentist z-test

We evaluate a marketing campaign. Historically, $10\%$ of visitors sign up ($p_0 = 0.10$). Under a new design, we see $130$ signups out of $1000$ visitors ($p = 0.13$). Is this difference statistically significant?

The test output reports:

```text
======================================================================
  FREQUENTIST ANALYSIS: One-Proportion z-Test
======================================================================

Null Hypothesis (H0):       p = 0.1000
Observed Proportion (p̂):    0.1300  (130 successes / 1000 trials)
Calculated z-score:         3.1623
Calculated p-value:         0.0016
95% Confidence Interval:    [0.1092, 0.1508]

Conclusion: Reject H0. The difference is statistically significant.
```


## Wrap-up

The **Probability** crate demonstrates:

- Structuring statistical models with custom validation rules in constructors.
- Refining probabilities iteratively using generic closures for likelihood functions.
- Generating output summaries by implementing the standard `Display` trait.

Next, we look at algebraic mathematics and differentiation rules.
