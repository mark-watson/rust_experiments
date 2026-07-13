# Classic AI: Probability and Bayesian Inference

Before the deep learning revolution, the dominant paradigm in machine learning was probabilistic reasoning. Spam filters, medical diagnostic systems, speech recognizers, and early recommendation engines were all Bayesian systems — they maintained explicit probability distributions over hypotheses and updated those distributions as evidence arrived. Many of these systems outperformed their successors for years after neural networks became fashionable, because probability theory provides something neural networks do not: a formal framework for reasoning under uncertainty.

**Bayesian inference** is the mathematical foundation of rational belief revision. It tells you how to update your confidence in a hypothesis when you observe new evidence — not approximately, not heuristically, but exactly, given your prior beliefs and a model of how evidence relates to hypotheses. The formula, known as Bayes' theorem, is elegant:

$$P(H | E) = \frac{P(E | H) \cdot P(H)}{P(E)}$$

This equation says: your updated belief in hypothesis $H$ after seeing evidence $E$ equals the likelihood of seeing that evidence if $H$ were true, multiplied by your prior belief in $H$, divided by the total probability of seeing that evidence across all hypotheses. Apply this repeatedly as evidence accumulates, and you get a mathematically principled learning rule.

The applications span every domain where decisions must be made under uncertainty:

- **Medical diagnosis**: Given that a patient tested positive, what is the probability they actually have the disease? (The answer is often surprisingly low for rare diseases, as we will see.)
- **Spam filtering**: Given the words in an email, what is the probability it is spam? (Naive Bayes classifiers dominated email filtering for decades.)
- **A/B testing**: Given the observed click-through rates, what is the probability that the new design genuinely outperforms the old one?
- **Fraud detection**: Given a transaction's features, what is the probability it is fraudulent?
- **Autonomous vehicles**: Given sensor readings, what are the probabilities of each possible interpretation of the environment?

This chapter explores a probability and statistics toolkit ported from the Common Lisp `probability` codebase. It contains three complementary modules:

1. **`bayes`**: Bayesian inference models with sequential update capabilities.
2. **`correlation`**: Pearson $r$ and Spearman $\rho$ correlation calculations.
3. **`frequentist`**: Hypothesis testing (z-tests) and confidence intervals.

The source code for this chapter is in the **Probability** crate.


## Crate Dependencies

The **Probability** crate has no external dependencies. It is written entirely in pure, idiomatic Rust:

```toml
[package]
name = "probability"
version = "0.1.0"
edition = "2021"
```


## Bayesian Inference with Updatable Priors

Our `BayesModel` maintains a map of hypothesis labels to their current probabilities. The probabilities must always sum to 1.0 — they represent a complete probability distribution over mutually exclusive hypotheses.

```rust
use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone)]
pub struct BayesModel {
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
            BayesError::SumNotOne(sum) =>
                write!(f, "Hypothesis probabilities must sum to 1.0 (got {sum})"),
            BayesError::HypothesisNotFound(h) =>
                write!(f, "Hypothesis not found: {h}"),
        }
    }
}
```

The custom `BayesError` enum illustrates Rust's approach to typed errors. A function that returns `Result<T, BayesError>` forces callers to acknowledge both the mathematical error (probabilities don't sum to 1) and the structural error (hypothesis not found). Unlike exception-based languages, the error cannot be silently swallowed — it must appear in the return type.

Construction validates that the probabilities form a valid distribution. We allow a small floating-point tolerance of $10^{-5}$ rather than requiring exact equality, because floating-point arithmetic never produces exact sums over multiple additions:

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

The `update` method is where Bayes' theorem comes to life. It takes an evidence label and a likelihood function, then revises all hypothesis probabilities:

```rust
impl BayesModel {
    pub fn update<L>(&mut self, evidence: &str, likelihood_fn: L) -> Result<(), BayesError>
    where
        L: Fn(&str, &str) -> f64,
    {
        let mut posteriors = HashMap::new();
        let mut total_probability_of_evidence = 0.0;

        // Compute P(E | H) * P(H) for each hypothesis
        for (hyp, &prior) in &self.priors {
            let likelihood = likelihood_fn(hyp, evidence);
            let unnormalized = likelihood * prior;
            posteriors.insert(hyp.clone(), unnormalized);
            total_probability_of_evidence += unnormalized;
        }

        // The denominator P(E) is the sum of all unnormalized posteriors
        if total_probability_of_evidence < 1e-15 {
            return Ok(()); // Evidence was impossible — don't update
        }

        // Normalize: P(H | E) = P(E | H) * P(H) / P(E)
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

The `likelihood_fn: L` parameter is a generic closure `Fn(&str, &str) -> f64` that the caller provides. It takes a hypothesis name and an evidence label, and returns the probability of observing that evidence given that hypothesis is true. This design is flexible: the same `BayesModel` struct works for medical screening, coin fairness testing, text classification, or any other Bayesian inference problem — the domain knowledge lives in the closure.

The normalization step divides each unnormalized posterior by `total_probability_of_evidence`, the **marginal likelihood** $P(E)$ in Bayes' formula. After normalization, the posteriors sum to 1.0 again and become the new priors for the next update. This is the mechanism that makes sequential Bayesian inference work: each `update` call is idempotent in structure, and calling it many times accumulates evidence into progressively more confident beliefs.


## Correlation and Frequentist Modules

The library also implements standard statistical tools that appear throughout data science and AI evaluation:

- **Pearson $r$**: Measures the linear correlation between two continuous variables. A score of +1 means perfect positive linear relationship; -1 means perfect negative; 0 means no linear relationship. Used to assess feature relevance and evaluate prediction quality.
- **Spearman $\rho$**: Measures monotonic correlation by converting raw values to ranks. More robust to outliers than Pearson because extreme values are compressed into their rank positions. The Spearman calculation re-uses the Pearson formula applied to ranks.
- **One-proportion z-test**: Tests whether an observed proportion differs significantly from a hypothesized baseline. Used in A/B testing, quality control, and any scenario where you want to know if a change made a statistically reliable difference.

The implementation details are in `src/correlation.rs` and `src/frequentist.rs`. Hypothesis tests return tuples of (z-score, p-value), keeping the raw statistical evidence available to callers who want to apply their own significance thresholds.


## Running the Demonstration Tests

Because this is a mathematical library, the most compelling demonstrations are in the test suite rather than a standalone example. Run them with output captured:

```bash
cargo test -p probability -- --nocapture
```

### 1. The Medical Screening Paradox

This scenario illustrates what statisticians call the **base rate fallacy** — a counterintuitive consequence of Bayes' theorem that surprises even medical professionals.

Setup: a rare disease affects 0.1% of the population ($P(\text{disease}) = 0.001$). A screening test has 99% sensitivity (true positive rate) and 5% false positive rate (the rate at which healthy people test positive).

A patient tests positive. What is the probability they actually have the disease? The intuitive answer — "99% accurate test, must be 99% likely to have the disease" — is completely wrong:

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

The 5% false positive rate applied to the 99.9% healthy population generates far more false positives than the 99% true positive rate generates true positives. After a positive test, the patient is still far more likely to be healthy than sick. This result — that test accuracy alone is insufficient without knowing the prevalence — is critical in medical AI. Screening tools deployed to general populations need to handle this base-rate effect carefully to avoid causing more harm than good through unnecessary follow-up procedures.

### 2. Sequential Bayesian Coin Tossing

A coin is either fair ($P(H) = 0.5$) or biased ($P(H) = 0.8$). We start with equal prior beliefs (50/50) and observe ten flips: H, H, T, H, H, H, H, T, H, H.

The sequential update shows belief evolving flip by flip:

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
...
After flip 10 (H): P(fair) = 0.1242, P(biased) = 0.8758

After 10 flips (8 heads, 2 tails):
P(biased) = 0.8758 (87.6%)
```

Each head increases our belief that the coin is biased. Each tail pulls it back toward fair. After 10 flips (8 heads, 2 tails), we are 87.6% confident the coin is biased. If it were truly fair, seeing 8+ heads out of 10 would happen less than 5.5% of the time — so our suspicion is well-grounded. The sequential nature of Bayesian updates is what makes it suitable for real-time applications: you update as data arrives, without needing to re-analyze the entire history.

### 3. Frequentist z-test

A marketing team runs a new website design. Historically, 10% of visitors sign up. Under the new design, 130 out of 1000 visitors signed up (13%). Is this improvement real or just noise?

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

A z-score of 3.16 corresponds to a p-value of 0.0016, meaning there is only a 0.16% chance of seeing a 3% improvement or larger by random chance if the new design had no real effect. This is strong evidence that the new design genuinely improves conversion. The 95% confidence interval [10.9%, 15.1%] tells us where the true improvement likely lies.


## Wrap-up

Probability theory is not just a mathematical curiosity for AI practitioners — it is the language in which uncertainty is expressed precisely. The Bayesian framework in this chapter gives you a rigorous foundation for problems that arise constantly in real-world AI: estimating the probability that a model's prediction is correct, deciding when you have enough data to act, combining evidence from multiple sources, and reasoning about hypotheses that cannot be directly observed.

The Rust implementation demonstrates an important design principle: the `Fn(&str, &str) -> f64` likelihood function parameter makes `BayesModel` a general-purpose inference engine. You supply the domain knowledge as a closure; the framework supplies the mathematical machinery. This is the correct boundary between library and application code — the library is maximally reusable because it knows nothing about the specific domain.

The `BayesError` enum, with its `Display` and `Error` implementations, models how professional Rust libraries handle domain-specific errors: typed variants that callers can match on, human-readable messages for display, and full compatibility with the standard error trait ecosystem.

The next chapter takes us in a different direction — from numerical probability to symbolic algebra. Instead of computing approximate floating-point answers, we will manipulate mathematical expressions in their symbolic form, applying differentiation and integration rules exactly as a human mathematician would with pencil and paper.
