# Classic AI: Probability and Bayesian Inference

Before the deep learning revolution, the dominant paradigm in machine learning was probabilistic reasoning. Spam filters, medical diagnostic systems, speech recognizers, and early recommendation engines were all Bayesian systems — they maintained explicit probability distributions over hypotheses and updated those distributions as evidence arrived. Many of these systems outperformed their successors for years after neural networks became fashionable, because probability theory provides something neural networks do not: a formal framework for reasoning under uncertainty.

**Bayesian inference** is the mathematical foundation of rational belief revision. It tells you how to update your confidence in a hypothesis when you observe new evidence — not approximately, not heuristically, but exactly, given your prior beliefs and a model of how evidence relates to hypotheses. The formula, known as Bayes' theorem, is elegant:

```$
P(H | E) = \frac{P(E | H) \cdot P(H)}{P(E)}
```

This equation says: your updated belief in hypothesis `H`$ after seeing evidence `E`$ equals the likelihood of seeing that evidence if `H`$ were true, multiplied by your prior belief in `H`$, divided by the total probability of seeing that evidence across all hypotheses. Apply this repeatedly as evidence accumulates, and you get a mathematically principled learning rule.

The applications span every domain where decisions must be made under uncertainty:

- **Medical diagnosis**: Given that a patient tested positive, what is the probability they actually have the disease? (The answer is often surprisingly low for rare diseases, as we will see.)
- **Spam filtering**: Given the words in an email, what is the probability it is spam? (Naive Bayes classifiers dominated email filtering for decades.)
- **A/B testing**: Given the observed click-through rates, what is the probability that the new design genuinely outperforms the old one?
- **Fraud detection**: Given a transaction's features, what is the probability it is fraudulent?
- **Autonomous vehicles**: Given sensor readings, what are the probabilities of each possible interpretation of the environment?

This chapter explores a probability and statistics toolkit ported from the Common Lisp `probability` codebase. It contains three complementary modules:

1. **`bayes`**: Bayesian inference models with sequential update capabilities.
2. **`correlation`**: Pearson `r`$ and Spearman `\rho`$ correlation calculations.
3. **`frequentist`**: Hypothesis testing (z-tests and chi-squared tests) and confidence intervals.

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

Our `BayesModel` maintains a list of hypothesis labels with their current probabilities. The probabilities sum to approximately 1.0 in floating point, subject to rounding, and represent a complete distribution over mutually exclusive hypotheses. We use a `Vec<(String, f64)>` rather than a `HashMap` so that hypotheses keep the order the caller gave them, which makes printed output predictable.

```rust
use std::fmt;

/// Errors from Bayesian model operations.
#[derive(Debug)]
pub enum BayesError {
    /// No usable priors (empty input, or all zero) — cannot normalise.
    ZeroPriors,
    /// A prior is negative, NaN, or infinite.
    InvalidPrior(String),
    /// A likelihood is negative, NaN, or infinite.
    InvalidLikelihood(String),
    /// The marginal likelihood P(E) is zero — evidence is impossible.
    ZeroMarginal,
    /// Hypothesis not found in the model.
    HypothesisNotFound(String),
}

impl fmt::Display for BayesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BayesError::ZeroPriors => {
                write!(f, "No usable priors (empty or all zero) — cannot normalise")
            }
            BayesError::InvalidPrior(h) => {
                write!(
                    f,
                    "Invalid prior for '{h}': must be finite and non-negative"
                )
            }
            BayesError::InvalidLikelihood(h) => {
                write!(
                    f,
                    "Invalid likelihood for '{h}': must be finite and non-negative"
                )
            }
            BayesError::ZeroMarginal => {
                write!(
                    f,
                    "Marginal likelihood is zero — evidence is impossible under all hypotheses"
                )
            }
            BayesError::HypothesisNotFound(h) => {
                write!(f, "Hypothesis '{h}' not found in model")
            }
        }
    }
}

impl std::error::Error for BayesError {}

#[derive(Debug, Clone)]
pub struct BayesModel {
    /// Ordered list of (hypothesis_name, probability).
    entries: Vec<(String, f64)>,
}
```

The custom `BayesError` enum illustrates Rust's approach to typed errors. A function that returns `Result<T, BayesError>` makes every way the operation can fail part of the signature: invalid priors or likelihoods, evidence that is impossible under every hypothesis, or asking about a hypothesis the model doesn't have. The caller still decides how to handle the error, but ignoring a `Result` produces a warning and reaching the success value requires an explicit choice. Implementing `std::error::Error` (which requires `Debug` and `Display`) lets a `BayesError` work with `?` in any function that returns `Box<dyn Error>`.

Construction validates each prior, scales by the largest value to avoid overflow, and then normalizes them so they sum to approximately 1. This means callers can pass relative weights such as `[("a", 2.0), ("b", 3.0)]` and get probabilities 0.4 and 0.6. One might still see a value such as 0.9999999999999999 after adding the results, because binary floating-point arithmetic cannot represent every probability exactly:

```rust
impl BayesModel {
    /// Create a Bayes model from a list of (hypothesis, prior) pairs.
    ///
    /// Priors are automatically normalised so they sum to approximately 1.
    ///
    /// # Errors
    ///
    /// Returns [`BayesError::InvalidPrior`] for negative, NaN, or infinite
    /// priors, and [`BayesError::ZeroPriors`] when there is nothing to
    /// normalise (empty input or all-zero priors).
    pub fn new(priors: Vec<(&str, f64)>) -> Result<Self, BayesError> {
        for (name, p) in &priors {
            if !p.is_finite() || *p < 0.0 {
                return Err(BayesError::InvalidPrior(name.to_string()));
            }
        }
        let max_prior = priors
            .iter()
            .map(|(_, p)| *p)
            .fold(0.0_f64, f64::max);
        // Priors above are validated finite and non-negative. Scaling by the
        // largest value avoids overflow when adding values near f64::MAX.
        if max_prior == 0.0 {
            return Err(BayesError::ZeroPriors);
        }
        let total_scaled: f64 = priors.iter().map(|(_, p)| p / max_prior).sum();
        let entries = priors
            .into_iter()
            .map(|(name, p)| (name.to_string(), (p / max_prior) / total_scaled))
            .collect();
        Ok(Self { entries })
    }
}
```


## Updating Beliefs with Closures

The `update` method is where Bayes' theorem comes to life. It takes an evidence label and a likelihood function, then revises all hypothesis probabilities:

```rust
impl BayesModel {
    /// Apply Bayes' Theorem to update the model with new evidence.
    ///
    /// `likelihood_fn` takes `(hypothesis_name, evidence)` and returns
    /// P(evidence | hypothesis).
    ///
    /// # Rust Concept: Closures as Arguments
    ///
    /// The likelihood function is passed as a closure, allowing the caller
    /// to capture any external state needed to compute likelihoods.
    pub fn update<F>(&mut self, evidence: &str, likelihood_fn: F) -> Result<(), BayesError>
    where
        F: Fn(&str, &str) -> f64,
    {
        // Compute unnormalised posteriors, rejecting invalid likelihoods
        // before they can corrupt the model's probability invariant.
        let mut unnormalised = Vec::with_capacity(self.entries.len());
        for (hyp, prior) in &self.entries {
            let likelihood = likelihood_fn(hyp, evidence);
            if !likelihood.is_finite() || likelihood < 0.0 {
                return Err(BayesError::InvalidLikelihood(hyp.clone()));
            }
            let weighted = likelihood * prior;
            if !weighted.is_finite() {
                return Err(BayesError::InvalidLikelihood(hyp.clone()));
            }
            unnormalised.push((hyp.clone(), weighted));
        }

        let max = unnormalised
            .iter()
            .map(|(_, p)| *p)
            .fold(0.0_f64, f64::max);
        if max == 0.0 {
            return Err(BayesError::ZeroMarginal);
        }
        // Scale before summing so a set of large-but-finite unnormalised
        // values cannot make the marginal overflow to infinity.
        let total_scaled: f64 = unnormalised.iter().map(|(_, p)| p / max).sum();

        // Normalise.
        self.entries = unnormalised
            .into_iter()
            .map(|(hyp, p)| (hyp, (p / max) / total_scaled))
            .collect();

        Ok(())
    }

    /// Return the posterior probability for a specific hypothesis.
    pub fn posterior(&self, hypothesis: &str) -> Result<f64, BayesError> {
        self.entries
            .iter()
            .find(|(h, _)| h == hypothesis)
            .map(|(_, p)| *p)
            .ok_or_else(|| BayesError::HypothesisNotFound(hypothesis.to_string()))
    }

    /// Return the hypothesis with the highest probability (MAP estimate).
    pub fn maximum_a_posteriori(&self) -> Option<(&str, f64)> {
        self.entries
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(h, p)| (h.as_str(), *p))
    }
}
```

The `likelihood_fn: F` parameter is a generic closure `Fn(&str, &str) -> f64` that the caller provides. It takes a hypothesis name and an evidence label, and returns the probability of observing that evidence given that hypothesis is true. This design is flexible: the same `BayesModel` struct works for medical screening, coin fairness testing, text classification, or any other Bayesian inference problem — the domain knowledge lives in the closure.

The update first checks every returned likelihood. A negative, NaN, or infinite value produces `BayesError::InvalidLikelihood` before any state changes. If every likelihood is zero, the marginal is zero and division would produce NaN for every posterior. `update` reports that case as `BayesError::ZeroMarginal`, again leaving the model unchanged. Scaling by the largest unnormalised posterior before summing also avoids overflow in the marginal.

The normalization step divides each unnormalized posterior by the **marginal likelihood** `P(E)`$ in Bayes' formula (using a scaled form of the division in the code). After normalization, the posteriors sum to approximately 1.0 again and become the new priors for the next update. This is the mechanism that makes sequential Bayesian inference work: each `update` call is idempotent in structure, and calling it many times accumulates evidence into progressively more confident beliefs.


## Correlation and Frequentist Modules

The library also implements standard statistical tools that appear throughout data science and AI evaluation:

- **Pearson `r`$**: Measures the linear correlation between two continuous variables. A score of +1 means perfect positive linear relationship; -1 means perfect negative; 0 means no linear relationship. Used to assess feature relevance and evaluate prediction quality.
- **Spearman `\rho`$**: Measures monotonic correlation by converting raw values to ranks. More robust to outliers than Pearson because extreme values are compressed into their rank positions. The Spearman calculation re-uses the Pearson formula applied to ranks.
- **One-proportion z-test**: Tests whether an observed proportion differs significantly from a hypothesized baseline. Used in A/B testing, quality control, and any scenario where you want to know if a change made a statistically reliable difference.

- **Pearson's chi-squared test**: Tests whether observed counts across categories (for example, the six faces of a die) match an expected distribution.

The implementation details are in `src/correlation.rs` and `src/frequentist.rs`. Hypothesis tests return small result structs (`ZTestResult`, `ChiSquaredResult`) that carry the test statistic and the p-value, keeping the raw statistical evidence available to callers who want to apply their own significance thresholds. The correlation functions return `Result`, with a `CorrelationError` for inputs of different lengths or fewer than two values.


## Running the Demonstration Tests

Because this is a mathematical library, the most compelling demonstrations are in the integration test file `tests/demo_tests.rs` rather than a standalone example. Run them with `--nocapture` so their printed output is shown, and with a single test thread so the output of different tests isn't interleaved:

```bash
cargo test -p probability --test demo_tests -- --nocapture --test-threads=1
```

The output below is excerpted from that run.

### 1. The Medical Screening Paradox

This scenario illustrates what statisticians call the **base rate fallacy** — a counterintuitive consequence of Bayes' theorem that surprises even medical professionals.

Setup: a rare disease affects 0.1% of the population (`P(\text{disease}) = 0.001`$). A screening test has 99% sensitivity (true positive rate) and 5% false positive rate (the rate at which healthy people test positive).

A patient tests positive. What is the probability they actually have the disease? The intuitive answer — "99% accurate test, must be 99% likely to have the disease" — is completely wrong:

```text
======================================================================
  BAYESIAN ANALYSIS: Medical Screening Test
======================================================================

Scenario:
  A rare disease affects 0.1% of the population.
  A screening test has:
    • Sensitivity (true-positive rate):  99%
    • False-positive rate:                5%

Question: if a patient tests POSITIVE, what is the probability
that they actually have the disease?

Prior probabilities:
  P(disease) = 0.001000  (0.10%)
  P(healthy) = 0.999000  (99.90%)
After a POSITIVE test result:
  P(disease) = 0.019435  (1.94%)
  P(healthy) = 0.980565  (98.06%)
MAP hypothesis: healthy (98.06%)

Key insight: despite 99% sensitivity, a positive test
only yields about 1.9% probability of disease because the
disease is so rare (0.1% prevalence). This is exactly
the kind of counter-intuitive result Bayes' Theorem reveals.
```

The 5% false positive rate applied to the 99.9% healthy population generates far more false positives than the 99% true positive rate generates true positives. After a positive test, the patient is still far more likely to be healthy than sick. This result — that test accuracy alone is insufficient without knowing the prevalence — is critical in medical AI. Screening tools deployed to general populations need to handle this base-rate effect carefully to avoid causing more harm than good through unnecessary follow-up procedures.

### 2. Sequential Bayesian Coin Tossing

A coin is either fair (`P(H) = 0.5`$) or biased (`P(H) = 0.8`$). We start with equal prior beliefs (50/50) and observe ten flips: H, H, T, H, H, H, H, T, H, H.

The sequential update shows belief evolving flip by flip:

```text
======================================================================
  SEQUENTIAL BAYESIAN UPDATES: Coin Fairness
======================================================================

Scenario: we have a coin that is either fair (P(H)=0.5)
or biased (P(H)=0.8). We start with equal prior belief.

Starting priors:
  P(fair) = 0.500000  (50.00%)
  P(biased) = 0.500000  (50.00%)
After flip 1 (H): P(fair) = 0.3846, P(biased) = 0.6154
After flip 2 (H): P(fair) = 0.2809, P(biased) = 0.7191
After flip 3 (T): P(fair) = 0.4941, P(biased) = 0.5059
After flip 4 (H): P(fair) = 0.3790, P(biased) = 0.6210
After flip 5 (H): P(fair) = 0.2761, P(biased) = 0.7239
After flip 6 (H): P(fair) = 0.1925, P(biased) = 0.8075
After flip 7 (H): P(fair) = 0.1297, P(biased) = 0.8703
After flip 8 (T): P(fair) = 0.2714, P(biased) = 0.7286
After flip 9 (H): P(fair) = 0.1889, P(biased) = 0.8111
After flip 10 (H): P(fair) = 0.1270, P(biased) = 0.8730

After 10 flips (8 heads, 2 tails):
P(biased) = 0.8730 (87.3%)

The evidence shifts our belief toward the biased hypothesis
because we saw 8/10 heads — closer to the biased coin's 80% rate.
```

Each head increases our belief that the coin is biased. Each tail pulls it back toward fair. After 10 flips (8 heads, 2 tails), we are 87.3% confident the coin is biased. If it were truly fair, seeing 8+ heads out of 10 would happen less than 5.5% of the time — so our suspicion is well-grounded. The sequential nature of Bayesian updates is what makes it suitable for real-time applications: you update as data arrives, without needing to re-analyze the entire history.

### 3. Frequentist Chi-Squared Test

Is a die fair? We roll it 100 times and compare the observed count for each face with the count a fair die would produce on average (100 / 6 ≈ 16.7). Pearson's chi-squared statistic adds up the squared differences between observed and expected counts, each divided by the expected count. The p-value tells us how often a fair die would produce a statistic at least this large purely by chance:

```text
======================================================================
  CHI-SQUARED TEST: Is This Die Fair?
======================================================================

Test 1: 100 rolls, fairly even distribution
  Face:     1     2     3     4     5     6
  Observed:    18    16    15    17    19    15
  Expected:  16.7  16.7  16.7  16.7  16.7  16.7
  χ² = 0.8000, df = 5, p-value = 9.770333e-1
  → FAIL TO REJECT H₀ — die appears fair

Test 2: 100 rolls, suspicious number of 6s
  Face:     1     2     3     4     5     6
  Observed:    10     8    12     9    11    50
  χ² = 80.6000, df = 5, p-value = 6.285155e-16
  → REJECT H₀ — die appears loaded!
```

In the first test the counts differ only slightly from 16.7, giving a small χ² of 0.8 and a p-value of about 0.977: a fair die would produce results at least this uneven roughly 98% of the time, so we have no reason to suspect it. In the second test, 50 sixes out of 100 rolls produce χ² = 80.6 and a p-value of about 6.3 × 10⁻¹⁶: essentially impossible for a fair die, so we reject the null hypothesis that the die is fair. The p-values are computed from the chi-squared upper tail through a regularized incomplete gamma calculation, not the Wilson-Hilferty approximation. Remember the caveat stated in `frequentist.rs`: a small p-value says the data would be very unlikely *if* the die were fair; it is not the probability that the die is fair.


## Wrap-up

Probability theory is not just a mathematical curiosity for AI practitioners — it is the language in which uncertainty is expressed precisely. The Bayesian framework in this chapter gives you a rigorous foundation for problems that arise constantly in real-world AI: estimating the probability that a model's prediction is correct, deciding when you have enough data to act, combining evidence from multiple sources, and reasoning about hypotheses that cannot be directly observed.

The Rust implementation demonstrates an important design principle: the `Fn(&str, &str) -> f64` likelihood function parameter makes `BayesModel` a general-purpose inference engine. You supply the domain knowledge as a closure; the framework supplies the mathematical machinery. This is the correct boundary between library and application code — the library is maximally reusable because it knows nothing about the specific domain.

The `BayesError` enum, with its `Display` and `Error` implementations, models how professional Rust libraries handle domain-specific errors: typed variants that callers can match on, human-readable messages for display, and full compatibility with the standard error trait ecosystem.

The next chapter takes us in a different direction — from numerical probability to symbolic algebra. Instead of sampling distributions or evaluating a formula at individual points, we will manipulate mathematical expressions in their symbolic form, applying differentiation and integration rules as a human mathematician would with pencil and paper. The coefficients are still `f64` values in that implementation, but the rules act on the expression structure.
