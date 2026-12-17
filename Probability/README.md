# Probability

A probability and statistics toolkit, ported from Common Lisp `probability`.

Three modules cover complementary approaches to statistical reasoning.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| `Vec<(String, f64)>` | Bayesian model storage |
| Closures as arguments | Likelihood functions for `BayesModel::update` |
| Custom error types | `BayesError`, `CorrelationError` |
| Iterator adaptors | `map`, `zip`, `fold`, `enumerate` throughout |
| `Display` trait | Pretty-printing for models and results |
| Tuple/struct returns | `ZTestResult`, `ChiSquaredResult`, `ConfidenceInterval` |
| `PartialOrd` on `f64` | Careful NaN handling in sorting |
| `std::f64::consts` | Using π in normal CDF |

## Modules

### `bayes` — Bayesian Inference

| Function | Description |
|----------|-------------|
| `BayesModel::new(priors)` | Create model (auto-normalised) |
| `model.update(evidence, likelihood_fn)` | Apply Bayes' Theorem |
| `model.posterior(hypothesis)` | Get P(hypothesis) |
| `model.posteriors()` | Get all (hypothesis, probability) pairs |
| `model.maximum_a_posteriori()` | MAP estimate |

### `correlation` — Correlation Helpers

| Function | Description |
|----------|-------------|
| `pearson_r(xs, ys)` | Pearson product-moment correlation |
| `spearman_rho(xs, ys)` | Spearman rank-order correlation |
| `correlation_matrix(data)` | All pairwise Pearson r values |
| `mean(xs)` / `std_dev(xs)` | Basic descriptive statistics |

### `frequentist` — Hypothesis Testing

| Function | Description |
|----------|-------------|
| `phi_approx(z)` | Standard normal CDF Φ(z) |
| `chi_squared_cdf(x, df)` | Chi-squared CDF |
| `chi_squared_sf(x, df)` | Upper chi-squared tail probability used for p-values |
| `z_score(observed, expected, std_dev)` | Standard z-score |
| `z_test_proportion(successes, n, p0)` | One-sample z-test |
| `chi_squared_test(observed, expected)` | Pearson's chi-squared goodness-of-fit test |
| `chi_squared_independence_test(table)` | Pearson's chi-squared test of independence for a contingency table |
| `confidence_interval_proportion(k, n, conf)` | Wilson score CI |

## Build & Test

```bash
# Unit tests (fast, offline)
cargo test -p probability

# With output — see interesting results with detailed explanations
cargo test -p probability -- --nocapture

# Run only the demo tests with output
cargo test -p probability --test demo_tests -- --nocapture
```

## Example

```rust
use probability::bayes::BayesModel;

// A rare disease (0.1% prevalence) with a "99% accurate" test
let mut model = BayesModel::new(vec![
    ("disease", 0.001),
    ("healthy", 0.999),
]).unwrap();

model.update("positive_test", |hypothesis, _| {
    match hypothesis {
        "disease" => 0.99,  // sensitivity
        "healthy" => 0.05,  // false positive rate
        _ => 0.0,
    }
}).unwrap();

let p = model.posterior("disease").unwrap();
println!("P(disease | positive) = {:.1}%", p * 100.0);
// → only ~1.9%, NOT 99%!  This is the base rate fallacy.
```

## Source

Ported from [loving-common-lisp/src/Probability](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
