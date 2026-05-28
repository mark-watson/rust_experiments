//! # probability
//!
//! A probability and statistics toolkit, ported from Common Lisp `probability`.
//!
//! Three modules cover complementary approaches to statistical reasoning:
//!
//! - **`bayes`** — Bayesian inference with updatable prior/posterior models
//! - **`correlation`** — Pearson r, Spearman ρ, and correlation matrices
//! - **`frequentist`** — z-tests, chi-squared tests, confidence intervals
//!
//! ## Rust Concepts Covered
//!
//! - **`HashMap`**: Bayesian model storage
//! - **Closures as arguments**: Likelihood functions for `BayesModel::update`
//! - **Custom error types**: `BayesError`, `StatsError`
//! - **Iterator adaptors**: `map`, `zip`, `fold`, `enumerate` throughout
//! - **`Display` trait**: Pretty-printing for models and results
//! - **Tuples as return types**: Multiple return values (z-score, p-value)
//! - **`PartialOrd` on `f64`**: Careful handling of NaN in sorting
//!
//! ## Example
//!
//! ```rust
//! use probability::bayes::BayesModel;
//!
//! let mut model = BayesModel::new(vec![
//!     ("disease", 0.001),
//!     ("healthy", 0.999),
//! ]).unwrap();
//!
//! model.update("positive_test", |hypothesis, _evidence| {
//!     match hypothesis {
//!         "disease" => 0.99,  // sensitivity
//!         "healthy" => 0.05,  // false positive rate
//!         _ => 0.0,
//!     }
//! }).unwrap();
//!
//! let p = model.posterior("disease").unwrap();
//! assert!(p < 0.03); // only ~1.9% despite 99% sensitivity!
//! ```

pub mod bayes;
pub mod correlation;
pub mod frequentist;
