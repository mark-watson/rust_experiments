//! Bayesian inference core.
//!
//! A Bayes model holds a set of hypotheses with associated probabilities.
//! `update` applies Bayes' Theorem:
//!
//!   P(H | E) = P(E | H) · P(H) / Σ_h P(E | h) · P(h)
//!
//! # Rust Concepts
//!
//! - **`Vec<(String, f64)>`** as ordered hypothesis store
//! - **Closures as function arguments**: the likelihood function
//! - **`Display` trait**: pretty-printing the model
//! - **Custom error type**: `BayesError`

use std::fmt;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// BayesModel
// ---------------------------------------------------------------------------

/// A Bayesian model: a normalised set of (hypothesis, probability) pairs.
///
/// # Example
///
/// ```rust
/// use probability::bayes::BayesModel;
///
/// let mut model = BayesModel::new(vec![
///     ("fair_coin", 0.5),
///     ("biased_coin", 0.5),
/// ]).unwrap();
///
/// // Update with evidence: we observed heads
/// model.update("heads", |hypothesis, _| {
///     match hypothesis {
///         "fair_coin" => 0.5,
///         "biased_coin" => 0.9,
///         _ => 0.0,
///     }
/// }).unwrap();
///
/// assert!(model.posterior("biased_coin").unwrap() > 0.5);
/// ```
#[derive(Debug, Clone)]
pub struct BayesModel {
    /// Ordered list of (hypothesis_name, probability).
    entries: Vec<(String, f64)>,
}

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
        let max_prior = priors.iter().map(|(_, p)| *p).fold(0.0_f64, f64::max);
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

        let max = unnormalised.iter().map(|(_, p)| *p).fold(0.0_f64, f64::max);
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

    /// Return all (hypothesis, probability) pairs.
    pub fn posteriors(&self) -> &[(String, f64)] {
        &self.entries
    }

    /// Return the hypothesis with the highest probability (MAP estimate).
    pub fn maximum_a_posteriori(&self) -> Option<(&str, f64)> {
        self.entries
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(h, p)| (h.as_str(), *p))
    }
}

impl fmt::Display for BayesModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (hyp, prob) in &self.entries {
            writeln!(f, "  P({hyp}) = {prob:.6}  ({:.2}%)", prob * 100.0)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalisation() {
        let model = BayesModel::new(vec![("a", 2.0), ("b", 3.0), ("c", 5.0)]).unwrap();
        let total: f64 = model.posteriors().iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-10);
        assert!((model.posterior("a").unwrap() - 0.2).abs() < 1e-10);
        assert!((model.posterior("b").unwrap() - 0.3).abs() < 1e-10);
        assert!((model.posterior("c").unwrap() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_zero_priors() {
        assert!(BayesModel::new(vec![("a", 0.0), ("b", 0.0)]).is_err());
    }

    #[test]
    fn test_empty_priors_rejected() {
        assert!(BayesModel::new(vec![]).is_err());
    }

    #[test]
    fn test_invalid_priors_rejected() {
        assert!(BayesModel::new(vec![("a", -1.0), ("b", 2.0)]).is_err());
        assert!(BayesModel::new(vec![("a", f64::NAN), ("b", 1.0)]).is_err());
        assert!(BayesModel::new(vec![("a", f64::INFINITY)]).is_err());
    }

    #[test]
    fn test_impossible_evidence_rejected() {
        let mut model = BayesModel::new(vec![("a", 0.5), ("b", 0.5)]).unwrap();
        assert!(model.update("impossible", |_, _| 0.0).is_err());
    }

    #[test]
    fn test_invalid_likelihood_rejected_without_changing_model() {
        let mut model = BayesModel::new(vec![("a", 0.5), ("b", 0.5)]).unwrap();
        let before = model.posteriors().to_vec();
        for bad in [f64::NAN, f64::INFINITY, -0.1] {
            let result = model.update("bad", |hyp, _| if hyp == "a" { bad } else { 1.0 });
            assert!(matches!(result, Err(BayesError::InvalidLikelihood(_))));
            assert_eq!(model.posteriors(), before.as_slice());
        }
    }

    #[test]
    fn test_large_priors_do_not_overflow() {
        let model = BayesModel::new(vec![("a", f64::MAX), ("b", f64::MAX)]).unwrap();
        assert!((model.posterior("a").unwrap() - 0.5).abs() < 1e-12);
        assert!((model.posterior("b").unwrap() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_update() {
        let mut model = BayesModel::new(vec![("fair", 0.5), ("biased", 0.5)]).unwrap();
        model
            .update("heads", |hyp, _| match hyp {
                "fair" => 0.5,
                "biased" => 0.9,
                _ => 0.0,
            })
            .unwrap();
        assert!(model.posterior("biased").unwrap() > 0.5);
    }

    #[test]
    fn test_map() {
        let model = BayesModel::new(vec![("a", 0.1), ("b", 0.9)]).unwrap();
        let (hyp, _) = model.maximum_a_posteriori().unwrap();
        assert_eq!(hyp, "b");
    }

    #[test]
    fn test_hypothesis_not_found() {
        let model = BayesModel::new(vec![("a", 1.0)]).unwrap();
        assert!(model.posterior("missing").is_err());
    }

    #[test]
    fn test_medical_screening() {
        // The classic example: rare disease, good test
        let mut model = BayesModel::new(vec![("disease", 0.001), ("healthy", 0.999)]).unwrap();
        model
            .update("positive", |hyp, _| match hyp {
                "disease" => 0.99,
                "healthy" => 0.05,
                _ => 0.0,
            })
            .unwrap();
        let p_disease = model.posterior("disease").unwrap();
        // Should be about 0.019 (1.9%), NOT 99%
        assert!(p_disease > 0.015 && p_disease < 0.025);
    }

    #[test]
    fn test_display() {
        let model = BayesModel::new(vec![("a", 0.3), ("b", 0.7)]).unwrap();
        let display = format!("{model}");
        assert!(display.contains("P(a)"));
        assert!(display.contains("P(b)"));
    }
}
